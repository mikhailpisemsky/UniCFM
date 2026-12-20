"""Тесты глобальной трассировки: RUDY-спрос, detour и признак загруженности в критике."""

import dataclasses

import numpy as np
import pytest
import torch

from unicfm.level1 import Critic, build_dataset, dataset_fingerprint
from unicfm.level2 import (
    DifferentiableSTA,
    apply_placement,
    make_placement,
    net_wire_lengths,
    run_exact_sta,
)
from unicfm.level2.geometry import wire_lengths_from_placement
from unicfm.level2.routing import (
    CONGESTION_GRID,
    effective_wire_lengths,
    estimate_congestion,
)
from unicfm.utils import create_chain_graph, create_simple_test_graph, load_benchmark


def _place(graph, coordinates):
    """Поставить ячейки в заданные точки; габариты — один сайт."""
    from unicfm.level2 import Placement

    num = graph.num_gates
    placement = Placement(
        x=np.array([point[0] for point in coordinates], dtype=float),
        y=np.array([point[1] for point in coordinates], dtype=float),
        width=np.ones(num, dtype=float),
        height=np.ones(num, dtype=float),
    )
    apply_placement(graph, placement)
    return placement


# --------------------------------------------------------------- RUDY-спрос


def test_congestion_is_zero_without_placement():
    """Без размещения трассировать нечего: все карты и признаки нулевые."""
    graph, _ = load_benchmark("adder4")

    routing = estimate_congestion(graph)

    assert routing.grid_map.shape == (CONGESTION_GRID, CONGESTION_GRID)
    assert not np.any(routing.demand)
    assert not np.any(routing.per_gate)
    assert not np.any(routing.per_net)


def test_rudy_demand_conserves_total_wirelength():
    """Интеграл спроса RUDY равен суммарной длине цепей: спрос ничего не теряет."""
    graph, _ = load_benchmark("adder4")
    apply_placement(graph, make_placement(graph, "random", seed=0))

    routing = estimate_congestion(graph)
    lengths = net_wire_lengths(graph, dtype=torch.float64).numpy()

    assert routing.demand.sum() == pytest.approx(lengths.sum(), rel=1e-9)


def test_congestion_map_is_relative():
    """Относительная загруженность: среднее по занятым бинам равно единице."""
    graph, _ = load_benchmark("mux8")
    apply_placement(graph, make_placement(graph, "clustered", seed=1))

    routing = estimate_congestion(graph)
    occupied = routing.grid_map > 0

    assert np.any(occupied)
    assert routing.grid_map[occupied].mean() == pytest.approx(1.0)
    assert np.all(routing.grid_map >= 0)


def test_per_net_congestion_is_mean_over_pin_bins():
    """Загруженность цепи — среднее по бинам её пинов; признак узла — бин ячейки."""
    graph = create_simple_test_graph()
    coordinates = [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)]
    _place(graph, coordinates)
    grid = 4

    routing = estimate_congestion(graph, grid=grid)

    # Ручной расчёт бинов: центр ячейки в сетке по занятой области размещения.
    x = np.array([point[0] for point in coordinates], dtype=float)
    y = np.array([point[1] for point in coordinates], dtype=float)
    die_width, die_height = 11.0, 21.0  # max(x + 1), max(y + 1)
    column = np.clip(((x + 0.5) / die_width * grid).astype(int), 0, grid - 1)
    row = np.clip(((y + 0.5) / die_height * grid).astype(int), 0, grid - 1)
    bins = row * grid + column
    flat_map = routing.grid_map.ravel()

    for gate in graph.gates.values():
        pins = [gate.id] + list(gate.fanout)
        expected_net = float(np.mean([flat_map[bins[pin]] for pin in pins]))
        assert routing.per_net[gate.id] == pytest.approx(expected_net)
        assert routing.per_gate[gate.id] == pytest.approx(flat_map[bins[gate.id]])


def test_degenerate_bbox_still_has_wire_length():
    """Цепь нулевой высоты не должна терять длину."""
    graph = create_simple_test_graph()
    _place(graph, [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)])

    lengths = net_wire_lengths(graph, dtype=torch.float64).numpy()

    # Цепь 3 вертикальна (bbox нулевой ширины), но её длина не нулевая.
    assert lengths[3] > 0
    # Спрос её вклад сохраняет — сохранение длины проверяет отдельный тест.
    assert estimate_congestion(graph).demand.sum() > 0.0

# ------------------------------------------------------------------ blockages


def test_blockages_raise_congestion_of_covered_bins():
    """Запрещённая область отнимает свободную площадь: загруженность её бинов растёт."""
    graph = create_simple_test_graph()
    _place(graph, [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)])

    base = estimate_congestion(graph)
    # Бин ячейки 4 обязан быть занятым спросом цепи 3: строка карты = y, столбец = x.
    assert base.per_gate[4] > 0
    # Область вокруг ячейки 4 — потребителя цепи 3, пинов цепи 0 она не касается.
    graph.blockages = [(4.0, 19.0, 7.0, 21.0)]
    blocked = estimate_congestion(graph)

    assert blocked.per_gate[4] > base.per_gate[4]
    assert blocked.per_net[3] > base.per_net[3]
    # Нормировка на среднее поднимает все бины, поэтому сравниваем отношение.
    assert blocked.per_net[3] / blocked.per_net[0] > base.per_net[3] / base.per_net[0]


def test_blockages_keep_rudy_demand_and_normalization():
    """Blockages меняют загруженность, но не спрос: интеграл длины сохраняется."""
    graph, _ = load_benchmark("adder4")
    apply_placement(graph, make_placement(graph, "random", seed=0))

    base = estimate_congestion(graph)
    lengths = net_wire_lengths(graph, dtype=torch.float64).numpy()
    # Без запрещённых областей загруженность — чистая нормировка спроса.
    assert base.grid_map[base.demand > 0].mean() == pytest.approx(1.0)

    graph.blockages = [(0.0, 0.0, 2.0, 2.0)]
    blocked = estimate_congestion(graph)

    assert np.array_equal(blocked.demand, base.demand)
    assert blocked.demand.sum() == pytest.approx(lengths.sum(), rel=1e-9)
    assert blocked.grid_map[blocked.grid_map > 0].mean() == pytest.approx(1.0)


def test_fully_blocked_die_keeps_congestion_finite():
    """Полностью закрытый die не даёт бесконечность, а равномерный зажим сокращается."""
    graph, _ = load_benchmark("adder4")
    apply_placement(graph, make_placement(graph, "random", seed=0))

    base = estimate_congestion(graph)
    graph.blockages = [(-100.0, -100.0, 100.0, 100.0)]
    blocked = estimate_congestion(graph)

    assert np.all(np.isfinite(blocked.grid_map))
    assert np.all(np.isfinite(blocked.per_net))
    # Одинаковая свободная доля во всех бинах уходит в нормировку.
    assert np.allclose(blocked.grid_map, base.grid_map, rtol=1e-9)


def test_graph_tensor_cache_distinguishes_blockages():
    """Смена запрещённых областей на том же графе инвалидирует кэш tensor_data."""
    graph = create_simple_test_graph()
    _place(graph, [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)])
    graph.congestion_alpha = 0.5

    base = graph.tensor_data()["congestion"].clone()
    graph.blockages = [(4.0, 19.0, 7.0, 21.0)]
    blocked = graph.tensor_data()["congestion"]

    assert not torch.equal(base, blocked)


def test_critic_cache_distinguishes_blockages():
    """Кэш размещения критика различает blockages: длины цепей зависят от них."""
    graph = create_simple_test_graph()
    placement = _place(graph, [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)]).as_array()
    graph.congestion_alpha = 0.5
    model = Critic()

    base = model._static_tensors(graph, placement)
    # Бин ячейки 4 закрыт целиком: загруженность цепи 3 обязана измениться.
    graph.blockages = [(4.0, 19.0, 7.0, 21.0)]
    blocked = model._static_tensors(graph, placement)

    assert base is not blocked
    assert not torch.equal(base.wire_lengths, blocked.wire_lengths)


# -------------------------------------------------------------------- detour


def test_effective_lengths_identity_and_monotonicity():
    """α=0 — тождество; detour только удлиняет цепи и растёт с α."""
    lengths = torch.tensor([0.0, 5.0, 20.0], dtype=torch.float64)
    congestion = np.array([0.0, 1.0, 2.0])

    assert torch.equal(effective_wire_lengths(lengths, congestion, 0.0), lengths)

    low = effective_wire_lengths(lengths, congestion, 0.1)
    high = effective_wire_lengths(lengths, congestion, 0.5)
    assert torch.all(low >= lengths)
    assert torch.all(high >= low)
    assert float(high[2]) == pytest.approx(20.0 * (1.0 + 0.5 * 2.0))


def test_exact_sta_detour_only_adds_delay():
    """Точный STA с α>0 не ускоряет схему; α=0 возвращает прежние числа бит-в-бит."""
    graph = create_chain_graph(levels=6, clock_period=10.0)
    apply_placement(graph, make_placement(graph, "random", seed=2))
    sizes = np.ones(graph.num_gates)

    base = run_exact_sta(graph, sizes)
    graph.congestion_alpha = 0.5
    detour = run_exact_sta(graph, sizes)

    assert np.all(detour.delays >= base.delays - 1e-12)
    assert detour.arrival_times.max() > base.arrival_times.max()

    graph.congestion_alpha = 0.0
    restored = run_exact_sta(graph, sizes)
    assert np.array_equal(restored.delays, base.delays)


def test_smoothed_sta_agrees_with_exact_when_congestion_enabled():
    """Сглаженный STA с detour сходится с точным STA на той же схеме."""
    graph = create_chain_graph(levels=6, clock_period=2.0)
    apply_placement(graph, make_placement(graph, "random", seed=4))
    graph.congestion_alpha = 0.3
    sta = DifferentiableSTA(
        graph, tau=10_000.0, clock_period=2.0, wire_length_mode="smooth", wire_tau=1e5
    )

    exact = run_exact_sta(graph, sta.current_sizes())
    smoothed = sta.smooth_metrics()

    assert smoothed["delay"] == pytest.approx(exact.arrival_times.max(), rel=0.02, abs=0.05)


# ---------------------------------------------------- признак загруженности


def test_critic_congestion_feature_enters_prediction():
    """Критик получает загруженность по узлам и длины с detour; предсказание конечно."""
    torch.manual_seed(0)
    graph, _ = load_benchmark("mux4")
    graph.congestion_alpha = 0.5
    sizes = np.full(graph.num_gates, 1.7)
    placement = make_placement(graph, "random", seed=0).as_array()

    circuit, sizes_tensor = Critic.graph_to_tensors(graph, sizes, placement=placement)

    assert circuit.congestion.shape == (graph.num_gates,)
    assert torch.any(circuit.congestion > 0)
    # L_eff >= L: detour только удлиняет цепи.
    raw = wire_lengths_from_placement(graph, placement)
    assert torch.all(circuit.wire_lengths >= raw - 1e-6)
    assert torch.any(circuit.wire_lengths > raw + 1e-6)

    model = Critic()
    output = model(circuit, sizes_tensor)
    for name in ("delay", "area", "power"):
        assert torch.isfinite(output[name])

    # Без трассировки те же размещение и размеры дают другие длины и нулевой признак.
    graph.congestion_alpha = 0.0
    base_circuit, _ = Critic.graph_to_tensors(graph, sizes, placement=placement)
    assert base_circuit.congestion.numel() == 0
    assert not torch.equal(base_circuit.wire_lengths, circuit.wire_lengths)


def test_critic_cache_distinguishes_congestion_alpha():
    """Смена α на том же графе инвалидирует кэш размещения."""
    graph, _ = load_benchmark("mux4")
    model = Critic()
    placement = make_placement(graph, "random", seed=0).as_array()

    base = model._static_tensors(graph, placement)
    graph.congestion_alpha = 0.5
    detour = model._static_tensors(graph, placement)

    assert base is not detour
    assert not torch.equal(base.wire_lengths, detour.wire_lengths)
    assert base.congestion.numel() == 0
    assert detour.congestion.numel() == graph.num_gates


def test_gradcheck_with_congestion_in_double_precision():
    """Признак загруженности не ломает дифференцируемость метрик по размерам."""
    graph = create_simple_test_graph()
    placement = make_placement(graph, "random", seed=1).as_array()
    graph.congestion_alpha = 0.5

    circuit, _ = Critic.graph_to_tensors(
        graph, np.ones(graph.num_gates), placement=placement
    )
    circuit = dataclasses.replace(circuit, node_features=circuit.node_features.double())
    model = Critic().double()
    sizes = torch.tensor(
        [1.2, 1.4, 1.6, 1.8, 1.5], dtype=torch.float64, requires_grad=True
    )

    def metrics(sizes_tensor):
        output = model(circuit, sizes_tensor)
        return tuple(output[name] for name in ("delay", "area", "power"))

    assert torch.autograd.gradcheck(metrics, (sizes,), eps=1e-6, atol=1e-6, rtol=1e-4)


# ------------------------------------------------------------------- выборка


def test_congestion_raises_dataset_targets():
    """Detour входит в цели выборки: задержки с трассировкой не меньше прежних."""
    graph, _ = load_benchmark("adder4")

    base = build_dataset([graph], samples_per_graph=2, seed=0, placement_modes=("random",))
    graph.congestion_alpha = 0.5
    detour = build_dataset([graph], samples_per_graph=2, seed=0, placement_modes=("random",))

    assert len(base) == len(detour)
    for left, right in zip(base, detour):
        assert np.array_equal(left.sizes, right.sizes)
        assert right.targets["delay"] >= left.targets["delay"] - 1e-12
    assert any(
        right.targets["delay"] > left.targets["delay"] + 1e-9
        for left, right in zip(base, detour)
    )


def test_dataset_fingerprint_tracks_routing_inputs():
    """Кэш выборки инвалидируется при любом входе, который меняет цели."""
    graph, _ = load_benchmark("adder4")

    base = dataset_fingerprint([graph], samples_per_graph=2, seed=0)

    graph.congestion_alpha = 0.5
    detour = dataset_fingerprint([graph], samples_per_graph=2, seed=0)
    assert base != detour

    graph.blockages = [(0.0, 0.0, 1.0, 1.0)]
    assert detour != dataset_fingerprint([graph], samples_per_graph=2, seed=0)

    graph.wire_length_model = "steiner"
    assert base != dataset_fingerprint([graph], samples_per_graph=2, seed=0)


# --------------------------------------------------------- модель длины Штейнера


def test_rudy_demand_conserves_steiner_wirelength():
    """Спрос RUDY сохраняет суммарную длину и в режиме Штейнера."""
    graph, _ = load_benchmark("mux8")
    apply_placement(graph, make_placement(graph, "random", seed=0))
    graph.wire_length_model = "steiner"

    routing = estimate_congestion(graph)
    lengths = net_wire_lengths(graph, dtype=torch.float64, model="steiner").numpy()

    assert routing.demand.sum() == pytest.approx(lengths.sum(), rel=1e-9)


def test_critic_cache_distinguishes_wire_length_model():
    """Смена модели длины на том же графе инвалидирует кэш размещения критика."""
    graph, _ = load_benchmark("dec38")
    model = Critic()
    placement = make_placement(graph, "random", seed=0).as_array()

    base = model._static_tensors(graph, placement)
    graph.wire_length_model = "steiner"
    steiner = model._static_tensors(graph, placement)

    assert base is not steiner
    assert not torch.equal(base.wire_lengths, steiner.wire_lengths)
