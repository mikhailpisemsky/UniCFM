"""Тесты геометрии: координаты, длины цепей, ёмкость и задержка провода."""

import numpy as np
import pytest
import torch

from unicfm.level1 import (
    Critic,
    build_dataset,
    measure,
    split_dataset,
)
from unicfm.level2 import (
    PLACEMENT_MODES,
    SITE_SIZE,
    DifferentiableSTA,
    Placement,
    apply_placement,
    blockage_violations,
    density_map,
    die_bounds,
    legalize_placement,
    make_placement,
    net_wire_lengths,
    run_exact_sta,
    smooth_net_wire_lengths,
    smooth_net_wire_lengths_from_coords,
    steiner_net_wire_lengths_from_coords,
)
from unicfm.level2.graph import CircuitGraph, Gate
from unicfm.utils import create_chain_graph, create_simple_test_graph, load_benchmark


def _place(graph, coordinates):
    """Поставить ячейки в заданные точки; габариты — один сайт."""
    num = graph.num_gates
    placement = Placement(
        x=np.array([point[0] for point in coordinates], dtype=float),
        y=np.array([point[1] for point in coordinates], dtype=float),
        width=np.ones(num, dtype=float),
        height=np.ones(num, dtype=float),
    )
    apply_placement(graph, placement)
    return placement


# --------------------------------------------------------------- длины цепей


def test_wire_lengths_are_zero_without_placement():
    """Без размещения длина каждой цепи нулевая — числа совпадают с прежними."""
    graph, _ = load_benchmark("adder4")

    lengths = net_wire_lengths(graph)

    assert lengths.shape == (graph.num_gates,)
    assert torch.all(lengths == 0)


def test_net_wire_lengths_match_manual_hpwl():
    """Длина цепи — полупериметр прямоугольника по драйверу и потребителям."""
    graph = create_simple_test_graph()
    # 0 -> AND(3), 1 -> AND(3), 2 -> OR(4), 3 -> OR(4), у 4 потребителей нет.
    _place(graph, [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)])

    lengths = net_wire_lengths(graph).numpy()

    assert lengths[0] == pytest.approx(10.0)
    assert lengths[1] == pytest.approx(10.0)
    assert lengths[2] == pytest.approx(15.0)
    assert lengths[3] == pytest.approx(15.0)
    # Цепь без потребителей провода не имеет.
    assert lengths[4] == pytest.approx(0.0)


def test_smooth_wire_lengths_match_exact_hpwl():
    """LSE-сглаженный HPWL сходится к точному при большой температуре."""
    graph = create_simple_test_graph()
    _place(graph, [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)])

    exact = net_wire_lengths(graph, dtype=torch.float64)
    smooth = smooth_net_wire_lengths(graph, tau=1e6, dtype=torch.float64)

    assert torch.allclose(smooth, exact, atol=1e-4)


def test_smooth_wire_lengths_are_zero_for_flat_placement():
    """Сглаживание не должно «придумывать» длину там, где её нет."""
    graph, _ = load_benchmark("adder4")

    smooth = smooth_net_wire_lengths(graph, tau=100.0, dtype=torch.float64)

    assert torch.all(smooth == 0)


def test_smooth_wire_lengths_gradient_matches_finite_differences():
    """Сглаженный HPWL дифференцируем по координатам — это и есть его смысл."""
    graph = create_simple_test_graph()
    xs = torch.tensor([0.0, 10.0, 0.0, 5.0, 5.0], dtype=torch.float64, requires_grad=True)
    ys = torch.tensor([0.0, 0.0, 10.0, 5.0, 20.0], dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda x, y: smooth_net_wire_lengths_from_coords(graph, x, y, tau=100.0),
        (xs, ys),
        eps=1e-6,
        atol=1e-6,
    )


# ------------------------------------------------------- физика межсоединений


def test_wire_length_raises_capacitance_and_delay():
    """Разнесение ячеек добавляет и ёмкость цепи, и задержку провода."""
    graph = create_chain_graph(levels=6, clock_period=10.0)
    sizes = np.ones(graph.num_gates)

    flat = run_exact_sta(graph, sizes)
    flat_load = float(graph.compute_loads(torch.as_tensor(sizes, dtype=torch.float64)).sum())

    apply_placement(graph, make_placement(graph, "random", seed=2))
    placed = run_exact_sta(graph, sizes)
    placed_load = float(graph.compute_loads(torch.as_tensor(sizes, dtype=torch.float64)).sum())

    assert placed_load > flat_load
    assert placed.arrival_times.max() > flat.arrival_times.max()
    assert placed.tns >= flat.tns


def test_zero_wire_capacitance_per_length_restores_flat_numbers():
    """«Пол + длина»: при нулевом коэффициенте длины на задержку не влияют."""
    graph = create_chain_graph(levels=6, clock_period=10.0)
    sizes = np.ones(graph.num_gates)
    flat = run_exact_sta(graph, sizes)

    apply_placement(graph, make_placement(graph, "random", seed=3))
    graph.c_wire_per_length = 0.0
    placed = run_exact_sta(graph, sizes)

    assert np.allclose(placed.delays, flat.delays)


def test_smoothed_sta_agrees_with_exact_when_placed():
    """Сглаженные длины не должны расходиться с точным STA на размещённой схеме."""
    graph = create_chain_graph(levels=6, clock_period=10.0)
    apply_placement(graph, make_placement(graph, "random", seed=4))
    graph.clock_period = 2.0
    sta = DifferentiableSTA(
        graph, tau=10_000.0, clock_period=2.0, wire_length_mode="smooth", wire_tau=1e5
    )

    exact = run_exact_sta(graph, sta.current_sizes())
    smoothed = sta.smooth_metrics()

    assert smoothed["tns"] == pytest.approx(exact.tns, rel=0.02, abs=1e-3)
    assert smoothed["delay"] == pytest.approx(exact.arrival_times.max(), abs=0.02)


# ------------------------------------------------------------------ размещение


def test_placement_generators_are_deterministic():
    """Зерно и индекс сэмпла полностью задают размещение."""
    graph, _ = load_benchmark("mux4")

    for mode in PLACEMENT_MODES:
        first = make_placement(graph, mode, seed=5, index=2)
        second = make_placement(graph, mode, seed=5, index=2)

        assert np.array_equal(first.as_array(), second.as_array())
        assert first.mode == mode

    with pytest.raises(ValueError):
        make_placement(graph, "no_such_mode")


def test_flat_mode_has_no_geometry():
    """Режим по умолчанию — это отсутствие размещения, а не «нулевая сетка»."""
    graph, _ = load_benchmark("mux4")

    placement = make_placement(graph, "flat")

    assert placement.is_flat
    assert not np.any(placement.as_array())


def test_non_flat_modes_fill_die_and_set_bounds():
    """Все ячейки попадают в границы die, и границы считаются по ним."""
    graph, _ = load_benchmark("mux4")

    for mode in ("random", "clustered", "wide", "tall"):
        placement = make_placement(graph, mode, seed=1, index=0)
        apply_placement(graph, placement)

        assert not placement.is_flat
        assert np.all(placement.width > 0) and np.all(placement.height > 0)
        bounds = die_bounds(graph)
        assert bounds is not None
        x0, y0, x1, y1 = bounds
        assert x0 <= placement.x.min() and placement.x.max() <= x1
        assert y0 <= placement.y.min() and placement.y.max() <= y1


def test_clustered_mode_assigns_regions():
    """Кластерный режим раскладывает связанные ячейки по именованным регионам."""
    graph, _ = load_benchmark("mux4")

    placement = make_placement(graph, "clustered", seed=1)
    apply_placement(graph, placement)

    assert placement.regions
    assert graph.regions
    assert any(gate.region for gate in graph.gates.values())


def test_density_map_counts_placed_cells():
    """Карта плотности — это распределение ячеек по клеткам сетки."""
    graph, _ = load_benchmark("adder4")

    assert float(density_map(graph, grid=8).sum()) == 0.0

    apply_placement(graph, make_placement(graph, "random", seed=0))
    counts = density_map(graph, grid=8)

    assert counts.shape == (8, 8)
    assert float(counts.sum()) == pytest.approx(float(graph.num_gates))


def test_blockage_violations_detect_overlap():
    """Ячейка внутри запрещённой области считается нарушением."""
    graph = create_simple_test_graph()
    _place(graph, [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)])

    graph.blockages = [(4.0, 4.0, 6.0, 6.0)]  # вокруг центра AND (5.5, 5.5)

    assert blockage_violations(graph) == 1

    graph.blockages = [(100.0, 100.0, 101.0, 101.0)]
    assert blockage_violations(graph) == 0


# -------------------------------------------------------------------- выборка


def test_dataset_samples_carry_placement():
    """Каждый сэмпл несёт размещение и его режим."""
    graph, _ = load_benchmark("adder4")

    dataset = build_dataset(
        [graph], samples_per_graph=3, seed=0, placement_modes=("flat", "random")
    )

    for sample in dataset:
        assert sample.placement.shape == (graph.num_gates, 4)
        assert sample.placement_mode in ("flat", "random")

    modes = {sample.placement_mode for sample in dataset}
    assert modes == {"flat", "random"}


def test_placement_changes_targets_but_not_sizes():
    """Режим размещения влияет на цели, а план размеров от него не зависит."""
    graph, _ = load_benchmark("adder4")

    flat = build_dataset([graph], samples_per_graph=4, seed=7, placement_modes=("flat",))
    placed = build_dataset([graph], samples_per_graph=4, seed=7, placement_modes=("random",))

    assert len(flat) == len(placed)
    delays_flat = []
    delays_placed = []
    for left, right in zip(flat, placed):
        assert np.array_equal(left.sizes, right.sizes)
        delays_flat.append(left.targets["delay"])
        delays_placed.append(right.targets["delay"])

    # Провод не может ускорить схему: длины только добавляют ёмкость и задержку.
    assert all(
        placed_delay >= flat_delay - 1e-12
        for placed_delay, flat_delay in zip(delays_placed, delays_flat)
    )
    assert any(
        placed_delay > flat_delay + 1e-9
        for placed_delay, flat_delay in zip(delays_placed, delays_flat)
    )


def test_split_dataset_can_hold_out_a_placement_mode():
    """Holdout по режиму размещения: незнакомая геометрия целиком в контроле."""
    graph, _ = load_benchmark("adder4")
    dataset = build_dataset(
        [graph], samples_per_graph=4, seed=1, placement_modes=("flat", "random")
    )

    train, test = split_dataset(dataset, holdout_placement="random")

    assert {sample.placement_mode for sample in test} == {"random"}
    assert {sample.placement_mode for sample in train} == {"flat"}
    assert len(train) + len(test) == len(dataset)

    with pytest.raises(ValueError):
        split_dataset(dataset, holdout_placement="no_such_mode")
    with pytest.raises(ValueError):
        split_dataset(dataset, holdout_placement="random", holdout_circuit="adder4")


def test_measure_uses_placement_applied_to_graph():
    """Точный STA видит геометрию схемы: без размещения он её и не учитывает."""
    graph, _ = load_benchmark("adder4")
    sizes = np.ones(graph.num_gates)

    flat = measure(graph, sizes)
    apply_placement(graph, make_placement(graph, "random", seed=0))
    placed = measure(graph, sizes)

    assert placed["delay"] > flat["delay"]
    assert placed["area"] == pytest.approx(flat["area"])


# --------------------------------------------------------------------- критик


def test_critic_placement_features_are_translation_invariant():
    """Нормировка на занятую область: сдвиг всего размещения не меняет признаки."""
    graph, _ = load_benchmark("mux4")
    placement = make_placement(graph, "random", seed=0)
    apply_placement(graph, placement)
    sizes = np.ones(graph.num_gates)

    base, _ = Critic.graph_to_tensors(graph, sizes, placement=placement.as_array())
    shifted = placement.as_array()
    shifted[:, :2] += 100.0
    other, _ = Critic.graph_to_tensors(graph, sizes, placement=shifted)

    assert torch.allclose(base.node_features, other.node_features, atol=1e-6)


def test_critic_features_without_placement_match_flat_placement():
    """Без размещения признаки те же, что при плоском: геометрии нет ни там, ни там."""
    graph, _ = load_benchmark("adder4")
    sizes = np.ones(graph.num_gates)

    base, _ = Critic.graph_to_tensors(graph, sizes)
    flat, _ = Critic.graph_to_tensors(graph, sizes, placement=np.zeros((graph.num_gates, 4)))

    assert torch.allclose(base.node_features, flat.node_features)


def test_critic_forward_depends_on_placement():
    """Размещение входит в предсказание, а нулевое размещение — это прежний расчёт."""
    torch.manual_seed(0)
    graph, _ = load_benchmark("mux4")
    sizes = np.full(graph.num_gates, 1.7)
    model = Critic()

    default = model.predict(graph, sizes)
    zeros = model.predict(graph, sizes, np.zeros((graph.num_gates, 4)))
    placed = model.predict(
        graph, sizes, make_placement(graph, "random", seed=0).as_array()
    )

    # Нулевое размещение не добавляет геометрии: числа те же, что и без него.
    for name in ("delay", "area", "power"):
        assert zeros[name] == pytest.approx(default[name], rel=1e-6)
    # Геометрия участвует в расчёте задержки, но не площади.
    assert placed["delay"] != pytest.approx(default["delay"], rel=1e-9)
    assert placed["area"] == pytest.approx(default["area"], rel=1e-6)


def test_critic_static_cache_distinguishes_placements():
    """Кэш не должен отдавать тензоры одного размещения для другого."""
    graph, _ = load_benchmark("mux4")
    model = Critic()
    first = make_placement(graph, "random", seed=0).as_array()
    second = make_placement(graph, "wide", seed=0).as_array()

    a = model._static_tensors(graph, first)
    b = model._static_tensors(graph, second)

    assert a is not b
    assert not torch.equal(a.wire_lengths, b.wire_lengths)
    # Повторный запрос того же размещения переиспользует посчитанное.
    assert model._static_tensors(graph, first) is a


# ------------------------------------------------------- масштаб die («края»)


def test_die_scale_scales_extent_but_not_cell_size():
    """Масштаб die растягивает координаты, но габариты ячейки остаются сайтом."""
    graph, _ = load_benchmark("mux4")
    base = make_placement(graph, "random", seed=0, die_scale=1.0)
    scaled = make_placement(graph, "random", seed=0, die_scale=2.0)

    assert np.allclose(scaled.x, 2.0 * base.x)
    assert np.allclose(scaled.y, 2.0 * base.y)
    assert np.array_equal(scaled.width, base.width)
    assert np.array_equal(scaled.height, base.height)


def test_die_scale_changes_targets():
    """Разреженный die удлиняет цепи и задержку — края плотности меняют цели."""
    graph, _ = load_benchmark("adder4")
    sizes = np.ones(graph.num_gates)

    apply_placement(graph, make_placement(graph, "random", seed=0, die_scale=1.0))
    base = measure(graph, sizes)
    apply_placement(graph, make_placement(graph, "random", seed=0, die_scale=4.0))
    sparse = measure(graph, sizes)

    assert sparse["delay"] > base["delay"]


def test_flat_mode_ignores_die_scale_and_legalize():
    graph, _ = load_benchmark("mux4")
    placement = make_placement(graph, "flat", die_scale=4.0, legalize=True)
    assert placement.is_flat


def test_die_scale_must_be_positive():
    graph, _ = load_benchmark("mux4")
    with pytest.raises(ValueError):
        make_placement(graph, "random", die_scale=0.0)


# --------------------------------------------------------- row/site легализация


def test_legalize_snaps_to_sites_and_rows():
    """После легализации координаты и ширина кратны сайту."""
    graph, _ = load_benchmark("adder4")
    placement = make_placement(graph, "random", seed=0, die_scale=0.5)

    legal = legalize_placement(placement)

    assert np.allclose(legal.x % SITE_SIZE, 0.0)
    assert np.allclose(legal.y % SITE_SIZE, 0.0)
    assert np.allclose(legal.width % SITE_SIZE, 0.0)
    assert np.all(legal.width >= SITE_SIZE)


def test_legalize_removes_overlaps_within_rows():
    """Ячейки одного ряда не пересекаются: упакованы курсором свободного сайта."""
    graph, _ = load_benchmark("adder4")
    placement = make_placement(graph, "random", seed=0, die_scale=0.5)

    legal = legalize_placement(placement)

    rows = np.round(legal.y / SITE_SIZE).astype(int)
    for row in np.unique(rows):
        ids = np.where(rows == row)[0]
        order = ids[np.argsort(legal.x[ids])]
        for left, right in zip(order[:-1], order[1:]):
            assert legal.x[left] + legal.width[left] <= legal.x[right] + 1e-9


def test_legalize_is_deterministic_and_keeps_rows():
    graph, _ = load_benchmark("mux4")
    placement = make_placement(graph, "random", seed=1)

    first = legalize_placement(placement)
    second = legalize_placement(placement)

    assert np.array_equal(first.as_array(), second.as_array())
    assert np.array_equal(
        np.round(first.y / SITE_SIZE), np.round(placement.y / SITE_SIZE)
    )


def test_legalize_flat_is_unchanged():
    graph, _ = load_benchmark("mux4")
    placement = make_placement(graph, "flat")
    assert legalize_placement(placement) is placement


def test_make_placement_legalize_flag():
    graph, _ = load_benchmark("adder4")
    legal = make_placement(graph, "random", seed=0, die_scale=0.5, legalize=True)
    assert np.allclose(legal.x % SITE_SIZE, 0.0)


# --------------------------------------------------------- оценка длины Штейнера


def test_steiner_equals_hpwl_for_low_fanout():
    """Для цепей с ≤3 пинами RSMT точен и равен HPWL — прежние числа не меняются."""
    graph = create_simple_test_graph()
    _place(graph, [(0, 0), (10, 0), (0, 10), (5, 5), (5, 20)])

    hpwl = net_wire_lengths(graph, model="hpwl")
    steiner = net_wire_lengths(graph, model="steiner")

    assert torch.equal(hpwl, steiner)


def test_steiner_adds_length_for_branching_net():
    """Драйвер + 3 потребителя в углах квадрата: HPWL = 2, остовное дерево = 3."""
    graph = CircuitGraph(name="fanout4")
    driver = graph.add_gate(Gate(id=0, type="BUF"))
    graph.mark_primary_input(driver.id)
    for gate_id in range(1, 4):
        graph.add_gate(Gate(id=gate_id, type="BUF"))
        graph.add_edge(0, gate_id)
        graph.mark_primary_output(gate_id)
    _place(graph, [(0, 0), (1, 0), (0, 1), (1, 1)])

    hpwl = net_wire_lengths(graph, model="hpwl").numpy()
    steiner = net_wire_lengths(graph, model="steiner").numpy()

    assert hpwl[0] == pytest.approx(2.0)
    assert steiner[0] == pytest.approx(3.0)


def test_steiner_not_shorter_than_hpwl():
    graph, _ = load_benchmark("mux8")
    apply_placement(graph, make_placement(graph, "random", seed=0))

    hpwl = net_wire_lengths(graph, model="hpwl", dtype=torch.float64)
    steiner = net_wire_lengths(graph, model="steiner", dtype=torch.float64)

    assert torch.all(steiner >= hpwl - 1e-9)


def test_steiner_from_coords_matches_graph_model():
    graph, _ = load_benchmark("dec38")
    placement = make_placement(graph, "random", seed=0)
    apply_placement(graph, placement)

    from_graph = net_wire_lengths(graph, model="steiner", dtype=torch.float64)
    from_coords = steiner_net_wire_lengths_from_coords(
        graph, placement.x, placement.y, dtype=torch.float64
    )

    assert torch.equal(from_graph, from_coords)


def test_wire_length_model_invalid_raises():
    graph, _ = load_benchmark("mux4")
    with pytest.raises(ValueError):
        net_wire_lengths(graph, model="no_such_model")


# ------------------------------------------------------------- слой металла


def test_metal_layer_reduces_wire_delay():
    """Верхний слой металла снижает сопротивление провода и задержку драйвера."""
    graph = create_chain_graph(levels=6, clock_period=10.0)
    apply_placement(graph, make_placement(graph, "random", seed=2))
    sizes = np.ones(graph.num_gates)

    base = run_exact_sta(graph, sizes)
    for gate in graph.gates.values():
        gate.metal_layer = 2
    layered = run_exact_sta(graph, sizes)

    assert np.all(layered.delays <= base.delays + 1e-12)
    assert layered.arrival_times.max() < base.arrival_times.max()


def test_metal_layer_default_keeps_numbers():
    graph = create_chain_graph(levels=6, clock_period=10.0)
    apply_placement(graph, make_placement(graph, "random", seed=2))
    sizes = np.ones(graph.num_gates)

    base = run_exact_sta(graph, sizes)
    for gate in graph.gates.values():
        gate.metal_layer = 1
    again = run_exact_sta(graph, sizes)

    assert np.array_equal(base.delays, again.delays)
