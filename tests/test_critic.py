"""Тесты критика (Level 1): датасет, обучение, сохранение весов."""

import dataclasses
import os

import numpy as np
import pytest
import torch

from unicfm.level1 import (
    DEFAULT_EDGE_SAMPLES,
    FEATURE_SCHEMA,
    METRIC_NAMES,
    PHYSICAL_COLUMNS,
    PHYSICAL_FEATURES,
    PHYSICAL_SCALES,
    Critic,
    build_dataset,
    build_dataset_parallel,
    dataset_fingerprint,
    load_or_build_dataset,
    measure,
    measure_with_endpoints,
    plan_sizes,
    split_dataset,
)
from unicfm.level1.critic import tns_from_arrivals
from unicfm.level1.critic.training import (
    init_head_priors,
    reference_scales,
    validation_report,
)
from unicfm.level2 import LIBRARY_COLUMNS, run_exact_sta
from unicfm.level2.geometry import SITE_SIZE
from unicfm.level2.graph import CircuitGraph, Gate
from unicfm.utils import load_benchmark


def test_measure_matches_exact_sta_and_library():
    graph, _ = load_benchmark("adder4")
    sizes = np.full(graph.num_gates, 1.7)

    targets = measure(graph, sizes)
    exact = run_exact_sta(graph, sizes)
    tensor = torch.as_tensor(sizes, dtype=torch.float64)
    endpoints = graph.primary_outputs or list(range(graph.num_gates))

    assert targets["delay"] == pytest.approx(float(exact.arrival_times[endpoints].max()))
    assert targets["area"] == pytest.approx(float(graph.area(tensor)))
    assert targets["power"] == pytest.approx(float(graph.power(tensor)))
    assert set(targets) == set(METRIC_NAMES)


def test_measure_takes_delay_at_outputs_not_internal_nodes():
    """Цель по задержке — время прихода на выходе, даже если у него есть потребители."""
    graph = CircuitGraph(name="po_with_fanout")
    for gate_id in range(2):
        gate = graph.add_gate(Gate(id=gate_id, type="INPUT", name=f"pi{gate_id}"))
        graph.mark_primary_input(gate.id)
    mid = graph.add_gate(Gate(id=2, type="AND", name="mid"))
    graph.add_edge(0, mid.id)
    graph.add_edge(1, mid.id)
    graph.mark_primary_output(mid.id)  # выход, у которого есть потребитель
    tail = graph.add_gate(Gate(id=3, type="BUF", name="tail"))
    graph.add_edge(mid.id, tail.id)

    sizes = np.ones(graph.num_gates)
    exact = run_exact_sta(graph, sizes)
    targets = measure(graph, sizes)

    assert targets["delay"] == pytest.approx(float(exact.arrival_times[mid.id]))
    assert targets["delay"] < float(exact.arrival_times.max())


def test_measure_with_endpoints_matches_exact_sta():
    """Плотная цель — это ровно времена прихода точного STA на каждом выходе."""
    graph, _ = load_benchmark("adder4")
    sizes = np.full(graph.num_gates, 1.3)

    targets, arrivals = measure_with_endpoints(graph, sizes)
    exact = run_exact_sta(graph, sizes)
    endpoints = graph.primary_outputs

    assert arrivals.shape == (len(endpoints),)
    assert np.allclose(arrivals, exact.arrival_times[endpoints])
    # Скалярная задержка остаётся максимумом по тому же вектору.
    assert targets["delay"] == pytest.approx(float(arrivals.max()))


def test_dataset_samples_carry_endpoint_arrivals():
    """Каждый сэмпл несёт вектор по всем выходам своей схемы."""
    graph, _ = load_benchmark("mux4")

    dataset = build_dataset([graph], samples_per_graph=2, seed=0)

    for sample in dataset:
        exact = run_exact_sta(sample.graph, sample.sizes)
        expected = exact.arrival_times[sample.graph.primary_outputs]
        assert sample.endpoint_arrivals.shape == (len(sample.graph.primary_outputs),)
        assert np.allclose(sample.endpoint_arrivals, expected)


def test_tns_from_endpoint_arrivals_matches_exact_sta():
    """TNS из вектора выходов и такта совпадает с точным STA: TNS = Σ max(0, arrival − clock)."""
    graph, _ = load_benchmark("adder4")
    clock = 2.2
    graph.clock_period = clock
    sizes = np.ones(graph.num_gates)

    _, arrivals = measure_with_endpoints(graph, sizes)
    exact = run_exact_sta(graph, sizes, clock_period=clock)

    tns = float(np.maximum(0.0, arrivals - clock).sum())
    assert tns == pytest.approx(exact.tns)


def test_dense_endpoint_loss_adds_term_and_gradients():
    """Плотный член лосса неотрицателен и проводит градиент до размеров."""
    torch.manual_seed(0)
    graph, _ = load_benchmark("adder4")
    model = Critic()
    sizes = np.full(graph.num_gates, 1.7)
    circuit, _ = Critic.graph_to_tensors(graph, sizes)
    targets, arrivals = measure_with_endpoints(graph, sizes)
    expected = torch.tensor([targets[name] for name in METRIC_NAMES], dtype=torch.float32)
    scale = expected.abs().clamp_min(1e-6)
    endpoint_expected = torch.as_tensor(arrivals, dtype=torch.float32)
    endpoint_scale = scale[0].clamp_min(1e-6)

    sizes_tensor = torch.tensor(sizes, dtype=torch.float32, requires_grad=True)
    scalar_only = model._batch_loss([(circuit, sizes_tensor, expected, scale)])
    with_dense = model._batch_loss(
        [(circuit, sizes_tensor, expected, scale, endpoint_expected, endpoint_scale)]
    )

    # Плотный член — MSE, поэтому он только добавляет к скалярному лоссу.
    assert float(with_dense.detach()) >= float(scalar_only.detach()) - 1e-6

    with_dense.backward()
    assert sizes_tensor.grad is not None
    assert torch.all(torch.isfinite(sizes_tensor.grad))
    assert torch.any(sizes_tensor.grad != 0)


def test_build_dataset_starts_from_unit_sizes():
    graph, _ = load_benchmark("adder4")

    dataset = build_dataset([graph], samples_per_graph=3, seed=0)

    # Первый сэмпл — единичные размеры: остальные строятся вокруг них.
    assert np.allclose(dataset[0].sizes, 1.0)
    # Случайные наборы добавляются к однородным масштабам и краевым наборам.
    assert len(dataset) > 3
    for sample in dataset:
        assert np.all(sample.sizes >= 0.5) and np.all(sample.sizes <= 4.0)


def test_build_dataset_adds_edge_samples_near_size_bounds():
    """Краевые наборы уводят средний размер к границам, а не только к 2.25."""
    graph, _ = load_benchmark("adder4")

    dataset = build_dataset([graph], samples_per_graph=0, seed=0)

    small = [
        sample
        for sample in dataset
        if 0.5 < float(np.mean(sample.sizes)) < 1.4 and float(np.std(sample.sizes)) > 0.0
    ]
    large = [
        sample
        for sample in dataset
        if 3.1 < float(np.mean(sample.sizes)) < 4.0 and float(np.std(sample.sizes)) > 0.0
    ]
    # Разброс внутри набора отличает краевые сэмплы от однородных масштабов.
    assert small and large
    assert len(small) + len(large) == DEFAULT_EDGE_SAMPLES


def test_split_dataset_is_disjoint_and_keeps_every_circuit():
    adder, _ = load_benchmark("adder4")
    mux, _ = load_benchmark("mux4")
    dataset = build_dataset([adder, mux], samples_per_graph=5, seed=1)

    train, test = split_dataset(dataset, test_fraction=0.3, seed=0)

    assert len(train) + len(test) == len(dataset)
    train_ids = {id(sample) for sample in train}
    assert not train_ids & {id(sample) for sample in test}
    # Разбиение идёт внутри каждой схемы, поэтому обе схемы есть в обеих частях.
    assert {id(sample.graph) for sample in train} == {id(sample.graph) for sample in test}


def test_split_dataset_can_hold_out_a_whole_circuit():
    adder, _ = load_benchmark("adder4")
    mux, _ = load_benchmark("mux4")
    dataset = build_dataset([adder, mux], samples_per_graph=5, seed=1)

    train, test = split_dataset(dataset, holdout_circuit="mux4")

    # Схема целиком в контроле — проверка переноса на незнакомую топологию.
    assert {sample.graph.name for sample in test} == {"mux4"}
    assert {sample.graph.name for sample in train} == {"adder4"}
    assert len(train) + len(test) == len(dataset)

    with pytest.raises(ValueError):
        split_dataset(dataset, holdout_circuit="no_such_circuit")


def test_graph_to_tensors_shapes():
    graph, _ = load_benchmark("adder4")
    sizes = np.ones(graph.num_gates)

    circuit, sizes_tensor = Critic.graph_to_tensors(graph, sizes)

    assert circuit.node_features.shape == (graph.num_gates, Critic().node_feature_dim)
    # Первые столбцы — физика ячейки (без one-hot типа), остальные признаки её не расширяют.
    assert Critic().physical_dim == PHYSICAL_FEATURES
    assert sizes_tensor.shape == (graph.num_gates,)
    # Рёбра «драйвер -> потребитель».
    assert circuit.edge_src.shape == circuit.edge_dst.shape == (graph.num_edges,)
    assert circuit.fanin_index.shape[0] == graph.num_gates
    assert circuit.fanin_mask.shape == circuit.fanin_index.shape
    # Уровни покрывают каждый вентиль ровно один раз.
    level_ids = [int(gate_id) for level in circuit.levels for gate_id in level]
    assert len(level_ids) == graph.num_gates
    assert set(level_ids) == set(graph.gates)
    assert {int(endpoint) for endpoint in circuit.endpoints} == set(graph.primary_outputs)


def test_predict_keeps_interface_before_training():
    graph, _ = load_benchmark("adder4")

    prediction = Critic().predict(graph, np.ones(graph.num_gates))

    assert set(prediction) == set(METRIC_NAMES)
    assert all(np.isfinite(value) for value in prediction.values())


def test_static_tensors_are_cached_per_graph():
    adder, _ = load_benchmark("adder4")
    mux, _ = load_benchmark("mux4")
    model = Critic(hidden_dim=8, num_layers=1)

    first = model._static_tensors(adder)
    second = model._static_tensors(adder)
    other = model._static_tensors(mux)

    # Повторный запрос той же схемы не пересобирает тензоры.
    assert first is second
    # Другая схема даёт свои тензоры нужного размера.
    assert other.node_features.shape[0] == mux.num_gates
    assert other is not first


def test_predict_matches_uncached_path():
    graph, _ = load_benchmark("mux4")
    sizes = np.full(graph.num_gates, 2.0)
    model = Critic(hidden_dim=8, num_layers=1)

    cached_prediction = model.predict(graph, sizes)

    circuit, sizes_tensor = Critic.graph_to_tensors(graph, sizes)
    with torch.no_grad():
        reference = model.forward(circuit, sizes_tensor)

    for name in METRIC_NAMES:
        assert cached_prediction[name] == pytest.approx(float(reference[name]), rel=1e-6)


def test_fit_reduces_loss_and_marks_model_trained():
    torch.manual_seed(0)
    graph, _ = load_benchmark("mux4")
    dataset = build_dataset([graph], samples_per_graph=8, seed=0)
    model = Critic(hidden_dim=16, num_layers=2)

    assert not model.is_trained
    losses = model.fit(dataset, epochs=40, learning_rate=1e-2, batch_size=4, seed=0)

    assert len(losses) == 40
    assert losses[-1] < losses[0]
    assert model.is_trained


def test_save_and_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    graph, _ = load_benchmark("mux4")
    dataset = build_dataset([graph], samples_per_graph=4, seed=0)
    sizes = np.full(graph.num_gates, 2.0)

    model = Critic(hidden_dim=16, num_layers=2)
    model.fit(dataset, epochs=5, batch_size=4, seed=0)
    path = model.save(tmp_path / "critic.pt")
    restored = Critic.load(path)

    assert restored.is_trained
    assert restored.hidden_dim == model.hidden_dim
    for name in METRIC_NAMES:
        assert restored.predict(graph, sizes)[name] == pytest.approx(
            model.predict(graph, sizes)[name], rel=1e-5
        )


def test_save_records_feature_schema_and_load_rejects_mismatch(tmp_path):
    """load отклоняет веса с другим смыслом столбцов — и переставленные, и старые."""
    model = Critic()
    path = model.save(tmp_path / "critic.pt")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["feature_schema"] == FEATURE_SCHEMA
    assert payload["physical_columns"] == list(PHYSICAL_COLUMNS)

    # Достаточно переставить столбцы: состав тот же, а смысл признаков уже другой.
    shuffled = dict(payload, physical_columns=list(reversed(PHYSICAL_COLUMNS)))
    torch.save(shuffled, path)
    with pytest.raises(ValueError):
        Critic.load(path)

    # Веса прежней архитектуры (one-hot типов) схемы признаков вообще не несут.
    legacy = dict(payload)
    legacy.pop("feature_schema")
    torch.save(legacy, path)
    with pytest.raises(ValueError, match="feature schema"):
        Critic.load(path)


def test_load_rejects_weights_with_incompatible_heads(tmp_path):
    """Несовместимая форма голов отклоняется с понятной ошибкой, а не падением torch."""
    model = Critic()
    path = model.save(tmp_path / "old.pt")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    # Прежние головы были таблицами по типу ячейки: другая ширина входа.
    payload["state_dict"]["delay_head.0.weight"] = torch.zeros(4, 3)
    torch.save(payload, path)

    with pytest.raises(ValueError, match="architecture"):
        Critic.load(path)


def test_smooth_max_is_exact_for_equal_inputs():
    """Смещение LSE вычитается явно: на равных входах максимум точен."""
    model = Critic()

    equal = torch.full((4,), 0.5)
    assert float(model._smooth_max(equal)) == pytest.approx(0.5, abs=1e-6)

    # На неравных входах результат лежит в [max - log(k)/tau, max].
    mixed = torch.tensor([0.1, 0.9, 0.4])
    result = float(model._smooth_max(mixed))
    bound = float(np.log(mixed.numel()) / model.smooth_temperature)
    # Нижняя граница достигается, когда вклады не-максимальных входов уходят
    # в ноль; сравнение с запасом на округление float32.
    assert 0.9 - bound - 1e-6 <= result <= 0.9


def test_fit_target_stats_exclude_internal_validation():
    """Нормировка целей считается только по обучающей части (без утечки контроля)."""
    graph, _ = load_benchmark("mux4")
    dataset = build_dataset([graph], samples_per_graph=8, seed=0)
    model = Critic(hidden_dim=8, num_layers=1)

    fraction = 0.25
    model.fit(dataset, epochs=2, batch_size=4, seed=0, validation_fraction=fraction)

    n = len(dataset)
    order = np.random.default_rng(0).permutation(n)
    validation_size = max(1, min(int(round(n * fraction)), n - 1))
    train_targets = np.array(
        [
            [dataset[i].targets[name] for name in METRIC_NAMES]
            for i in order[validation_size:]
        ]
    )

    assert model.target_mean.numpy() == pytest.approx(train_targets.mean(axis=0), rel=1e-5)
    assert model.target_std.numpy() == pytest.approx(train_targets.std(axis=0), rel=1e-5)


def test_heads_are_shared_networks_over_cell_physics():
    """Головы — общие сети «физика -> коэффициенты»: одна сеть на все ячейки."""
    model = Critic(hidden_dim=16, num_layers=3)

    for head in (
        model.delay_head,
        model.cell_capacitance,
        model.area_head,
        model.power_head,
    ):
        assert isinstance(head, torch.nn.Sequential)
        # Вход — только физические параметры ячейки, а не one-hot её типа.
        assert head[0].in_features == model.physical_dim
        # Голова что-то предсказывает: ширина выхода задаётся архитектурой.
        assert head[-1].out_features > 0


def test_area_is_proportional_to_scale_without_constant_term():
    """Площадь строго пропорциональна однородному масштабу, а не аффинна."""
    model = Critic()
    graph, _ = load_benchmark("mux4")
    areas = [
        model.predict(graph, np.full(graph.num_gates, scale))["area"]
        for scale in (1.0, 2.0, 3.0)
    ]
    assert areas[1] == pytest.approx(2.0 * areas[0], rel=1e-4, abs=1e-4)
    assert areas[2] == pytest.approx(3.0 * areas[0], rel=1e-4, abs=1e-4)


def test_physical_features_follow_physical_columns():
    """Столбцы физики берутся по имени: c_wire из LIBRARY_COLUMNS их не сдвигает."""
    graph, _ = load_benchmark("mux4")
    features = Critic._node_features(graph)

    for gate_id in range(graph.num_gates):
        parameters = graph.cell_for(graph.gates[gate_id].type).parameters()
        for index, column in enumerate(PHYSICAL_COLUMNS):
            source = LIBRARY_COLUMNS.index(column)
            expected = float(parameters[source]) / PHYSICAL_SCALES[index]
            assert features[gate_id, index] == pytest.approx(expected)


def test_zero_area_and_power_correction_gives_exact_analytics():
    """Нулевая лог-поправка голов area/power даёт точные формулы графа."""
    graph, _ = load_benchmark("mux4")
    sizes = np.linspace(0.6, 3.4, graph.num_gates)
    tensor = torch.as_tensor(sizes, dtype=torch.float64)

    model = Critic()
    with torch.no_grad():
        for head in (model.area_head, model.power_head):
            head[-1].weight.zero_()
            head[-1].bias.zero_()

    prediction = model.predict(graph, sizes)

    assert prediction["area"] == pytest.approx(float(graph.area(tensor)), rel=1e-4)
    assert prediction["power"] == pytest.approx(float(graph.power(tensor)), rel=1e-4)


def test_primary_input_arrival_ignores_its_own_delay():
    """Вход схемы стартует с нуля: задержка ячейки входа не влияет на приход."""
    graph = CircuitGraph(name="pi_as_output")
    pi = graph.add_gate(Gate(id=0, type="INPUT", name="pi0"))
    graph.mark_primary_input(pi.id)
    graph.mark_primary_output(pi.id)

    model = Critic()
    baseline = model.predict(graph, np.ones(graph.num_gates))

    # Делаем задержку каждой ячейки явно ненулевой: на входе это не должно сказаться.
    with torch.no_grad():
        model.delay_head[-1].bias.fill_(5.0)

    changed = model.predict(graph, np.ones(graph.num_gates))
    for name in METRIC_NAMES:
        assert changed[name] == pytest.approx(baseline[name], rel=1e-6, abs=1e-6)
    assert changed["delay"] == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------- нормировка функции потерь
#
# Лосс проверяется отдельно от сети: forward подменяется заглушкой.


def _loss_sample(graph, sizes, targets, scale):
    """Один элемент батча ``_batch_loss``: схема, размеры, цели и эталон масштаба."""
    circuit, sizes_tensor = Critic.graph_to_tensors(graph, sizes)
    expected = torch.tensor([float(targets[name]) for name in METRIC_NAMES], dtype=torch.float32)
    reference = torch.tensor([float(scale[name]) for name in METRIC_NAMES], dtype=torch.float32)
    return circuit, sizes_tensor, expected, reference


def _stub_forward(model, monkeypatch, predicted):
    """Подменить ``forward`` фиксированными предсказаниями по метрикам."""

    def forward(circuit, sizes):
        return {
            name: torch.tensor(float(predicted[name]), dtype=torch.float32)
            for name in METRIC_NAMES
        }

    monkeypatch.setattr(model, "forward", forward)


def test_batch_loss_responds_to_relative_error_not_absolute_scale(monkeypatch):
    """Лосс реагирует на относительную ошибку, а не на абсолютный масштаб целей."""
    graph, _ = load_benchmark("adder4")
    model = Critic()
    sizes = np.ones(graph.num_gates)

    def loss_for(expected_values, factor):
        targets = dict(zip(METRIC_NAMES, expected_values))
        predicted = {name: factor * targets[name] for name in METRIC_NAMES}
        _stub_forward(model, monkeypatch, predicted)
        # Эталон масштаба в пределе одной схемы — её собственные цели.
        return float(model._batch_loss([_loss_sample(graph, sizes, targets, targets)]))

    small = loss_for((2.5, 120.0, 4.0), 1.1)
    large = loss_for((2500.0, 120000.0, 4000.0), 1.1)
    # Одна и та же относительная ошибка даёт одинаковый вклад независимо от величины.
    assert large == pytest.approx(small, rel=1e-5)

    # Точное предсказание вклада не даёт, а рост ошибки его увеличивает.
    assert loss_for((2.5, 120.0, 4.0), 1.0) == pytest.approx(0.0, abs=1e-12)
    assert loss_for((2.5, 120.0, 4.0), 1.5) > small > 0.0


def test_batch_loss_sums_samples_and_fit_averages_by_batch_size(monkeypatch):
    """``_batch_loss`` суммирует сэмплы, а среднее по батчу делает вызывающий."""
    graph, _ = load_benchmark("adder4")
    # Член на худшую ошибку — один на батч, а не на сэмпл: для проверки
    # посэмплной суммы он выключается.
    model = Critic(worst_loss_weight=0.0)
    sizes = np.ones(graph.num_gates)
    small = _loss_sample(
        graph, sizes, {"delay": 2.0, "area": 100.0, "power": 4.0},
        {"delay": 2.0, "area": 100.0, "power": 4.0},
    )
    large = _loss_sample(
        graph, sizes, {"delay": 4.0, "area": 200.0, "power": 8.0},
        {"delay": 4.0, "area": 200.0, "power": 8.0},
    )

    _stub_forward(model, monkeypatch, {"delay": 2.5, "area": 110.0, "power": 4.5})

    batched = float(model._batch_loss([small, large])) / 2
    averaged = (float(model._batch_loss([small])) + float(model._batch_loss([large]))) / 2

    assert batched == pytest.approx(averaged, rel=1e-6)


def test_batch_loss_applies_sample_weight(monkeypatch):
    """Седьмой элемент батча — вес сэмпла (приоритет источника цели)."""
    graph, _ = load_benchmark("adder4")
    # Вес источника умножает посэмплный лосс; член на худшую ошибку от
    # источника не зависит и для этой проверки выключается.
    model = Critic(worst_loss_weight=0.0)
    sizes = np.ones(graph.num_gates)
    targets = {"delay": 2.0, "area": 100.0, "power": 4.0}
    sample = _loss_sample(graph, sizes, targets, targets)
    # Вес идёт после плотной цели; пустой вектор её выключает.
    empty = torch.zeros(0)

    _stub_forward(model, monkeypatch, {"delay": 2.5, "area": 110.0, "power": 4.5})

    plain = float(model._batch_loss([sample]))
    weighted = float(model._batch_loss([sample + (empty, empty, 3.0)]))

    assert weighted == pytest.approx(3.0 * plain, rel=1e-6)


def test_batch_loss_is_finite_when_circuit_targets_are_zero(monkeypatch):
    """Вырожденный эталон (нулевые цели схемы) не даёт inf благодаря clamp_min(1e-6)."""
    graph, _ = load_benchmark("adder4")
    model = Critic()
    sizes = np.ones(graph.num_gates)
    targets = {name: 0.0 for name in METRIC_NAMES}
    scale = {name: 1e-6 for name in METRIC_NAMES}

    _stub_forward(model, monkeypatch, {name: 1e-3 for name in METRIC_NAMES})
    loss = float(model._batch_loss([_loss_sample(graph, sizes, targets, scale)]))

    assert np.isfinite(loss)


def test_batch_loss_log_delay_penalizes_underestimation_more(monkeypatch):
    """Лог-таргет: недооценка delay штрафуется сильнее переоценки той же величины."""
    graph, _ = load_benchmark("adder4")
    model = Critic(worst_loss_weight=0.0)
    sizes = np.ones(graph.num_gates)
    targets = {"delay": 2.0, "area": 100.0, "power": 4.0}

    def loss_for(factor):
        predicted = dict(targets, delay=2.0 * factor)
        _stub_forward(model, monkeypatch, predicted)
        return float(model._batch_loss([_loss_sample(graph, sizes, targets, targets)]))

    # Area/power точны — разницу создаёт только лог-остаток задержки:
    # log(0.5)² > log(1.5)², хотя относительные ошибки симметричны (±50 %).
    assert loss_for(0.5) > loss_for(1.5) > 0.0
    assert loss_for(1.0) == pytest.approx(0.0, abs=1e-12)


def test_batch_loss_worst_term_adds_huber_of_worst_residual(monkeypatch):
    """Член на худшую ошибку добавляет хубер худшего относительного остатка батча."""
    graph, _ = load_benchmark("adder4")
    sizes = np.ones(graph.num_gates)
    targets = {"delay": 2.0, "area": 100.0, "power": 4.0}
    predicted = {"delay": 3.0, "area": 100.0, "power": 4.0}
    sample = _loss_sample(graph, sizes, targets, targets)

    plain_model = Critic(worst_loss_weight=0.0)
    worst_model = Critic(worst_loss_weight=1.0)
    for model in (plain_model, worst_model):
        _stub_forward(model, monkeypatch, predicted)

    plain = float(plain_model._batch_loss([sample]))
    worst = float(worst_model._batch_loss([sample]))

    # Худший относительный остаток — delay |3 − 2| / 2 = 0.5; у одного сэмпла
    # гладкий максимум точен, хубер(0.5) = 0.25.
    assert worst - plain == pytest.approx(0.25, rel=1e-6)


# ------------------------------------------------- дифференцируемость и градиенты


def test_gradients_reach_every_head():
    """Ни одна голова не должна выпадать из лосса."""
    torch.manual_seed(0)
    graph, _ = load_benchmark("adder4")
    model = Critic()
    sizes = np.full(graph.num_gates, 1.7)
    circuit, _ = Critic.graph_to_tensors(graph, sizes)
    targets = measure(graph, sizes)
    expected = torch.tensor([targets[name] for name in METRIC_NAMES], dtype=torch.float32)
    reference = expected.abs().clamp_min(1e-6)

    loss = model._batch_loss(
        [(circuit, torch.tensor(sizes, dtype=torch.float32), expected, reference)]
    )
    loss.backward()

    for name in ("cell_capacitance", "delay_head", "area_head", "power_head"):
        grads = [parameter.grad for parameter in getattr(model, name).parameters()]
        assert grads and all(grad is not None for grad in grads), name
        assert all(torch.all(torch.isfinite(grad)) for grad in grads), name
        assert any(bool(torch.any(grad != 0)) for grad in grads), name


def test_loss_gradient_wrt_sizes_is_finite_and_nonzero():
    """Градиент по размерам конечен на границах области поиска и на floor."""
    torch.manual_seed(0)
    graph, _ = load_benchmark("mux4")
    circuit, _ = Critic.graph_to_tensors(graph, np.ones(graph.num_gates))
    targets = measure(graph, np.ones(graph.num_gates))
    expected = torch.tensor([targets[name] for name in METRIC_NAMES], dtype=torch.float32)
    reference = expected.abs().clamp_min(1e-6)

    # 0.5 и 4.0 — границы SIZE_BOUNDS, то есть вся область поиска оптимизатора.
    for bound in (0.5, 1.7, 4.0):
        model = Critic()
        sizes_tensor = torch.tensor(
            np.full(graph.num_gates, bound), dtype=torch.float32, requires_grad=True
        )
        loss = model._batch_loss([(circuit, sizes_tensor, expected, reference)])
        loss.backward()

        assert torch.isfinite(loss), bound
        assert sizes_tensor.grad is not None
        assert torch.all(torch.isfinite(sizes_tensor.grad)), bound
        assert torch.any(sizes_tensor.grad != 0), bound


def test_loss_and_gradient_are_finite_at_size_floor():
    """Защитный floor деления не пропускает inf/nan; на самом полу градиент обрывается."""
    torch.manual_seed(0)
    graph, _ = load_benchmark("mux4")
    circuit, _ = Critic.graph_to_tensors(graph, np.ones(graph.num_gates))
    targets = measure(graph, np.ones(graph.num_gates))
    expected = torch.tensor([targets[name] for name in METRIC_NAMES], dtype=torch.float32)
    reference = expected.abs().clamp_min(1e-6)
    model = Critic()
    sizes_tensor = torch.tensor(
        np.full(graph.num_gates, 1e-6), dtype=torch.float32, requires_grad=True
    )

    loss = model._batch_loss([(circuit, sizes_tensor, expected, reference)])
    loss.backward()

    assert torch.isfinite(loss)
    assert sizes_tensor.grad is not None
    assert torch.all(torch.isfinite(sizes_tensor.grad))


def _gradcheck_graph():
    """Минимальная схема для проверки производных: два входа, AND, BUF на выходе."""
    graph = CircuitGraph(name="gradcheck")
    for gate_id in range(2):
        gate = graph.add_gate(Gate(id=gate_id, type="INPUT", name=f"pi{gate_id}"))
        graph.mark_primary_input(gate.id)
    and_gate = graph.add_gate(Gate(id=2, type="AND", name="and0"))
    graph.add_edge(0, and_gate.id)
    graph.add_edge(1, and_gate.id)
    buffer = graph.add_gate(Gate(id=3, type="BUF", name="buf0"))
    graph.add_edge(and_gate.id, buffer.id)
    graph.mark_primary_output(buffer.id)
    return graph


def test_gradcheck_of_metrics_in_double_precision():
    """Аналитические производные по размерам совпадают с численными (float64)."""
    graph = _gradcheck_graph()
    circuit, _ = Critic.graph_to_tensors(graph, np.ones(graph.num_gates))
    # Признаки узлов собираются в float32; для gradcheck нужен float64 целиком.
    circuit = dataclasses.replace(circuit, node_features=circuit.node_features.double())
    model = Critic().double()
    sizes = torch.tensor([1.2, 1.4, 1.6, 1.8], dtype=torch.float64, requires_grad=True)

    def metrics(sizes_tensor):
        output = model(circuit, sizes_tensor)
        return tuple(output[name] for name in METRIC_NAMES)

    assert torch.autograd.gradcheck(metrics, (sizes,), eps=1e-6, atol=1e-6, rtol=1e-4)


# ------------------------------------------------- план и параллельная сборка


def test_plan_sizes_reproduces_build_dataset_order():
    """План размеров — единственный источник порядка, и он совпадает со сборкой."""
    adder, _ = load_benchmark("adder4")
    mux, _ = load_benchmark("mux4")
    graphs = [adder, mux]

    plan = plan_sizes(graphs, samples_per_graph=3, seed=7)
    dataset = build_dataset(graphs, samples_per_graph=3, seed=7)

    assert len(plan) == len(dataset)
    for (index, sizes), sample in zip(plan, dataset):
        assert sample.graph is graphs[index]
        assert np.array_equal(sizes, sample.sizes)


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="нужно минимум два процесса")
def test_parallel_dataset_matches_serial():
    """Число процессов не влияет на выборку: параллельная сборка равна последовательной."""
    adder, _ = load_benchmark("adder4")
    mux, _ = load_benchmark("mux4")
    graphs = [adder, mux]

    serial = build_dataset(graphs, samples_per_graph=2, seed=3)
    parallel = build_dataset_parallel(graphs, samples_per_graph=2, seed=3, workers=2)

    assert len(serial) == len(parallel)
    for left, right in zip(serial, parallel):
        # Сэмплы обязаны ссылаться на графы родителя: split_dataset группирует по id.
        assert left.graph is right.graph
        assert np.array_equal(left.sizes, right.sizes)
        for name in METRIC_NAMES:
            assert left.targets[name] == pytest.approx(right.targets[name], rel=1e-12)
        # Плотная цель тоже обязана совпадать: она часть выборки.
        assert np.array_equal(left.endpoint_arrivals, right.endpoint_arrivals)


def test_dataset_cache_keeps_graph_identity(tmp_path):
    """Из кэша возвращаются те же объекты графов, на которые ссылаются сэмплы."""
    adder, _ = load_benchmark("adder4")

    _, samples, from_cache = load_or_build_dataset(
        [adder], samples_per_graph=2, seed=0, cache_dir=tmp_path
    )
    assert not from_cache

    cached_graphs, cached_samples, from_cache = load_or_build_dataset(
        [adder], samples_per_graph=2, seed=0, cache_dir=tmp_path
    )
    assert from_cache
    assert len(cached_samples) == len(samples)
    assert {id(sample.graph) for sample in cached_samples} == {
        id(graph) for graph in cached_graphs
    }


def test_dataset_fingerprint_tracks_everything_that_changes_the_dataset():
    """Кэш инвалидируется при любом входе, который меняет выборку или цели."""
    adder, _ = load_benchmark("adder4")
    mux, _ = load_benchmark("mux4")

    base = dataset_fingerprint([adder], samples_per_graph=2, seed=0)
    # Повторный вызов обязан вернуть тот же хэш: иначе кэш не работает вовсе.
    assert base == dataset_fingerprint([adder], samples_per_graph=2, seed=0)
    assert base != dataset_fingerprint([adder], samples_per_graph=2, seed=1)
    assert base != dataset_fingerprint([adder, mux], samples_per_graph=2, seed=0)

    placed = {"samples_per_graph": 2, "seed": 0, "placement_modes": ("random",)}
    base_random = dataset_fingerprint([adder], **placed)
    assert base_random != dataset_fingerprint([adder], **placed, placement_scales=(0.5, 2.0))
    assert base_random != dataset_fingerprint([adder], **placed, legalize_placements=True)

    # Слой металла меняет задержку проводов, а значит и цели в кэше.
    adder.gates[0].metal_layer = 2
    assert base != dataset_fingerprint([adder], samples_per_graph=2, seed=0)


# ------------------------------------------- масштабы die, легализация и слои


def test_build_dataset_covers_die_scales():
    """Масштабы die чередуются так, что каждый режим покрывает все края плотности."""
    graph, _ = load_benchmark("adder4")

    dataset = build_dataset(
        [graph],
        samples_per_graph=0,
        seed=0,
        placement_modes=("random",),
        placement_scales=(0.5, 2.0),
    )

    assert {sample.die_scale for sample in dataset} == {0.5, 2.0}
    assert all(sample.placement_mode == "random" for sample in dataset)


def test_build_dataset_legalize_snaps_placements():
    graph, _ = load_benchmark("adder4")

    dataset = build_dataset(
        [graph],
        samples_per_graph=2,
        seed=0,
        placement_modes=("random",),
        legalize_placements=True,
    )

    for sample in dataset:
        assert np.allclose(sample.placement[:, 0] % SITE_SIZE, 0.0)
        assert np.allclose(sample.placement[:, 1] % SITE_SIZE, 0.0)


# ---------------------------------------------------------------- голова TNS


def test_tns_target_from_endpoints_matches_exact_sta():
    """Цель головы TNS — тот же TNS, что считает точный STA по endpoints."""
    graph, _ = load_benchmark("adder4")
    clock = 2.2
    graph.clock_period = clock
    sizes = np.ones(graph.num_gates)

    circuit, _ = Critic.graph_to_tensors(graph, sizes)
    _, arrivals = measure_with_endpoints(graph, sizes)
    exact = run_exact_sta(graph, sizes, clock_period=clock)

    target = tns_from_arrivals(
        torch.as_tensor(arrivals, dtype=torch.float32), circuit.endpoint_required
    )
    assert float(target) == pytest.approx(exact.tns, rel=1e-5)


def test_tns_head_contribution_is_zero_without_violation():
    """Уложившиеся endpoints не дают вклада: нуль при нулевом нарушении даёт relu."""
    graph, _ = load_benchmark("adder4")
    model = Critic()
    # Постоянная голова: вклад целиком определяется нарушением, а его нет.
    with torch.no_grad():
        model.tns_head[-1].weight.zero_()

    assert model.predict_tns(graph, np.ones(graph.num_gates)) == pytest.approx(0.0, abs=1e-6)


def test_tns_head_starts_at_exact_formula_and_gets_gradient():
    """Голова TNS обучается из стартового состояния: множитель 1 и живой градиент.

    Прежний старт делал вклад равным нулю ТОЧНО, а clamp_min(0) в той же точке
    обнулял производную: голова предсказывала TNS = 0 все эпохи обучения.
    """
    torch.manual_seed(0)
    graph, _ = load_benchmark("adder4")
    # Короткий такт делает нарушения положительными — иначе градиент нулевой.
    graph.clock_period = 0.05
    model = Critic(hidden_dim=8, num_layers=1)
    sizes = np.full(graph.num_gates, 1.7)
    circuit, sizes_tensor = Critic.graph_to_tensors(graph, sizes)
    targets, arrivals = measure_with_endpoints(graph, sizes)
    expected = torch.tensor([targets[name] for name in METRIC_NAMES], dtype=torch.float32)
    scale = expected.abs().clamp_min(1e-6)
    endpoint_expected = torch.as_tensor(arrivals, dtype=torch.float32)

    init_head_priors(
        model,
        [(circuit, sizes_tensor, expected, scale, endpoint_expected, scale[0], 1.0)],
    )

    output = model(circuit, sizes_tensor)
    slack = torch.relu(output["endpoint_arrivals"] - circuit.endpoint_required).detach()
    assert float(slack.sum()) > 0.0
    # Стартовый множитель единичный: TNS совпадает с Σ max(0, arrival − required).
    assert float(output["tns"].detach()) == pytest.approx(float(slack.sum()), rel=1e-4)

    loss = model._batch_loss(
        [(circuit, sizes_tensor, expected, scale, endpoint_expected, scale[0])]
    )
    loss.backward()

    grads = [parameter.grad for parameter in model.tns_head.parameters()]
    assert grads and all(grad is not None for grad in grads)
    assert all(torch.all(torch.isfinite(grad)) for grad in grads)
    assert any(bool(torch.any(grad != 0)) for grad in grads)


# --------------------------------------------- контроль: эталон, MAPE, EMA весов


def test_reference_scales_split_by_placement_mode_and_use_median():
    """Эталон масштаба — медиана по (схема, режим): режимы размещения не смешиваются."""
    entries = [
        ("adder4", "flat", torch.tensor([1.0, 10.0, 2.0])),
        ("adder4", "flat", torch.tensor([3.0, 30.0, 6.0])),
        ("adder4", "clustered", torch.tensor([9.0, 90.0, 18.0])),
        ("mux4", "flat", torch.tensor([2.0, 20.0, 4.0])),
    ]

    mode_scales, circuit_scales = reference_scales(entries)

    # Медиана чётного числа значений — нижняя, а не среднее: 1.0, не 2.0.
    assert float(mode_scales[("adder4", "flat")][0]) == pytest.approx(1.0)
    # clustered не разбавлен flat: у режима свой эталон.
    assert float(mode_scales[("adder4", "clustered")][0]) == pytest.approx(9.0)
    # Резерв по схеме целиком — для режимов, которых в обучении не было.
    assert float(circuit_scales["adder4"][0]) == pytest.approx(3.0)
    assert ("mux4", "flat") in mode_scales


def test_validation_report_mape_is_relative_to_target(monkeypatch):
    """MAPE контроля считается относительно цели — как в порогах приёмки."""
    graph, _ = load_benchmark("adder4")
    model = Critic()
    sizes = np.ones(graph.num_gates)
    targets = {"delay": 2.0, "area": 100.0, "power": 4.0}
    predicted = {"delay": 2.5, "area": 90.0, "power": 4.0}

    _stub_forward(model, monkeypatch, predicted)
    mape, breakdown = validation_report(
        model, [_loss_sample(graph, sizes, targets, targets)]
    )

    assert mape["delay"] == pytest.approx(0.25)
    assert mape["area"] == pytest.approx(0.10)
    assert mape["power"] == pytest.approx(0.0)
    # Разложение считает те же члены, что и лосс: вклад есть там, где есть ошибка.
    assert breakdown["delay"] > 0.0
    assert breakdown["area"] > 0.0
    assert breakdown["power"] == pytest.approx(0.0, abs=1e-9)


def test_fit_records_validation_mape_and_breakdown():
    """Контроль сохраняет на каждую эпоху и MAPE, и разложение по членам лосса."""
    torch.manual_seed(0)
    graph, _ = load_benchmark("mux4")
    dataset = build_dataset([graph], samples_per_graph=8, seed=0)
    model = Critic(hidden_dim=8, num_layers=1)

    model.fit(dataset, epochs=3, batch_size=4, seed=0)

    assert len(model.validation_losses) == 3
    assert len(model.validation_mape) == 3
    assert len(model.validation_breakdown) == 3
    for mape in model.validation_mape:
        assert set(mape) == set(METRIC_NAMES)
        assert all(value >= 0.0 for value in mape.values())
    for breakdown in model.validation_breakdown:
        assert {"delay", "area", "power"} <= set(breakdown)
        # Плотные члены контроля: приходы на endpoints и голова TNS.
        assert {"endpoints", "tns"} <= set(breakdown)


def test_best_epoch_is_argmin_of_worst_validation_mape():
    """Эпоха выбирается по худшей MAPE — по критерию приёмки, а не по лоссу."""
    torch.manual_seed(0)
    graph, _ = load_benchmark("mux4")
    dataset = build_dataset([graph], samples_per_graph=8, seed=0)
    model = Critic(hidden_dim=8, num_layers=1)

    model.fit(dataset, epochs=6, learning_rate=1e-2, batch_size=4, seed=0)

    worst = [max(mape.values()) for mape in model.validation_mape]
    best = min(range(len(worst)), key=lambda index: worst[index])

    assert model.best_epoch == best + 1
    assert model.best_mape == pytest.approx(worst[best])
    # Печатаемый отчёт берёт лосс именно с этой эпохи, а не минимум истории.
    assert model.best_validation == pytest.approx(model.validation_losses[best])


def test_weight_ema_is_off_by_default_and_validated():
    """EMA весов по умолчанию выключена; 0.9 сглаживает веса, 1.0 — ошибка."""
    graph, _ = load_benchmark("mux4")
    dataset = build_dataset([graph], samples_per_graph=8, seed=0)

    torch.manual_seed(0)
    plain = Critic(hidden_dim=8, num_layers=1).fit(dataset, epochs=2, batch_size=4, seed=0)
    torch.manual_seed(0)
    explicit_off = Critic(hidden_dim=8, num_layers=1).fit(
        dataset, epochs=2, batch_size=4, seed=0, weight_ema=0.0
    )
    assert explicit_off == pytest.approx(plain, rel=1e-6)

    torch.manual_seed(0)
    smoothed = Critic(hidden_dim=8, num_layers=1).fit(
        dataset, epochs=3, batch_size=4, seed=0, weight_ema=0.9
    )
    assert all(np.isfinite(loss) for loss in smoothed)

    with pytest.raises(ValueError, match="weight_ema"):
        Critic(hidden_dim=8, num_layers=1).fit(
            dataset, epochs=1, batch_size=4, seed=0, weight_ema=1.0
        )
