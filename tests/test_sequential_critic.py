"""Фаза 5: критик и датасет с регистрами — endpoints, required-векторы, клоки в кэше.

Комбинационные якоря живут в tests/test_critic.py: без регистров endpoints,
плотная цель и лосс обязаны оставаться прежними.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from unicfm.level1 import (
    METRIC_NAMES,
    Critic,
    build_dataset,
    build_dataset_parallel,
    dataset_fingerprint,
    endpoint_required_times,
    measure_with_endpoints,
    tns_wns_from_arrivals,
)
from unicfm.level1.critic import circuit_endpoints
from unicfm.level2 import (
    DEFAULT_CLOCK_NAME,
    DFF_SETUP,
    CircuitGraph,
    Clock,
    Gate,
    run_exact_sta,
)
from unicfm.utils import load_benchmark, parse_bench

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _register_loop_graph(clock_period: float = 2.0) -> CircuitGraph:
    """PI → AND → DFF → BUF → (обратно в AND): цикл замкнут через регистр."""
    graph = CircuitGraph(name="reg_loop", clock_period=clock_period)
    graph.add_gate(Gate(id=0, type="INPUT", name="pi"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="AND", name="comb"))
    graph.add_gate(Gate(id=2, type="DFF", name="q", clock=DEFAULT_CLOCK_NAME))
    graph.add_gate(Gate(id=3, type="BUF", name="po"))
    graph.add_edge(0, 1)
    graph.add_edge(3, 1)
    graph.add_edge(1, 2)
    graph.add_edge(2, 3)
    graph.mark_primary_output(3)
    return graph


def _load_s27() -> CircuitGraph:
    return parse_bench(_PROJECT_ROOT / "benchmarks" / "iscas89" / "bench" / "s27.bench")


# --------------------------------------------------------------- endpoints


def test_combinational_endpoints_and_scalar_tns_unchanged():
    graph, _ = load_benchmark("adder4")
    assert circuit_endpoints(graph) == tuple(graph.primary_outputs)

    arrivals = np.array([1.0, 2.5, 0.5])
    derived = tns_wns_from_arrivals(arrivals, 2.2)
    assert derived["tns"] == pytest.approx(float(np.maximum(0.0, arrivals - 2.2).sum()))
    assert derived["wns"] == pytest.approx(2.2 - arrivals.max())
    assert tns_wns_from_arrivals(np.zeros(0), 2.2) == {"tns": 0.0, "wns": 2.2}


def test_circuit_endpoints_include_dff_pins_in_sta_order():
    graph = _register_loop_graph()
    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    assert circuit_endpoints(graph) == (3, 2)
    assert list(circuit_endpoints(graph)) == exact.endpoint_ids.tolist()


def test_measure_with_endpoints_uses_d_pin_arrivals():
    graph = _register_loop_graph(clock_period=2.0)
    sizes = np.ones(graph.num_gates)

    targets, arrivals = measure_with_endpoints(graph, sizes)
    exact = run_exact_sta(graph, sizes)

    np.testing.assert_allclose(arrivals, exact.endpoint_arrivals)
    # D-пин: приход на D (выход AND), а не приход на Q регистра.
    assert arrivals[1] == pytest.approx(exact.arrival_times[1])
    assert arrivals[1] != pytest.approx(exact.arrival_times[2])
    assert targets["delay"] == pytest.approx(float(arrivals.max()))


def test_tns_wns_with_required_vector_matches_exact():
    graph = _register_loop_graph(clock_period=0.4)
    sizes = np.ones(graph.num_gates)

    _, arrivals = measure_with_endpoints(graph, sizes)
    required = endpoint_required_times(graph)
    exact = run_exact_sta(graph, sizes)

    assert required.shape == arrivals.shape
    assert required[1] == pytest.approx(0.4 - DFF_SETUP)
    derived = tns_wns_from_arrivals(arrivals, required)
    assert derived["tns"] == pytest.approx(exact.tns)
    assert derived["wns"] == pytest.approx(exact.wns)

    with pytest.raises(ValueError, match="shape"):
        tns_wns_from_arrivals(arrivals, np.ones(arrivals.size + 1))


# ----------------------------------------------------------------- датасет


def test_dataset_carries_required_and_samples_register_sizes():
    graph = _register_loop_graph(clock_period=2.0)

    dataset = build_dataset([graph], samples_per_graph=4, seed=0)

    for sample in dataset:
        # Регистр — обычная переменная: его размер берётся из области поиска.
        assert 0.5 <= sample.sizes[2] <= 4.0
        exact = run_exact_sta(sample.graph, sample.sizes)
        np.testing.assert_allclose(sample.endpoint_arrivals, exact.endpoint_arrivals)
        np.testing.assert_allclose(sample.endpoint_required, exact.endpoint_required)
        assert sample.endpoint_required.shape == (2,)


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="нужно минимум два процесса")
def test_parallel_dataset_matches_serial_with_registers():
    graph = _register_loop_graph()

    serial = build_dataset([graph], samples_per_graph=2, seed=3)
    parallel = build_dataset_parallel([graph], samples_per_graph=2, seed=3, workers=2)

    for left, right in zip(serial, parallel):
        assert np.array_equal(left.sizes, right.sizes)
        assert np.array_equal(left.endpoint_arrivals, right.endpoint_arrivals)
        assert np.array_equal(left.endpoint_required, right.endpoint_required)


def test_fingerprint_depends_on_clocks():
    graph = _register_loop_graph()
    base = dataset_fingerprint([graph], samples_per_graph=2, seed=0)

    graph.clock_period = 3.0
    assert base != dataset_fingerprint([graph], samples_per_graph=2, seed=0)

    graph.clocks["fast"] = Clock(name="fast", period=1.0)
    assert base != dataset_fingerprint([graph], samples_per_graph=2, seed=0)

    graph.gates[2].clock = "fast"
    assert base != dataset_fingerprint([graph], samples_per_graph=2, seed=0)


# ------------------------------------------------------------------ критик


def test_static_cache_invalidates_on_clock_change():
    graph = _register_loop_graph(clock_period=2.0)
    model = Critic()

    first = model._static_tensors(graph)
    assert model._static_tensors(graph) is first

    graph.clock_period = 3.0
    second = model._static_tensors(graph)
    assert second is not first
    assert float(second.endpoint_required[0]) == pytest.approx(3.0)


def test_register_is_level_zero_startpoint():
    """Регистр — исток первого уровня: стартовая точка с clk-to-Q, а не конец пути."""
    graph = _register_loop_graph()
    circuit = Critic.build_vector_circuit(graph)

    assert 2 in circuit.levels[0].tolist()
    assert bool(circuit.is_sequential[2])
    assert float(circuit.launch_time[2]) == 0.0
    assert float(circuit.clk_to_q[2]) > 0.0
    # required-вектор схемы совпадает с тем, что считает точный STA.
    np.testing.assert_allclose(
        circuit.endpoint_required.numpy(), endpoint_required_times(graph), atol=1e-6
    )


def test_predict_with_arrivals_aligns_required_vector():
    graph = _register_loop_graph(clock_period=0.4)
    model = Critic()

    metrics, arrivals = model.predict_with_arrivals(graph, np.ones(graph.num_gates))
    required = endpoint_required_times(graph)

    assert set(metrics) == set(METRIC_NAMES)
    assert arrivals.shape == required.shape
    derived = tns_wns_from_arrivals(arrivals, required)
    assert np.isfinite(derived["tns"]) and np.isfinite(derived["wns"])


def test_critic_learns_sequential_circuit():
    torch.manual_seed(0)
    graph = _load_s27()
    dataset = build_dataset([graph], samples_per_graph=6, seed=0)
    model = Critic(hidden_dim=16, num_layers=2)

    losses = model.fit(dataset, epochs=40, learning_rate=1e-2, batch_size=4, seed=0)

    assert losses[-1] < losses[0]
    assert model.is_trained
    metrics, arrivals = model.predict_with_arrivals(graph, np.ones(graph.num_gates))
    assert all(np.isfinite(value) for value in metrics.values())
    assert arrivals.shape == (len(circuit_endpoints(graph)),)
    assert np.isfinite(arrivals).all()