"""Тесты оптимизатора подбора размеров ячеек."""

import numpy as np
import pytest

from unicfm.level2 import DifferentiableSTA, GateSizingOptimizer
from unicfm.utils import create_chain_graph, create_simple_test_graph, load_benchmark


def test_sizes_stay_within_bounds():
    graph = create_simple_test_graph()
    sta = DifferentiableSTA(graph, tau=1000.0)
    optimizer = GateSizingOptimizer(sta, area_weight=0.1, size_bounds=(0.5, 4.0))

    result = optimizer.optimize(max_iterations=30)

    assert np.all(result.sizes >= 0.5)
    assert np.all(result.sizes <= 4.0)
    assert result.sizes.shape == (graph.num_gates,)


def test_history_is_recorded():
    graph = create_simple_test_graph()
    sta = DifferentiableSTA(graph, tau=1000.0)
    optimizer = GateSizingOptimizer(sta, area_weight=0.1)

    result = optimizer.optimize(max_iterations=20)

    assert result.iterations > 0
    assert len(optimizer.get_optimization_history()) == result.iterations
    for entry in result.history:
        assert {"iteration", "loss", "tns", "wns", "area", "power"} <= set(entry)


def test_area_shrinks_when_timing_is_loose():
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 10.0  # запас по времени большой
    sta = DifferentiableSTA(graph, clock_period=10.0)
    optimizer = GateSizingOptimizer(sta, area_weight=0.5)

    before = sta.metrics()
    result = optimizer.optimize(max_iterations=40)

    assert result.area < before["area"]
    assert result.tns == pytest.approx(0.0, abs=1e-6)


def test_tns_improves_when_timing_is_tight():
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 1.0  # недостижимо при размерах по умолчанию
    sta = DifferentiableSTA(graph, clock_period=1.0)
    optimizer = GateSizingOptimizer(sta, area_weight=0.01)

    before = sta.metrics()
    result = optimizer.optimize(max_iterations=60)

    assert before["tns"] > 0.0
    assert result.tns < before["tns"]


def test_adam_optimizer_respects_bounds():
    graph = create_chain_graph(levels=4, clock_period=1.0)
    sta = DifferentiableSTA(graph, tau=1000.0)
    optimizer = GateSizingOptimizer(sta, area_weight=0.1)

    result = optimizer.optimize_adam(learning_rate=0.05, num_steps=30)

    assert np.all(result.sizes >= 0.5)
    assert np.all(result.sizes <= 4.0)
    assert result.iterations == 30
