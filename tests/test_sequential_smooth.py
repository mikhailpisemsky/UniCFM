"""Фаза 4: сглаженный STA с регистрами и hold-слаками в целевой функции."""

import numpy as np
import pytest

from unicfm.level2 import (
    DEFAULT_CLOCK_NAME,
    DFF_CLK_TO_Q,
    DFF_SETUP,
    CircuitGraph,
    Clock,
    DifferentiableSTA,
    Gate,
    GateSizingOptimizer,
    run_exact_sta,
)
from unicfm.utils import load_benchmark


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


# ------------------------------------------- сглаженный STA против точного


def test_smooth_matches_exact_on_register_loop():
    graph = _register_loop_graph(clock_period=2.0)
    sta = DifferentiableSTA(graph, tau=10_000.0)

    result = sta()
    exact = run_exact_sta(graph, sta.current_sizes())

    assert float(result["tns"].detach()) == pytest.approx(exact.tns, abs=0.02)
    assert float(result["wns"].detach()) == pytest.approx(exact.wns, abs=0.02)
    np.testing.assert_allclose(
        result["endpoint_arrivals"].detach().numpy(),
        exact.endpoint_arrivals,
        atol=0.02,
    )
    assert float(result["slacks"][2].detach()) == pytest.approx(exact.slacks[2], abs=0.02)


def test_dff_q_startpoint_in_smooth_forward():
    graph = _register_loop_graph()
    sta = DifferentiableSTA(graph, tau=1000.0)

    result = sta()

    # Приход на Q не сглаживается: launch + clk_to_q + задержка (провод Q).
    expected = DFF_CLK_TO_Q + float(result["delays"][2].detach())
    assert float(result["arrival_times"][2].detach()) == pytest.approx(expected, abs=1e-6)
    assert float(result["endpoint_required"][1].detach()) == pytest.approx(2.0 - DFF_SETUP)


def test_multiclock_smooth_matches_exact():
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks["fast"] = Clock(name="fast", period=1.0, phase=0.25, skew=0.05)
    graph.gates[2].clock = "fast"
    sta = DifferentiableSTA(graph, tau=10_000.0)

    result = sta()
    exact = run_exact_sta(graph, sta.current_sizes())

    np.testing.assert_allclose(
        result["endpoint_required"].detach().numpy(),
        exact.endpoint_required,
        atol=1e-5,
    )
    assert float(result["tns"].detach()) == pytest.approx(exact.tns, abs=0.02)
    assert float(result["wns"].detach()) == pytest.approx(exact.wns, abs=0.02)


def test_metrics_delay_uses_endpoint_arrivals():
    graph = _register_loop_graph(clock_period=2.0)
    sta = DifferentiableSTA(graph, tau=1000.0)

    exact = run_exact_sta(graph, sta.current_sizes())

    assert sta.metrics()["delay"] == pytest.approx(float(exact.endpoint_arrivals.max()))


def test_gradients_are_finite_with_registers():
    graph = _register_loop_graph(clock_period=0.5)
    sta = DifferentiableSTA(graph, tau=1000.0)

    info = sta.get_gradients("tns_smooth")

    assert np.isfinite(info["gradients"]).all()
    assert info["max_abs_gradient"] > 0.0


def test_critical_path_stops_at_register_boundary():
    graph = CircuitGraph(name="reg_chain", clock_period=0.3)
    graph.add_gate(Gate(id=0, type="INPUT", name="a"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="AND", name="c1"))
    graph.add_gate(Gate(id=2, type="DFF", name="q1"))
    graph.add_gate(Gate(id=3, type="BUF", name="mid"))
    graph.add_gate(Gate(id=4, type="DFF", name="q2"))
    graph.add_gate(Gate(id=5, type="BUF", name="y"))
    for src, dst in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
        graph.add_edge(src, dst)
    graph.mark_primary_output(5)
    sta = DifferentiableSTA(graph, tau=1000.0)

    path = sta.critical_path()

    # Исток — вход схемы или Q регистра; внутри пути регистров нет.
    first = graph.gates[path[0]]
    assert first.is_primary_input or first.is_sequential
    assert all(not graph.gates[i].is_sequential for i in path[1:-1])
    for source, target in zip(path, path[1:]):
        assert source in graph.gates[target].fanin


# --------------------------------------------- размер регистра и hold в цели


def test_init_and_reset_apply_to_dff_size():
    graph = _register_loop_graph()
    sta = DifferentiableSTA(graph, init_size=2.5)

    # Регистр — такая же переменная оптимизации, как комбинационная ячейка.
    assert float(sta.sizes[2]) == 2.5
    assert float(sta.sizes[1]) == 2.5

    sta.reset_sizes(3.0)
    assert float(sta.sizes[2]) == 3.0
    assert float(sta.sizes[1]) == 3.0


def test_lbfgs_sizes_dff_and_improves_tns():
    graph = _register_loop_graph(clock_period=0.4)
    sta = DifferentiableSTA(graph, tau=1000.0)
    initial_tns = run_exact_sta(graph, sta.current_sizes()).tns
    assert initial_tns > 0.0

    optimizer = GateSizingOptimizer(sta, area_weight=0.01)
    result = optimizer.optimize(max_iterations=60)

    assert ((result.sizes >= 0.5) & (result.sizes <= 4.0)).all()
    assert result.tns <= initial_tns + 1e-9


def test_adam_sizes_dff():
    graph = _register_loop_graph(clock_period=0.4)
    sta = DifferentiableSTA(graph, tau=1000.0)

    optimizer = GateSizingOptimizer(sta, area_weight=0.01)
    result = optimizer.optimize_adam(learning_rate=0.05, num_steps=40)

    assert ((result.sizes >= 0.5) & (result.sizes <= 4.0)).all()
    assert np.isfinite(result.loss)


def test_smooth_hold_slack_matches_exact():
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks[DEFAULT_CLOCK_NAME] = Clock(name=DEFAULT_CLOCK_NAME, period=2.0, skew=0.05)
    sta = DifferentiableSTA(graph, tau=10_000.0)

    result = sta()
    exact = run_exact_sta(graph, sta.current_sizes())

    np.testing.assert_allclose(
        result["hold_slacks"].detach().numpy(), exact.hold_slacks, atol=1e-2
    )
    assert float(result["hold_wns"].detach()) == pytest.approx(
        float(exact.hold_slacks.min()), abs=1e-2
    )


def test_hold_weight_penalizes_violation():
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks[DEFAULT_CLOCK_NAME] = Clock(name=DEFAULT_CLOCK_NAME, period=2.0, skew=0.2)
    sta = DifferentiableSTA(graph, tau=1000.0)

    # При большом skew ранний приход на D не успевает: hold нарушен.
    assert float(sta()["hold_wns"].detach()) < 0.0
    assert float(sta.loss(area_weight=0.0, hold_weight=1.0).detach()) > float(
        sta.loss(area_weight=0.0).detach()
    )