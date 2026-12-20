"""Фаза 6: агент и инструменты на последовательностных схемах.

Required-векторы вместо скалярного такта, нормировка slack по самому строгому
клоку, hold-допуск в критерии выполнимости, hold-отчёт. Комбинационные
якоря: tests/test_agent.py остаётся нетронутым.
"""

import numpy as np
import pytest
import torch

from unicfm.level1 import Critic, tns_wns_from_arrivals
from unicfm.level2 import (
    DEFAULT_CLOCK_NAME,
    DFF_HOLD,
    DFF_SETUP,
    CircuitGraph,
    Clock,
    DifferentiableSTA,
    Gate,
    GateSizingOptimizer,
)
from unicfm.level3.agent import UniCFMAgent
from unicfm.level3.state import GoalSpecification
from unicfm.level3.tools import (
    ToolDeps,
    analyze_timing,
    endpoint_clock_periods,
    endpoint_required,
    fast_evaluate,
    screen_sizes,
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


def _deps(graph: CircuitGraph, encoder: Critic | None = None) -> ToolDeps:
    sta = DifferentiableSTA(graph, tau=1000.0)
    optimizer = GateSizingOptimizer(sta, area_weight=0.1)
    return ToolDeps(sta=sta, optimizer=optimizer, encoder=encoder or Critic())


def _fake_trained_critic(delay: float, gates: int) -> Critic:
    """Критик-заглушка: считается обученным, константная задержка всем ячейкам."""
    critic = Critic(hidden_dim=8, num_layers=1)
    critic.set_target_stats([delay, delay, delay], [1.0, 1.0, 1.0])
    with torch.no_grad():
        critic.delay_head[-1].weight.zero_()
        # Ненулевой только блок const: задержка не зависит от физики ячейки.
        critic.delay_head[-1].bias.zero_()
        critic.delay_head[-1].bias[0] = delay / gates
    return critic


# ------------------------------------------------------------- hold-отчёт


def test_analyze_timing_reports_hold_wns():
    graph = CircuitGraph(name="hold_chain", clock_period=2.0)
    graph.add_gate(Gate(id=0, type="INPUT", name="a"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="DFF", name="q1"))
    graph.add_gate(Gate(id=2, type="DFF", name="q2"))
    graph.add_gate(Gate(id=3, type="BUF", name="y"))
    for src, dst in ((0, 1), (1, 2), (2, 3)):
        graph.add_edge(src, dst)
    graph.mark_primary_output(3)
    graph.clocks[DEFAULT_CLOCK_NAME] = Clock(name=DEFAULT_CLOCK_NAME, period=2.0, skew=0.1)

    timing = analyze_timing(_deps(graph))

    # Худший hold — D-пин q1 от входа схемы: 0 − (skew + hold).
    assert timing["hold_wns"] == pytest.approx(-(0.1 + DFF_HOLD))
    # Hold не влияет на setup-метрики.
    assert timing["tns"] == 0.0


def test_combinational_hold_wns_is_zero():
    graph, _ = load_benchmark("adder4")
    assert analyze_timing(_deps(graph))["hold_wns"] == 0.0


# ------------------------------------------------------ required в инструментах


def test_tools_expose_endpoint_required():
    graph = _register_loop_graph(clock_period=2.0)
    deps = _deps(graph)

    for result in (fast_evaluate(deps), screen_sizes(deps, deps.sta.current_sizes())):
        assert result["endpoint_arrivals"].shape == (2,)
        np.testing.assert_allclose(
            result["endpoint_required"], [2.0, 2.0 - DFF_SETUP], atol=1e-6
        )


def test_endpoint_required_goal_override_shifts_default_only():
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks["fast"] = Clock(name="fast", period=1.0, phase=0.25, skew=0.05)
    graph.gates[2].clock = "fast"
    deps = _deps(graph)

    base = endpoint_required(deps)
    overridden = endpoint_required(deps, clock_period=3.0)

    np.testing.assert_allclose(base, [2.0, 0.25 + 1.0 - 0.05 - DFF_SETUP], atol=1e-6)
    np.testing.assert_allclose(overridden, [3.0, base[1]], atol=1e-6)
    np.testing.assert_allclose(endpoint_clock_periods(deps), [2.0, 1.0])


# ---------------------------------------------------------- наблюдение критика


def test_observe_critic_normalizes_by_tightest_clock():
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks["fast"] = Clock(name="fast", period=1.0)
    graph.gates[2].clock = "fast"
    deps = _deps(graph)
    agent = UniCFMAgent(verbose=False)

    timing = analyze_timing(deps)
    observation = agent._observe_critic(deps, timing)

    predicted = fast_evaluate(deps)
    slack = tns_wns_from_arrivals(
        predicted["endpoint_arrivals"], predicted["endpoint_required"]
    )
    # Самый строгий такт endpoints — 1.0 нс, а не такт по умолчанию 2.0.
    expected = max(
        abs(slack["tns"] - timing["tns"]), abs(slack["wns"] - timing["wns"])
    ) / 1.0
    assert observation["slack_error"] == pytest.approx(expected)
    assert observation["predicted_tns"] == pytest.approx(slack["tns"])


def test_observe_critic_combinational_anchor():
    """Один клок: нормировка и TNS бит-в-бит как со скалярным тактом."""
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 2.2
    deps = _deps(graph)
    agent = UniCFMAgent(verbose=False)

    timing = analyze_timing(deps)
    observation = agent._observe_critic(deps, timing)

    predicted = fast_evaluate(deps)
    old_slack = tns_wns_from_arrivals(predicted["endpoint_arrivals"], 2.2)
    expected = max(
        abs(old_slack["tns"] - timing["tns"]) / 2.2,
        abs(old_slack["wns"] - timing["wns"]) / 2.2,
    )
    assert observation["slack_error"] == pytest.approx(expected, rel=1e-12)
    assert observation["predicted_tns"] == pytest.approx(old_slack["tns"])


# ------------------------------------------------------------- скрининг шага


def test_screen_area_step_shrinks_register_too():
    """Регистр — обычная переменная: вне критического пути он тоже сжимается."""
    graph = CircuitGraph(name="branches", clock_period=2.0)
    graph.add_gate(Gate(id=0, type="INPUT", name="a"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="AND", name="c1"))
    graph.add_gate(Gate(id=2, type="AND", name="c2"))
    graph.add_gate(Gate(id=3, type="AND", name="c3"))
    graph.add_gate(Gate(id=4, type="BUF", name="y1"))
    graph.add_gate(Gate(id=5, type="DFF", name="q"))
    graph.add_gate(Gate(id=6, type="BUF", name="y2"))
    for src, dst in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6)):
        graph.add_edge(src, dst)
    graph.mark_primary_output(4)
    graph.mark_primary_output(6)
    deps = _deps(graph)
    agent = UniCFMAgent(verbose=False)

    verdict = agent._screen_area_step(
        deps, deps.sta, GoalSpecification(clock_period=2.0)
    )
    candidate = verdict["candidate_sizes"]

    # Критический путь — длинная комбинационная ветвь; регистр и его буфер вне её,
    # поэтому сжимаются оба, а ячейка на пути остаётся нетронутой.
    assert 5 not in deps.sta.critical_path()
    assert candidate[5] < 1.0
    assert candidate[6] < 1.0
    assert candidate[1] == pytest.approx(1.0)


def test_screen_area_step_multiclock_violation():
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks["fast"] = Clock(name="fast", period=1.0)
    graph.gates[2].clock = "fast"
    deps = _deps(graph, encoder=_fake_trained_critic(1000.0, graph.num_gates))
    agent = UniCFMAgent(verbose=False)

    verdict = agent._screen_area_step(
        deps, deps.sta, GoalSpecification(clock_period=2.0)
    )

    # Заглушка предсказывает огромные приходы: нарушены оба endpoint,
    # включая D-пин на строгом клоке.
    assert verdict["violates"] is True
    assert verdict["candidate_tns"] > 0.0
    assert verdict["candidate_sizes"][2] < 1.0


# ------------------------------------------------------------- полный цикл


def test_agent_closes_timing_on_register_loop():
    # Такт 0.8 нс: минимальная задержка петли с sized-регистром (r_on/d_int у DFF)
    # ≈ 0.71 нс, поэтому стартовое нарушение ещё есть, а закрыть его можно.
    graph = _register_loop_graph(clock_period=0.8)
    sta = DifferentiableSTA(graph, tau=1000.0)
    optimizer = GateSizingOptimizer(sta, area_weight=0.1)
    agent = UniCFMAgent(max_iterations=6, optimizer_iterations=40, verbose=False)

    # Допуск hold: путь PI -> D не имеет input delay (вход схемы стартует с нуля),
    # поэтому его hold-слак равен -hold ячейки и размерами не исправляется.
    goal = GoalSpecification(clock_period=0.8, max_hold=0.05)
    result = agent.run("close sequential timing", sta, optimizer, Critic(), goal=goal)

    assert result["success"] is True
    assert result["final"]["tns"] <= 0.0
    # Регистр — переменная оптимизации: размер остаётся в границах поиска.
    assert 0.5 <= result["sizes"][2] <= 4.0
    assert "hold_wns" in result["final"]