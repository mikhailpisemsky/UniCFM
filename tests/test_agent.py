"""Тесты агентного оркестратора (уровень 3)."""

import numpy as np
import pytest
import torch

from unicfm import (
    Critic,
    DifferentiableSTA,
    GateSizingOptimizer,
    GoalSpecification,
    UniCFMAgent,
)
from unicfm.level1 import tns_wns_from_arrivals
from unicfm.level2 import run_exact_sta
from unicfm.level3.tools import ToolDeps, compute_gradients, fast_evaluate, screen_sizes
from unicfm.utils import create_chain_graph, load_benchmark


def _build(clock_period: float):
    graph, _ = load_benchmark("adder4")
    graph.clock_period = clock_period
    sta = DifferentiableSTA(graph, clock_period=clock_period)
    optimizer = GateSizingOptimizer(sta, area_weight=0.1)
    return graph, sta, optimizer


def test_agent_reaches_target_tns():
    _, sta, optimizer = _build(2.2)  # нужна реальная работа: нарушение ~0.4 нс
    agent = UniCFMAgent(max_iterations=6, optimizer_iterations=40, verbose=False)

    result = agent.run("close timing on adder4", sta, optimizer, Critic())

    assert result["success"] is True
    assert result["final"]["tns"] <= 0.0
    assert result["iterations"] <= 6
    assert result["final"]["area"] > 0.0
    assert result["sizes"].shape == (sta.graph.num_gates,)


def test_agent_respects_iteration_budget():
    _, sta, optimizer = _build(1.0)
    agent = UniCFMAgent(max_iterations=1, optimizer_iterations=10, verbose=False)

    result = agent.run("tight clock", sta, optimizer)

    assert result["iterations"] <= 1
    assert len(result["history"]) <= 1


def test_agent_does_not_loop_on_impossible_target():
    graph = create_chain_graph(levels=10, clock_period=0.05)
    sta = DifferentiableSTA(graph, clock_period=0.05)
    optimizer = GateSizingOptimizer(sta, area_weight=0.01)
    agent = UniCFMAgent(max_iterations=5, optimizer_iterations=10, verbose=False)

    result = agent.run("impossible clock", sta, optimizer)

    assert result["iterations"] <= 5
    assert result["success"] is False
    assert result["reason"] in {"max_iterations", "tabu", "needs_escalation"}


def test_agent_state_tracks_history_and_tabu():
    _, sta, optimizer = _build(2.5)
    agent = UniCFMAgent(max_iterations=3, optimizer_iterations=20, verbose=False)

    result = agent.run("track state", sta, optimizer)
    state = result["state"]

    assert state.iteration == len(state.history)
    assert state.current_ppa is not None
    assert len(state.tabu_list) >= 1
    assert len(state.history) >= 1


def test_agent_reports_critical_path():
    _, sta, optimizer = _build(2.5)
    agent = UniCFMAgent(max_iterations=2, optimizer_iterations=10, verbose=False)

    result = agent.run("critical path", sta, optimizer, goal=GoalSpecification(clock_period=2.5))

    path = result["final"]["critical_path"]
    assert path[0] in sta.graph.primary_inputs
    assert path[-1] in sta.graph.primary_outputs
    assert np.isfinite(result["final"]["area"])


def _fake_trained_critic(delay: float = 1000.0, gates: int = 29):
    """Критик-заглушка: считается обученным и предсказывает задержку порядка delay."""
    critic = Critic(hidden_dim=8, num_layers=1)
    critic.set_target_stats([delay, delay, delay], [1.0, 1.0, 1.0])
    with torch.no_grad():
        critic.delay_head[-1].weight.zero_()
        # Ненулевой только блок const: одинаковая задержка всем ячейкам.
        critic.delay_head[-1].bias.zero_()
        critic.delay_head[-1].bias[0] = delay / gates
    return critic


def test_agent_skips_area_step_when_critic_predicts_violation():
    # Такт 5.0 нс при задержке 2.63 нс: тайминг выполнен сразу, поэтому первая
    # же стратегия — сокращение площади. Доверие форсируется обоими порогами:
    # проверяется решение по TNS, а не точность заглушки.
    _, sta, optimizer = _build(5.0)
    agent = UniCFMAgent(
        max_iterations=3,
        optimizer_iterations=10,
        verbose=False,
        critic_min_checks=1,
        critic_trust_threshold=1e9,
        critic_slack_threshold=1e9,
    )

    result = agent.run(
        "critic gate",
        sta,
        optimizer,
        _fake_trained_critic(),
        goal=GoalSpecification(clock_period=5.0),
    )

    assert result["critic"]["active"] is True
    assert result["critic"]["decisions"] == 1
    assert result["reason"] == "critic_no_headroom"
    # Шаг пропущен до обращения к оптимизатору, поэтому итераций нет.
    assert result["iterations"] == 0
    assert result["critic"]["mean_slack_error"] is not None


def test_agent_keeps_area_step_when_critic_predicts_headroom():
    """Заглушка предсказывает arrivals глубоко под тактом — шаг не пропускается."""
    _, sta, optimizer = _build(5.0)
    agent = UniCFMAgent(
        max_iterations=2,
        optimizer_iterations=10,
        verbose=False,
        critic_min_checks=1,
        critic_trust_threshold=1e9,
        critic_slack_threshold=1e9,
    )

    result = agent.run(
        "critic headroom",
        sta,
        optimizer,
        _fake_trained_critic(delay=0.1),
        goal=GoalSpecification(clock_period=5.0),
    )

    assert result["critic"]["active"] is True
    assert result["critic"]["decisions"] == 0
    assert result["reason"] != "critic_no_headroom"
    assert result["iterations"] >= 1


def test_critic_trust_requires_metric_and_slack_accuracy():
    """Доверие требует и точности метрик, и точности slack (в долях такта)."""
    agent = UniCFMAgent(
        critic_min_checks=2, critic_trust_threshold=0.1, critic_slack_threshold=0.05
    )

    assert agent._critic_trusted([0.05, 0.05], [0.01, 0.01]) is True
    # Метрики точные, slack грубый — доверия нет.
    assert agent._critic_trusted([0.05, 0.05], [0.2, 0.2]) is False
    # Slack точный, метрики грубые — доверия нет.
    assert agent._critic_trusted([0.5, 0.5], [0.01, 0.01]) is False
    # Сверок меньше минимума — доверия нет.
    assert agent._critic_trusted([0.05], [0.01]) is False


def test_tns_wns_from_arrivals_matches_exact_sta():
    """Аналитические TNS/WNS из вектора arrivals совпадают с точным STA."""
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 2.2
    sizes = np.ones(graph.num_gates)

    exact = run_exact_sta(graph, sizes)
    arrivals = exact.arrival_times[graph.primary_outputs]
    derived = tns_wns_from_arrivals(arrivals, 2.2)

    assert derived["tns"] == pytest.approx(exact.tns)
    assert derived["wns"] == pytest.approx(exact.wns)
    # Пустой вектор выходов: нарушений нет, WNS равен такту.
    assert tns_wns_from_arrivals(np.zeros(0), 2.2) == {"tns": 0.0, "wns": 2.2}


def test_tools_expose_endpoint_arrivals():
    """fast_evaluate и screen_sizes отдают вектор arrivals по всем выходам."""
    graph, sta, optimizer = _build(2.5)
    deps = ToolDeps(sta=sta, optimizer=optimizer, encoder=Critic())

    observed = fast_evaluate(deps)
    screened = screen_sizes(deps, sta.current_sizes())

    for result in (observed, screened):
        assert result["endpoint_arrivals"].shape == (len(graph.primary_outputs),)
        assert np.all(np.isfinite(result["endpoint_arrivals"]))
        for name in ("delay", "area", "power"):
            assert np.isfinite(result[name])


def test_agent_ignores_untrained_critic():
    _, sta, optimizer = _build(5.0)
    agent = UniCFMAgent(max_iterations=3, optimizer_iterations=10, verbose=False)

    result = agent.run(
        "no critic",
        sta,
        optimizer,
        Critic(),
        goal=GoalSpecification(clock_period=5.0),
    )

    assert result["critic"]["active"] is False
    assert result["critic"]["checks"] == 0
    assert result["critic"]["decisions"] == 0
    assert result["reason"] != "critic_no_headroom"


def test_compute_gradients_projects_outward_components_at_bounds():
    """На границах размеров обнуляется только градиент, направленный наружу."""
    graph, sta, optimizer = _build(1.0)  # жёсткий такт: TNS падает с ростом размеров
    deps = ToolDeps(sta=sta, optimizer=optimizer, encoder=Critic())
    high = sta.size_bounds[1]

    # Внутри интервала проекция ничего не меняет.
    sta.set_sizes(np.full(graph.num_gates, 1.0))
    raw = sta.get_gradients("tns_smooth")
    inner = compute_gradients(deps)
    assert inner["max_abs_gradient"] == pytest.approx(raw["max_abs_gradient"])
    assert inner["top_gates"] == raw["top_gates"]

    # Все ячейки на верхней границе: отрицательный градиент требует
    # запрещённого роста — он обнуляется, положительный остаётся.
    sta.set_sizes(np.full(graph.num_gates, high))
    raw = sta.get_gradients("tns_smooth")
    assert (raw["gradients"] < 0.0).any()
    projected = compute_gradients(deps)
    expected = raw["gradients"].copy()
    expected[expected < 0.0] = 0.0
    assert projected["max_abs_gradient"] == pytest.approx(float(np.abs(expected).max()))
    assert projected["gradient_norm"] == pytest.approx(float(np.linalg.norm(expected)))
    assert projected["gradient_norm"] < float(np.linalg.norm(raw["gradients"]))
