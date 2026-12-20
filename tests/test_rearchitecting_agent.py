"""Агентные сценарии архитектурных шагов (фаза 5).

Условие «градиенты исчезли» форсируется порогом gradient_threshold: тест
проверяет решение агента сменить архитектуру, а не точность порога.
"""

import numpy as np

from unicfm import (
    DifferentiableSTA,
    GateSizingOptimizer,
    GoalSpecification,
    UniCFMAgent,
)
from unicfm.level1 import topology_fingerprint
from unicfm.level2 import run_exact_sta
from unicfm.level2.functional import EQUIVALENT, check_combinational_equivalence
from unicfm.level2.transforms import rebalance_trees
from unicfm.level3.state import AgentState
from unicfm.utils import create_and_chain_graph


def _chain_setup(clock: float):
    graph = create_and_chain_graph(8)
    graph.clock_period = clock
    sta = DifferentiableSTA(graph, clock_period=clock)
    optimizer = GateSizingOptimizer(sta, area_weight=0.01)
    return graph, sta, optimizer


def _chain_delays():
    graph = create_and_chain_graph(8)
    sizes = np.ones(graph.num_gates)
    chain_delay = float(run_exact_sta(graph, sizes).endpoint_arrivals.max())
    balanced = rebalance_trees(graph)[0].graph
    balanced_delay = float(
        run_exact_sta(balanced, np.ones(balanced.num_gates)).endpoint_arrivals.max()
    )
    assert balanced_delay < chain_delay
    return chain_delay, balanced_delay


def test_agent_rearchitects_when_sizing_stalls():
    chain_delay, balanced_delay = _chain_delays()
    # Такт между деревом и цепочкой: цепочка не выполнима при единичных
    # размерах, сбалансированное дерево — выполнима с запасом.
    clock = balanced_delay + 0.3 * (chain_delay - balanced_delay)
    graph, sta, optimizer = _chain_setup(clock)

    agent = UniCFMAgent(
        max_iterations=6,
        optimizer_iterations=20,
        architecture_sizing_iterations=10,
        verbose=False,
        use_critic=False,
        gradient_threshold=1e9,
        max_escalations=4,
    )
    result = agent.run(
        "rearchitect the chain",
        sta,
        optimizer,
        goal=GoalSpecification(clock_period=clock),
    )

    assert result["rearchitected"] is True
    assert result["success"] is True
    assert result["final"]["tns"] <= 0.0
    # Итоговый граф — другой, но функционально эквивалентный исходному.
    assert result["graph"] is not graph
    assert topology_fingerprint(result["graph"]) != topology_fingerprint(graph)
    verdict = check_combinational_equivalence(graph, result["graph"])
    assert verdict.verdict == EQUIVALENT
    # Латентность не менялась: цель не разрешала добавленные такты.
    assert result["latency_added"] == 0
    assert any("architecture" in step for step in result["history"])
    arch_steps = [s for s in result["history"] if "architecture" in s]
    assert arch_steps[0]["architecture"]["transform"] == "rebalance_trees"


def test_agent_legacy_mode_only_escalates():
    chain_delay, _ = _chain_delays()
    graph, sta, optimizer = _chain_setup(clock=0.01 * chain_delay)

    agent = UniCFMAgent(
        max_iterations=4,
        optimizer_iterations=10,
        verbose=False,
        use_critic=False,
        use_rearchitecting=False,
        gradient_threshold=1e9,
        max_escalations=2,
    )
    result = agent.run("legacy escalation", sta, optimizer)

    assert result["success"] is False
    assert result["reason"] == "needs_escalation"
    assert result["rearchitected"] is False
    assert result["graph"] is graph
    assert result["latency_added"] == 0


def test_tabu_hash_includes_topology():
    goal = GoalSpecification(clock_period=1.0)
    timing = {"delay": 1.0, "area": 2.0, "power": 3.0, "tns": 0.5, "wns": -0.5}
    state_a = AgentState(task_id="a", goal=goal)
    state_b = AgentState(task_id="b", goal=goal)
    state_a.update_ppa(timing)
    state_b.update_ppa(timing)
    state_a.topology_fingerprint = "topology_one"
    state_b.topology_fingerprint = "topology_two"
    # Одинаковые PPA на разных архитектурах — разные состояния.
    assert state_a.state_hash() != state_b.state_hash()
    state_a.add_to_tabu()
    assert state_a.is_in_tabu()
    assert not state_b.is_in_tabu()


def test_result_schema_contains_architecture_fields():
    chain_delay, balanced_delay = _chain_delays()
    clock = balanced_delay + 0.3 * (chain_delay - balanced_delay)
    _, sta, optimizer = _chain_setup(clock)
    agent = UniCFMAgent(
        max_iterations=2,
        optimizer_iterations=10,
        verbose=False,
        use_critic=False,
        gradient_threshold=1e9,
        max_escalations=4,
    )
    result = agent.run("schema", sta, optimizer)
    for key in ("graph", "latency_added", "rearchitected", "sizes", "state"):
        assert key in result
    assert result["sizes"].shape == (result["graph"].num_gates,)


def test_agent_escalates_when_sizing_repeats_state():
    """Неподвижная точка sizing при живом градиенте: архитектура, а не tabu.

    gradient_threshold=0 отключает путь «градиенты исчезли»: эскалация
    возможна только через повтор состояния — все размеры упёрлись в
    границы, но сырой градиент остаётся ненулевым.
    """
    chain_delay, balanced_delay = _chain_delays()
    clock = balanced_delay + 0.3 * (chain_delay - balanced_delay)
    graph, sta, optimizer = _chain_setup(clock)

    agent = UniCFMAgent(
        max_iterations=6,
        optimizer_iterations=20,
        architecture_sizing_iterations=10,
        verbose=False,
        use_critic=False,
        gradient_threshold=0.0,
        max_escalations=4,
    )
    result = agent.run(
        "sizing stalled at bounds",
        sta,
        optimizer,
        goal=GoalSpecification(clock_period=clock),
    )

    assert result["reason"] != "tabu"
    assert result["rearchitected"] is True
    assert result["success"] is True
    assert result["final"]["tns"] <= 0.0
    arch_steps = [step for step in result["history"] if "architecture" in step]
    assert arch_steps[0]["architecture"]["transform"] == "rebalance_trees"
    assert any("вернулся в посещённое состояние" in line for line in result["log"])


def test_retiming_skipped_without_registers():
    """Без регистров единственная эскалация уходит на rearchitecting, не retiming.

    max_escalations=1: прежде пустой retiming съедал бюджет, и агент
    останавливался с needs_escalation, так и не дойдя до дерева.
    """
    chain_delay, balanced_delay = _chain_delays()
    clock = balanced_delay + 0.3 * (chain_delay - balanced_delay)
    _, sta, optimizer = _chain_setup(clock)

    agent = UniCFMAgent(
        max_iterations=4,
        optimizer_iterations=20,
        architecture_sizing_iterations=10,
        verbose=False,
        use_critic=False,
        gradient_threshold=1e9,
        max_escalations=1,
    )
    result = agent.run(
        "no registers to retime",
        sta,
        optimizer,
        goal=GoalSpecification(clock_period=clock),
    )

    assert result["rearchitected"] is True
    assert result["success"] is True
    assert result["state"].escalations == 1
    assert not any("retiming" in line for line in result["log"])
