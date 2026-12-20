"""Тесты генератора архитектурных кандидатов (фаза 4)."""

import numpy as np

from unicfm.level1 import (
    ArchitectureCandidate,
    Critic,
    candidates_from_results,
    propose_candidates,
    rank_candidates,
    screen_candidates,
    topology_fingerprint,
    transfer_sizes,
    verify_candidate,
)
from unicfm.level2 import CircuitGraph, Gate
from unicfm.level2.transforms import GraphEditor, TransformResult, rebalance_trees
from unicfm.utils import (
    create_and_chain_graph,
    create_simple_test_graph,
    create_staged_chain_graph,
)


def _buf_chain(length: int) -> CircuitGraph:
    graph = CircuitGraph(name=f"bufchain{length}")
    graph.add_gate(Gate(id=0, type="INPUT", name="x"))
    graph.mark_primary_input(0)
    previous = 0
    for index in range(length):
        gate = graph.add_gate(Gate(id=index + 1, type="BUF", name=f"b{index}"))
        graph.add_edge(previous, gate.id)
        previous = gate.id
    graph.mark_primary_output(previous)
    return graph


def test_transfer_sizes_maps_survivors_and_defaults_new():
    graph = create_and_chain_graph(8)
    sizes = np.linspace(0.6, 3.0, graph.num_gates)
    result = rebalance_trees(graph)[0]
    transferred = transfer_sizes(result, sizes)
    assert transferred.shape == (result.graph.num_gates,)
    for old_id, new_id in result.gate_map.items():
        assert transferred[new_id] == sizes[old_id]
    new_ids = set(range(result.graph.num_gates)) - set(result.gate_map.values())
    assert new_ids  # ребалансировка создаёт новые вентили
    assert all(transferred[i] == 1.0 for i in new_ids)
    assert transferred.min() >= 0.5 and transferred.max() <= 4.0


def test_propose_policy_respects_observation_and_latency():
    graph = create_staged_chain_graph(depth=4)
    sizes = np.ones(graph.num_gates)

    # Тайминг выполнен: только самопроверяемые упрощения/ребалансировка.
    calm = propose_candidates(graph, sizes, tns=0.0)
    assert all(c.transform.name in ("simplify", "rebalance_trees") for c in calm)

    # Нарушен: retiming доступен, конвейеризация без разрешения запрещена.
    violated = propose_candidates(graph, sizes, tns=1.0, allow_latency_change=False)
    assert any(c.transform.name.startswith("retime") for c in violated)
    assert all(c.latency_change == 0 for c in violated)

    # Разрешение на латентность открывает pipeline (на цепочке буферов).
    chain = _buf_chain(6)
    pipelined = propose_candidates(
        chain, np.ones(chain.num_gates), tns=1.0, allow_latency_change=True
    )
    assert any(c.transform.name == "pipeline_cut" for c in pipelined)
    assert all(c.latency_change <= 1 for c in pipelined)


def test_candidates_deduplicated_by_topology():
    graph = create_and_chain_graph(6)
    result = rebalance_trees(graph)[0]
    candidates = candidates_from_results([result, result], np.ones(graph.num_gates))
    assert len(candidates) == 1


def test_screening_skips_untrained_critic():
    graph = create_and_chain_graph(6)
    candidates = propose_candidates(graph, np.ones(graph.num_gates), tns=1.0)
    assert candidates
    screen_candidates(candidates, Critic())
    assert all(c.predicted is None for c in candidates)


def test_ranking_requires_trust():
    graph = create_and_chain_graph(6)
    candidates = propose_candidates(graph, np.ones(graph.num_gates), tns=1.0)
    assert len(candidates) >= 1
    # Искусственные предсказания: обратный порядок по TNS.
    for index, candidate in enumerate(candidates):
        candidate.predicted_tns = float(len(candidates) - index)
        candidate.predicted = {"delay": 0.0, "area": 1.0, "power": 1.0}
    untrusted = rank_candidates(candidates, critic_trusted=False)
    assert untrusted == candidates
    trusted = rank_candidates(candidates, critic_trusted=True)
    assert trusted[0].predicted_tns == min(c.predicted_tns for c in candidates)
    assert rank_candidates(candidates, critic_trusted=True, max_keep=1) == trusted[:1]


def test_acceptance_rejects_functionally_broken_candidate():
    graph = create_simple_test_graph()
    editor = GraphEditor(graph)
    # Ломаем функцию: OR выхода становится AND.
    editor.gates[graph.primary_outputs[0]].type = "AND"
    broken_graph, gate_map = editor.finalize()
    candidate = ArchitectureCandidate(
        transform=TransformResult(
            graph=broken_graph,
            gate_map=gate_map,
            register_map={},
            latency_change=0,
            name="broken",
        ),
        sizes=np.ones(broken_graph.num_gates),
    )
    verify_candidate(candidate, graph)
    assert candidate.accepted is False
    assert candidate.equivalence.verdict == "not_equivalent"
    assert "эквивалентность" in candidate.rejection_reason
    assert candidate.exact is None  # до STA дело не дошло


def test_acceptance_checks_hold_budget():
    graph = create_staged_chain_graph(depth=4)
    sizes = np.ones(graph.num_gates)
    candidates = propose_candidates(graph, sizes, tns=1.0)
    retimed = [c for c in candidates if c.transform.name.startswith("retime")]
    assert retimed
    candidate = retimed[0]
    # Пути «вход → D» входных регистров дают hold-нарушение ~0.02 нс.
    verify_candidate(candidate, graph, max_hold=0.0)
    assert candidate.accepted is False
    assert "hold" in candidate.rejection_reason
    verify_candidate(candidate, graph, max_hold=0.1)
    assert candidate.accepted is True
    assert candidate.exact is not None


def test_topology_fingerprint_tracks_architecture():
    graph = create_and_chain_graph(8)
    rebalanced = rebalance_trees(graph)[0].graph
    assert topology_fingerprint(graph) != topology_fingerprint(rebalanced)
    assert topology_fingerprint(graph) == topology_fingerprint(graph)
