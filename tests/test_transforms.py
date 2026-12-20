"""Тесты графовых трансформаций (фаза 2): функция, латентность, id, кэши."""

import numpy as np
import pytest

from unicfm.level2 import CircuitGraph, Clock, Gate, run_exact_sta
from unicfm.level2.functional import (
    EQUIVALENT,
    check_combinational_equivalence,
    check_sequential_equivalence,
)
from unicfm.level2.transforms import (
    GraphEditor,
    duplicate_driver_candidates,
    make_result,
    pipeline_candidates,
    pipeline_cut,
    rebalance_trees,
    retime_candidates,
    simplify,
)
from unicfm.utils import (
    create_and_chain_graph,
    create_balanced_tree_graph,
    create_staged_chain_graph,
    load_benchmark,
)


def _combinational_depth(graph: CircuitGraph) -> int:
    depth = {}
    for gate_id in graph.topological_order:
        gate = graph.gates[gate_id]
        depth[gate_id] = (
            1 + max(depth[src] for src in gate.fanin) if gate.fanin else 0
        )
    return max(depth.values())


def test_new_generators_loadable():
    for name in ("and_chain", "staged_chain"):
        graph, resolved = load_benchmark(name)
        assert graph.num_gates > 0
        assert resolved == graph.name


def test_editor_renumbers_and_preserves_config():
    graph = create_and_chain_graph(5)
    graph.clocks["fast"] = Clock(name="fast", period=2.0)
    graph.blockages.append((0.0, 0.0, 1.0, 1.0))
    graph.congestion_alpha = 0.1
    editor = GraphEditor(graph)
    extra = editor.add_gate("BUF", fanin=(graph.primary_outputs[0],), name="extra")
    editor.set_primary_output(graph.primary_outputs[0], False)
    editor.set_primary_output(extra, True)
    new_graph, gate_map = editor.finalize()

    assert sorted(new_graph.gates) == list(range(new_graph.num_gates))
    assert new_graph.num_gates == graph.num_gates + 1
    assert gate_map[graph.primary_outputs[0]] in new_graph.gates
    assert new_graph.clocks["fast"].period == 2.0
    assert new_graph.blockages == graph.blockages
    assert new_graph.congestion_alpha == 0.1
    assert new_graph.library is graph.library
    # Исходный граф не мутирован.
    assert graph.num_gates == len(graph.gates)
    assert graph.primary_outputs == [max(graph.gates)]


def test_rebalance_reduces_depth_and_preserves_function():
    graph = create_and_chain_graph(8)
    results = rebalance_trees(graph)
    assert len(results) == 1
    result = results[0]
    assert result.latency_change == 0
    assert _combinational_depth(result.graph) < _combinational_depth(graph)
    verdict = check_combinational_equivalence(graph, result.graph)
    assert verdict.verdict == EQUIVALENT
    assert verdict.exhaustive is True
    # Исходник не тронут: его глубина та же, что у нетронутой цепочки.
    assert _combinational_depth(graph) == _combinational_depth(create_and_chain_graph(8))
    assert "wire_length" in result.graph.tensor_data()


def test_rebalance_noop_on_balanced_tree():
    assert rebalance_trees(create_balanced_tree_graph(depth=3)) == []


def test_retime_backward_preserves_function_and_latency():
    graph = create_staged_chain_graph(depth=4)
    candidates = retime_candidates(graph)
    backward = [c for c in candidates if c.name == "retime_backward"]
    assert backward
    for result in backward:
        assert result.latency_change == 0
        registers_before = sum(g.is_sequential for g in graph.gates.values())
        registers_after = sum(g.is_sequential for g in result.graph.gates.values())
        assert registers_after > registers_before
        verdict = check_sequential_equivalence(
            graph, result.graph, latency_shift=0, warmup_cycles=2
        )
        assert verdict.verdict == EQUIVALENT


def test_retime_forward_merges_registers():
    graph = create_staged_chain_graph(depth=1)
    candidates = retime_candidates(graph)
    forward = [c for c in candidates if c.name == "retime_forward"]
    assert forward
    result = forward[0]
    registers_before = sum(g.is_sequential for g in graph.gates.values())
    registers_after = sum(g.is_sequential for g in result.graph.gates.values())
    assert registers_after < registers_before
    verdict = check_sequential_equivalence(
        graph, result.graph, latency_shift=0, warmup_cycles=2
    )
    assert verdict.verdict == EQUIVALENT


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


def test_pipeline_valid_cut_adds_latency():
    graph = _buf_chain(6)
    cut_gate = 3  # середина цепочки: единственный путь пересекает разрез однажды
    result = pipeline_cut(graph, [cut_gate])
    assert result is not None
    assert result.latency_change == 1
    registers = [g for g in result.graph.gates.values() if g.is_sequential]
    assert len(registers) == 1
    verdict = check_sequential_equivalence(
        graph, result.graph, latency_shift=1, warmup_cycles=1
    )
    assert verdict.verdict == EQUIVALENT


def test_pipeline_candidates_on_chain():
    results = pipeline_candidates(_buf_chain(6))
    assert results
    assert all(r.latency_change == 1 for r in results)


def test_pipeline_rejects_reconvergent_cut():
    # Поздние входы обходят разрез: путь пересекает его ноль раз.
    graph = create_and_chain_graph(8)
    middle_and = graph.primary_outputs[0] - 3
    assert pipeline_cut(graph, [middle_and]) is None


def test_pipeline_rejects_invalid_cut_gates():
    graph = _buf_chain(4)
    with pytest.raises(ValueError):
        pipeline_cut(graph, [0])  # INPUT в разрезе
    with pytest.raises(ValueError):
        pipeline_cut(graph, [999])  # неизвестный id


def test_duplicate_driver_splits_fanout():
    graph = CircuitGraph(name="fanout")
    graph.add_gate(Gate(id=0, type="INPUT", name="x"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="INPUT", name="y"))
    graph.mark_primary_input(1)
    driver = graph.add_gate(Gate(id=2, type="AND", name="d"))
    graph.add_edge(0, driver.id)
    graph.add_edge(1, driver.id)
    for index in range(6):
        buf = graph.add_gate(Gate(id=3 + index, type="BUF", name=f"o{index}"))
        graph.add_edge(driver.id, buf.id)
        graph.mark_primary_output(buf.id)

    candidates = duplicate_driver_candidates(graph, min_fanout=4)
    assert len(candidates) == 1
    result = candidates[0]
    assert result.latency_change == 0
    verdict = check_combinational_equivalence(graph, result.graph)
    assert verdict.verdict == EQUIVALENT
    clones = [g for g in result.graph.gates.values() if g.name.endswith("_dup")]
    assert len(clones) == 1
    assert len(clones[0].fanout) == 3


def test_simplify_folds_bypasses_and_merges():
    graph = CircuitGraph(name="messy")
    graph.add_gate(Gate(id=0, type="INPUT", name="x"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="INPUT", name="y"))
    graph.mark_primary_input(1)
    const = graph.add_gate(Gate(id=2, type="CONST", name="0"))
    # Сворачиваются только вентили со всеми константными входами: AND(c0, c0)
    # (повторная связь снимается дедупликацией рёбер) — один константный вход.
    folded = graph.add_gate(Gate(id=3, type="AND", name="folded"))
    graph.add_edge(const.id, folded.id)
    graph.add_edge(const.id, folded.id)
    buf = graph.add_gate(Gate(id=4, type="BUF", name="buf"))
    graph.add_edge(folded.id, buf.id)
    first = graph.add_gate(Gate(id=5, type="AND", name="first"))
    graph.add_edge(0, first.id)
    graph.add_edge(1, first.id)
    duplicate = graph.add_gate(Gate(id=6, type="AND", name="duplicate"))
    graph.add_edge(0, duplicate.id)
    graph.add_edge(1, duplicate.id)
    out = graph.add_gate(Gate(id=7, type="OR", name="out"))
    graph.add_edge(buf.id, out.id)
    graph.add_edge(duplicate.id, out.id)
    graph.mark_primary_output(out.id)

    results = simplify(graph)
    assert len(results) == 1
    result = results[0]
    assert result.graph.num_gates < graph.num_gates
    assert not any(g.type == "BUF" for g in result.graph.gates.values())
    verdict = check_combinational_equivalence(graph, result.graph)
    assert verdict.verdict == EQUIVALENT


def test_simplify_noop_on_clean_graph():
    assert simplify(create_and_chain_graph(5)) == []


def test_transform_result_maps_sizes_source():
    graph = create_and_chain_graph(6)
    results = rebalance_trees(graph)
    result = results[0]
    # Все выжившие id исходника присутствуют в карте.
    assert set(result.gate_map) <= set(graph.gates)
    sizes = np.ones(result.graph.num_gates)
    exact = run_exact_sta(result.graph, sizes)
    assert np.isfinite(exact.tns)


def test_make_result_default_register_map():
    graph = create_staged_chain_graph(depth=2)
    editor = GraphEditor(graph)
    result = make_result(editor, "identity")
    registers = {g.id for g in graph.gates.values() if g.is_sequential}
    assert set(result.register_map) == registers
    assert result.latency_change == 0
