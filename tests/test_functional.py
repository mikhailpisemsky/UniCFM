"""Тесты логической симуляции и проверки эквивалентности (фаза 1)."""

import pytest

from unicfm.level2 import CircuitGraph, Gate
from unicfm.level2.functional import (
    EQUIVALENT,
    NOT_EQUIVALENT,
    UNKNOWN,
    LogicSimulator,
    check_combinational_equivalence,
    check_sequential_equivalence,
    constant_value,
    directed_inputs,
    exhaustive_inputs,
)
from unicfm.utils import create_simple_test_graph, parse_blif_text


def _expected_simple(columns, count):
    """(pi0 & pi1) | pi2 — эталон побитово."""
    mask = (1 << count) - 1
    return (columns[0] & columns[1]) | columns[2]


def test_simulator_matches_truth_table():
    graph = create_simple_test_graph()
    sim = LogicSimulator(graph)
    columns, count = exhaustive_inputs(graph.primary_inputs)
    values = sim.evaluate(columns, count)
    assert values[graph.primary_outputs[0]] == _expected_simple(columns, count)


def test_exhaustive_columns_enumerate_assignments():
    ids = [10, 20, 30]
    columns, count = exhaustive_inputs(ids)
    assert count == 8
    for k, gate_id in enumerate(ids):
        for vector in range(count):
            assert (columns[gate_id] >> vector) & 1 == (vector >> k) & 1


def test_directed_inputs_cover_corners():
    ids = [0, 1, 2]
    columns, count = directed_inputs(ids)
    assert count == 2 * len(ids) + 2
    # Вектор 0 — все нули, вектор 1 — все единицы.
    assert all(columns[i] & 1 == 0 for i in ids)
    assert all((columns[i] >> 1) & 1 == 1 for i in ids)


def test_logic_cubes_preserved_and_simulated():
    text = """
.model logic_test
.inputs a b c
.outputs y
.names a b c y
1-0 1
-11 1
.end
"""
    graph = parse_blif_text(text)
    logic = [g for g in graph.gates.values() if g.type == "LOGIC"]
    assert len(logic) == 1
    assert logic[0].truth_table is not None

    sim = LogicSimulator(graph)
    columns, count = exhaustive_inputs(graph.primary_inputs)
    values = sim.evaluate(columns, count)
    a, b, c = (columns[i] for i in graph.primary_inputs)
    mask = (1 << count) - 1
    expected = (a & (mask ^ c)) | (b & c)
    assert values[graph.primary_outputs[0]] == expected


def test_const_values_from_table_and_name():
    # CONST из таблицы кубов и CONST из имени "1" (соглашение bench-парсера).
    graph = CircuitGraph(name="consts")
    c0 = graph.add_gate(Gate(id=0, type="CONST", name="c0", truth_table=[]))
    c1 = graph.add_gate(Gate(id=1, type="CONST", name="1"))
    assert constant_value(c0) == 0
    assert constant_value(c1) == 1
    sim = LogicSimulator(graph)
    values = sim.evaluate({}, 4)
    assert values[0] == 0
    assert values[1] == 0b1111


def test_unknown_logic_semantics_rejected():
    graph = CircuitGraph(name="unknown")
    graph.add_gate(Gate(id=0, type="INPUT", name="a"))
    graph.gates[0].is_primary_input = True
    graph.primary_inputs.append(0)
    graph.add_gate(Gate(id=1, type="LOGIC", name="y"))
    graph.add_edge(0, 1)
    with pytest.raises(ValueError, match="таблицы"):
        LogicSimulator(graph)


def _register_chain(num_registers: int) -> CircuitGraph:
    graph = CircuitGraph(name=f"shift{num_registers}")
    graph.add_gate(Gate(id=0, type="INPUT", name="d"))
    graph.mark_primary_input(0)
    previous = 0
    for index in range(num_registers):
        reg = graph.add_gate(
            Gate(id=index + 1, type="DFF", name=f"q{index}", clock="clk")
        )
        graph.add_edge(previous, reg.id)
        previous = reg.id
    graph.mark_primary_output(previous)
    return graph


def test_dff_state_delays_by_one_cycle():
    graph = _register_chain(1)
    sim = LogicSimulator(graph)
    # Один вектор: бит 0 — единственный тестовый случай.
    trace = sim.run_sequential([{0: 1}, {0: 0}, {0: 1}], num_vectors=1)
    assert [out[1] for out in trace] == [0, 1, 0]


def test_combinational_equivalence_exhaustive():
    graph_a = create_simple_test_graph()
    graph_b = create_simple_test_graph()
    result = check_combinational_equivalence(graph_a, graph_b)
    assert result.verdict == EQUIVALENT
    assert result.exhaustive is True
    assert result.checked_vectors == 8


def test_combinational_counterexample():
    graph_a = create_simple_test_graph()
    graph_b = create_simple_test_graph()
    # Ломаем функцию: OR заменяем на AND.
    or_gate = graph_b.primary_outputs[0]
    graph_b.gates[or_gate].type = "AND"
    result = check_combinational_equivalence(graph_a, graph_b)
    assert result.verdict == NOT_EQUIVALENT
    assert result.counterexample is not None
    assert result.counterexample["output"] == graph_a.gates[or_gate].name
    # Контрпример воспроизводится: назначения дают разные значения выхода.
    assignment = result.counterexample["inputs"]
    expected = (assignment["pi0"] & assignment["pi1"]) | assignment["pi2"]
    actual = assignment["pi0"] & assignment["pi1"] & assignment["pi2"]
    assert expected != actual


def test_equivalence_unknown_on_io_mismatch():
    graph_a = create_simple_test_graph()
    graph_b = _register_chain(1)
    result = check_combinational_equivalence(graph_a, graph_b)
    assert result.verdict == UNKNOWN


def test_sequential_latency_shift():
    graph_a = _register_chain(1)
    graph_b = _register_chain(2)
    matched = check_sequential_equivalence(graph_a, graph_b, latency_shift=1)
    assert matched.verdict == EQUIVALENT
    assert matched.exhaustive is False
    wrong_shift = check_sequential_equivalence(graph_a, graph_b, latency_shift=0)
    assert wrong_shift.verdict == NOT_EQUIVALENT
    assert wrong_shift.counterexample is not None


def test_sequential_unknown_without_comparison_window():
    graph_a = _register_chain(1)
    graph_b = _register_chain(2)
    result = check_sequential_equivalence(
        graph_a, graph_b, latency_shift=5, cycles=4, warmup_cycles=1
    )
    assert result.verdict == UNKNOWN
