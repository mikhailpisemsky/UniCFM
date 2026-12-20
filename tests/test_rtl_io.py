"""Тесты экспорта/импорта BLIF и структурного Verilog (фаза 3)."""

import numpy as np
import pytest

from unicfm.level2 import CircuitGraph, Clock, Gate
from unicfm.level2.functional import (
    EQUIVALENT,
    check_combinational_equivalence,
    check_sequential_equivalence,
)
from unicfm.utils import (
    VerilogParseError,
    create_and_chain_graph,
    create_chain_graph,
    create_simple_test_graph,
    create_staged_chain_graph,
    parse_blif_text,
    parse_verilog_text,
    to_blif,
    to_verilog,
)


@pytest.mark.parametrize(
    "factory",
    [create_simple_test_graph, lambda: create_and_chain_graph(6), lambda: create_chain_graph(6)],
)
@pytest.mark.parametrize(
    ("export", "parse"),
    [(to_blif, parse_blif_text), (to_verilog, parse_verilog_text)],
    ids=["blif", "verilog"],
)
def test_combinational_roundtrip(factory, export, parse):
    """Экспорт и обратный разбор сохраняют функцию схемы."""
    graph = factory()
    restored = parse(export(graph))
    verdict = check_combinational_equivalence(graph, restored)
    assert verdict.verdict == EQUIVALENT


def test_blif_roundtrip_logic_and_const():
    text = """
.model logic_const
.inputs a b c
.outputs y
.names k0
.names k1
1
.names a b c t
1-0 1
-11 1
.names t k0 k1 y
1-- 1
-1- 1
--1 1
.end
"""
    graph = parse_blif_text(text)
    restored = parse_blif_text(to_blif(graph))
    verdict = check_combinational_equivalence(graph, restored)
    assert verdict.verdict == EQUIVALENT
    assert verdict.exhaustive is True


def test_blif_roundtrip_sequential():
    graph = create_staged_chain_graph(depth=3)
    restored = parse_blif_text(to_blif(graph))
    assert sum(g.is_sequential for g in restored.gates.values()) == sum(
        g.is_sequential for g in graph.gates.values()
    )
    verdict = check_sequential_equivalence(graph, restored, warmup_cycles=1)
    assert verdict.verdict == EQUIVALENT


def test_verilog_roundtrip_sequential():
    graph = create_staged_chain_graph(depth=3)
    restored = parse_verilog_text(to_verilog(graph))
    assert sum(g.is_sequential for g in restored.gates.values()) == sum(
        g.is_sequential for g in graph.gates.values()
    )
    # «Чисто клоковый» порт clk снят: лишнего INPUT-вентиля нет.
    assert not any(g.name == "clk" for g in restored.gates.values())
    verdict = check_sequential_equivalence(graph, restored, warmup_cycles=1)
    assert verdict.verdict == EQUIVALENT


def test_verilog_escaped_identifiers_preserve_names():
    graph = CircuitGraph(name="1bad-name")
    graph.add_gate(Gate(id=0, type="INPUT", name="1gat"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="INPUT", name="2gat"))
    graph.mark_primary_input(1)
    out = graph.add_gate(Gate(id=2, type="AND", name="3gat"))
    graph.add_edge(0, out.id)
    graph.add_edge(1, out.id)
    graph.mark_primary_output(out.id)

    text = to_verilog(graph)
    assert "\\1gat" in text
    restored = parse_verilog_text(text)
    assert {g.name for g in restored.gates.values() if g.type == "INPUT"} == {
        "1gat",
        "2gat",
    }
    verdict = check_combinational_equivalence(graph, restored)
    assert verdict.verdict == EQUIVALENT


def test_verilog_sizes_are_comments():
    graph = create_simple_test_graph()
    sizes = np.full(graph.num_gates, 1.5)
    text = to_verilog(graph, sizes=sizes)
    assert "// size=1.500" in text
    restored = parse_verilog_text(text)
    assert check_combinational_equivalence(graph, restored).verdict == EQUIVALENT
    with pytest.raises(ValueError):
        to_verilog(graph, sizes=np.ones(graph.num_gates + 1))


def test_verilog_named_clock_roundtrip():
    graph = CircuitGraph(name="clocked", clock_period=10.0)
    graph.clocks["fast"] = Clock(name="fast", period=2.0)
    graph.add_gate(Gate(id=0, type="INPUT", name="d"))
    graph.mark_primary_input(0)
    reg = graph.add_gate(Gate(id=1, type="DFF", name="q", clock="fast"))
    graph.add_edge(0, reg.id)
    graph.mark_primary_output(reg.id)

    restored = parse_verilog_text(to_verilog(graph))
    registers = [g for g in restored.gates.values() if g.is_sequential]
    assert len(registers) == 1
    assert registers[0].clock == "fast"
    assert "fast" in restored.clocks
    # Период формат не передаёт: именованный клок получает период схемы.
    assert restored.clocks["fast"].period == restored.clock_period
    assert check_sequential_equivalence(graph, restored).verdict == EQUIVALENT


def test_verilog_input_as_output_gets_buffer():
    graph = CircuitGraph(name="passthrough")
    graph.add_gate(Gate(id=0, type="INPUT", name="x"))
    graph.mark_primary_input(0)
    graph.mark_primary_output(0)
    text = to_verilog(graph)
    restored = parse_verilog_text(text)
    assert any(g.type == "BUF" for g in restored.gates.values())
    assert check_combinational_equivalence(graph, restored).verdict == EQUIVALENT


def test_verilog_parser_rejects_undriven_net():
    text = "module m(a, y); input a; output y; buf g0 (y, z); endmodule"
    with pytest.raises(VerilogParseError, match="драйвера"):
        parse_verilog_text(text)


def test_verilog_parser_rejects_multiple_drivers():
    text = (
        "module m(a, y); input a; output y; "
        "buf g0 (y, a); buf g1 (y, a); endmodule"
    )
    with pytest.raises(VerilogParseError, match="несколько драйверов"):
        parse_verilog_text(text)


def test_verilog_parser_rejects_unknown_statement():
    text = "module m(a, y); input a; output y; trireg y; endmodule"
    with pytest.raises(VerilogParseError):
        parse_verilog_text(text)
