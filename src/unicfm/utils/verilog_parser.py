"""Парсер структурного Verilog-подмножества, которое пишет ``verilog_writer``.

Назначение — round-trip ``graph → .v → graph`` без внешних инструментов:
примитивы Verilog, ``assign`` для констант и SOP (дизъюнкция скобочных
конъюнкций литералов), ``always @(posedge clk) q <= d`` для регистров.
Поведенческий RTL, иерархия, ANSI-порты и блочные комментарии не поддержаны.

Порядок ячеек повторяет соглашение BLIF-парсера: входы, логика в порядке
файла, регистры, буферы-развязки «вход как выход». «Чисто клоковые» входы
(объявлены портом, используются только как posedge-клок, не питают логику)
снимаются: в графе клок живёт в ``clocks``/``clock_period``, а не вентилем.
Периоды именованных клоков формат не передаёт — они получают период схемы.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from ..level2.graph import DEFAULT_CLOCK_NAME, CircuitGraph, Clock, Gate

_PRIMITIVES = {
    "and": "AND",
    "nand": "NAND",
    "or": "OR",
    "nor": "NOR",
    "xor": "XOR",
    "xnor": "XNOR",
    "not": "NOT",
    "buf": "BUF",
}

_MODULE_RE = re.compile(r"^module\s+(\S+)\s*\((.*)\)$")
_ASSIGN_RE = re.compile(r"^assign\s+(\S+)\s*=\s*(.+)$")
_INSTANCE_RE = re.compile(r"^(\w+)\s+(\S+)\s*\(\s*(.*?)\s*\)$")
_ALWAYS_RE = re.compile(
    r"^always\s*@\s*\(\s*posedge\s+([^)\s]+)\s*\)\s*(\S+)\s*<=\s*(\S+)$"
)
_TERM_RE = re.compile(r"\(([^()]*)\)")
_BARE_NET_RE = re.compile(r"^\\?[^\s(),;]+$")


class VerilogParseError(ValueError):
    """Ошибка разбора структурного Verilog."""


def _name(token: str) -> str:
    """Снять escape с идентификатора (``\\name`` → ``name``)."""
    return token[1:] if token.startswith("\\") else token


def _statements(text: str) -> List[str]:
    """Убрать комментарии, нарезать на операторы, нормализовать пробелы."""
    stripped = "\n".join(line.split("//", 1)[0] for line in text.splitlines())
    if "/*" in stripped:
        raise VerilogParseError("блочные комментарии не поддержаны")
    return [" ".join(part.split()) for part in stripped.split(";") if part.strip()]


def _split_ports(body: str) -> List[str]:
    return [_name(token.strip()) for token in body.split(",") if token.strip()]


def _parse_sop(rhs: str) -> Tuple[List[str], List[str]]:
    """SOP → (упорядоченные входные цепи, кубы BLIF с выходом 1)."""
    terms = _TERM_RE.findall(rhs)
    residue = _TERM_RE.sub("", rhs).replace("|", "").strip()
    if not terms or residue:
        raise VerilogParseError(f"не разобрано SOP-выражение: {rhs!r}")
    ordered: List[str] = []
    polarities: List[Dict[str, bool]] = []
    for term in terms:
        polarity: Dict[str, bool] = {}
        for literal in term.split("&"):
            literal = literal.strip()
            negated = literal.startswith("~")
            net = _name(literal[1:].strip() if negated else literal)
            if not net or not _BARE_NET_RE.match(literal):
                raise VerilogParseError(f"не разобран литерал {literal!r}")
            if net in polarity and polarity[net] != negated:
                raise VerilogParseError(f"противоречивый куб: {term!r}")
            polarity[net] = negated
            if net not in ordered:
                ordered.append(net)
        polarities.append(polarity)
    rows = [
        "".join(
            "-" if net not in polarity else ("0" if polarity[net] else "1")
            for net in ordered
        )
        + " 1"
        for polarity in polarities
    ]
    return ordered, rows


def parse_verilog(path: Union[str, Path]) -> CircuitGraph:
    """Прочитать ``.v`` файл структурного подмножества и вернуть граф."""
    path = Path(path)
    graph = parse_verilog_text(path.read_text(encoding="utf-8"))
    return graph


def parse_verilog_text(text: str) -> CircuitGraph:
    """Разобрать структурный Verilog из строки."""
    module = "circuit"
    inputs: List[str] = []
    outputs: List[str] = []
    # (выходная цепь, тип, входные цепи, кубы для CONST/LOGIC)
    logic: List[Tuple[str, str, List[str], Optional[List[str]]]] = []
    flops: List[Tuple[str, str, str]] = []  # (Q, D, клок)

    for statement in _statements(text):
        if match := _MODULE_RE.match(statement):
            module = _name(match[1])
        elif statement == "endmodule":
            continue
        elif statement.startswith(("input ", "output ")):
            keyword, body = statement.split(" ", 1)
            (inputs if keyword == "input" else outputs).extend(_split_ports(body))
        elif statement.startswith(("wire ", "reg ", "inout ")):
            if statement.startswith("inout "):
                raise VerilogParseError("inout-порты не поддержаны")
            continue  # объявления цепей: связность задают операторы
        elif match := _ALWAYS_RE.match(statement):
            flops.append((_name(match[2]), _name(match[3]), _name(match[1])))
        elif match := _ASSIGN_RE.match(statement):
            out_net = _name(match[1])
            rhs = match[2].strip()
            if rhs in ("1'b0", "1'b1"):
                logic.append((out_net, "CONST", [], ["1"] if rhs == "1'b1" else []))
            elif rhs.startswith("~") and _BARE_NET_RE.match(rhs[1:].strip()):
                logic.append((out_net, "NOT", [_name(rhs[1:].strip())], None))
            elif _BARE_NET_RE.match(rhs):
                logic.append((out_net, "BUF", [_name(rhs)], None))
            else:
                ordered, rows = _parse_sop(rhs)
                logic.append((out_net, "LOGIC", ordered, rows))
        elif match := _INSTANCE_RE.match(statement):
            primitive = _PRIMITIVES.get(match[1])
            if primitive is None:
                raise VerilogParseError(f"неизвестный примитив {match[1]!r}")
            terminals = _split_ports(match[3])
            if len(terminals) < 2:
                raise VerilogParseError(f"примитив {match[1]} без входов")
            logic.append((terminals[0], primitive, terminals[1:], None))
        else:
            raise VerilogParseError(f"не разобран оператор: {statement!r}")

    inputs = list(dict.fromkeys(inputs))
    outputs = list(dict.fromkeys(outputs))
    clock_names = {clock for _, _, clock in flops}
    logic_nets = {net for _, _, fanin, _ in logic for net in fanin} | {
        d_net for _, d_net, _ in flops
    }
    # «Чисто клоковые» входы вентилем не становятся: клок — свойство графа.
    clock_only = {
        net
        for net in inputs
        if net in clock_names and net not in logic_nets and net not in outputs
    }

    graph = CircuitGraph(name=module)
    driver: Dict[str, int] = {}
    pending: List[Tuple[int, List[str]]] = []
    next_id = 0

    for net in inputs:
        if net in clock_only:
            continue
        gate = graph.add_gate(Gate(id=next_id, type="INPUT", name=net))
        graph.mark_primary_input(gate.id)
        driver[net] = gate.id
        next_id += 1

    for out_net, kind, fanin, rows in logic:
        if out_net in driver:
            raise VerilogParseError(f"цепь {out_net!r} имеет несколько драйверов")
        gate = graph.add_gate(
            Gate(id=next_id, type=kind, name=out_net, truth_table=rows)
        )
        driver[out_net] = gate.id
        pending.append((gate.id, fanin))
        next_id += 1

    for q_net, d_net, clock in flops:
        if q_net in driver:
            raise VerilogParseError(f"цепь {q_net!r} имеет несколько драйверов")
        gate = graph.add_gate(Gate(id=next_id, type="DFF", name=q_net, clock=clock))
        driver[q_net] = gate.id
        pending.append((gate.id, [d_net]))
        next_id += 1
        # Клок по умолчанию не регистрируется: период живёт в clock_period.
        if clock != DEFAULT_CLOCK_NAME and clock not in graph.clocks:
            graph.clocks[clock] = Clock(name=clock, period=graph.clock_period)

    for net in outputs:
        gate_id = driver.get(net)
        if gate_id is None:
            raise VerilogParseError(f"выход {net!r} не имеет драйвера")
        if graph.gates[gate_id].is_primary_input:
            buffer_gate = graph.add_gate(Gate(id=next_id, type="BUF", name=f"{net}__po"))
            graph.add_edge(gate_id, buffer_gate.id)
            gate_id = buffer_gate.id
            next_id += 1
        graph.mark_primary_output(gate_id)

    for gate_id, fanin_nets in pending:
        for net in fanin_nets:
            source = driver.get(net)
            if source is None:
                raise VerilogParseError(f"цепь {net!r} не имеет драйвера")
            graph.add_edge(source, gate_id)

    graph.topological_order
    return graph
