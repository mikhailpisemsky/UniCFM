"""Экспорт структурного Verilog: примитивы, assign-константы/SOP, DFF-always.

Подмножество нарочно узкое — ровно то, что читает ``verilog_parser``:
- входы/выходы модуля — порты; выходы вентилей — цепи (wire/reg);
- канонические типы — примитивы Verilog (and/nand/or/nor/xor/xnor/not/buf);
- CONST — ``assign net = 1'b0/1'b1``; LOGIC — SOP по кубам (дизъюнкция
  скобочных конъюнкций литералов);
- DFF — ``always @(posedge clk) q <= d;``; клоки, не являющиеся входами
  схемы, добавляются портами (парсер снимает «чисто клоковые» входы);
- размеры ячеек — комментарии ``// size=...`` (на функция не влияют).

Имена цепей сохраняются точно: невалидные простые идентификаторы пишутся
escaped-идентификаторами (``\\name`` с пробелом-терминатором). Пробелы и
символы ``(),;\\`` в именах заменяются на ``_`` — их не представляет и
escaped-форма. Периоды клоков формат не передаёт (только комментарий).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from ..level2.functional.sim import constant_value, parse_cube
from ..level2.graph import DEFAULT_CLOCK_NAME, CircuitGraph, Gate

_PRIMITIVES = {
    "AND": "and",
    "NAND": "nand",
    "OR": "or",
    "NOR": "nor",
    "XOR": "xor",
    "XNOR": "xnor",
    "NOT": "not",
    "BUF": "buf",
}

# Слова, которые нельзя использовать как простой идентификатор.
_KEYWORDS = frozenset(
    set(_PRIMITIVES.values())
    | {
        "module", "endmodule", "input", "output", "inout", "wire", "reg",
        "assign", "always", "posedge", "negedge", "begin", "end", "parameter",
    }
)

_SIMPLE_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
_UNREPRESENTABLE = re.compile(r"[\s(),;\\]")


def _identifier(name: str, fallback: str) -> str:
    """Простой идентификатор, если можно; иначе escaped (терминатор — пробел)."""
    name = _UNREPRESENTABLE.sub("_", name) or fallback
    if _SIMPLE_ID.match(name) and name not in _KEYWORDS:
        return name
    return "\\" + name


def _net_identifiers(graph: CircuitGraph) -> Dict[int, str]:
    used: set = set()
    names: Dict[int, str] = {}
    for gate_id in sorted(graph.gates):
        base = _identifier(graph.gates[gate_id].name, f"n{gate_id}")
        name = base
        suffix = 2
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        used.add(name)
        names[gate_id] = name
    return names


def _sop_expression(gate: Gate, fanin_names: List[str]) -> str:
    """SOP по кубам LOGIC: дизъюнкция скобочных конъюнкций литералов."""
    if gate.truth_table is None:
        raise ValueError(
            f"LOGIC id={gate.id}: нет таблицы истинности — экспорт невозможен"
        )
    ones = [
        parse_cube(row)[0] for row in gate.truth_table if parse_cube(row)[1] == "1"
    ]
    if not ones:
        return "1'b0"
    if any(pattern == "" for pattern in ones):
        return "1'b1"
    terms: List[str] = []
    for pattern in ones:
        literals = [
            ("~" if bit == "0" else "") + name
            for bit, name in zip(pattern, fanin_names)
            if bit != "-"
        ]
        terms.append("(" + " & ".join(literals) + ")")
    return " | ".join(terms)


def _size_comment(sizes: Optional[Sequence[float]], gate_id: int) -> str:
    if sizes is None:
        return ""
    return f" // size={float(sizes[gate_id]):.3f}"


def to_verilog(
    graph: CircuitGraph, sizes: Optional[Sequence[float]] = None
) -> str:
    """Собрать текст структурного Verilog для графа (и размеров, если даны)."""
    if sizes is not None and len(sizes) != graph.num_gates:
        raise ValueError(
            f"sizes: ожидалось {graph.num_gates} значений, получено {len(sizes)}"
        )
    names = _net_identifiers(graph)
    # «Вход как выход» развязывается буфером (соглашение парсеров): один и
    # тот же порт не может быть одновременно input и output.
    used = set(names.values())
    po_buffers: Dict[int, str] = {}
    for gate_id in graph.primary_outputs:
        if graph.gates[gate_id].type != "INPUT":
            continue
        base = _identifier(graph.gates[gate_id].name + "__po", f"n{gate_id}__po")
        aux = base
        suffix = 2
        while aux in used:
            aux = f"{base}_{suffix}"
            suffix += 1
        used.add(aux)
        po_buffers[gate_id] = aux
    module = _identifier(graph.name, "circuit").lstrip("\\")
    if not _SIMPLE_ID.match(module):
        module = re.sub(r"[^A-Za-z0-9_$]", "_", module)
        if not re.match(r"^[A-Za-z_]", module):
            module = "m_" + module

    # Клоки регистров: не-вход схемы становится дополнительным портом.
    input_nets = {names[i] for i in graph.primary_inputs}
    clock_ports: List[str] = []
    for gate in graph.gates.values():
        if not gate.is_sequential:
            continue
        clock = _identifier(gate.clock or DEFAULT_CLOCK_NAME, DEFAULT_CLOCK_NAME)
        if clock not in input_nets and clock not in clock_ports:
            clock_ports.append(clock)

    input_ports = [names[i] for i in graph.primary_inputs] + clock_ports
    output_ports = [po_buffers.get(i, names[i]) for i in graph.primary_outputs]

    lines: List[str] = ["// Generated by UniCFM (structural Verilog subset)."]
    for clock in graph.clocks.values():
        lines.append(
            f"// clock {clock.name}: period={clock.period} ns, "
            f"phase={clock.phase} ns, skew={clock.skew} ns"
        )
    lines.append(f"module {module} ( " + " , ".join(input_ports + output_ports) + " );")
    if input_ports:
        lines.append("  input " + " , ".join(input_ports) + " ;")
    if output_ports:
        lines.append("  output " + " , ".join(output_ports) + " ;")

    wire_nets = [
        names[gate_id]
        for gate_id in sorted(graph.gates)
        if graph.gates[gate_id].type != "INPUT"
        and not graph.gates[gate_id].is_sequential
    ] + [po_buffers[gate_id] for gate_id in sorted(po_buffers)]
    reg_nets = [
        names[gate_id]
        for gate_id in sorted(graph.gates)
        if graph.gates[gate_id].is_sequential
    ]
    if wire_nets:
        lines.append("  wire " + " , ".join(wire_nets) + " ;")
    if reg_nets:
        lines.append("  reg " + " , ".join(reg_nets) + " ;")

    for gate_id in graph.topological_order:
        gate = graph.gates[gate_id]
        if gate.type == "INPUT" or gate.is_sequential:
            continue
        net = names[gate_id]
        fanin = [names[src] for src in gate.fanin]
        comment = _size_comment(sizes, gate_id)
        if gate.type == "CONST":
            value = constant_value(gate)
            if value is None:
                raise ValueError(
                    f"CONST id={gate_id}: значение константы неизвестно — экспорт невозможен"
                )
            lines.append(f"  assign {net} = 1'b{value} ;{comment}")
        elif gate.type == "LOGIC":
            lines.append(f"  assign {net} = {_sop_expression(gate, fanin)} ;{comment}")
        else:
            primitive = _PRIMITIVES.get(gate.type)
            if primitive is None:
                raise ValueError(f"Неизвестный тип ячейки {gate.type!r} (id={gate_id})")
            terminals = " , ".join([net] + fanin)
            lines.append(f"  {primitive} g{gate_id} ( {terminals} ) ;{comment}")

    for gate_id, aux in sorted(po_buffers.items()):
        lines.append(f"  buf po{gate_id} ( {aux} , {names[gate_id]} ) ;")

    for gate_id in sorted(graph.gates):
        gate = graph.gates[gate_id]
        if not gate.is_sequential:
            continue
        clock = _identifier(gate.clock or DEFAULT_CLOCK_NAME, DEFAULT_CLOCK_NAME)
        d_net = names[gate.fanin[0]]
        comment = _size_comment(sizes, gate_id)
        # Пробел перед ')' обязателен: escaped-идентификатор клока
        # завершается только пробелом.
        lines.append(f"  always @(posedge {clock} ) {names[gate_id]} <= {d_net} ;{comment}")

    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def write_verilog(
    graph: CircuitGraph,
    path: Union[str, Path],
    sizes: Optional[Sequence[float]] = None,
) -> None:
    """Записать граф в ``.v`` файл структурного подмножества."""
    Path(path).write_text(to_verilog(graph, sizes=sizes), encoding="utf-8")
