"""Упрощения без изменения функции: константы, буферы, дубликаты, мёртвый код.

- Константная пропагация: вентиль со всеми константными входами сворачивается
  в CONST (регистры не сворачиваются — их состояние не известно статически).
- Обход BUF: потребители получают драйвер напрямую; буфер-развязка
  «вход схемы как выход» сохраняется (соглашение парсеров).
- Дедупликация: одинаковый тип, порядок входов, клок и таблица истинности —
  вентили сливаются (порядок входов важен для LOGIC, поэтому не сортируется).
- Мёртвый код: комбинационные стоки без флага выхода удаляются; регистры
  сохраняются — их D-пины остаются endpoints тайминга.

Латентность не меняется; все шаги безопасны при нулевом начальном состоянии.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..functional.sim import constant_value, parse_cube
from ..graph import CircuitGraph, Gate
from .editor import GraphEditor, TransformResult, make_result


def _fold(gate: Gate, values: List[int]) -> Optional[int]:
    """Значение вентиля на константных входах; None — семантика неизвестна."""
    kind = gate.type
    if kind == "BUF":
        return values[0]
    if kind == "NOT":
        return 1 - values[0]
    if kind == "LOGIC":
        if gate.truth_table is None:
            return None
        for row in gate.truth_table:
            pattern, output = parse_cube(row)
            if output != "1":
                continue
            if all(
                bit == "-" or int(bit) == value
                for bit, value in zip(pattern, values)
            ):
                return 1
        return 0
    if kind in ("AND", "NAND"):
        result = int(all(values))
        return result if kind == "AND" else 1 - result
    if kind in ("OR", "NOR"):
        result = int(any(values))
        return result if kind == "OR" else 1 - result
    if kind in ("XOR", "XNOR"):
        result = 0
        for value in values:
            result ^= value
        return result if kind == "XOR" else 1 - result
    return None


def simplify(graph: CircuitGraph) -> List[TransformResult]:
    """Один кандидат со всеми упрощениями; пустой список — менять нечего."""
    editor = GraphEditor(graph)
    changed = False

    # 1. Константная пропагация до неподвижной точки.
    constants: Dict[int, int] = {}
    for gate_id, gate in editor.gates.items():
        if gate.type == "CONST":
            value = constant_value(gate)
            if value is not None:
                constants[gate_id] = value
    folded = True
    while folded:
        folded = False
        for gate_id in sorted(editor.gates):
            gate = editor.gates[gate_id]
            if gate_id in constants or gate.is_sequential or gate.type == "INPUT":
                continue
            if not gate.fanin or any(src not in constants for src in gate.fanin):
                continue
            value = _fold(gate, [constants[src] for src in gate.fanin])
            if value is None:
                continue
            editor.set_fanin(gate_id, [])
            gate.type = "CONST"
            gate.truth_table = ["1"] if value else []
            constants[gate_id] = value
            folded = True
            changed = True

    # 2. Обход буферов; развязку «вход как выход» не трогаем.
    for gate_id in sorted(editor.gates):
        gate = editor.gates.get(gate_id)
        if gate is None or gate.type != "BUF":
            continue
        driver = gate.fanin[0]
        if gate.is_primary_output and editor.gates[driver].type in ("INPUT", "CONST"):
            continue
        editor.bypass_gate(gate_id)
        changed = True

    # 3. Дедупликация: первый по id — канонический, остальные сливаются в него.
    seen: Dict[tuple, int] = {}
    for gate_id in sorted(editor.gates):
        gate = editor.gates.get(gate_id)
        if gate is None or gate.type in ("INPUT", "CONST"):
            continue
        key = (
            gate.type,
            tuple(gate.fanin),
            gate.clock if gate.is_sequential else "",
            tuple(gate.truth_table or ()),
        )
        if key in seen:
            editor.merge_gate(gate_id, seen[key])
            changed = True
        else:
            seen[key] = gate_id

    # 4. Мёртвый код: комбинационные стоки без флага выхода, до неподвижной точки.
    removed = True
    while removed:
        removed = False
        for gate_id in sorted(editor.gates):
            gate = editor.gates.get(gate_id)
            if gate is None:
                continue
            if (
                not gate.fanout
                and not gate.is_primary_output
                and not gate.is_sequential
                and gate.type != "INPUT"
            ):
                editor.remove_gate(gate_id)
                removed = True
                changed = True

    if not changed:
        return []
    return [
        make_result(
            editor,
            "simplify",
            details=f"вентилей было {graph.num_gates}, стало {len(editor.gates)}",
        )
    ]
