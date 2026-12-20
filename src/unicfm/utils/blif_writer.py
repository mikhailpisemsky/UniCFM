"""Экспорт BLIF: писатель к существующему парсеру (round-trip графа).

Канонические типы раскладываются в таблицы истинности, ``LOGIC``/``CONST``
отдают сохранённые кубы, регистры пишутся как ``.latch ... re <clk> 0``.
Round-trip сохраняет функцию, но не точную топологию: парсер нормализует
типы (AND с одним входом читается как BUF) и развязывает «вход как выход»
буфером. Периоды именованных клоков формат BLIF не передаёт — при чтении
они получают период схемы.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union

from ..level2.functional.sim import constant_value
from ..level2.graph import DEFAULT_CLOCK_NAME, CircuitGraph, Gate

# Исчерпывающая таблица XOR/XNOR растёт как 2^n: дальше писать нечего.
_MAX_PARITY_FANIN = 16


def _net_names(graph: CircuitGraph) -> Dict[int, str]:
    """Уникальные непустые имена цепей без пробелов (контракт BLIF)."""
    used: set = set()
    names: Dict[int, str] = {}
    for gate_id in sorted(graph.gates):
        gate = graph.gates[gate_id]
        base = "".join("_" if ch.isspace() else ch for ch in gate.name) or f"n{gate_id}"
        name = base
        suffix = 2
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        used.add(name)
        names[gate_id] = name
    return names


def _truth_table(gate: Gate) -> List[str]:
    """Таблица истинности вентиля в формате строк BLIF (только единицы выхода)."""
    kind = gate.type
    fanin = len(gate.fanin)
    if kind == "CONST":
        value = constant_value(gate)
        if value is None:
            raise ValueError(
                f"CONST id={gate.id}: значение константы неизвестно — экспорт невозможен"
            )
        return ["1"] if value else []
    if kind == "LOGIC":
        if gate.truth_table is None:
            raise ValueError(
                f"LOGIC id={gate.id}: нет таблицы истинности — экспорт невозможен"
            )
        return list(gate.truth_table)
    if fanin == 0:
        raise ValueError(f"{kind} id={gate.id}: нет входов")
    if kind == "BUF":
        return ["1 1"]
    if kind == "NOT":
        return ["0 1"]
    if kind == "AND":
        return ["1" * fanin + " 1"]
    if kind == "NAND":
        # On-set: выход 1, если хотя бы один вход 0 (по кубу на каждый вход).
        return [
            "-" * index + "0" + "-" * (fanin - index - 1) + " 1"
            for index in range(fanin)
        ]
    if kind == "OR":
        return [
            "-" * index + "1" + "-" * (fanin - index - 1) + " 1"
            for index in range(fanin)
        ]
    if kind == "NOR":
        # On-set: единственный куб — все входы 0.
        return ["0" * fanin + " 1"]
    if kind in ("XOR", "XNOR"):
        if fanin > _MAX_PARITY_FANIN:
            raise ValueError(
                f"{kind} id={gate.id}: fanin {fanin} > {_MAX_PARITY_FANIN} — "
                "таблица чётности слишком велика для BLIF"
            )
        rows: List[str] = []
        for pattern in range(1 << fanin):
            parity = bin(pattern).count("1") % 2
            output = parity if kind == "XOR" else 1 - parity
            if output:
                rows.append(format(pattern, f"0{fanin}b") + " 1")
        return rows
    raise ValueError(f"Неизвестный тип ячейки {kind!r} (id={gate.id})")


def to_blif(graph: CircuitGraph) -> str:
    """Собрать текст BLIF для графа."""
    names = _net_names(graph)
    model = "".join("_" if ch.isspace() else ch for ch in graph.name) or "circuit"
    lines: List[str] = [f".model {model}"]
    lines.append(".inputs " + " ".join(names[i] for i in graph.primary_inputs))
    lines.append(".outputs " + " ".join(names[i] for i in graph.primary_outputs))

    for gate_id in graph.topological_order:
        gate = graph.gates[gate_id]
        if gate.type == "INPUT" or gate.is_sequential:
            continue
        lines.append(".names " + " ".join(names[src] for src in gate.fanin) + f" {names[gate_id]}")
        lines.extend(_truth_table(gate))

    for gate_id in sorted(graph.gates):
        gate = graph.gates[gate_id]
        if not gate.is_sequential:
            continue
        clock = gate.clock or DEFAULT_CLOCK_NAME
        d_net = names[gate.fanin[0]]
        lines.append(f".latch {d_net} {names[gate_id]} re {clock} 0")

    lines.append(".end")
    return "\n".join(lines) + "\n"


def write_blif(graph: CircuitGraph, path: Union[str, Path]) -> None:
    """Записать граф в ``.blif`` файл."""
    Path(path).write_text(to_blif(graph), encoding="utf-8")
