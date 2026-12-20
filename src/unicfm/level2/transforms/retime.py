"""Retiming: перенос регистров через комбинационные вентили.

Латентность сохраняется: задержка вентиля переезжает из одной стадии
конвейера в другую, функция на выходах не меняется (после заполнения
конвейера — сравнение с прогревом, см. check_sequential_equivalence).

Назад (backward): регистр после вентиля переносится на все его входы —
задержка вентиля уходит в следующую стадию. Вперёд (forward): регистры
перед вентилем сливаются в один после него — задержка вентиля уходит в
предыдущую стадию, число регистров сокращается.

Ограничения MVP: перенос через INPUT/CONST запрещён (путь «вход → D»
даёт неисправимый размерами hold), клоки переносимых регистров должны
совпадать, начальное состояние нулевое.
"""

from __future__ import annotations

from typing import List

from ..graph import CircuitGraph
from .editor import GraphEditor, TransformResult, make_result

_SKIP = frozenset({"INPUT", "CONST"})


def retime_candidates(
    graph: CircuitGraph, max_candidates: int = 8
) -> List[TransformResult]:
    """По одному кандидату на каждый допустимый перенос (детерминированно)."""
    results: List[TransformResult] = []

    # Назад: DFF сразу после комбинационного вентиля с единственным потребителем.
    for gate_id in sorted(graph.gates):
        register = graph.gates[gate_id]
        if not register.is_sequential:
            continue
        driver_id = register.fanin[0]
        driver = graph.gates[driver_id]
        if driver.is_sequential or driver.type in _SKIP or not driver.fanin:
            continue
        if driver.fanout != [gate_id]:
            continue
        if any(graph.gates[src].type in _SKIP for src in driver.fanin):
            continue

        editor = GraphEditor(graph)
        new_registers = [
            editor.add_gate(
                "DFF",
                fanin=(src,),
                name=f"{register.name or gate_id}_rt{index}",
                clock=register.clock,
                geometry_from=gate_id,
            )
            for index, src in enumerate(driver.fanin)
        ]
        editor.set_fanin(driver_id, new_registers)
        # Потребители Q-сети теперь получают выход вентиля: значение то же,
        # задержка вентиля переехала за регистры.
        for consumer in list(register.fanout):
            editor.remove_edge(gate_id, consumer)
            editor.add_edge(driver_id, consumer)
        if register.is_primary_output:
            editor.set_primary_output(gate_id, False)
            editor.set_primary_output(driver_id, True)
        editor.remove_gate(gate_id)
        results.append(
            make_result(
                editor,
                "retime_backward",
                details=f"регистр {gate_id} перенесён на входы вентиля {driver_id}",
                register_map={gate_id: new_registers[0]},
            )
        )
        if len(results) >= max_candidates:
            return results

    # Вперёд: все входы вентиля — регистры с единственным потребителем и одним клоком.
    for gate_id in sorted(graph.gates):
        gate = graph.gates[gate_id]
        if gate.is_sequential or gate.type in _SKIP or not gate.fanin:
            continue
        registers = gate.fanin
        if not all(graph.gates[reg].is_sequential for reg in registers):
            continue
        if any(graph.gates[reg].fanout != [gate_id] for reg in registers):
            continue
        if any(graph.gates[reg].is_primary_output for reg in registers):
            continue
        clocks = {graph.gates[reg].clock for reg in registers}
        if len(clocks) != 1:
            continue

        editor = GraphEditor(graph)
        d_nets = [graph.gates[reg].fanin[0] for reg in registers]
        new_register = editor.add_gate(
            "DFF",
            fanin=(gate_id,),
            name=f"{gate.name or gate_id}_rt",
            clock=next(iter(clocks)),
            geometry_from=registers[0],
        )
        for consumer in list(gate.fanout):
            editor.remove_edge(gate_id, consumer)
            editor.add_edge(new_register, consumer)
        if gate.is_primary_output:
            editor.set_primary_output(gate_id, False)
            editor.set_primary_output(new_register, True)
        editor.set_fanin(gate_id, d_nets)
        for reg in registers:
            editor.remove_gate(reg)
        results.append(
            make_result(
                editor,
                "retime_forward",
                details=(
                    f"регистры {registers} слиты в один после вентиля {gate_id}"
                ),
                register_map={registers[0]: new_register},
            )
        )
        if len(results) >= max_candidates:
            return results

    return results
