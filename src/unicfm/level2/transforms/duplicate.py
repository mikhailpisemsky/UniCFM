"""Дублирование драйверов высокого fanout: разгрузка нагрузки ценой площади.

Клон вентиля получает те же входы (и клок/состояние для DFF — начальное
состояние нулевое, поэтому клоны регистров эквивалентны), а потребители
делятся пополам детерминированно по возрастанию id. Функция и латентность
не меняются; выигрыш по таймингу решает STA, не трансформация.
"""

from __future__ import annotations

from typing import List

from ..graph import CircuitGraph
from .editor import GraphEditor, TransformResult, make_result

_SKIP = frozenset({"INPUT", "CONST"})


def duplicate_driver_candidates(
    graph: CircuitGraph, min_fanout: int = 4, max_candidates: int = 8
) -> List[TransformResult]:
    """По одному кандидату на каждый драйвер с fanout не ниже порога."""
    results: List[TransformResult] = []
    for gate_id in sorted(graph.gates):
        gate = graph.gates[gate_id]
        if gate.type in _SKIP or len(gate.fanout) < min_fanout:
            continue
        editor = GraphEditor(graph)
        clone = editor.add_gate(
            gate.type,
            fanin=tuple(gate.fanin),
            name=f"{gate.name or gate_id}_dup",
            clock=gate.clock,
            truth_table=gate.truth_table,
            geometry_from=gate_id,
        )
        consumers = sorted(gate.fanout)
        for consumer in consumers[len(consumers) // 2 :]:
            editor.remove_edge(gate_id, consumer)
            editor.add_edge(clone, consumer)
        results.append(
            make_result(
                editor,
                "duplicate_driver",
                details=(
                    f"вентиль {gate_id} (fanout={len(consumers)}) разделён "
                    f"с клоном {clone}"
                ),
            )
        )
        if len(results) >= max_candidates:
            break
    return results
