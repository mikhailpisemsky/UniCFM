"""Конвейеризация: вставка стадии регистров на разрезе комбинационной логики.

Разрез допустим, только если каждый путь «стартовая точка → конечная точка»
пересекает его ровно один раз: тогда все пути удлиняются на один такт
согласованно и функция сохраняется со сдвигом латентности +1. Reconvergence
(путь пересекает разрез дважды или обходит его) делает разрез недействительным
— кандидат отклоняется, а не чинится балансировочными регистрами (вне MVP).

Стартовые точки — INPUT/CONST и Q регистров; конечные — выходы схемы и
D-пины регистров. Разрез не может содержать INPUT/CONST/DFF.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from ..graph import CircuitGraph
from .editor import GraphEditor, TransformResult, make_result

_STARTPOINT = frozenset({"INPUT", "CONST"})


def _combinational_depths(graph: CircuitGraph) -> Dict[int, int]:
    """Глубина от стартовых точек: у INPUT/CONST/DFF ноль, дальше 1 + max."""
    depth: Dict[int, int] = {}
    for gate_id in graph.topological_order:
        gate = graph.gates[gate_id]
        if gate.type in _STARTPOINT or gate.is_sequential:
            depth[gate_id] = 0
        else:
            depth[gate_id] = 1 + max(depth[src] for src in gate.fanin)
    return depth


def _crossing_ranges(
    graph: CircuitGraph, cut: Set[int]
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Мин/макс число пересечений разреза по путям от стартовых точек."""
    low: Dict[int, int] = {}
    high: Dict[int, int] = {}
    for gate_id in graph.topological_order:
        gate = graph.gates[gate_id]
        if gate.type in _STARTPOINT or gate.is_sequential:
            low[gate_id] = high[gate_id] = 0
        else:
            low[gate_id] = min(low[src] for src in gate.fanin)
            high[gate_id] = max(high[src] for src in gate.fanin)
        if gate_id in cut:
            low[gate_id] += 1
            high[gate_id] += 1
    return low, high


def _cut_separates(graph: CircuitGraph, cut: Set[int]) -> bool:
    """Каждый путь к конечной точке пересекает разрез ровно один раз."""
    low, high = _crossing_ranges(graph, cut)
    endpoints: List[int] = []
    for gate_id in graph.primary_outputs:
        gate = graph.gates[gate_id]
        endpoints.append(gate.fanin[0] if gate.is_sequential else gate_id)
    for gate in graph.gates.values():
        if gate.is_sequential:
            endpoints.append(gate.fanin[0])
    return all(low[gate_id] == 1 and high[gate_id] == 1 for gate_id in endpoints)


def pipeline_cut(
    graph: CircuitGraph, cut_gate_ids: List[int], clock: str = ""
) -> Optional[TransformResult]:
    """Вставить регистры после вентилей разреза; None — разрез недействителен.

    Неверные id или недопустимые типы в разрезе — ValueError (ошибка вызова);
    структурно недействительный разрез — молчаливый None (кандидат отклонён).
    """
    cut = sorted(set(cut_gate_ids))
    if not cut:
        return None
    for gate_id in cut:
        if gate_id not in graph.gates:
            raise ValueError(f"Unknown gate id {gate_id} in cut")
        gate = graph.gates[gate_id]
        if gate.is_sequential or gate.type in _STARTPOINT:
            raise ValueError(
                f"Gate {gate_id} ({gate.type}) cannot be in a pipeline cut"
            )
    if not _cut_separates(graph, set(cut)):
        return None

    editor = GraphEditor(graph)
    for gate_id in cut:
        gate = graph.gates[gate_id]
        register = editor.add_gate(
            "DFF",
            fanin=(gate_id,),
            name=f"{gate.name or gate_id}_pipe",
            clock=clock,
            geometry_from=gate_id,
        )
        # Исходные списки fanout безопасны: рёбра между вентилярами разреза
        # меняются только входящие, исходящие у каждого свои.
        for consumer in list(gate.fanout):
            editor.remove_edge(gate_id, consumer)
            editor.add_edge(register, consumer)
        if gate.is_primary_output:
            editor.set_primary_output(gate_id, False)
            editor.set_primary_output(register, True)
    return make_result(
        editor,
        "pipeline_cut",
        details=f"стадия из {len(cut)} регистров на разрезе {cut}",
        latency_change=1,
    )


def pipeline_candidates(
    graph: CircuitGraph, max_candidates: int = 4
) -> List[TransformResult]:
    """Предложения разрезов по уровням глубины; недействительные отсеиваются."""
    depth = _combinational_depths(graph)
    max_depth = max(depth.values(), default=0)
    results: List[TransformResult] = []
    for boundary in range(1, max_depth):
        cut = [
            gate_id
            for gate_id, level in depth.items()
            if level == boundary
            and graph.gates[gate_id].fanout
            and not graph.gates[gate_id].is_sequential
            and graph.gates[gate_id].type not in _STARTPOINT
        ]
        if not cut:
            continue
        result = pipeline_cut(graph, cut)
        if result is not None:
            results.append(result)
            if len(results) >= max_candidates:
                break
    return results
