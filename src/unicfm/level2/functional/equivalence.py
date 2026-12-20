"""Проверка функциональной эквивалентности двух графов.

Консервативная политика: кандидат принимается только при вердикте
``equivalent``; ``unknown`` (разные интерфейсы, неизвестная семантика
ячейки) так же отклоняется, как и ``not_equivalent``.

Комбинационная проверка исчерпывающая на малых входах (все 2^n назначений
одним бит-параллельным проходом) и рандомизированная на больших — там
``exhaustive=False`` честно помечает ограниченную уверенность.

Последовательная проверка сравнивает трассы выходов при одинаковом потоке
входов и нулевом начальном состоянии, со сдвигом латентности и прогревом:
retiming с нулевым начальным состоянием может отличаться на первых тактах,
пока конвейер не заполнится.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..graph import CircuitGraph
from .sim import LogicSimulator, directed_inputs, exhaustive_inputs, random_inputs

EQUIVALENT = "equivalent"
NOT_EQUIVALENT = "not_equivalent"
UNKNOWN = "unknown"


@dataclass
class EquivalenceResult:
    """Вердикт проверки; контрпример — при ``not_equivalent``."""

    verdict: str
    exhaustive: bool = False
    checked_vectors: int = 0
    reason: str = ""
    counterexample: Optional[Dict[str, Any]] = field(default=None)


def _pair_by_name_or_order(
    ids_a: List[int],
    ids_b: List[int],
    graph_a: CircuitGraph,
    graph_b: CircuitGraph,
) -> Tuple[Optional[List[Tuple[int, int]]], str]:
    """Сопоставить порты по именам, при неполных именах — по порядку."""
    names_a = [graph_a.gates[i].name for i in ids_a]
    names_b = [graph_b.gates[i].name for i in ids_b]
    if (
        all(names_a)
        and all(names_b)
        and len(set(names_a)) == len(names_a)
        and set(names_a) == set(names_b)
    ):
        index_b = {graph_b.gates[i].name: i for i in ids_b}
        return [(i, index_b[graph_a.gates[i].name]) for i in ids_a], ""
    if len(ids_a) != len(ids_b):
        return None, f"разное число портов: {len(ids_a)} против {len(ids_b)}"
    return list(zip(ids_a, ids_b)), ""


def _align_io(
    graph_a: CircuitGraph, graph_b: CircuitGraph
) -> Tuple[Optional[List[Tuple[int, int]]], Optional[List[Tuple[int, int]]], str]:
    inputs, error = _pair_by_name_or_order(
        graph_a.primary_inputs, graph_b.primary_inputs, graph_a, graph_b
    )
    if error:
        return None, None, f"входы: {error}"
    outputs, error = _pair_by_name_or_order(
        graph_a.primary_outputs, graph_b.primary_outputs, graph_a, graph_b
    )
    if error:
        return None, None, f"выходы: {error}"
    return inputs, outputs, ""


def _port_name(graph: CircuitGraph, gate_id: int) -> str:
    return graph.gates[gate_id].name or str(gate_id)


def _decode_assignment(
    columns: Dict[int, int],
    pairs: List[Tuple[int, int]],
    graph_a: CircuitGraph,
    vector: int,
) -> Dict[str, int]:
    return {
        _port_name(graph_a, id_a): (columns[id_a] >> vector) & 1 for id_a, _ in pairs
    }


def check_combinational_equivalence(
    graph_a: CircuitGraph,
    graph_b: CircuitGraph,
    num_vectors: int = 256,
    seed: int = 0,
    exhaustive_max_inputs: int = 12,
) -> EquivalenceResult:
    """Сравнить комбинационные функции двух графов без регистров."""
    for graph in (graph_a, graph_b):
        if any(gate.is_sequential for gate in graph.gates.values()):
            return EquivalenceResult(
                UNKNOWN,
                reason="граф содержит регистры — используйте check_sequential_equivalence",
            )
    try:
        sim_a = LogicSimulator(graph_a)
        sim_b = LogicSimulator(graph_b)
    except ValueError as exc:
        return EquivalenceResult(UNKNOWN, reason=str(exc))

    input_pairs, output_pairs, error = _align_io(graph_a, graph_b)
    if error:
        return EquivalenceResult(UNKNOWN, reason=error)
    assert input_pairs is not None and output_pairs is not None
    if not output_pairs:
        return EquivalenceResult(UNKNOWN, reason="нет выходов для сравнения")

    batches: List[Tuple[Dict[int, int], int]] = []
    exhaustive = len(input_pairs) <= exhaustive_max_inputs
    if exhaustive:
        columns, total = exhaustive_inputs([id_a for id_a, _ in input_pairs])
        batches.append((columns, total))
    else:
        columns, total = directed_inputs([id_a for id_a, _ in input_pairs])
        batches.append((columns, total))
        rng = random.Random(seed)
        batches.append(
            (random_inputs([id_a for id_a, _ in input_pairs], num_vectors, rng), num_vectors)
        )

    checked = 0
    for columns_a, count in batches:
        columns_b = {id_b: columns_a[id_a] for id_a, id_b in input_pairs}
        values_a = sim_a.evaluate(columns_a, count)
        values_b = sim_b.evaluate(columns_b, count)
        checked += count
        for id_a, id_b in output_pairs:
            diff = values_a[id_a] ^ values_b[id_b]
            if diff:
                vector = (diff & -diff).bit_length() - 1
                return EquivalenceResult(
                    NOT_EQUIVALENT,
                    exhaustive=exhaustive,
                    checked_vectors=checked,
                    counterexample={
                        "vector": vector,
                        "inputs": _decode_assignment(columns_a, input_pairs, graph_a, vector),
                        "output": _port_name(graph_a, id_a),
                        "expected": (values_a[id_a] >> vector) & 1,
                        "actual": (values_b[id_b] >> vector) & 1,
                    },
                )
    return EquivalenceResult(
        EQUIVALENT,
        exhaustive=exhaustive,
        checked_vectors=checked,
        reason="" if exhaustive else "рандомизированная проверка: ограниченная уверенность",
    )


def check_sequential_equivalence(
    graph_a: CircuitGraph,
    graph_b: CircuitGraph,
    latency_shift: int = 0,
    cycles: int = 64,
    warmup_cycles: int = 1,
    num_vectors: int = 64,
    seed: int = 0,
) -> EquivalenceResult:
    """Сравнить трассы выходов с учётом сдвига латентности.

    ``latency_shift`` — сколько лишних тактов у graph_b относительно graph_a
    (конвейеризация: +1 на стадию). Сравниваются выходы a[c] и b[c+shift]
    после прогрева; начальное состояние обоих графов нулевое.
    """
    try:
        sim_a = LogicSimulator(graph_a)
        sim_b = LogicSimulator(graph_b)
    except ValueError as exc:
        return EquivalenceResult(UNKNOWN, reason=str(exc))

    input_pairs, output_pairs, error = _align_io(graph_a, graph_b)
    if error:
        return EquivalenceResult(UNKNOWN, reason=error)
    assert input_pairs is not None and output_pairs is not None
    if not output_pairs:
        return EquivalenceResult(UNKNOWN, reason="нет выходов для сравнения")

    offset_a = max(0, -latency_shift)
    offset_b = max(0, latency_shift)
    compared = cycles - max(offset_a, offset_b) - warmup_cycles
    if compared <= 0:
        return EquivalenceResult(
            UNKNOWN, reason="слишком мало тактов для сравнения с учётом сдвига и прогрева"
        )

    rng = random.Random(seed)
    ids_a = [id_a for id_a, _ in input_pairs]
    stream = [random_inputs(ids_a, num_vectors, rng) for _ in range(cycles)]
    stream_b = [
        {id_b: vectors[id_a] for id_a, id_b in input_pairs} for vectors in stream
    ]
    trace_a = sim_a.run_sequential(stream, num_vectors)
    trace_b = sim_b.run_sequential(stream_b, num_vectors)

    for c in range(warmup_cycles, cycles - max(offset_a, offset_b)):
        cycle_a = c + offset_a
        cycle_b = c + offset_b
        for id_a, id_b in output_pairs:
            diff = trace_a[cycle_a][id_a] ^ trace_b[cycle_b][id_b]
            if diff:
                vector = (diff & -diff).bit_length() - 1
                return EquivalenceResult(
                    NOT_EQUIVALENT,
                    checked_vectors=(c - warmup_cycles + 1) * num_vectors,
                    counterexample={
                        "cycle_a": cycle_a,
                        "cycle_b": cycle_b,
                        "vector": vector,
                        "output": _port_name(graph_a, id_a),
                        "expected": (trace_a[cycle_a][id_a] >> vector) & 1,
                        "actual": (trace_b[cycle_b][id_b] >> vector) & 1,
                    },
                )
    return EquivalenceResult(
        EQUIVALENT,
        exhaustive=False,
        checked_vectors=compared * num_vectors,
        reason="рандомизированная проверка трасс с нулевым начальным состоянием",
    )
