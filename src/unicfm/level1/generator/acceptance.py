"""Приёмка архитектурного кандидата: эквивалентность → точный STA → hold.

Единый конвейер для всех источников кандидатов (каталог, LLM-план).
Функциональная эквивалентность обязательна: ``unknown`` отклоняется так же,
как несовпадение. Чисто комбинационные пары без сдвига латентности
проверяются исчерпывающе; остальные — сравнением трасс со сдвигом
``latency_change`` и прогревом (retiming с нулевым начальным состоянием
может отличаться на первых тактах).

Приёмка здесь — допуск к сравнению, а не решение о победе: улучшение PPA
и sizing-дооптимизацию решает агент. Hold нового графа обязан укладываться
в допуск цели: новые регистры создают пути «вход → D», которые размерами
не исправляются.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from ...level2.exact_sta import run_exact_sta
from ...level2.functional import (
    EQUIVALENT,
    check_combinational_equivalence,
    check_sequential_equivalence,
)
from ...level2.graph import CircuitGraph
from .candidates import ArchitectureCandidate


def _has_registers(graph: CircuitGraph) -> bool:
    return any(gate.is_sequential for gate in graph.gates.values())


def verify_candidate(
    candidate: ArchitectureCandidate,
    source_graph: CircuitGraph,
    clock_period: Optional[float] = None,
    max_hold: float = 0.0,
    cycles: int = 64,
    warmup_cycles: int = 1,
    num_vectors: int = 64,
    seed: int = 0,
) -> ArchitectureCandidate:
    """Проверить кандидата и заполнить вердикты (мутирует кандидата)."""
    graph = candidate.graph
    if (
        candidate.latency_change == 0
        and not _has_registers(graph)
        and not _has_registers(source_graph)
    ):
        verdict = check_combinational_equivalence(source_graph, graph, seed=seed)
    else:
        verdict = check_sequential_equivalence(
            source_graph,
            graph,
            latency_shift=candidate.latency_change,
            cycles=cycles,
            warmup_cycles=warmup_cycles,
            num_vectors=num_vectors,
            seed=seed,
        )
    candidate.equivalence = verdict
    if verdict.verdict != EQUIVALENT:
        candidate.accepted = False
        candidate.rejection_reason = (
            f"эквивалентность: {verdict.verdict}"
            + (f" ({verdict.reason})" if verdict.reason else " (контрпример)")
        )
        return candidate

    exact = run_exact_sta(graph, candidate.sizes, clock_period=clock_period)
    candidate.exact = exact
    hold_violation = (
        max(0.0, -float(exact.hold_slacks.min())) if exact.hold_slacks.size else 0.0
    )
    if hold_violation > max_hold:
        candidate.accepted = False
        candidate.rejection_reason = (
            f"hold: нарушение {hold_violation:.4f} нс больше допуска {max_hold:.4f} нс"
        )
        return candidate

    candidate.accepted = True
    candidate.rejection_reason = ""
    return candidate


def verify_candidates(
    candidates: Sequence[ArchitectureCandidate],
    source_graph: CircuitGraph,
    clock_period: Optional[float] = None,
    max_hold: float = 0.0,
    cycles: int = 64,
    warmup_cycles: int = 1,
    num_vectors: int = 64,
    seed: int = 0,
) -> List[ArchitectureCandidate]:
    """Принять/отклонить каждого кандидата независимо; порядок сохраняется."""
    return [
        verify_candidate(
            candidate,
            source_graph,
            clock_period=clock_period,
            max_hold=max_hold,
            cycles=cycles,
            warmup_cycles=warmup_cycles,
            num_vectors=num_vectors,
            seed=seed,
        )
        for candidate in candidates
    ]
