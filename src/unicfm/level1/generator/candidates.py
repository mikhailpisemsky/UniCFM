"""Детерминированный генератор архитектурных кандидатов (половина «декодера»).

Наблюдение задаёт каталог: тайминг нарушен — retiming, дублирование драйверов
и (если цель допускает латентность) конвейеризация; упрощения и ребалансировка
предлагаются всегда — они самопроверяемы и не ухудшают функцию. Исполнение —
чистые трансформации Level 2; размеры переносятся по карте id (новые ячейки
получают единичный размер), приёмка — общая для всех источников кандидатов.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...level2.exact_sta import ExactTiming
from ...level2.functional import EquivalenceResult
from ...level2.graph import CircuitGraph
from ...level2.transforms import (
    TransformResult,
    duplicate_driver_candidates,
    pipeline_candidates,
    rebalance_trees,
    retime_candidates,
    simplify,
)
from ..dataset import SIZE_BOUNDS


@dataclass
class ArchitectureCandidate:
    """Кандидат на смену архитектуры: новый граф, перенесённые размеры, вердикты.

    Поля скрининга заполняет ``screening``, поля приёмки — ``acceptance``;
    сравнение с исходным состоянием и sizing-дооптимизация — за агентом.
    """

    transform: TransformResult
    sizes: np.ndarray
    predicted: Optional[Dict[str, float]] = None
    predicted_slack: Optional[Dict[str, float]] = None
    predicted_tns: Optional[float] = None
    exact: Optional[ExactTiming] = None
    equivalence: Optional[EquivalenceResult] = None
    accepted: bool = False
    rejection_reason: str = ""

    @property
    def graph(self) -> CircuitGraph:
        return self.transform.graph

    @property
    def latency_change(self) -> int:
        return self.transform.latency_change


def transfer_sizes(
    transform: TransformResult,
    sizes: np.ndarray,
    default_size: float = 1.0,
) -> np.ndarray:
    """Перенести размеры на новый граф: выжившие ячейки — по карте id.

    Новые ячейки получают ``default_size``; всё зажимается в границы
    оптимизатора — тёплый старт sizing-дооптимизации остаётся допустимым.
    """
    sizes = np.asarray(sizes, dtype=float)
    if transform.gate_map and max(transform.gate_map) >= sizes.size:
        raise ValueError(
            f"sizes: вектор длины {sizes.size} не покрывает исходный граф "
            f"(максимальный id {max(transform.gate_map)})"
        )
    low, high = SIZE_BOUNDS
    transferred = np.full(
        transform.graph.num_gates, float(np.clip(default_size, low, high))
    )
    for old_id, new_id in transform.gate_map.items():
        transferred[new_id] = sizes[old_id]
    return np.clip(transferred, low, high)


def _topology_key(graph: CircuitGraph) -> Tuple:
    """Отпечаток топологии для дедупликации (имена не важны)."""
    return (
        tuple(
            (graph.gates[i].type, tuple(graph.gates[i].fanin), graph.gates[i].clock)
            for i in range(graph.num_gates)
        ),
        tuple(graph.primary_inputs),
        tuple(graph.primary_outputs),
    )


def topology_fingerprint(graph: CircuitGraph) -> str:
    """Короткий отпечаток топологии: tabu-list и ключи сравнения состояний."""
    return hashlib.sha1(repr(_topology_key(graph)).encode("utf-8")).hexdigest()[:12]


def candidates_from_results(
    results: Sequence[TransformResult],
    sizes: np.ndarray,
    max_candidates: int = 12,
) -> List[ArchitectureCandidate]:
    """Собрать кандидатов из результатов трансформаций, отсеяв повторы топологии."""
    seen: set = set()
    candidates: List[ArchitectureCandidate] = []
    for result in results:
        key = _topology_key(result.graph)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            ArchitectureCandidate(
                transform=result, sizes=transfer_sizes(result, sizes)
            )
        )
        if len(candidates) >= max_candidates:
            break
    return candidates


def propose_candidates(
    graph: CircuitGraph,
    sizes: np.ndarray,
    tns: float = 0.0,
    allow_latency_change: bool = False,
    max_candidates: int = 12,
    min_fanout: int = 4,
) -> List[ArchitectureCandidate]:
    """Кандидаты по наблюдению: нарушенный TNS открывает полный каталог.

    ``allow_latency_change`` — разрешение цели на конвейеризацию; по умолчанию
    латентность менять нельзя, и pipeline-кандидаты не предлагаются.
    """
    results: List[TransformResult] = []
    results += simplify(graph)
    results += rebalance_trees(graph)
    if tns > 0.0:
        results += retime_candidates(graph)
        results += duplicate_driver_candidates(graph, min_fanout=min_fanout)
        if allow_latency_change:
            results += pipeline_candidates(graph)
    return candidates_from_results(results, sizes, max_candidates=max_candidates)
