"""Скрининг архитектурных кандидатов критиком: дешёвый отсев до точного STA.

Без весов предсказания не считаются; ранжирование — только после сверки
критика с точным STA. TNS кандидата — худшая из двух оценок: расчёт из
предсказанных arrivals и голова TNS (при согласии в пределах доли такта).
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ...level2.graph import DEFAULT_CLOCK_NAME, CircuitGraph
from ..critic import Critic, circuit_endpoints, tns_wns_from_arrivals
from ..dataset import endpoint_required_times
from .candidates import ArchitectureCandidate


def _required_times(
    graph: CircuitGraph, clock_period: Optional[float] = None
) -> np.ndarray:
    """Required endpoints с переопределением клока по умолчанию (как в STA)."""
    required = endpoint_required_times(graph)
    if clock_period is not None:
        delta = float(clock_period) - float(graph.clock_period)
        if delta:
            on_default = np.array(
                [
                    not (
                        graph.gates[i].clock
                        and graph.gates[i].clock in graph.clocks
                        and graph.gates[i].clock != DEFAULT_CLOCK_NAME
                    )
                    for i in circuit_endpoints(graph)
                ],
                dtype=float,
            )
            required = required + delta * on_default
    return required


def screen_candidates(
    candidates: Sequence[ArchitectureCandidate],
    encoder: Critic,
    clock_period: Optional[float] = None,
    head_tolerance: float = 0.1,
) -> List[ArchitectureCandidate]:
    """Заполнить предсказания кандидатов; критик без весов — пропуск."""
    candidates = list(candidates)
    if not encoder.is_trained:
        return candidates
    for candidate in candidates:
        graph = candidate.graph
        metrics, arrivals, head_tns = encoder.predict_bundle(graph, candidate.sizes)
        required = _required_times(graph, clock_period)
        slack = tns_wns_from_arrivals(arrivals, required)
        period = float(
            clock_period if clock_period is not None else graph.clock_period
        )
        tolerance = head_tolerance * max(abs(period), 1e-9)
        computed = float(slack["tns"])
        candidate.predicted = metrics
        candidate.predicted_slack = slack
        candidate.predicted_tns = (
            float(head_tns)
            if computed > 0.0 and abs(head_tns - computed) <= tolerance
            else computed
        )
    return candidates


def rank_candidates(
    candidates: Sequence[ArchitectureCandidate],
    critic_trusted: bool,
    max_keep: Optional[int] = None,
) -> List[ArchitectureCandidate]:
    """Порядок кандидатов: критик рулит только после сверки с точным STA.

    Без доверия (или без предсказаний) сохраняется порядок каталога —
    детерминированный и не зависящий от необученной сети.
    """
    candidates = list(candidates)
    if critic_trusted and all(c.predicted_tns is not None for c in candidates):
        candidates = sorted(
            candidates,
            key=lambda c: (float(c.predicted_tns), float(c.predicted["area"])),
        )
    if max_keep is not None:
        candidates = candidates[: int(max_keep)]
    return candidates
