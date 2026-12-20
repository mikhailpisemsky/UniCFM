"""Генератор архитектурных кандидатов: каталог, скрининг критиком, приёмка.

Половина «декодера» Level 1: детерминированный подбор трансформаций по
наблюдению, опциональный LLM-планировщик (только имена каталога, не RTL),
скрининг критиком до дорогого STA и обязательная проверка эквивалентности.
Решение о победе кандидата и sizing-дооптимизация — за агентом (Level 3).
"""

from .acceptance import verify_candidate, verify_candidates
from .candidates import (
    ArchitectureCandidate,
    candidates_from_results,
    propose_candidates,
    topology_fingerprint,
    transfer_sizes,
)
from .llm import propose_with_llm
from .screening import rank_candidates, screen_candidates

__all__ = [
    "ArchitectureCandidate",
    "transfer_sizes",
    "topology_fingerprint",
    "candidates_from_results",
    "propose_candidates",
    "screen_candidates",
    "rank_candidates",
    "verify_candidate",
    "verify_candidates",
    "propose_with_llm",
]
