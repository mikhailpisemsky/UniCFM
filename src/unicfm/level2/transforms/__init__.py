"""Графовые микроархитектурные трансформации: кандидаты на смену архитектуры.

Каждая трансформация возвращает новые графы (исходный не мутируется) с
метаданными приёмки: картой id, соответствием регистров и изменением
латентности. Функциональную эквивалентность кандидата обязан подтвердить
вызывающий через ``unicfm.level2.functional`` — трансформации сохраняют
функцию по построению, но проверка остаётся обязательным шагом приёмки.
"""

from .duplicate import duplicate_driver_candidates
from .editor import GraphEditor, TransformResult, make_result
from .pipeline import pipeline_candidates, pipeline_cut
from .rebalance import rebalance_trees
from .retime import retime_candidates
from .simplify import simplify

__all__ = [
    "GraphEditor",
    "TransformResult",
    "make_result",
    "rebalance_trees",
    "retime_candidates",
    "pipeline_cut",
    "pipeline_candidates",
    "duplicate_driver_candidates",
    "simplify",
]
