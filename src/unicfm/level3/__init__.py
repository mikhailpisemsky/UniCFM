"""Level 3 — агентная оркестрация.

Агент выбирает действия и вызывает инструменты Level 2; здесь же его состояние
и защиты от зацикливания.
"""

from .agent import UniCFMAgent
from .state import ActionOutcome, AgentState, GoalSpecification, PPAMetrics, Strategy
from .tools import (
    ToolDeps,
    adjust_temperature,
    analyze_critical_paths,
    analyze_timing,
    compute_gradients,
    fast_evaluate,
    optimize_sizes,
)

__all__ = [
    "UniCFMAgent",
    "AgentState",
    "ActionOutcome",
    "GoalSpecification",
    "PPAMetrics",
    "Strategy",
    "ToolDeps",
    "analyze_timing",
    "compute_gradients",
    "optimize_sizes",
    "fast_evaluate",
    "analyze_critical_paths",
    "adjust_temperature",
]
