"""Опциональный LLM-бэкенд агента: те же инструменты, отданные Pydantic AI."""

from __future__ import annotations

from typing import Any, Dict, Optional

SYSTEM_PROMPT = """\
Ты — инженер по проектированию интегральных схем.
Задача: подобрать размеры логических ячеек (gate sizing) так, чтобы
TNS <= 0 при минимальной площади.

Работай итеративно: сначала проанализируй тайминг, затем посмотри градиенты,
затем запусти оптимизацию. Если максимальный модуль градиента близок к нулю,
а WNS всё ещё отрицательный — сообщи, что нужна смена микроархитектуры.
"""


def is_available() -> bool:
    """Установлена ли необязательная зависимость ``pydantic-ai``."""
    try:  # pragma: no cover - зависит от окружения
        import pydantic_ai  # noqa: F401
    except Exception:
        return False
    return True


def run_with_llm(
    task: str,
    deps: Any,
    model: str,
) -> Optional[Dict[str, Any]]:
    """Прогнать задачу через агента Pydantic AI.

    ``None`` — бэкенд недоступен, ``{"error": ...}`` — он упал.
    """
    if not is_available():
        return None

    try:  # pragma: no cover - требует API-ключ и доступ в сеть
        from pydantic_ai import Agent, RunContext

        from .tools import (
            ToolDeps,
            adjust_temperature,
            analyze_timing,
            compute_gradients,
            fast_evaluate,
            optimize_sizes,
        )

        agent = Agent(model, deps_type=ToolDeps, system_prompt=SYSTEM_PROMPT)

        # Обёртки приводят сигнатуру к виду, который ждёт Pydantic AI.
        @agent.tool
        def analyze_timing_tool(ctx: RunContext[ToolDeps]) -> Dict[str, Any]:
            """Текущее состояние тайминга и площадь."""
            return analyze_timing(ctx.deps)

        @agent.tool
        def compute_gradients_tool(ctx: RunContext[ToolDeps]) -> Dict[str, Any]:
            """Градиенты TNS по размерам ячеек."""
            return compute_gradients(ctx.deps)

        @agent.tool
        def optimize_sizes_tool(
            ctx: RunContext[ToolDeps], area_weight: float = 0.1, max_iterations: int = 50
        ) -> Dict[str, Any]:
            """Градиентная оптимизация размеров."""
            return optimize_sizes(ctx.deps, area_weight, max_iterations)

        @agent.tool
        def fast_evaluate_tool(ctx: RunContext[ToolDeps]) -> Dict[str, float]:
            """Быстрая оценка PPA через GNN-критик."""
            # Времена прихода нужны только числовому агенту, LLM получает скаляры.
            predicted = fast_evaluate(ctx.deps)
            predicted.pop("endpoint_arrivals", None)
            return predicted

        @agent.tool
        def adjust_temperature_tool(ctx: RunContext[ToolDeps], new_tau: float) -> Dict[str, Any]:
            """Настройка температуры LSE."""
            return adjust_temperature(ctx.deps, new_tau)

        agent.run_sync(task, deps=deps)
        return {"metrics": deps.sta.metrics(), "log": ["LLM backend completed"]}

    except Exception as exc:  # pragma: no cover - страховка на случай сбоя бэкенда
        return {"error": str(exc)}
