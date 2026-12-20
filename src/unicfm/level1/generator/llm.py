"""Опциональный LLM-планировщик архитектурных шагов (Pydantic AI).

LLM не пишет RTL: он предлагает только план из разрешённого каталога
(имена трансформаций и параметры), исполнение остаётся детерминированным,
а проверка — общей приёмкой. Ответ валидируется строго (JSON, белый список
шагов, диапазоны параметров); при любой проблеме — ``None``, и вызывающий
возвращается к детерминированному генератору. Зависимость необязательная,
импортируется только внутри вызова.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np

from ...level2.graph import CircuitGraph
from ...level2.transforms import (
    TransformResult,
    duplicate_driver_candidates,
    pipeline_candidates,
    rebalance_trees,
    retime_candidates,
    simplify,
)
from .candidates import ArchitectureCandidate, candidates_from_results

# Белый список шагов плана: только каталог Level 2, ничего исполняемого.
_CATALOG = ("simplify", "rebalance_trees", "retime", "duplicate_driver", "pipeline")

SYSTEM_PROMPT = """\
Ты — инженер по проектированию интегральных схем. Тайминг схемы нарушен,
подбор размеров ячеек (gate sizing) больше не помогает.

Предложи план смены микроархитектуры СТРОГО в формате JSON без пояснений:
{"steps": ["..."], "min_fanout": 4, "allow_latency_change": false}

Допустимые шаги (только из этого списка):
- "simplify" — константы, буферы, дубликаты, мёртвый код;
- "rebalance_trees" — сбалансированные деревья вместо цепочек AND/OR/XOR;
- "retime" — перенос регистров через вентили (латентность сохраняется);
- "duplicate_driver" — клоны драйверов с fanout >= min_fanout;
- "pipeline" — стадия регистров на разрезе (латентность +1 такт;
  допустимо только при allow_latency_change=true).

Выбирай шаги по наблюдению: длинный критический путь — rebalance_trees;
регистры на пути — retime; большой fanout — duplicate_driver.
"""


def is_available() -> bool:
    """Установлена ли необязательная зависимость ``pydantic-ai``."""
    try:  # pragma: no cover - зависит от окружения
        import pydantic_ai  # noqa: F401
    except Exception:
        return False
    return True


def _observation(graph: CircuitGraph, tns: float) -> Dict[str, Any]:
    registers = sum(1 for gate in graph.gates.values() if gate.is_sequential)
    max_fanout = max((len(gate.fanout) for gate in graph.gates.values()), default=0)
    return {
        "num_gates": graph.num_gates,
        "num_registers": registers,
        "max_fanout": max_fanout,
        "tns": float(tns),
        "clock_period": float(graph.clock_period),
    }


def _extract_json(text: str) -> Dict[str, Any]:
    """Достать JSON-объект из ответа (возможно, в markdown-ограждении)."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("в ответе нет JSON-объекта")
    plan = json.loads(text[start : end + 1])
    if not isinstance(plan, dict):
        raise ValueError("план должен быть JSON-объектом")
    return plan


def _validate_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("план должен содержать непустой список steps")
    if any(step not in _CATALOG for step in steps):
        raise ValueError(f"недопустимые шаги: допустимо только {_CATALOG}")
    min_fanout = int(plan.get("min_fanout", 4))
    if not 2 <= min_fanout <= 64:
        raise ValueError("min_fanout вне диапазона [2, 64]")
    allow_latency_change = bool(plan.get("allow_latency_change", False))
    return {
        "steps": list(steps),
        "min_fanout": min_fanout,
        "allow_latency_change": allow_latency_change,
    }


def _execute_plan(
    plan: Dict[str, Any], graph: CircuitGraph
) -> List[TransformResult]:
    results: List[TransformResult] = []
    for step in plan["steps"]:
        if step == "simplify":
            results += simplify(graph)
        elif step == "rebalance_trees":
            results += rebalance_trees(graph)
        elif step == "retime":
            results += retime_candidates(graph)
        elif step == "duplicate_driver":
            results += duplicate_driver_candidates(graph, min_fanout=plan["min_fanout"])
        elif step == "pipeline":
            if plan["allow_latency_change"]:
                results += pipeline_candidates(graph)
    return results


def propose_with_llm(
    graph: CircuitGraph,
    sizes: np.ndarray,
    model: str,
    tns: float = 0.0,
    task: str = "",
    max_candidates: int = 12,
) -> Optional[List[ArchitectureCandidate]]:
    """Кандидаты по LLM-плану; ``None`` — бэкенд недоступен или план невалиден."""
    if not is_available():
        return None
    try:  # pragma: no cover - требует API-ключ и доступ в сеть
        from pydantic_ai import Agent

        observation = _observation(graph, tns)
        prompt = (
            f"Наблюдение: {json.dumps(observation, ensure_ascii=False)}\n"
            + (f"Задача: {task}\n" if task else "")
            + "Ответь только JSON-планом."
        )
        agent = Agent(model, system_prompt=SYSTEM_PROMPT)
        result = agent.run_sync(prompt)
        text = getattr(result, "output", None) or getattr(result, "data", "")
        plan = _validate_plan(_extract_json(str(text)))
        results = _execute_plan(plan, graph)
        return candidates_from_results(results, sizes, max_candidates=max_candidates)
    except Exception:  # pragma: no cover - страховка: откат к детерминированному циклу
        return None
