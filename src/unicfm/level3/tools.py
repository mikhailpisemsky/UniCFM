"""Инструменты агента (Level 3): функции ``ToolDeps -> dict`` без скрытого состояния."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from ..level1 import Critic, endpoint_required_times
from ..level1.critic import circuit_endpoints
from ..level2 import DEFAULT_CLOCK_NAME, DifferentiableSTA, GateSizingOptimizer
from .state import AgentState


@dataclass
class ToolDeps:
    """Общие зависимости, которые получает каждый инструмент."""

    sta: DifferentiableSTA
    optimizer: GateSizingOptimizer
    encoder: Critic
    state: Optional[AgentState] = None


def endpoint_required(deps: ToolDeps, clock_period: Optional[float] = None) -> np.ndarray:
    """Требуемые времена endpoints: capture их клоков (D-пины — минус setup).

    clock_period переопределяет период клока по умолчанию (как в точном STA);
    именованные клоки сохраняют свои периоды. Без регистров и явных клоков
    это вектор из clock_period — прежняя скалярная семантика.
    """
    graph = deps.sta.graph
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


def endpoint_clock_periods(deps: ToolDeps) -> np.ndarray:
    """Периоды клоков endpoints — для нормировки ошибки slack в долях такта."""
    graph = deps.sta.graph
    return np.array(
        [graph.clock_for(graph.gates[i].clock).period for i in circuit_endpoints(graph)],
        dtype=float,
    )


def analyze_timing(deps: ToolDeps) -> Dict[str, Any]:
    """Показать, где мы находимся: метрики плюс критический путь."""
    metrics = deps.sta.metrics()
    path = deps.sta.critical_path()
    return {
        **metrics,
        "critical_path": path,
        "critical_path_length": len(path),
        "num_gates": deps.sta.graph.num_gates,
        "timing_met": metrics["tns"] <= 0.0,
    }


def compute_gradients(deps: ToolDeps) -> Dict[str, Any]:
    """Влияние каждой ячейки на TNS: топ-10, максимум и норма градиента.

    Градиент проектируется на границы размеров: компонента, направленная
    наружу интервала на самой границе, обнуляется. Без проекции упёршаяся
    в верхнюю границу ячейка сохраняет большой градиент («увеличь ещё —
    станет лучше»), порог «градиенты исчезли» не срабатывает никогда, и
    агент продолжает крутить sizing, хотя размеры уже бессильны.
    """
    info = deps.sta.get_gradients("tns_smooth")
    gradients = np.array(info["gradients"], dtype=float, copy=True)
    sizes = deps.sta.current_sizes()
    low, high = deps.sta.size_bounds
    tolerance = 1e-9
    # На нижней границе запрещено уменьшение: положительный градиент (TNS
    # растёт с размером) требует именно его — обнуляем. На верхней — симметрично.
    gradients[(sizes <= low + tolerance) & (gradients > 0.0)] = 0.0
    gradients[(sizes >= high - tolerance) & (gradients < 0.0)] = 0.0
    order = np.argsort(np.abs(gradients))[::-1]
    top_gates = [int(i) for i in order[:10]]
    return {
        "top_gates": top_gates,
        "top_gradients": [float(gradients[i]) for i in top_gates],
        "max_abs_gradient": float(np.abs(gradients).max()) if gradients.size else 0.0,
        "mean_abs_gradient": float(np.abs(gradients).mean()) if gradients.size else 0.0,
        "gradient_norm": float(np.linalg.norm(gradients)),
    }


def optimize_sizes(
    deps: ToolDeps,
    area_weight: float = 0.1,
    max_iterations: int = 50,
    hold_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """Запустить оптимизацию размеров и вернуть изменение метрик."""
    deps.optimizer.area_weight = float(area_weight)
    if hold_weight is not None:
        deps.optimizer.hold_weight = float(hold_weight)
    before = deps.sta.metrics()

    result = deps.optimizer.optimize(max_iterations=int(max_iterations))

    if deps.state is not None:
        deps.state.area_weight = float(area_weight)
        deps.state.record_action(
            "optimize_sizes",
            {"area_weight": float(area_weight), "max_iterations": int(max_iterations)},
            result.as_dict(),
        )

    return {
        "tns": result.tns,
        "wns": result.wns,
        "area": result.area,
        "power": result.power,
        "loss": result.loss,
        "optimizer_iterations": result.iterations,
        "tns_before": before["tns"],
        "area_before": before["area"],
        "area_delta": result.area - before["area"],
    }


def fast_evaluate(deps: ToolDeps) -> Dict[str, Any]:
    """Оценка критиком текущих размеров: метрики, приходы, required и TNS-голова."""
    predicted, arrivals, tns = deps.encoder.predict_bundle(
        deps.sta.graph, deps.sta.current_sizes()
    )
    return {
        **predicted,
        "endpoint_arrivals": arrivals,
        "endpoint_required": endpoint_required(deps),
        # TNS отдельной головы: не требует required-вектора потребителя.
        "predicted_tns": tns,
    }


def screen_sizes(deps: ToolDeps, sizes: np.ndarray) -> Dict[str, Any]:
    """Предсказать метрики, приходы и TNS для произвольных размеров без правки схемы."""
    predicted, arrivals, tns = deps.encoder.predict_bundle(
        deps.sta.graph, np.asarray(sizes, dtype=float)
    )
    return {
        **predicted,
        "endpoint_arrivals": arrivals,
        "endpoint_required": endpoint_required(deps),
        "predicted_tns": tns,
    }


def analyze_critical_paths(deps: ToolDeps) -> Dict[str, Any]:
    """Разобрать критический путь по шагам: какая ячейка сколько вносит."""
    result = deps.sta()
    path = deps.sta.critical_path()
    delays = result["delays"].detach().cpu().numpy()
    slacks = result["slacks"].detach().cpu().numpy()

    return {
        "path": path,
        "length": len(path),
        "gates": [
            {
                "gate_id": int(gate_id),
                "type": deps.sta.graph.gates[gate_id].type,
                "name": deps.sta.graph.gates[gate_id].name,
                "delay": float(delays[gate_id]),
                "slack": float(slacks[gate_id]),
            }
            for gate_id in path
        ],
        "path_delay": float(sum(delays[gate_id] for gate_id in path)),
    }


def adjust_temperature(deps: ToolDeps, new_tau: float) -> Dict[str, Any]:
    """Сменить температуру сглаживания."""
    old_tau = deps.sta.tau
    deps.sta.set_temperature(float(new_tau))
    if deps.state is not None:
        deps.state.tau = float(new_tau)
    return {"old_tau": float(old_tau), "new_tau": float(new_tau)}
