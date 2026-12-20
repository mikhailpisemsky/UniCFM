"""Состояние агента (Level 3): метрики, история действий, tabu-list."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set


class Strategy(str, Enum):
    """Что агент собирается делать на текущем шаге."""

    LOCAL_SIZING = "local_sizing"
    AREA_REDUCTION = "area_reduction"
    JOINT_OPTIMIZATION = "joint_optimization"
    RETIMING = "retiming"
    REARCHITECTING = "rearchitecting"


@dataclass
class GoalSpecification:
    """Что требуется получить от схемы."""

    clock_period: float
    max_tns: float = 0.0
    # Допустимое нарушение hold, нс: 0 — hold обязан быть неотрицательным.
    max_hold: float = 0.0
    target_area: Optional[float] = None
    target_power: Optional[float] = None
    # Допустимая добавленная латентность в тактах (конвейеризация):
    # None — менять латентность нельзя; k >= 0 — суммарно не более k тактов.
    max_latency_cycles: Optional[int] = None


@dataclass
class PPAMetrics:
    """Снимок метрик: мощность, производительность, площадь."""

    delay: float
    area: float
    power: float
    tns: float
    wns: float

    @classmethod
    def from_timing(cls, timing: Dict[str, Any]) -> "PPAMetrics":
        """Собрать снимок из словаря, который возвращает инструмент анализа."""
        return cls(
            delay=float(timing["delay"]),
            area=float(timing["area"]),
            power=float(timing["power"]),
            tns=float(timing["tns"]),
            wns=float(timing["wns"]),
        )

    def as_dict(self) -> Dict[str, float]:
        return {
            "delay": self.delay,
            "area": self.area,
            "power": self.power,
            "tns": self.tns,
            "wns": self.wns,
        }


@dataclass
class ActionOutcome:
    """Запись об одном действии: что вызвали, с чем и что получили."""

    action: str
    parameters: Dict[str, Any]
    result: Dict[str, Any]
    timestamp: float


@dataclass
class AgentState:
    """Всё, что агент знает о текущем запуске."""

    task_id: str
    goal: GoalSpecification
    current_ppa: Optional[PPAMetrics] = None
    iteration: int = 0
    history: List[ActionOutcome] = field(default_factory=list)
    tabu_list: Set[str] = field(default_factory=set)
    current_strategy: Optional[Strategy] = None
    failed_strategies: Set[Strategy] = field(default_factory=set)
    tau: float = 1000.0
    area_weight: float = 0.1
    escalations: int = 0
    # Отпечаток текущей топологии: разные архитектуры не должны сталкиваться
    # в tabu-list при похожих TNS/площади.
    topology_fingerprint: str = ""
    # Суммарная добавленная латентность архитектурными шагами (такты).
    latency_added: int = 0

    def update_ppa(self, timing: Dict[str, Any]) -> PPAMetrics:
        self.current_ppa = PPAMetrics.from_timing(timing)
        return self.current_ppa

    def record_action(
        self,
        action: str,
        parameters: Dict[str, Any],
        result: Dict[str, Any],
        timestamp: Optional[float] = None,
    ) -> None:
        self.history.append(
            ActionOutcome(
                action=action,
                parameters=dict(parameters),
                result=dict(result),
                timestamp=timestamp if timestamp is not None else time.time(),
            )
        )
        self.iteration += 1

    def state_hash(self) -> str:
        """Грубый отпечаток состояния (с округлением) для tabu-list."""
        if self.current_ppa is None:
            return "initial"
        return (
            f"{self.topology_fingerprint}_"
            f"{self.current_ppa.tns:.4f}_{self.current_ppa.area:.3f}"
        )

    def is_in_tabu(self) -> bool:
        return self.state_hash() in self.tabu_list

    def add_to_tabu(self) -> None:
        self.tabu_list.add(self.state_hash())

    def forget_current_state(self) -> None:
        """Снять запрет с текущего состояния (после намеренного отката)."""
        self.tabu_list.discard(self.state_hash())

    def mark_strategy_failed(self, strategy: Strategy) -> None:
        self.failed_strategies.add(strategy)
