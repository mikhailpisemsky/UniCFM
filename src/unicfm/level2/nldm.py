"""NLDM-таблицы ``value(slew, load)``: билинейная интерполяция на NumPy и torch.

Устройство сетки и правила чтения — в README («NLDM-таблицы»).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import torch


def _check_axis(values: Sequence[float], name: str) -> Tuple[float, ...]:
    """Проверить ось таблицы: непустая, конечная и строго возрастающая."""
    axis = tuple(float(value) for value in values)
    if not axis:
        raise ValueError(f"NLDM axis {name!r} is empty")
    if any(not np.isfinite(value) for value in axis):
        raise ValueError(f"NLDM axis {name!r} has non-finite values")
    if any(later <= earlier for earlier, later in zip(axis, axis[1:])):
        raise ValueError(f"NLDM axis {name!r} must be strictly increasing")
    return axis


@dataclass(frozen=True)
class DelayTable:
    """Таблица ``value(slew, load)`` с билинейной интерполяцией и зажимом краёв."""

    slew: Tuple[float, ...]
    load: Tuple[float, ...]
    values: Tuple[Tuple[float, ...], ...]

    def __post_init__(self) -> None:
        slew = _check_axis(self.slew, "slew")
        load = _check_axis(self.load, "load")
        rows = tuple(tuple(float(value) for value in row) for row in self.values)
        if len(rows) != len(slew):
            raise ValueError(
                f"NLDM table has {len(rows)} rows for {len(slew)} slew points"
            )
        for index, row in enumerate(rows):
            if len(row) != len(load):
                raise ValueError(
                    f"NLDM row {index} has {len(row)} values for {len(load)} load points"
                )
        object.__setattr__(self, "slew", slew)
        object.__setattr__(self, "load", load)
        object.__setattr__(self, "values", rows)

    # ------------------------------------------------------------- свойства

    @property
    def shape(self) -> Tuple[int, int]:
        """Размер сетки ``(slew, load)``."""
        return len(self.slew), len(self.load)

    def is_constant_in_slew(self) -> bool:
        """Все строки одинаковы — таблица не зависит от входного фронта."""
        return all(row == self.values[0] for row in self.values[1:])

    # --------------------------------------------------------------- NumPy

    def evaluate(self, slew: np.ndarray, load: np.ndarray) -> np.ndarray:
        """Билинейная интерполяция на NumPy; края зажимаются к сетке."""
        slew_values = np.asarray(slew, dtype=float)
        load_values = np.asarray(load, dtype=float)
        table = np.asarray(self.values, dtype=float)
        slew_axis = np.asarray(self.slew, dtype=float)
        load_axis = np.asarray(self.load, dtype=float)

        slew_hi, slew_weight = _bracket(slew_values, slew_axis)
        load_hi, load_weight = _bracket(load_values, load_axis)
        slew_lo = np.maximum(slew_hi - 1, 0)
        load_lo = np.maximum(load_hi - 1, 0)

        lower = table[slew_lo, load_lo] * (1.0 - load_weight) + table[slew_lo, load_hi] * load_weight
        upper = table[slew_hi, load_lo] * (1.0 - load_weight) + table[slew_hi, load_hi] * load_weight
        return lower * (1.0 - slew_weight) + upper * slew_weight

    # --------------------------------------------------------------- torch

    def evaluate_torch(
        self, slew: torch.Tensor, load: torch.Tensor
    ) -> torch.Tensor:
        """Та же интерполяция на torch: градиент течёт по slew и по load."""
        table = torch.as_tensor(self.values, dtype=slew.dtype, device=slew.device)
        slew_axis = torch.as_tensor(self.slew, dtype=slew.dtype, device=slew.device)
        load_axis = torch.as_tensor(self.load, dtype=load.dtype, device=load.device)

        slew_hi, slew_weight = _bracket_torch(slew, slew_axis)
        load_hi, load_weight = _bracket_torch(load, load_axis)
        slew_lo = (slew_hi - 1).clamp_min(0)
        load_lo = (load_hi - 1).clamp_min(0)

        lower = (
            table[slew_lo, load_lo] * (1.0 - load_weight)
            + table[slew_lo, load_hi] * load_weight
        )
        upper = (
            table[slew_hi, load_lo] * (1.0 - load_weight)
            + table[slew_hi, load_hi] * load_weight
        )
        return lower * (1.0 - slew_weight) + upper * slew_weight

    # ------------------------------------------------------------- сериализация

    def as_dict(self) -> dict:
        """Представление для хеша библиотеки и паспорта обучения."""
        return {
            "slew": [round(value, 12) for value in self.slew],
            "load": [round(value, 12) for value in self.load],
            "values": [
                [round(value, 12) for value in row] for row in self.values
            ],
        }


def _bracket(values: np.ndarray, axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Индексы верхней точки интервала и вес в ней (зажим к краям сетки)."""
    upper = np.searchsorted(axis, values, side="right")
    upper = np.clip(upper, 1, axis.size - 1)
    lower = axis[upper - 1]
    span = axis[upper] - lower
    weight = np.clip((values - lower) / span, 0.0, 1.0)
    return upper, weight


def _bracket_torch(
    values: torch.Tensor, axis: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """torch-версия :func:`_bracket`: индексы и веса без разрывов по границам."""
    upper = torch.searchsorted(axis, values.contiguous(), right=True)
    upper = upper.clamp(1, axis.numel() - 1)
    lower = axis[upper - 1]
    span = (axis[upper] - lower).clamp_min(1e-12)
    weight = ((values - lower) / span).clamp(0.0, 1.0)
    return upper, weight


def linear_table(
    slew_axis: Sequence[float],
    load_axis: Sequence[float],
    offset: float,
    resistance: float,
) -> DelayTable:
    """Таблица вида ``offset + resistance · load`` — линейная по нагрузке.

    Используется синтетической библиотекой (Элмор, записанный таблицей).
    """
    values = tuple(
        tuple(offset + resistance * float(load) for load in load_axis)
        for _slew in slew_axis
    )
    return DelayTable(slew=tuple(slew_axis), load=tuple(load_axis), values=values)
