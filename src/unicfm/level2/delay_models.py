"""Модели задержки ячейки: NLDM-таблицы и fallback-модель Элмора.

Формулы и соглашение о нормировке нагрузки на размер — в README
(«Модели задержки»).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

from .geometry import (
    WIRE_CAPACITANCE_PER_LENGTH,
    WIRE_DELAY_COEFFICIENT,
    WIRE_RESISTANCE_PER_LENGTH,
)
from .nldm import DelayTable

# Входной фронт по умолчанию (нс). У первичных входов и на выходе Q регистра
# фронт задаётся извне, а в графе его нет — берётся это значение. Таблицам
# синтетической библиотеки он безразличен, таблицам Liberty — нет.
DEFAULT_INPUT_SLEW = 0.02


def _wire_term(
    wire_length: Optional[Union[float, np.ndarray, torch.Tensor]],
    resistance_per_length: Union[float, np.ndarray, torch.Tensor],
    capacitance_per_length: float,
    coefficient: float,
) -> Optional[Union[float, np.ndarray, torch.Tensor]]:
    """RC-задержка провода: коэффициент · r_ℓ · c_ℓ · L² (ноль без длины)."""
    if wire_length is None:
        return None
    return coefficient * resistance_per_length * capacitance_per_length * wire_length * wire_length


class ElmoreDelayModel(nn.Module):
    """d = r_on/s·(c_out·s + load) + d_int·s [+ 0.38·r_w·c_w·L²].

    Задержка провода входит в задержку драйвера; параметры провода — именованные.
    Сопротивление на длину может быть вектором по цепям (слой металла).
    """

    def forward(
        self,
        sizes: torch.Tensor,
        loads: torch.Tensor,
        r_on: torch.Tensor,
        c_out: torch.Tensor,
        d_int: torch.Tensor,
        *,
        wire_length: Optional[torch.Tensor] = None,
        wire_resistance_per_length: Union[float, torch.Tensor] = WIRE_RESISTANCE_PER_LENGTH,
        wire_capacitance_per_length: float = WIRE_CAPACITANCE_PER_LENGTH,
        wire_delay_coefficient: float = WIRE_DELAY_COEFFICIENT,
    ) -> torch.Tensor:
        driving_resistance = r_on / sizes
        total_capacitance = c_out * sizes + loads
        delay = driving_resistance * total_capacitance + d_int * sizes
        wire = _wire_term(
            wire_length,
            wire_resistance_per_length,
            wire_capacitance_per_length,
            wire_delay_coefficient,
        )
        if wire is not None:
            delay = delay + wire
        return delay

    @staticmethod
    def numpy_delays(
        sizes: np.ndarray,
        loads: np.ndarray,
        r_on: np.ndarray,
        c_out: np.ndarray,
        d_int: np.ndarray,
        *,
        wire_length: Optional[np.ndarray] = None,
        wire_resistance_per_length: Union[float, np.ndarray] = WIRE_RESISTANCE_PER_LENGTH,
        wire_capacitance_per_length: float = WIRE_CAPACITANCE_PER_LENGTH,
        wire_delay_coefficient: float = WIRE_DELAY_COEFFICIENT,
    ) -> np.ndarray:
        """То же самое на NumPy — эталон для проверки точности."""
        delay = r_on / sizes * (c_out * sizes + loads) + d_int * sizes
        wire = _wire_term(
            wire_length,
            wire_resistance_per_length,
            wire_capacitance_per_length,
            wire_delay_coefficient,
        )
        if wire is not None:
            delay = delay + wire
        return delay


class NldmDelayModel(ElmoreDelayModel):
    """Задержка по NLDM-таблицам, для ячеек без таблиц — по Элмору.

    ``tables`` — последовательность таблиц задержки по ячейкам (``None`` у ячейки
    без таблицы), ``slew`` — входной фронт каждой ячейки. Задержка ячейки
    с таблицей: ``d_int·s + table(load/s, slew) + проводной член``; остальные
    считаются ровно как раньше — моделью Элмора, поэтому схема без таблиц
    даёт прежние числа.
    """

    def forward(
        self,
        sizes: torch.Tensor,
        loads: torch.Tensor,
        r_on: torch.Tensor,
        c_out: torch.Tensor,
        d_int: torch.Tensor,
        *,
        tables: Optional[Sequence[Optional[DelayTable]]] = None,
        slew: Optional[torch.Tensor] = None,
        wire_length: Optional[torch.Tensor] = None,
        wire_resistance_per_length: Union[float, torch.Tensor] = WIRE_RESISTANCE_PER_LENGTH,
        wire_capacitance_per_length: float = WIRE_CAPACITANCE_PER_LENGTH,
        wire_delay_coefficient: float = WIRE_DELAY_COEFFICIENT,
    ) -> torch.Tensor:
        delay = super().forward(
            sizes,
            loads,
            r_on,
            c_out,
            d_int,
            wire_length=wire_length,
            wire_resistance_per_length=wire_resistance_per_length,
            wire_capacitance_per_length=wire_capacitance_per_length,
            wire_delay_coefficient=wire_delay_coefficient,
        )
        if tables is None or slew is None:
            return delay
        if not any(table is not None for table in tables):
            return delay

        # Нормированная нагрузка и фронт: таблица задана для единичного размера.
        scaled_loads = loads / sizes
        wire = _wire_term(
            wire_length,
            wire_resistance_per_length,
            wire_capacitance_per_length,
            wire_delay_coefficient,
        )
        table_values = []
        for index, table in enumerate(tables):
            if table is None:
                table_values.append(delay[index])
                continue
            rc = table.evaluate_torch(
                slew[index].reshape(1), scaled_loads[index].reshape(1)
            ).reshape(())
            value = d_int[index] * sizes[index] + rc
            if wire is not None:
                value = value + wire[index]
            table_values.append(value)
        return torch.stack(table_values)

    @staticmethod
    def numpy_delays(
        sizes: np.ndarray,
        loads: np.ndarray,
        r_on: np.ndarray,
        c_out: np.ndarray,
        d_int: np.ndarray,
        *,
        tables: Optional[Sequence[Optional[DelayTable]]] = None,
        slew: Optional[np.ndarray] = None,
        wire_length: Optional[np.ndarray] = None,
        wire_resistance_per_length: Union[float, np.ndarray] = WIRE_RESISTANCE_PER_LENGTH,
        wire_capacitance_per_length: float = WIRE_CAPACITANCE_PER_LENGTH,
        wire_delay_coefficient: float = WIRE_DELAY_COEFFICIENT,
    ) -> np.ndarray:
        """NumPy-версия :meth:`forward`: эталон и путь точного STA."""
        delay = ElmoreDelayModel.numpy_delays(
            sizes,
            loads,
            r_on,
            c_out,
            d_int,
            wire_length=wire_length,
            wire_resistance_per_length=wire_resistance_per_length,
            wire_capacitance_per_length=wire_capacitance_per_length,
            wire_delay_coefficient=wire_delay_coefficient,
        )
        if tables is None or slew is None:
            return delay
        if not any(table is not None for table in tables):
            return delay

        scaled_loads = loads / sizes
        wire = _wire_term(
            wire_length,
            wire_resistance_per_length,
            wire_capacitance_per_length,
            wire_delay_coefficient,
        )
        result = delay.copy()
        for index, table in enumerate(tables):
            if table is None:
                continue
            rc = float(
                table.evaluate(
                    np.asarray([slew[index]], dtype=float),
                    np.asarray([scaled_loads[index]], dtype=float),
                )[0]
            )
            value = float(d_int[index] * sizes[index]) + rc
            if wire is not None:
                value += float(np.asarray(wire)[index])
            result[index] = value
        return result

