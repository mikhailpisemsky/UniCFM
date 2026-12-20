"""Синтетическая библиотека проекта: коэффициенты и NLDM-таблицы из них.

Таблицы задержки — та же формула Элмора, записанная таблицей; числа STA
не меняются. Подробности — в README («Библиотека ячеек»).
"""

from __future__ import annotations

from typing import Dict, Tuple

from ..nldm import DelayTable, linear_table
from .cells import DFF_CLK_TO_Q, DFF_HOLD, DFF_SETUP, Cell, CellLibrary

# Сетка NLDM синтетической библиотеки. Slew-ось на значения не влияет;
# границы нагрузки широкие, чтобы зажим краёв почти не срабатывал.
NLDM_SLEW_AXIS: Tuple[float, ...] = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
NLDM_LOAD_AXIS: Tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
# Переход фронта синтетической ячейки: t = base + slope · load (нс, нФ).
NLDM_TRANSITION_BASE = 0.02
NLDM_TRANSITION_SLOPE = 0.01

# Коэффициенты: r_on, c_in, c_out, c_wire, d_int, area, power_beta, power_gamma.
_BUILTIN_PARAMETERS: Dict[str, Tuple[float, ...]] = {
    "INPUT": (0.000, 1.00, 0.0, 2.0, 0.000, 0.0, 0.000, 0.000),
    "CONST": (0.000, 0.00, 1.0, 2.0, 0.000, 0.0, 0.000, 0.000),
    "BUF": (0.040, 1.00, 1.0, 2.0, 0.010, 0.8, 0.020, 0.004),
    "NOT": (0.035, 1.00, 1.0, 2.0, 0.009, 0.7, 0.020, 0.004),
    "AND": (0.050, 1.20, 1.1, 2.0, 0.014, 1.0, 0.030, 0.006),
    "NAND": (0.045, 1.20, 1.1, 2.0, 0.013, 0.9, 0.030, 0.006),
    "OR": (0.055, 1.20, 1.2, 2.0, 0.016, 1.1, 0.030, 0.007),
    "NOR": (0.050, 1.20, 1.2, 2.0, 0.015, 1.0, 0.030, 0.007),
    "XOR": (0.080, 1.50, 1.3, 2.0, 0.022, 1.6, 0.050, 0.010),
    "XNOR": (0.080, 1.50, 1.3, 2.0, 0.022, 1.6, 0.050, 0.010),
    "LOGIC": (0.055, 1.20, 1.2, 2.0, 0.016, 1.1, 0.030, 0.007),
    # DFF: r_on/d_int задают драйв Q-сети; clk_to_q/setup/hold размером
    # не масштабируются. Площадь и мощность ≈ 3× BUF.
    "DFF": (0.020, 1.00, 1.1, 2.0, 0.008, 3.0, 0.060, 0.012),
}


def _builtin_tables(r_on: float, c_out: float) -> Dict[str, DelayTable]:
    """NLDM-таблицы синтетической ячейки, выведенные из её же коэффициентов."""
    delay = linear_table(
        NLDM_SLEW_AXIS, NLDM_LOAD_AXIS, offset=r_on * c_out, resistance=r_on
    )
    transition = linear_table(
        NLDM_SLEW_AXIS,
        NLDM_LOAD_AXIS,
        offset=NLDM_TRANSITION_BASE,
        resistance=NLDM_TRANSITION_SLOPE,
    )
    return {
        "cell_rise": delay,
        "cell_fall": delay,
        "rise_transition": transition,
        "fall_transition": transition,
    }


def builtin_library() -> CellLibrary:
    """Синтетическая библиотека проекта (не GSRC/ASAP7)."""
    cells = []
    for function, values in _BUILTIN_PARAMETERS.items():
        r_on, c_in, c_out, c_wire, d_int, area, beta, gamma = values
        is_register = function == "DFF"
        cells.append(
            Cell(
                name=function,
                function=function,
                area_per_unit=area,
                c_in=c_in,
                c_out=c_out,
                c_wire=c_wire,
                r_on=r_on,
                d_int=d_int,
                power_beta=beta,
                power_gamma=gamma,
                clk_to_q=DFF_CLK_TO_Q if is_register else 0.0,
                setup=DFF_SETUP if is_register else 0.0,
                hold=DFF_HOLD if is_register else 0.0,
                **_builtin_tables(r_on, c_out),
            )
        )
    return CellLibrary(name="builtin", cells=tuple(cells))
