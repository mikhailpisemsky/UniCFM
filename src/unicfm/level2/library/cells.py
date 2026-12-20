"""Ячейки и библиотека: канонические функции, физика, варианты drive strength.

Имя реальной ячейки (``AND2_X1``) нормализуется к канонической функции;
варианты одной функции хранятся рядом для интерполяции по размеру.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

from ..nldm import DelayTable

# Канонические функции — алфавит схемы (.bench, .blif).
CANONICAL_FUNCTIONS: Tuple[str, ...] = (
    "INPUT",
    "CONST",
    "BUF",
    "NOT",
    "AND",
    "NAND",
    "OR",
    "NOR",
    "XOR",
    "XNOR",
    "LOGIC",
    "DFF",
)

# Порядок полей физики в кортеже параметров ячейки.
LIBRARY_COLUMNS: Tuple[str, ...] = (
    "r_on",
    "c_in",
    "c_out",
    "c_wire",
    "d_int",
    "area_per_unit",
    "power_beta",
    "power_gamma",
)

# Тайминг регистра (нс) синтетической библиотеки; в Liberty приходит дугами.
DFF_CLK_TO_Q = 0.25
DFF_SETUP = 0.05
DFF_HOLD = 0.02

# Служебные функции, всегда нужные графу: входы, константы, запасной тип.
SERVICE_FUNCTIONS: Tuple[str, ...] = ("INPUT", "CONST", "LOGIC")

# Псевдонимы имён ячеек: INV → NOT, DFFR → DFF и так далее.
_ALIASES: Dict[str, str] = {
    "INV": "NOT",
    "INVERTER": "NOT",
    "BUFFER": "BUF",
    "TIE0": "CONST",
    "TIE1": "CONST",
    "TIEH": "CONST",
    "TIEL": "CONST",
    "SDFF": "DFF",
    "DFFR": "DFF",
    "DFFS": "DFF",
    "DFFQ": "DFF",
}

# Хвост drive strength в имени ячейки: AND2_X1 → AND2, DFF_X4 → DFF.
_DRIVE_SUFFIX_RE = re.compile(r"_(?:X|B|D)\d+.*$")
# Сам drive strength из имени: AND2_X4 → 4. Нет суффикса — 0 (неизвестно).
_DRIVE_RE = re.compile(r"_(?:X|B)(\d+)")


class LibraryParseError(ValueError):
    """Ошибка разбора Liberty-файла или сопоставления имён ячеек."""


@dataclass(frozen=True)
class Cell:
    """Одна ячейка библиотеки: каноническая функция и коэффициенты физики.

    ``clk_to_q``/``setup``/``hold`` заполнены только у регистров.
    NLDM-таблицы ``None`` — задержка считается моделью Элмора (fallback).
    """

    name: str
    function: str
    area_per_unit: float = 0.0
    c_in: float = 0.0
    c_out: float = 0.0
    c_wire: float = 0.0
    r_on: float = 0.0
    d_int: float = 0.0
    power_beta: float = 0.0
    power_gamma: float = 0.0
    clk_to_q: float = 0.0
    setup: float = 0.0
    hold: float = 0.0
    cell_rise: Optional[DelayTable] = None
    cell_fall: Optional[DelayTable] = None
    rise_transition: Optional[DelayTable] = None
    fall_transition: Optional[DelayTable] = None

    def parameters(self) -> Tuple[float, ...]:
        """Колонки физики в порядке :data:`LIBRARY_COLUMNS`."""
        return (
            self.r_on,
            self.c_in,
            self.c_out,
            self.c_wire,
            self.d_int,
            self.area_per_unit,
            self.power_beta,
            self.power_gamma,
        )


@dataclass(frozen=True)
class CellLibrary:
    """Набор ячеек с вариантами drive strength по каноническим функциям.

    Хеш содержимого входит в ключи кэшей графа и выборки.
    """

    name: str
    cells: Tuple[Cell, ...]
    _by_function: Dict[str, Tuple[Cell, ...]] = field(
        init=False, repr=False, compare=False
    )
    _by_name: Dict[str, Cell] = field(init=False, repr=False, compare=False)
    _hash: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.cells:
            raise ValueError("Library must contain at least one cell")

        by_function: Dict[str, List[Cell]] = {}
        by_name: Dict[str, Cell] = {}
        for cell in self.cells:
            if cell.function not in CANONICAL_FUNCTIONS:
                raise ValueError(
                    f"Cell {cell.name!r} has unknown function {cell.function!r}: "
                    f"expected one of {', '.join(CANONICAL_FUNCTIONS)}"
                )
            if cell.name in by_name:
                raise ValueError(f"Duplicate cell name {cell.name!r} in library")
            by_name[cell.name] = cell
            by_function.setdefault(cell.function, []).append(cell)

        object.__setattr__(
            self,
            "_by_function",
            {
                function: tuple(sorted(cells, key=_variant_order))
                for function, cells in by_function.items()
            },
        )
        object.__setattr__(self, "_by_name", by_name)
        # Хеш считается один раз: он входит в ключи кэшей (горячий путь).
        object.__setattr__(self, "_hash", _library_hash(self.name, self.cells))

    # ------------------------------------------------------------- доступ

    def functions(self) -> Tuple[str, ...]:
        """Функции, для которых в библиотеке есть хотя бы одна ячейка."""
        return tuple(self._by_function)

    def variants(self, function: str) -> Tuple[Cell, ...]:
        """Все варианты функции по возрастанию drive strength (пусто — нет такой)."""
        return self._by_function.get(function, ())

    def find(self, function: str) -> Optional[Cell]:
        """Базовая (самая слабая) ячейка функции; ``None``, если функции нет."""
        variants = self.variants(function)
        return variants[0] if variants else None

    def base(self, function: str) -> Cell:
        """Базовая ячейка функции; отсутствие функции — ошибка."""
        cell = self.find(function)
        if cell is None:
            raise KeyError(f"Library {self.name!r} has no cell for {function!r}")
        return cell

    def cell(self, name: str) -> Optional[Cell]:
        """Ячейка по имени из файла библиотеки (``AND2_X1``)."""
        return self._by_name.get(name)

    def parameters(self, function: str) -> Tuple[float, ...]:
        """Параметры физики базовой ячейки функции."""
        return self.base(function).parameters()

    def interpolated_parameters(
        self,
        function: str,
        size: float,
        size_bounds: Tuple[float, float] = (0.5, 4.0),
    ) -> Tuple[float, ...]:
        """Параметры на непрерывном размере: линейная интерполяция по вариантам.

        Крайние значения попадают в самый слабый и самый сильный вариант;
        один вариант на функцию — параметры возвращаются как есть.
        """
        variants = self.variants(function) or self.variants("LOGIC")
        if not variants:
            raise KeyError(f"Library {self.name!r} has no cell for {function!r}")
        if len(variants) == 1:
            return variants[0].parameters()

        low, high = float(size_bounds[0]), float(size_bounds[1])
        span = max(high - low, 1e-9)
        position = min(max((float(size) - low) / span, 0.0), 1.0) * (len(variants) - 1)
        lower = int(math.floor(position))
        upper = min(lower + 1, len(variants) - 1)
        weight = position - lower
        first = variants[lower].parameters()
        second = variants[upper].parameters()
        return tuple(a + (b - a) * weight for a, b in zip(first, second))

    def with_cells(self, *cells: Cell) -> "CellLibrary":
        """Копия библиотеки с добавленными (или заменёнными по имени) ячейками."""
        by_name = {cell.name: cell for cell in self.cells}
        for cell in cells:
            by_name[cell.name] = cell
        return CellLibrary(
            name=self.name, cells=tuple(by_name[name] for name in sorted(by_name))
        )

    @property
    def hash(self) -> str:
        """Хеш содержимого библиотеки — часть ключей кэшей и паспорта обучения."""
        return self._hash


def _library_hash(name: str, cells: Tuple[Cell, ...]) -> str:
    """Стабильный хеш библиотеки: ячейки сортируются по имени, числа округляются."""
    payload = {
        "name": name,
        "cells": [
            [
                cell.name,
                cell.function,
                *(round(float(value), 12) for value in cell.parameters()),
                round(float(cell.clk_to_q), 12),
                round(float(cell.setup), 12),
                round(float(cell.hold), 12),
                # NLDM-таблицы меняют задержки так же, как коэффициенты.
                [
                    table.as_dict() if table is not None else None
                    for table in (
                        cell.cell_rise,
                        cell.cell_fall,
                        cell.rise_transition,
                        cell.fall_transition,
                    )
                ],
            ]
            for cell in sorted(cells, key=lambda cell: cell.name)
        ],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def delay_table(cell: Cell) -> Optional[DelayTable]:
    """NLDM-таблица задержки ячейки; ``None`` — считать по Элмору.

    Худший угол (rise/fall) не моделируется: берётся cell_rise, иначе cell_fall.
    """
    return cell.cell_rise if cell.cell_rise is not None else cell.cell_fall


def transition_table(cell: Cell) -> Optional[DelayTable]:
    """NLDM-таблица фронта ячейки; ``None`` — фронт не меняется."""
    return cell.rise_transition if cell.rise_transition is not None else cell.fall_transition


def _drive_strength(name: str) -> float:
    """Drive strength из имени ячейки (``AND2_X4`` → 4); 0 — суффикса нет."""
    match = _DRIVE_RE.search(name.upper())
    return float(match.group(1)) if match else 0.0


def _variant_order(cell: Cell) -> Tuple[float, float]:
    """Порядок вариантов функции: drive strength из имени, затем входная ёмкость."""
    return (_drive_strength(cell.name), float(cell.c_in))


def canonical_function(
    name: str, overrides: Optional[Mapping[str, str]] = None
) -> str:
    """Сопоставить имя ячейки канонической функции; неизвестное имя — ошибка.

    ``overrides`` (имя ячейки → функция) разбирается первым.
    """
    if overrides and name in overrides:
        function = overrides[name]
        if function not in CANONICAL_FUNCTIONS:
            raise LibraryParseError(
                f"override для {name!r} задаёт неизвестную функцию {function!r}"
            )
        return function

    key = _DRIVE_SUFFIX_RE.sub("", name.strip().upper())
    if key in CANONICAL_FUNCTIONS:
        return key

    # Самый длинный подходящий префикс: AND2 → AND, NAND2 → NAND, INV → NOT.
    prefixes = sorted(list(CANONICAL_FUNCTIONS) + list(_ALIASES), key=len, reverse=True)
    for prefix in prefixes:
        if key.startswith(prefix):
            return _ALIASES.get(prefix, prefix)

    raise LibraryParseError(
        f"не удалось сопоставить ячейку {name!r} канонической функции: "
        f"добавьте её в overrides (доступны {', '.join(CANONICAL_FUNCTIONS)})"
    )
