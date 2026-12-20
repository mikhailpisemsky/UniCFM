"""Схема признаков критика и матрица признаков узлов.

Признаки узла: физика ячейки из библиотеки, счётчики/флаги, геометрия размещения.
Подробности схемы признаков — в README («Критик: признаки и архитектура»).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ...level2.geometry import (
    SITE_SIZE,
    _region_name,
    cell_density_from_coords,
)
from ...level2.graph import CircuitGraph
from ...level2.library import CANONICAL_FUNCTIONS, LIBRARY_COLUMNS
from ...level2.routing import CONGESTION_GRID, _placement_coords

# Алфавит функций библиотеки (контракт для внешних потребителей).
GATE_TYPES: List[str] = list(CANONICAL_FUNCTIONS)

# Физические параметры ячейки в порядке LIBRARY_COLUMNS (без c_wire).
PHYSICAL_COLUMNS: Tuple[str, ...] = (
    "r_on",
    "c_in",
    "c_out",
    "d_int",
    "area_per_unit",
    "power_beta",
    "power_gamma",
)
# Опорные масштабы — константы архитектуры, не статистика библиотеки.
PHYSICAL_SCALES: Tuple[float, ...] = (0.05, 1.0, 1.0, 0.015, 1.0, 0.03, 0.006)
# Физика плюс признак регистра.
PHYSICAL_FEATURES = len(PHYSICAL_COLUMNS) + 1
# Позиции тех же величин в cell.parameters(): c_wire в головы не входит, поэтому
# позиция физики и позиция в LIBRARY_COLUMNS расходятся начиная с d_int.
PHYSICAL_SOURCE_COLUMNS: Tuple[int, ...] = tuple(
    LIBRARY_COLUMNS.index(column) for column in PHYSICAL_COLUMNS
)
# Счётчики и флаги: fanin, fanout, вход схемы, выход схемы.
_COUNT_FEATURES = 4
# Геометрия: центр x/y, габариты в сайтах, id региона, плотность.
_GEOMETRY_FEATURES = 6
_COUNT_OFFSET = PHYSICAL_FEATURES
_GEOMETRY_OFFSET = _COUNT_OFFSET + _COUNT_FEATURES
# Плотность — последний геометрический столбец (входит в голову задержки).
_DENSITY_COLUMN = _GEOMETRY_OFFSET + _GEOMETRY_FEATURES - 1
NODE_FEATURE_DIM = _GEOMETRY_OFFSET + _GEOMETRY_FEATURES

# Версия схемы признаков в файле весов; несовместимые файлы отвергаются.
# 4: головы area/power — лог-поправки к физическому prior, голова TNS —
# безразмерный вклад (в forward умножается на required); прежние веса значат другое.
# 5: столбцы физики берутся по имени из LIBRARY_COLUMNS (c_wire больше не сдвигает
# d_int/area/power), вклад головы TNS равен нулю при нулевом нарушении.
# 6: голова TNS — множитель к relu(нарушению), старт с единицы; прежние веса
# задавали сдвиг softplus и означают другое.
FEATURE_SCHEMA = 6

# Базисные функции задержки; коэффициенты при них — функции физики ячейки.
DELAY_BASIS: Tuple[str, ...] = (
    "const",
    "load_per_size",
    "size",
    "congestion",
    "wire_squared",
    "density",
)

# Порядок метрик задаёт порядок в буферах нормировки.
METRIC_NAMES: Tuple[str, ...] = ("delay", "area", "power")


def geometry_features(
    graph: CircuitGraph, placement: Optional[np.ndarray]
) -> np.ndarray:
    """Геометрия узла (N, 6): центр в долях die, габариты в сайтах, регион, плотность."""
    features = np.zeros((graph.num_gates, _GEOMETRY_FEATURES), dtype=np.float32)
    coords = _placement_coords(graph, placement)
    if coords is None:
        return features
    x, y, width, height = coords

    # Нормировка на занятую область: без зависимости от сдвига и масштаба die.
    x0, y0 = float(x.min()), float(y.min())
    span_x = max(float(np.max(x + width)) - x0, 1e-9)
    span_y = max(float(np.max(y + height)) - y0, 1e-9)
    centers_x = x + 0.5 * width
    centers_y = y + 0.5 * height
    features[:, 0] = (centers_x - x0) / span_x
    features[:, 1] = (centers_y - y0) / span_y
    features[:, 2] = width / SITE_SIZE
    features[:, 3] = height / SITE_SIZE

    # Регион — порядковый номер в отсортированном списке имён, 0 — вне регионов.
    regions = tuple(sorted(graph.regions.items()))
    if regions:
        numbers = {name: index + 1 for index, (name, _rect) in enumerate(regions)}
        for gate_id in range(graph.num_gates):
            name = _region_name(regions, float(centers_x[gate_id]), float(centers_y[gate_id]))
            features[gate_id, 4] = numbers.get(name, 0) / len(regions)

    features[:, 5] = cell_density_from_coords(
        x, y, width, height, grid=CONGESTION_GRID
    )
    return features


def node_features(
    graph: CircuitGraph,
    node_feature_dim: int = NODE_FEATURE_DIM,
    placement: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Матрица признаков узлов: физика ячейки, счётчики/флаги, геометрия размещения."""
    features = np.zeros((graph.num_gates, node_feature_dim), dtype=np.float32)
    for gate_id in range(graph.num_gates):
        gate = graph.gates[gate_id]
        cell = graph.cell_for(gate.type)
        # Столбцы берутся по имени из LIBRARY_COLUMNS: c_wire пропускается,
        # иначе d_int/area/power читались бы из чужих колонок.
        parameters = cell.parameters()
        for index, (source, scale) in enumerate(
            zip(PHYSICAL_SOURCE_COLUMNS, PHYSICAL_SCALES)
        ):
            features[gate_id, index] = float(parameters[source]) / scale
        features[gate_id, PHYSICAL_FEATURES - 1] = float(gate.is_sequential)
        features[gate_id, _COUNT_OFFSET] = len(gate.fanin)
        features[gate_id, _COUNT_OFFSET + 1] = len(gate.fanout)
        features[gate_id, _COUNT_OFFSET + 2] = float(gate.is_primary_input)
        features[gate_id, _COUNT_OFFSET + 3] = float(gate.is_primary_output)
    features[:, _GEOMETRY_OFFSET:] = geometry_features(graph, placement)
    return features
