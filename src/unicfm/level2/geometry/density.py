"""Плотность размещения: границы die, карты занятости, нарушения blockages."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np
import torch

from .placement import Rect

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from ..graph import CircuitGraph


def die_bounds(graph: "CircuitGraph") -> Optional[Rect]:
    """Границы die: явно заданные либо охватывающие все поставленные ячейки."""
    if graph.die_bounds is not None:
        return graph.die_bounds

    placed = [
        gate
        for gate in graph.gates.values()
        if gate.width > 0.0 or gate.height > 0.0
    ]
    if not placed:
        return None
    return (
        min(gate.x for gate in placed),
        min(gate.y for gate in placed),
        max(gate.x + gate.width for gate in placed),
        max(gate.y + gate.height for gate in placed),
    )


def density_map(graph: "CircuitGraph", grid: int = 16) -> torch.Tensor:
    """Карта занятости: число ячеек в каждой клетке сетки ``grid x grid``."""
    if grid < 1:
        raise ValueError("grid must be positive")

    counts = np.zeros((int(grid), int(grid)), dtype=float)
    bounds = die_bounds(graph)
    if bounds is None:
        return torch.tensor(counts, dtype=torch.float32)

    x0, y0, x1, y1 = bounds
    width = max(x1 - x0, 1e-9)
    height = max(y1 - y0, 1e-9)
    centers_x: List[float] = []
    centers_y: List[float] = []
    for gate in graph.gates.values():
        if gate.width <= 0.0 and gate.height <= 0.0:
            continue
        centers_x.append(gate.x + 0.5 * gate.width)
        centers_y.append(gate.y + 0.5 * gate.height)
    if not centers_x:
        return torch.tensor(counts, dtype=torch.float32)

    column = np.clip(((np.array(centers_x) - x0) / width * grid).astype(int), 0, grid - 1)
    row = np.clip(((np.array(centers_y) - y0) / height * grid).astype(int), 0, grid - 1)
    np.add.at(counts, (row, column), 1.0)
    return torch.tensor(counts, dtype=torch.float32)


def cell_density_from_coords(
    xs: np.ndarray,
    ys: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
    grid: int = 16,
) -> np.ndarray:
    """Относительная плотность в бине каждой ячейки (N,); среднее по занятым бинам = 1."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    widths = np.asarray(widths, dtype=float)
    heights = np.asarray(heights, dtype=float)
    grid = int(grid)
    if grid < 1:
        raise ValueError("grid must be positive")

    density = np.zeros(xs.shape[0], dtype=float)
    placed = (widths > 0.0) | (heights > 0.0)
    if not np.any(placed):
        return density

    x0, y0 = float(xs[placed].min()), float(ys[placed].min())
    span_x = max(float((xs + widths)[placed].max()) - x0, 1e-9)
    span_y = max(float((ys + heights)[placed].max()) - y0, 1e-9)
    column = np.clip(((xs + 0.5 * widths - x0) / span_x * grid).astype(int), 0, grid - 1)
    row = np.clip(((ys + 0.5 * heights - y0) / span_y * grid).astype(int), 0, grid - 1)

    counts = np.zeros((grid, grid), dtype=float)
    np.add.at(counts, (row[placed], column[placed]), 1.0)
    occupied = counts > 0.0
    relative = counts / counts[occupied].mean()
    density[placed] = relative[row[placed], column[placed]]
    return density


def blockage_violations(graph: "CircuitGraph") -> int:
    """Сколько ячеек стоит внутри запрещённых областей (blockage)."""
    violations = 0
    for gate in graph.gates.values():
        if gate.width <= 0.0 and gate.height <= 0.0:
            continue
        center_x = gate.x + 0.5 * gate.width
        center_y = gate.y + 0.5 * gate.height
        for x0, y0, x1, y1 in graph.blockages:
            if x0 <= center_x <= x1 and y0 <= center_y <= y1:
                violations += 1
                break
    return violations
