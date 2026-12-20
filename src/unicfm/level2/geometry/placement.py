"""Размещение ячеек: координаты, генераторы режимов, легализация в сайты/ряды."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from ..graph import CircuitGraph

# Сторона площадки, на которую ставится одна ячейка, мкм.
SITE_SIZE = 1.0

Rect = Tuple[float, float, float, float]

# Режимы размещения; flat — геометрии нет (все координаты нулевые).
PLACEMENT_MODES: Tuple[str, ...] = ("flat", "random", "clustered", "wide", "tall")
DEFAULT_PLACEMENT_MODE = "flat"

# Крайние масштабы die: от тесной плотности (×0.25 площади) до разреженной (×16).
PLACEMENT_DIE_SCALES: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)


@dataclass(frozen=True)
class Placement:
    """Координаты и габариты ячеек; индексы совпадают с id вентилей."""

    x: np.ndarray
    y: np.ndarray
    width: np.ndarray
    height: np.ndarray
    # Именованные прямоугольники (x0, y0, x1, y1): регион, в котором стоит ячейка.
    regions: Tuple[Tuple[str, Rect], ...] = ()
    mode: str = DEFAULT_PLACEMENT_MODE

    def __post_init__(self) -> None:
        sizes = {self.x.shape, self.y.shape, self.width.shape, self.height.shape}
        if len(sizes) != 1:
            raise ValueError("Placement arrays must have the same shape")
        if self.x.ndim != 1:
            raise ValueError("Placement arrays must be one-dimensional")

    @property
    def num_gates(self) -> int:
        return int(self.x.shape[0])

    @property
    def is_flat(self) -> bool:
        """Размещения нет: все координаты и габариты нулевые."""
        return not (
            np.any(self.x)
            or np.any(self.y)
            or np.any(self.width)
            or np.any(self.height)
        )

    def as_array(self) -> np.ndarray:
        """Плотное представление ``(N, 4)``: x, y, width, height."""
        return np.column_stack([self.x, self.y, self.width, self.height]).astype(float)

    @classmethod
    def from_array(cls, array: np.ndarray, mode: str = DEFAULT_PLACEMENT_MODE) -> "Placement":
        """Обратное к :meth:`as_array`; пустой массив — размещение без геометрии."""
        values = np.asarray(array, dtype=float)
        if values.size == 0:
            values = np.zeros((0, 4), dtype=float)
        if values.ndim != 2 or values.shape[1] != 4:
            raise ValueError("Placement array must have shape (N, 4)")
        return cls(values[:, 0], values[:, 1], values[:, 2], values[:, 3], (), mode)


def empty_placement(num_gates: int, mode: str = DEFAULT_PLACEMENT_MODE) -> Placement:
    """Размещение без геометрии: длины всех цепей нулевые."""
    zeros = np.zeros(int(num_gates), dtype=float)
    return Placement(zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), (), mode)


def placement_from_graph(graph: "CircuitGraph") -> Placement:
    """Снять координаты, которые сейчас записаны в вентилях схемы."""
    ids = range(graph.num_gates)
    return Placement(
        np.array([graph.gates[i].x for i in ids], dtype=float),
        np.array([graph.gates[i].y for i in ids], dtype=float),
        np.array([graph.gates[i].width for i in ids], dtype=float),
        np.array([graph.gates[i].height for i in ids], dtype=float),
        tuple(graph.regions.items()),
        graph.placement_mode,
    )


def apply_placement(graph: "CircuitGraph", placement: Placement) -> None:
    """Записать размещение в схему: координаты вентилей, регионы, границы die."""
    if placement.num_gates != graph.num_gates:
        raise ValueError(
            f"Placement has {placement.num_gates} gates, graph has {graph.num_gates}"
        )

    for gate_id in range(graph.num_gates):
        gate = graph.gates[gate_id]
        gate.x = float(placement.x[gate_id])
        gate.y = float(placement.y[gate_id])
        gate.width = float(placement.width[gate_id])
        gate.height = float(placement.height[gate_id])
        gate.region = _region_name(placement.regions, gate.x, gate.y)

    graph.regions = dict(placement.regions)
    graph.placement_mode = placement.mode
    # Длины цепей кэшируются вместе с параметрами библиотеки — их надо сбросить.
    graph._invalidate()


def apply_placement_array(graph: "CircuitGraph", array: np.ndarray) -> None:
    """Применить размещение из массива ``(N, 4)``; пустой массив — без геометрии."""
    values = np.asarray(array, dtype=float)
    if values.size == 0:
        placement = empty_placement(graph.num_gates)
    else:
        placement = Placement.from_array(values)
    apply_placement(graph, placement)


def _region_name(regions: Sequence[Tuple[str, Rect]], x: float, y: float) -> str:
    for name, (x0, y0, x1, y1) in regions:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return name
    return ""


def legalize_placement(placement: Placement, site: float = SITE_SIZE) -> Placement:
    """Легализация MVP: снап в сайты/ряды и упаковка ряда без перекрытий.

    Сдвиг только вправо от исходного места; один ряд на ячейку.
    """
    site = float(site)
    if site <= 0.0:
        raise ValueError("site must be positive")
    if placement.is_flat:
        return placement

    x = np.asarray(placement.x, dtype=float)
    y = np.asarray(placement.y, dtype=float)
    width = np.asarray(placement.width, dtype=float)
    height = np.asarray(placement.height, dtype=float)

    # Ширина округляется вверх до целого числа сайтов (минимум один).
    width_sites = np.maximum(1, np.ceil(width / site - 1e-9)).astype(np.int64)
    new_width = width_sites * site
    rows = np.round(y / site).astype(np.int64)
    new_y = rows * site
    snapped = np.round(x / site).astype(np.int64)
    new_x = np.zeros_like(x)

    # Упаковка ряда: сортировка по снапнутому x, затем курсор свободного сайта.
    for row in np.unique(rows):
        members = np.where(rows == row)[0]
        order = members[np.lexsort((members, x[members], snapped[members]))]
        cursor: Optional[int] = None
        for gate_id in order:
            start = int(snapped[gate_id])
            if cursor is not None:
                start = max(start, cursor)
            new_x[gate_id] = start * site
            cursor = start + int(width_sites[gate_id])

    return Placement(new_x, new_y, new_width, height.copy(), placement.regions, placement.mode)


def _connectivity_order(graph: "CircuitGraph") -> List[int]:
    """Обход схемы в ширину по связям: соседи по цепи попадают рядом."""
    order: List[int] = []
    seen = set()
    starts = list(graph.primary_inputs) + sorted(graph.gates)
    for start in starts:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        while stack:
            gate_id = stack.pop()
            order.append(gate_id)
            gate = graph.gates[gate_id]
            for neighbour in list(gate.fanout) + list(gate.fanin):
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
    return order


def make_placement(
    graph: "CircuitGraph",
    mode: str = DEFAULT_PLACEMENT_MODE,
    seed: int = 0,
    index: int = 0,
    die_scale: float = 1.0,
    legalize: bool = False,
) -> Placement:
    """Сгенерировать размещение заданного режима; зерно = (seed, index сэмпла).

    ``die_scale`` масштабирует сторону die, ``legalize`` снапит в сайты/ряды.
    Режим flat их игнорирует.
    """
    if mode not in PLACEMENT_MODES:
        raise ValueError(f"Unknown placement mode '{mode}': expected one of {PLACEMENT_MODES}")
    die_scale = float(die_scale)
    if die_scale <= 0.0:
        raise ValueError("die_scale must be positive")

    num_gates = graph.num_gates
    if mode == "flat":
        return empty_placement(num_gates, mode)

    rng = np.random.default_rng([int(seed), int(index)])
    side = max(1.0, float(np.ceil(np.sqrt(max(num_gates, 1))))) * SITE_SIZE * die_scale
    width = np.full(num_gates, SITE_SIZE, dtype=float)
    height = np.full(num_gates, SITE_SIZE, dtype=float)
    regions: List[Tuple[str, Rect]] = []

    if mode == "random":
        x = rng.uniform(0.0, side, num_gates)
        y = rng.uniform(0.0, side, num_gates)
    elif mode == "wide":
        # Вытянутый по горизонтали die: длинные горизонтальные связи.
        x = rng.uniform(0.0, 4.0 * side, num_gates)
        y = rng.uniform(0.0, 0.25 * side, num_gates)
    elif mode == "tall":
        # То же, но по вертикали.
        x = rng.uniform(0.0, 0.25 * side, num_gates)
        y = rng.uniform(0.0, 4.0 * side, num_gates)
    else:
        # clustered: связанные по цепи вентили ставятся рядом, кластеры — по die.
        order = _connectivity_order(graph)
        cluster_size = max(2, int(round(np.sqrt(max(num_gates, 1)))))
        x = np.zeros(num_gates, dtype=float)
        y = np.zeros(num_gates, dtype=float)
        for cluster_id, start in enumerate(range(0, len(order), cluster_size)):
            members = order[start : start + cluster_size]
            center_x = rng.uniform(0.0, side)
            center_y = rng.uniform(0.0, side)
            radius = 0.5 * np.sqrt(len(members)) * SITE_SIZE
            for gate_id in members:
                x[gate_id] = center_x + rng.uniform(-radius, radius)
                y[gate_id] = center_y + rng.uniform(-radius, radius)
            name = f"cluster{cluster_id}"
            regions.append(
                (
                    name,
                    (
                        float(x[members].min()),
                        float(y[members].min()),
                        float(x[members].max() + SITE_SIZE),
                        float(y[members].max() + SITE_SIZE),
                    ),
                )
            )

    placement = Placement(x, y, width, height, tuple(regions), mode)
    if legalize:
        placement = legalize_placement(placement)
    return placement
