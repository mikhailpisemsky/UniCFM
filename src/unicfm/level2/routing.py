"""MVP глобальной трассировки: RUDY-оценка загруженности и detour провода.

Детали метода — в README («Физика и геометрия»).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import numpy as np
import torch

from .geometry import SITE_SIZE, _pin_pairs, steiner_net_wire_lengths_from_coords

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from .graph import CircuitGraph

# Число бинов грубой сетки трассировки по каждой оси.
CONGESTION_GRID = 16

# Минимальная свободная доля бина: полностью закрытый бин не даёт бесконечность.
_BLOCKAGE_FREE_FLOOR = 0.05


@dataclass(frozen=True)
class RoutingCongestion:
    """Результат глобальной трассировки: карта спроса и загруженность по узлам/цепям."""

    demand: np.ndarray  # (G, G) спрос провода на бин, мкм (RUDY); строка = y, столбец = x
    grid_map: np.ndarray  # (G, G) загруженность спроса на свободную площадь: среднее = 1
    per_gate: np.ndarray  # (N,) загруженность бина, в котором стоит ячейка
    per_net: np.ndarray  # (N,) среднее по бинам пинов цепи (драйвер + потребители)


def _placement_coords(
    graph: "CircuitGraph", placement: Optional[np.ndarray]
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Координаты и габариты ячеек; None — размещения нет."""
    if placement is None:
        ids = range(graph.num_gates)
        x = np.array([graph.gates[i].x for i in ids], dtype=float)
        y = np.array([graph.gates[i].y for i in ids], dtype=float)
        width = np.array([graph.gates[i].width for i in ids], dtype=float)
        height = np.array([graph.gates[i].height for i in ids], dtype=float)
    else:
        values = np.asarray(placement, dtype=float)
        if values.size == 0:
            return None
        x, y, width, height = values[:, 0], values[:, 1], values[:, 2], values[:, 3]
    if not (np.any(x) or np.any(y) or np.any(width) or np.any(height)):
        return None
    return x, y, width, height


def _free_fraction(
    blockages: Sequence[Tuple[float, float, float, float]],
    edges_x: np.ndarray,
    edges_y: np.ndarray,
) -> np.ndarray:
    """Свободная доля площади каждого бина (G, G): единица минус доля blockages."""
    bin_area = np.outer(np.diff(edges_y), np.diff(edges_x))
    if len(blockages) == 0:
        return np.ones_like(bin_area)

    rects = np.asarray(blockages, dtype=float)
    overlap_x = np.clip(
        np.minimum(rects[:, 2][:, None], edges_x[None, 1:])
        - np.maximum(rects[:, 0][:, None], edges_x[None, :-1]),
        0.0,
        None,
    )
    overlap_y = np.clip(
        np.minimum(rects[:, 3][:, None], edges_y[None, 1:])
        - np.maximum(rects[:, 1][:, None], edges_y[None, :-1]),
        0.0,
        None,
    )
    # Перекрывающиеся blockages суммируются, поэтому доля обрезается снизу.
    blocked = overlap_y.T @ overlap_x
    return np.clip(1.0 - blocked / bin_area, _BLOCKAGE_FREE_FLOOR, 1.0)


def estimate_congestion(
    graph: "CircuitGraph",
    placement: Optional[np.ndarray] = None,
    grid: int = CONGESTION_GRID,
) -> RoutingCongestion:
    """RUDY-оценка загруженности: спрос цепей по бинам сетки ``grid x grid``."""
    grid = int(grid)
    if grid < 1:
        raise ValueError("grid must be positive")

    num_gates = graph.num_gates
    zeros_map = np.zeros((grid, grid), dtype=float)
    empty = RoutingCongestion(
        zeros_map, zeros_map.copy(), np.zeros(num_gates), np.zeros(num_gates)
    )

    coords = _placement_coords(graph, placement)
    if coords is None:
        return empty
    x, y, width, height = coords

    src, dst = _pin_pairs(graph)
    if src.size == 0:
        return empty

    # Bbox цепи по пинам: драйвер плюс все потребители.
    max_x, min_x = x.copy(), x.copy()
    max_y, min_y = y.copy(), y.copy()
    np.maximum.at(max_x, src, x[dst])
    np.minimum.at(min_x, src, x[dst])
    np.maximum.at(max_y, src, y[dst])
    np.minimum.at(min_y, src, y[dst])

    has_fanout = np.zeros(num_gates, dtype=bool)
    has_fanout[src] = True

    # Вырожденный bbox расширяется до одного сайта: нулевая площадь иначе
    # обнулила бы спрос горизонтальных и вертикальных цепей.
    span_x = np.maximum(max_x - min_x, SITE_SIZE)
    span_y = np.maximum(max_y - min_y, SITE_SIZE)
    net_x1 = min_x + span_x
    net_y1 = min_y + span_y
    hpwl = (max_x - min_x) + (max_y - min_y)
    # Спрос размазывает длину выбранной модели цепи: для steiner интеграл спроса
    # сохраняет суммарную длину Штейнера, как для hpwl — суммарный HPWL.
    if graph.wire_length_model == "steiner":
        net_lengths = steiner_net_wire_lengths_from_coords(
            graph, x, y, dtype=torch.float64
        ).numpy()
    else:
        net_lengths = hpwl
    # Плотность спроса: длина цепи на площадь её bbox.
    density = np.where(has_fanout, net_lengths / (span_x * span_y), 0.0)

    # Границы сетки — по размещению, расширенному до bbox цепей: иначе спрос
    # у края die обрезался бы и суммарная длина не сохранялась.
    x0, y0 = float(x.min()), float(y.min())
    x1 = max(float(np.max(x + width)), float(net_x1.max()))
    y1 = max(float(np.max(y + height)), float(net_y1.max()))
    die_width = max(x1 - x0, 1e-9)
    die_height = max(y1 - y0, 1e-9)
    edges_x = np.linspace(x0, x0 + die_width, grid + 1)
    edges_y = np.linspace(y0, y0 + die_height, grid + 1)

    # Пересечение bbox каждой цепи с каждым бином; спрос = плотность * площадь.
    # Матричное произведение заменяет цикл по бинам: (G, N) @ (N, G) -> (G, G).
    # Оси карты — (строка = y, столбец = x), как индексация бинов ячеек ниже.
    overlap_x = np.clip(
        np.minimum(net_x1[:, None], edges_x[None, 1:])
        - np.maximum(min_x[:, None], edges_x[None, :-1]),
        0.0,
        None,
    )
    overlap_y = np.clip(
        np.minimum(net_y1[:, None], edges_y[None, 1:])
        - np.maximum(min_y[:, None], edges_y[None, :-1]),
        0.0,
        None,
    )
    demand = overlap_y.T @ (overlap_x * density[:, None])

    # Загруженность — спрос на свободную площадь бина (blockages отнимают треки),
    # затем нормировка: среднее по занятым бинам равно единице.
    grid_map = np.zeros_like(demand)
    occupied = demand > 0.0
    if np.any(occupied):
        supply = demand / _free_fraction(graph.blockages, edges_x, edges_y)
        grid_map = supply / supply[occupied].mean()

    # Бин каждой ячейки по её центру.
    column = np.clip(((x + 0.5 * width - x0) / die_width * grid).astype(int), 0, grid - 1)
    row = np.clip(((y + 0.5 * height - y0) / die_height * grid).astype(int), 0, grid - 1)
    bin_of_gate = row * grid + column

    # Пулинг загруженности по пинам цепи через index_add: драйвер + потребители.
    flat_map = torch.as_tensor(grid_map.ravel(), dtype=torch.float64)
    gate_bins = torch.as_tensor(bin_of_gate, dtype=torch.long)
    src_t = torch.as_tensor(src, dtype=torch.long)
    dst_t = torch.as_tensor(dst, dtype=torch.long)
    pin_congestion = flat_map[gate_bins]
    net_sum = pin_congestion.clone()
    net_sum.index_add_(0, src_t, pin_congestion[dst_t])
    pin_count = torch.ones(num_gates, dtype=torch.float64)
    pin_count.index_add_(0, src_t, torch.ones(src.size, dtype=torch.float64))
    per_net = (net_sum / pin_count).numpy()

    return RoutingCongestion(demand, grid_map, pin_congestion.numpy(), per_net)


def effective_wire_lengths(
    lengths: torch.Tensor,
    per_net: np.ndarray,
    alpha: float,
) -> torch.Tensor:
    """Detour от загруженности: ``L_eff = L * (1 + alpha * congestion)``."""
    alpha = float(alpha)
    if alpha == 0.0:
        return lengths
    factor = 1.0 + alpha * torch.as_tensor(
        np.asarray(per_net, dtype=float), dtype=lengths.dtype, device=lengths.device
    )
    return lengths * factor
