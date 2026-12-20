"""Длины цепей: HPWL, оценка Штейнера, LSE-сглаженный HPWL, RC-задержка провода."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import numpy as np
import torch

from .placement import Placement

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from ..graph import CircuitGraph

# Один слой металла; задержка распределённой RC-линии t = 0.38 * r * c * L^2.
WIRE_RESISTANCE_PER_LENGTH = 0.01  # Ом/мкм
WIRE_CAPACITANCE_PER_LENGTH = 0.01  # фФ/мкм
WIRE_DELAY_COEFFICIENT = 0.38

# Температура сглаженного HPWL по умолчанию.
DEFAULT_WIRE_TAU = 100.0

# Модели длины цепи: HPWL (полупериметр bbox) или оценка Штейнера.
WIRE_LENGTH_MODELS: Tuple[str, ...] = ("hpwl", "steiner")
DEFAULT_WIRE_LENGTH_MODEL = "hpwl"


def _pin_pairs(graph: "CircuitGraph") -> Tuple[np.ndarray, np.ndarray]:
    """Пары ``(драйвер, потребитель)`` по всем связям схемы."""
    src: List[int] = []
    dst: List[int] = []
    for gate in graph.gates.values():
        for fanout_id in gate.fanout:
            src.append(gate.id)
            dst.append(fanout_id)
    return np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)


def _hpwl_array(graph: "CircuitGraph", xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """HPWL каждой цепи (N,) на NumPy: полупериметр bbox по драйверу и потребителям."""
    src, dst = _pin_pairs(graph)
    max_x, min_x = xs.copy(), xs.copy()
    max_y, min_y = ys.copy(), ys.copy()
    if src.size:
        np.maximum.at(max_x, src, xs[dst])
        np.minimum.at(min_x, src, xs[dst])
        np.maximum.at(max_y, src, ys[dst])
        np.minimum.at(min_y, src, ys[dst])
    return (max_x - min_x) + (max_y - min_y)


def _rectilinear_mst_length(px: np.ndarray, py: np.ndarray) -> float:
    """Длина прямоугольного минимального остовного дерева пинов (Прим, Manhattan)."""
    count = px.shape[0]
    distance = np.abs(px[:, None] - px[None, :]) + np.abs(py[:, None] - py[None, :])
    in_tree = np.zeros(count, dtype=bool)
    in_tree[0] = True
    best = distance[0].copy()
    best[0] = np.inf
    total = 0.0
    for _ in range(count - 1):
        nearest = int(np.argmin(best))
        total += float(best[nearest])
        in_tree[nearest] = True
        best = np.where(in_tree, np.inf, np.minimum(best, distance[nearest]))
    return total


def steiner_net_wire_lengths_from_coords(
    graph: "CircuitGraph",
    xs: np.ndarray,
    ys: np.ndarray,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Оценка длины Штейнера (N,): для ≤3 пинов RSMT = HPWL, для ≥4 — MST сверху."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    num_gates = graph.num_gates
    if xs.shape[0] != num_gates or ys.shape[0] != num_gates:
        raise ValueError("Coordinate arrays must have one entry per gate")

    lengths = _hpwl_array(graph, xs, ys)
    for gate in graph.gates.values():
        pins = [gate.id] + list(gate.fanout)
        if len(pins) < 4:
            continue
        pin_x, pin_y = xs[pins], ys[pins]
        lengths[gate.id] = _rectilinear_mst_length(pin_x, pin_y)
    return torch.as_tensor(lengths, dtype=dtype, device=device)


def net_wire_lengths_from_coords(
    graph: "CircuitGraph",
    xs: np.ndarray,
    ys: np.ndarray,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
    model: str = DEFAULT_WIRE_LENGTH_MODEL,
) -> torch.Tensor:
    """Длина каждой цепи (N,) на NumPy; дифференцируемый вариант — smooth_net_wire_lengths."""
    if model not in WIRE_LENGTH_MODELS:
        raise ValueError(f"Unknown wire length model '{model}': expected one of {WIRE_LENGTH_MODELS}")
    if model == "steiner":
        return steiner_net_wire_lengths_from_coords(graph, xs, ys, dtype, device)
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xs.shape[0] != graph.num_gates or ys.shape[0] != graph.num_gates:
        raise ValueError("Coordinate arrays must have one entry per gate")
    return torch.as_tensor(_hpwl_array(graph, xs, ys), dtype=dtype, device=device)


def net_wire_lengths(
    graph: "CircuitGraph",
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
    model: str = DEFAULT_WIRE_LENGTH_MODEL,
) -> torch.Tensor:
    """Длины цепей по координатам, записанным в вентилях схемы."""
    ids = range(graph.num_gates)
    xs = np.array([graph.gates[i].x for i in ids], dtype=float)
    ys = np.array([graph.gates[i].y for i in ids], dtype=float)
    return net_wire_lengths_from_coords(graph, xs, ys, dtype=dtype, device=device, model=model)


def wire_lengths_from_placement(
    graph: "CircuitGraph",
    placement: Union[Placement, np.ndarray],
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
    model: str = DEFAULT_WIRE_LENGTH_MODEL,
) -> torch.Tensor:
    """Длины цепей для заданного размещения, без изменения самой схемы."""
    if isinstance(placement, Placement):
        values = placement.as_array()
    else:
        values = np.asarray(placement, dtype=float)
    if values.size == 0:
        return torch.zeros(graph.num_gates, dtype=dtype, device=device)
    return net_wire_lengths_from_coords(
        graph, values[:, 0], values[:, 1], dtype=dtype, device=device, model=model
    )


def _pin_matrix(
    graph: "CircuitGraph", device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Пины всех цепей в виде дополненной матрицы ``(N, K)`` плюс маска и счётчики."""
    pins = [
        [gate_id] + list(graph.gates[gate_id].fanout) for gate_id in range(graph.num_gates)
    ]
    width = max((len(pin_ids) for pin_ids in pins), default=1)
    index = np.zeros((graph.num_gates, width), dtype=np.int64)
    mask = np.zeros((graph.num_gates, width), dtype=bool)
    for gate_id, pin_ids in enumerate(pins):
        index[gate_id, : len(pin_ids)] = pin_ids
        mask[gate_id, : len(pin_ids)] = True
    return (
        torch.as_tensor(index, dtype=torch.long, device=device),
        torch.as_tensor(mask, device=device),
        torch.as_tensor(mask.sum(axis=1), dtype=torch.long, device=device),
    )


def smooth_net_wire_lengths_from_coords(
    graph: "CircuitGraph",
    xs: torch.Tensor,
    ys: torch.Tensor,
    tau: float = DEFAULT_WIRE_TAU,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """LSE-сглаженный HPWL с поправкой log(k)/tau; дифференцируем по координатам."""
    index, mask, counts = _pin_matrix(graph, device)
    tau = float(tau)
    tiny = torch.finfo(xs.dtype).min
    correction = torch.log(counts.clamp_min(1).to(xs.dtype)) / tau

    def span(values: torch.Tensor) -> torch.Tensor:
        pinned = values[index]
        upper = torch.logsumexp(torch.where(mask, tau * pinned, tiny), dim=1) / tau
        lower = -torch.logsumexp(torch.where(mask, -tau * pinned, tiny), dim=1) / tau
        return (upper - correction) - (lower + correction)

    return span(xs) + span(ys)


def smooth_net_wire_lengths(
    graph: "CircuitGraph",
    tau: float = DEFAULT_WIRE_TAU,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Сглаженные длины цепей по координатам, записанным в вентилях схемы."""
    ids = range(graph.num_gates)
    xs = torch.tensor([graph.gates[i].x for i in ids], dtype=dtype, device=device)
    ys = torch.tensor([graph.gates[i].y for i in ids], dtype=dtype, device=device)
    return smooth_net_wire_lengths_from_coords(graph, xs, ys, tau=tau, device=device)


def wire_delay(
    lengths: torch.Tensor,
    resistance_per_length: float = WIRE_RESISTANCE_PER_LENGTH,
    capacitance_per_length: float = WIRE_CAPACITANCE_PER_LENGTH,
    coefficient: float = WIRE_DELAY_COEFFICIENT,
) -> torch.Tensor:
    """Задержка распределённой RC-линии: ``0.38 * r * c * L^2``."""
    return coefficient * resistance_per_length * capacitance_per_length * lengths * lengths
