"""Сэмплы критика и план выборки: размеры, размещения, точные цели из STA."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from ...level2.exact_sta import run_exact_sta
from ...level2.geometry import (
    DEFAULT_PLACEMENT_MODE,
    PLACEMENT_MODES,
    apply_placement_array,
    make_placement,
)
from ...level2.graph import CircuitGraph
from ..critic import circuit_endpoints

# Границы совпадают с областью поиска оптимизатора.
SIZE_BOUNDS: Tuple[float, float] = (0.5, 4.0)

# Однородные масштабы делают наклон метрик по размеру измеримым.
UNIFORM_SCALES: Tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)

# Полоса у границ области поиска: наборы, где почти все ячейки малы или велики.
# Равномерные наборы дают средний размер ≈ 2.25, поэтому края диапазона иначе
# покрыты только однородными масштабами — по одному сэмплу на масштаб.
EDGE_BAND_RATIO = 0.25
# Сколько краевых наборов добавлять на схему по умолчанию. 24, а не 8:
# наборы делятся на режимы размещения и две полосы, и при 8 на (режим, полоса)
# приходилось 1-2 сэмпла — голове физики не хватало данных у границ размеров,
# что давало недооценку задержки на крупных ячейках и переоценку на мелких.
DEFAULT_EDGE_SAMPLES = 24

# Режимы размещения по умолчанию: flat — геометрии нет.
DEFAULT_PLACEMENT_MODES: Tuple[str, ...] = (DEFAULT_PLACEMENT_MODE,)


@dataclass(frozen=True)
class CriticSample:
    """Один пример: схема, размеры, точные цели, плотная цель и размещение.

    Поля и формат — в README («Выборка критика»).
    """

    graph: CircuitGraph
    sizes: np.ndarray
    targets: Dict[str, float]
    endpoint_arrivals: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    placement: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    placement_mode: str = DEFAULT_PLACEMENT_MODE
    die_scale: float = 1.0
    endpoint_required: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float))
    # Источник цели: "analytic" — точный STA, иное — измеренные данные P&R.
    source: str = "analytic"


def measure_with_endpoints(
    graph: CircuitGraph, sizes: np.ndarray
) -> Tuple[Dict[str, float], np.ndarray]:
    """Точные метрики схемы и приходы на каждом endpoint (плотная цель).

    Геометрия берётся из самой схемы: размещение сэмпла применяется до вызова.
    """
    sizes = np.asarray(sizes, dtype=float)
    exact = run_exact_sta(graph, sizes)
    endpoint_arrivals = np.asarray(exact.endpoint_arrivals, dtype=float)
    # float64, чтобы цели не зависели от точности тензоров внутри STA.
    tensor = torch.as_tensor(sizes, dtype=torch.float64)
    targets = {
        "delay": float(endpoint_arrivals.max()),
        "area": float(graph.area(tensor)),
        "power": float(graph.power(tensor)),
    }
    return targets, endpoint_arrivals


def endpoint_required_times(graph: CircuitGraph) -> np.ndarray:
    """Требуемые времена endpoints: capture их клоков (D-пины — минус setup).

    От размеров не зависят; порядок совпадает с circuit_endpoints.
    """
    capture = graph.tensor_data(dtype=torch.float64)["capture_time"]
    endpoints = circuit_endpoints(graph)
    return capture[list(endpoints)].numpy().astype(float)


def measure(graph: CircuitGraph, sizes: np.ndarray) -> Dict[str, float]:
    """Точные скалярные метрики схемы: задержка из STA, площадь и мощность."""
    return measure_with_endpoints(graph, sizes)[0]


def apply_sample_placement(graph: CircuitGraph, placement: np.ndarray) -> None:
    """Поставить сэмпл на его место: записать размещение в схему."""
    apply_placement_array(graph, placement)


def sample_sizes(
    num_gates: int,
    rng: np.random.Generator,
    size_bounds: Tuple[float, float] = SIZE_BOUNDS,
) -> np.ndarray:
    """Случайный набор размеров в допустимых границах."""
    low, high = size_bounds
    return rng.uniform(low, high, size=num_gates)


def sample_sizes_near_bound(
    num_gates: int,
    rng: np.random.Generator,
    size_bounds: Tuple[float, float] = SIZE_BOUNDS,
    high: bool = False,
    band_ratio: float = EDGE_BAND_RATIO,
) -> np.ndarray:
    """Размеры в полосе у одной из границ: средний размер уходит к 0.5 или 4.0."""
    low, upper = size_bounds
    band = (upper - low) * float(band_ratio)
    if high:
        return rng.uniform(upper - band, upper, size=num_gates)
    return rng.uniform(low, low + band, size=num_gates)


def plan_sizes(
    graphs: Sequence[CircuitGraph],
    samples_per_graph: int = 64,
    seed: int = 0,
    size_bounds: Tuple[float, float] = SIZE_BOUNDS,
    include_unit_sizes: bool = True,
    uniform_scales: Sequence[float] = UNIFORM_SCALES,
    edge_samples_per_graph: int = DEFAULT_EDGE_SAMPLES,
) -> List[Tuple[int, np.ndarray]]:
    """План ``(индекс схемы, размеры)`` — общий для последовательной и параллельной сборки."""
    rng = np.random.default_rng(seed)
    # Отдельный поток: краевые наборы не сдвигают равномерные.
    edge_rng = np.random.default_rng(seed + 7919)
    plan: List[Tuple[int, np.ndarray]] = []

    for index, graph in enumerate(graphs):
        if include_unit_sizes:
            plan.append((index, np.ones(graph.num_gates)))
        for scale in uniform_scales:
            if include_unit_sizes and float(scale) == 1.0:
                continue
            plan.append((index, np.full(graph.num_gates, float(scale))))
        # Края области поиска: наборы малых и крупных ячеек вперемешку.
        for position in range(int(edge_samples_per_graph)):
            plan.append(
                (
                    index,
                    sample_sizes_near_bound(
                        graph.num_gates,
                        edge_rng,
                        size_bounds,
                        high=bool(position % 2),
                    ),
                )
            )
        for _ in range(int(samples_per_graph)):
            plan.append(
                (index, sample_sizes(graph.num_gates, rng, size_bounds))
            )

    return plan


def plan_samples(
    graphs: Sequence[CircuitGraph],
    samples_per_graph: int = 64,
    seed: int = 0,
    size_bounds: Tuple[float, float] = SIZE_BOUNDS,
    include_unit_sizes: bool = True,
    uniform_scales: Sequence[float] = UNIFORM_SCALES,
    edge_samples_per_graph: int = DEFAULT_EDGE_SAMPLES,
    placement_modes: Sequence[str] = DEFAULT_PLACEMENT_MODES,
    placement_scales: Sequence[float] = (1.0,),
) -> List[Tuple[int, np.ndarray, str, float]]:
    """План ``(индекс схемы, размеры, режим, масштаб die)``; режимы и масштабы чередуются."""
    modes = tuple(placement_modes) or DEFAULT_PLACEMENT_MODES
    scales = tuple(float(scale) for scale in placement_scales) or (1.0,)
    unknown = [mode for mode in modes if mode not in PLACEMENT_MODES]
    if unknown:
        raise ValueError(
            f"Unknown placement modes {unknown}: expected a subset of {PLACEMENT_MODES}"
        )
    if any(scale <= 0.0 for scale in scales):
        raise ValueError("placement_scales must be positive")
    return [
        (
            index,
            sizes,
            modes[position % len(modes)],
            scales[(position // len(modes)) % len(scales)],
        )
        for position, (index, sizes) in enumerate(
            plan_sizes(
                graphs,
                samples_per_graph=samples_per_graph,
                seed=seed,
                size_bounds=size_bounds,
                include_unit_sizes=include_unit_sizes,
                uniform_scales=uniform_scales,
                edge_samples_per_graph=edge_samples_per_graph,
            )
        )
    ]


def plan_placements(
    graphs: Sequence[CircuitGraph],
    plan: Sequence[Tuple[int, np.ndarray, str, float]],
    seed: int = 0,
    legalize: bool = False,
) -> List[np.ndarray]:
    """Размещения плана в виде массивов (N, 4); считаются в родительском процессе."""
    return [
        make_placement(
            graphs[index], mode, seed=seed, index=position, die_scale=scale, legalize=legalize
        ).as_array()
        for position, (index, _sizes, mode, scale) in enumerate(plan)
    ]


def build_dataset(
    graphs: Sequence[CircuitGraph],
    samples_per_graph: int = 64,
    seed: int = 0,
    size_bounds: Tuple[float, float] = SIZE_BOUNDS,
    include_unit_sizes: bool = True,
    uniform_scales: Sequence[float] = UNIFORM_SCALES,
    edge_samples_per_graph: int = DEFAULT_EDGE_SAMPLES,
    placement_modes: Sequence[str] = DEFAULT_PLACEMENT_MODES,
    placement_scales: Sequence[float] = (1.0,),
    legalize_placements: bool = False,
) -> List[CriticSample]:
    """Собрать выборку: единичные размеры, однородные масштабы, края и случайные наборы."""
    samples: List[CriticSample] = []
    plan = plan_samples(
        graphs,
        samples_per_graph=samples_per_graph,
        seed=seed,
        size_bounds=size_bounds,
        include_unit_sizes=include_unit_sizes,
        uniform_scales=uniform_scales,
        edge_samples_per_graph=edge_samples_per_graph,
        placement_modes=placement_modes,
        placement_scales=placement_scales,
    )
    placements = plan_placements(graphs, plan, seed=seed, legalize=legalize_placements)

    for (index, sizes, mode, scale), placement in zip(plan, placements):
        graph = graphs[index]
        apply_sample_placement(graph, placement)
        targets, endpoint_arrivals = measure_with_endpoints(graph, sizes)
        samples.append(
            CriticSample(
                graph, sizes, targets, endpoint_arrivals, placement, mode, scale,
                endpoint_required=endpoint_required_times(graph),
            )
        )
    return samples
