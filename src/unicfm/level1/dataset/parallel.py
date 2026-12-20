"""Параллельная сборка выборки: точный STA в нескольких процессах.

План размеров и размещений строится в родителе, поэтому результат
не зависит от числа процессов.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ...level2.graph import CircuitGraph
from .sampling import (
    DEFAULT_EDGE_SAMPLES,
    DEFAULT_PLACEMENT_MODES,
    SIZE_BOUNDS,
    UNIFORM_SCALES,
    CriticSample,
    apply_sample_placement,
    endpoint_required_times,
    measure_with_endpoints,
    plan_placements,
    plan_samples,
)

_WORKER_GRAPHS: Optional[Sequence[CircuitGraph]] = None


def _init_worker(graphs: Sequence[CircuitGraph]) -> None:
    """Запомнить схемы в процессе-исполнителе (передаются один раз на процесс)."""
    global _WORKER_GRAPHS
    _WORKER_GRAPHS = graphs
    # Один поток на процесс: иначе N процессов конкурируют за одни ядра.
    torch.set_num_threads(1)


def _measure_task(
    task: Tuple[int, np.ndarray, np.ndarray]
) -> Tuple[Dict[str, float], np.ndarray]:
    """Точные метрики для одной задачи ``(индекс схемы, размеры, размещение)``."""
    if _WORKER_GRAPHS is None:  # задача пришла в процесс без initializer
        raise RuntimeError("Worker is not initialised with circuit graphs")
    graph_index, sizes, placement = task
    graph = _WORKER_GRAPHS[graph_index]
    apply_sample_placement(graph, placement)
    return measure_with_endpoints(graph, sizes)


def build_dataset_parallel(
    graphs: Sequence[CircuitGraph],
    samples_per_graph: int = 64,
    seed: int = 0,
    workers: int = 1,
    size_bounds: Tuple[float, float] = SIZE_BOUNDS,
    include_unit_sizes: bool = True,
    uniform_scales: Sequence[float] = UNIFORM_SCALES,
    edge_samples_per_graph: int = DEFAULT_EDGE_SAMPLES,
    placement_modes: Sequence[str] = DEFAULT_PLACEMENT_MODES,
    placement_scales: Sequence[float] = (1.0,),
    legalize_placements: bool = False,
    progress: Optional[Callable[[int, int], None]] = None,
) -> List[CriticSample]:
    """Как build_dataset, но точный STA в нескольких процессах."""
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
    tasks = [
        (index, sizes, placement)
        for (index, sizes, _mode, _scale), placement in zip(plan, placements)
    ]
    measured: List[Tuple[Dict[str, float], np.ndarray]] = []

    if workers <= 1 or len(tasks) < 2:
        for done, (index, sizes, placement) in enumerate(tasks, 1):
            graph = graphs[index]
            apply_sample_placement(graph, placement)
            measured.append(measure_with_endpoints(graph, sizes))
            if progress is not None:
                progress(done, len(tasks))
    else:
        with ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=_init_worker,
            initargs=(list(graphs),),
        ) as pool:
            for done, value in enumerate(pool.map(_measure_task, tasks, chunksize=1), 1):
                measured.append(value)
                if progress is not None:
                    progress(done, len(tasks))

    # Сэмплы ссылаются на графы родителя: split_dataset группирует по id(graph).
    return [
        CriticSample(
            graphs[index], sizes, targets, endpoint_arrivals, placement, mode, scale,
            endpoint_required=endpoint_required_times(graphs[index]),
        )
        for (index, sizes, mode, scale), placement, (targets, endpoint_arrivals) in zip(
            plan, placements, measured
        )
    ]
