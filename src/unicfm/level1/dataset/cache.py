"""Кэш выборки на диске: ключ-отпечаток и загрузка/сборка."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch

from ...level2.graph import CircuitGraph
from .parallel import build_dataset_parallel
from .sampling import (
    DEFAULT_EDGE_SAMPLES,
    DEFAULT_PLACEMENT_MODES,
    SIZE_BOUNDS,
    UNIFORM_SCALES,
    CriticSample,
)

# Версия структуры сэмпла; история версий — в README («Выборка критика»).
# 10: план включает краевые наборы (edge_samples_per_graph).
_DATASET_SCHEMA = 10


def dataset_fingerprint(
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
) -> str:
    """Ключ кэша: меняется при изменении схем, зерна или параметров выборки."""
    payload = {
        "schema": _DATASET_SCHEMA,
        "samples_per_graph": int(samples_per_graph),
        "seed": int(seed),
        "size_bounds": [float(size_bounds[0]), float(size_bounds[1])],
        "include_unit_sizes": bool(include_unit_sizes),
        "uniform_scales": [float(scale) for scale in uniform_scales],
        "edge_samples_per_graph": int(edge_samples_per_graph),
        "placement_modes": [str(mode) for mode in placement_modes],
        "placement_scales": [float(scale) for scale in placement_scales],
        "legalize_placements": bool(legalize_placements),
        # Режим трассировки, blockages, модель длины, слои, клоки и библиотека
        # меняют цели сэмплов.
        "graphs": [
            [
                graph.name,
                graph.num_gates,
                graph.num_edges,
                float(graph.congestion_alpha),
                [list(map(float, rect)) for rect in graph.blockages],
                str(graph.wire_length_model),
                [int(graph.gates[i].metal_layer) for i in range(graph.num_gates)],
                float(graph.clock_period),
                [graph.gates[i].clock for i in range(graph.num_gates)],
                sorted(
                    [clock.name, float(clock.period), float(clock.phase), float(clock.skew)]
                    for clock in graph.clocks.values()
                ),
                str(graph.library.hash),
            ]
            for graph in graphs
        ],
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:16]


def load_or_build_dataset(
    graphs: Sequence[CircuitGraph],
    samples_per_graph: int = 64,
    seed: int = 0,
    workers: int = 1,
    cache_dir: Optional[Union[str, Path]] = None,
    size_bounds: Tuple[float, float] = SIZE_BOUNDS,
    include_unit_sizes: bool = True,
    uniform_scales: Sequence[float] = UNIFORM_SCALES,
    edge_samples_per_graph: int = DEFAULT_EDGE_SAMPLES,
    placement_modes: Sequence[str] = DEFAULT_PLACEMENT_MODES,
    placement_scales: Sequence[float] = (1.0,),
    legalize_placements: bool = False,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[List[CircuitGraph], List[CriticSample], bool]:
    """Вернуть ``(схемы, выборка, из_кэша)``; при попадании графы берутся из файла кэша."""
    options = {
        "size_bounds": size_bounds,
        "include_unit_sizes": include_unit_sizes,
        "uniform_scales": uniform_scales,
        "edge_samples_per_graph": edge_samples_per_graph,
        "placement_modes": placement_modes,
        "placement_scales": placement_scales,
        "legalize_placements": legalize_placements,
    }

    if cache_dir is None:
        return (
            list(graphs),
            build_dataset_parallel(
                graphs,
                samples_per_graph=samples_per_graph,
                seed=seed,
                workers=workers,
                progress=progress,
                **options,
            ),
            False,
        )

    fingerprint = dataset_fingerprint(
        graphs, samples_per_graph=samples_per_graph, seed=seed, **options
    )
    path = Path(cache_dir) / f"critic_dataset_{fingerprint}.pt"

    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return list(payload["graphs"]), list(payload["samples"]), True

    samples = build_dataset_parallel(
        graphs,
        samples_per_graph=samples_per_graph,
        seed=seed,
        workers=workers,
        progress=progress,
        **options,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"graphs": list(graphs), "samples": samples}, path)
    return list(graphs), samples, False
