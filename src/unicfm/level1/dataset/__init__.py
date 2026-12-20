"""Выборка критика: цели из точного STA.

Модули: sampling — сэмплы и план, parallel — сборка в процессах,
cache — кэш на диске, splitting — разбиение и holdout.
Публичный API реэкспортируется здесь для совместимости импортов.
"""

from .cache import dataset_fingerprint, load_or_build_dataset
from .parallel import build_dataset_parallel
from .sampling import (
    DEFAULT_EDGE_SAMPLES,
    DEFAULT_PLACEMENT_MODES,
    EDGE_BAND_RATIO,
    SIZE_BOUNDS,
    UNIFORM_SCALES,
    CriticSample,
    apply_sample_placement,
    build_dataset,
    endpoint_required_times,
    measure,
    measure_with_endpoints,
    plan_placements,
    plan_samples,
    plan_sizes,
    sample_sizes,
    sample_sizes_near_bound,
)
from .splitting import split_dataset, target_matrix

__all__ = [
    "CriticSample",
    "SIZE_BOUNDS",
    "UNIFORM_SCALES",
    "EDGE_BAND_RATIO",
    "DEFAULT_EDGE_SAMPLES",
    "DEFAULT_PLACEMENT_MODES",
    "apply_sample_placement",
    "build_dataset",
    "build_dataset_parallel",
    "dataset_fingerprint",
    "endpoint_required_times",
    "load_or_build_dataset",
    "measure",
    "measure_with_endpoints",
    "plan_placements",
    "plan_samples",
    "plan_sizes",
    "sample_sizes",
    "sample_sizes_near_bound",
    "split_dataset",
    "target_matrix",
]
