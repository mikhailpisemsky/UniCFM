"""Разбиение выборки на обучение/контроль и матрица целей."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..critic import METRIC_NAMES
from .sampling import CriticSample


def split_dataset(
    samples: Sequence[CriticSample],
    test_fraction: float = 0.2,
    seed: int = 0,
    holdout_circuit: Optional[str] = None,
    holdout_placement: Optional[str] = None,
    holdout_library: Optional[str] = None,
) -> Tuple[List[CriticSample], List[CriticSample]]:
    """Разбиение на обучение/контроль; holdout — схема, режим размещения или библиотека."""
    requested = [
        name
        for name, value in (
            ("holdout_circuit", holdout_circuit),
            ("holdout_placement", holdout_placement),
            ("holdout_library", holdout_library),
        )
        if value is not None
    ]
    if len(requested) > 1:
        raise ValueError(f"Use one holdout at a time, got {', '.join(requested)}")

    if holdout_library is not None:
        train = [
            sample for sample in samples if sample.graph.library.name != holdout_library
        ]
        test = [
            sample for sample in samples if sample.graph.library.name == holdout_library
        ]
        if not test:
            available = sorted({sample.graph.library.name for sample in samples})
            raise ValueError(
                f"Cannot hold out library '{holdout_library}': available libraries are "
                f"{', '.join(available) or 'none'}"
            )
        if not train:
            raise ValueError(
                f"Cannot hold out library '{holdout_library}': nothing left for training"
            )
        return train, test

    if holdout_placement is not None:
        train = [sample for sample in samples if sample.placement_mode != holdout_placement]
        test = [sample for sample in samples if sample.placement_mode == holdout_placement]
        if not test:
            available = sorted({sample.placement_mode for sample in samples})
            raise ValueError(
                f"Cannot hold out placement '{holdout_placement}': available modes are "
                f"{', '.join(available) or 'none'}"
            )
        if not train:
            raise ValueError(
                f"Cannot hold out placement '{holdout_placement}': nothing left for training"
            )
        return train, test

    if holdout_circuit is not None:
        train = [sample for sample in samples if sample.graph.name != holdout_circuit]
        test = [sample for sample in samples if sample.graph.name == holdout_circuit]
        if not test:
            available = sorted({sample.graph.name for sample in samples})
            raise ValueError(
                f"Cannot hold out '{holdout_circuit}': available circuits are "
                f"{', '.join(available) or 'none'}"
            )
        if not train:
            raise ValueError(
                f"Cannot hold out '{holdout_circuit}': nothing left for training"
            )
        return train, test

    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")

    rng = np.random.default_rng(seed)
    groups: Dict[int, List[int]] = {}
    for index, sample in enumerate(samples):
        # Схемы внутри выборки — одни и те же объекты, поэтому id стабилен.
        groups.setdefault(id(sample.graph), []).append(index)

    train_indices: List[int] = []
    test_indices: List[int] = []
    for indices in groups.values():
        order = rng.permutation(len(indices))
        count = max(1, int(round(len(indices) * test_fraction)))
        test_indices.extend(indices[i] for i in order[:count])
        train_indices.extend(indices[i] for i in order[count:])

    train_indices.sort()
    test_indices.sort()
    return (
        [samples[i] for i in train_indices],
        [samples[i] for i in test_indices],
    )


def target_matrix(samples: Sequence[CriticSample]) -> np.ndarray:
    """Матрица целей ``(N, len(METRIC_NAMES))``."""
    return np.array(
        [[sample.targets[name] for name in METRIC_NAMES] for sample in samples],
        dtype=float,
    )
