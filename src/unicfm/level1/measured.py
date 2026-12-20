"""Загрузка измеренных целей P&R из JSON в сэмплы критика.

Формат файла — в README («Измеренные цели»).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from ..level2.graph import CircuitGraph
from .critic import METRIC_NAMES, circuit_endpoints
from .dataset import CriticSample


class MeasuredTargetsError(ValueError):
    """Ошибка формата файла измеренных целей."""


def load_measured_samples(
    path: Union[str, Path],
    graphs: Sequence[CircuitGraph],
    source: Optional[str] = None,
) -> List[CriticSample]:
    """Прочитать измеренные цели и вернуть сэмплы с ``source='measured'``."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise MeasuredTargetsError(f"{path}: не JSON ({error})") from error

    if not isinstance(payload, Mapping) or "samples" not in payload:
        raise MeasuredTargetsError(f"{path}: ожидался объект с полем «samples»")
    entries = payload["samples"]
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise MeasuredTargetsError(f"{path}: «samples» должен быть списком")
    sample_source = source or str(payload.get("source") or "measured")

    by_name = {graph.name: graph for graph in graphs}
    samples = [
        _build_sample(path, index, entry, by_name, sample_source)
        for index, entry in enumerate(entries, 1)
    ]
    if not samples:
        raise MeasuredTargetsError(f"{path}: нет ни одного сэмпла")
    return samples


def _build_sample(
    path: Path,
    index: int,
    entry: Any,
    by_name: Mapping[str, CircuitGraph],
    source: str,
) -> CriticSample:
    """Собрать один сэмпл и проверить его формы."""
    where = f"{path}: сэмпл {index}"
    if not isinstance(entry, Mapping):
        raise MeasuredTargetsError(f"{where}: ожидался объект")

    name = str(entry.get("circuit", ""))
    graph = by_name.get(name)
    if graph is None:
        available = ", ".join(sorted(by_name)) or "нет"
        raise MeasuredTargetsError(
            f"{where}: неизвестная схема {name!r} (доступны: {available})"
        )

    sizes = np.asarray(entry.get("sizes", []), dtype=float)
    if sizes.shape != (graph.num_gates,):
        raise MeasuredTargetsError(
            f"{where}: sizes имеет форму {sizes.shape}, ожидалась ({graph.num_gates},)"
        )
    if not np.all(np.isfinite(sizes)) or np.any(sizes <= 0.0):
        raise MeasuredTargetsError(f"{where}: sizes должны быть положительными и конечными")

    targets = entry.get("targets") or {}
    if not isinstance(targets, Mapping):
        raise MeasuredTargetsError(f"{where}: «targets» должен быть объектом")
    missing = [metric for metric in METRIC_NAMES if metric not in targets]
    if missing:
        raise MeasuredTargetsError(f"{where}: в targets нет {', '.join(missing)}")
    values: Dict[str, float] = {metric: float(targets[metric]) for metric in METRIC_NAMES}
    if not all(np.isfinite(list(values.values()))):
        raise MeasuredTargetsError(f"{where}: targets должны быть конечными")

    return CriticSample(
        graph=graph,
        sizes=sizes,
        targets=values,
        endpoint_arrivals=_endpoint_arrivals(where, entry.get("endpoint_arrivals"), graph),
        placement=_placement(where, entry.get("placement"), graph.num_gates),
        placement_mode="measured",
        source=source,
    )


def _placement(where: str, raw: Any, num_gates: int) -> np.ndarray:
    """Размещение сэмпла (N, 4) или пустой массив, если его нет в файле."""
    if raw is None:
        return np.zeros(0, dtype=float)
    values = np.asarray(raw, dtype=float)
    if values.shape != (num_gates, 4):
        raise MeasuredTargetsError(
            f"{where}: placement имеет форму {values.shape}, ожидалась ({num_gates}, 4)"
        )
    return values


def _endpoint_arrivals(where: str, raw: Any, graph: CircuitGraph) -> np.ndarray:
    """Плотная цель по endpoints схемы или пустой массив, если её нет."""
    if raw is None:
        return np.zeros(0, dtype=float)
    values = np.asarray(raw, dtype=float)
    expected = len(circuit_endpoints(graph))
    if values.shape != (expected,):
        raise MeasuredTargetsError(
            f"{where}: endpoint_arrivals имеет форму {values.shape}, ожидалась ({expected},)"
        )
    return values
