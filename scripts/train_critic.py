#!/usr/bin/env python3
"""Обучение критика на метриках точного STA: отчёт, baseline и пороги приёмки."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from unicfm.level1 import (
    DEFAULT_EDGE_SAMPLES,
    FEATURE_SCHEMA,
    METRIC_NAMES,
    PHYSICAL_COLUMNS,
    Critic,
    CriticSample,
    apply_sample_placement,
    dataset_fingerprint,
    load_measured_samples,
    load_or_build_dataset,
    measure,
    relative_rmse_percent,
    split_dataset,
    tns_wns_from_arrivals,
)
from unicfm.level2.geometry import PLACEMENT_DIE_SCALES, PLACEMENT_MODES, WIRE_LENGTH_MODELS
from unicfm.level2.graph import CircuitGraph
from unicfm.level2.library import CellLibrary, parse_liberty_file
from unicfm.utils import available_benchmarks, load_benchmark

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "models" / "critic.pt"
# Кэш выборки: повторный прогон не пересчитывает точный STA.
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "models" / "cache"

# Эпох по умолчанию; обоснование длины прогона — в README.
DEFAULT_EPOCHS = 150
DEFAULT_WORKERS = max(1, min(os.cpu_count() or 1, 8))

# Стандартный режим обучения: все три размещения и включённая трассировка.
DEFAULT_TRAIN_PLACEMENT_MODES: Tuple[str, ...] = ("flat", "random", "clustered")
DEFAULT_CONGESTION_ALPHA = 0.1

# Порог средней абсолютной ошибки головы TNS, нс/endpoint: у выполненных схем
# TNS = 0 (относительная ошибка не определена), сумма зависит от числа endpoints.
DEFAULT_MAX_TNS_ERROR = 0.05

# Сглаживание весов по умолчанию. Шаг Adam не ограничен клипом градиента, а
# задержка накапливается по уровням, поэтому контроль соседних эпох расходится
# на десятки процентов. EMA гасит эти колебания, а выбор эпохи идёт на
# сглаженных весах — то есть на тех же, что сохраняются.
DEFAULT_WEIGHT_EMA = 0.9

METRIC_LABELS = {"delay": "Delay, нс", "area": "Area, мкм2", "power": "Power, мВт"}
METRIC_UNITS = {"delay": "нс", "area": "мкм2", "power": "мВт"}

# Интервалы среднего размера ячеек для разбивки ошибки.
SIZE_BUCKETS: Tuple[Tuple[float, float], ...] = ((0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.0))

# Модель «схема + размеры + размещение (N, 4) -> метрики».
Predictor = Callable[[CircuitGraph, np.ndarray, np.ndarray], Dict[str, float]]

BASELINE_LABELS = {"mean": "Среднее по схеме", "linear": "Линейная по размеру"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Обучение критика UniCFM")
    parser.add_argument(
        "--benchmarks",
        nargs="*",
        default=None,
        help=f"Схемы для обучения (по умолчанию все: {', '.join(available_benchmarks()) or 'нет'})",
    )
    parser.add_argument(
        "--library",
        nargs="*",
        default=None,
        help=(
            "Liberty-файлы библиотек ячеек (подмножество: area, pin capacitance, "
            "cell_rise/cell_fall, setup/hold). Несколько файлов раздаются схемам по "
            "кругу в порядке --benchmarks: так одна библиотека может целиком уйти в "
            "контроль (--holdout-library). Без флага — синтетическая библиотека проекта"
        ),
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help=(
            "Веса первой ступени: обучение продолжается с них, а не с нуля "
            "(двухступенчатый режим «аналитика -> измеренные данные P&R»)"
        ),
    )
    parser.add_argument(
        "--measured",
        nargs="*",
        default=None,
        help=(
            "JSON с измеренными целями реального P&R (второй этап). Сэмплы "
            "добавляются к выборке аналитики с источником из файла и в кэш не пишутся"
        ),
    )
    parser.add_argument(
        "--source-weights",
        nargs="*",
        default=None,
        help=(
            "Веса источников целей в виде имя=значение (например, "
            "analytic=1.0 measured=5.0). Веса нормируются на средний вес обучающих "
            "сэмплов, поэтому меняют только соотношение. Без флага все источники равны"
        ),
    )
    parser.add_argument("--samples-per-graph", type=int, default=64, help="Случайных наборов размеров на схему")
    parser.add_argument(
        "--edge-samples-per-graph",
        type=int,
        default=DEFAULT_EDGE_SAMPLES,
        help=(
            "Случайных наборов в полосе у границ размера (0.5-1.4 и 3.1-4.0) на схему. "
            "Равномерные наборы дают средний размер ≈ 2.25, поэтому без них края "
            "области поиска покрыты только однородными масштабами"
        ),
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Эпох обучения")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Шаг AdamW")
    parser.add_argument("--batch-size", type=int, default=32, help="Размер мини-батча")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Доля контрольной выборки")
    parser.add_argument(
        "--holdout-circuit",
        default=None,
        help=(
            "Схема, которая целиком уходит в контроль: проверка переноса на "
            "незнакомую топологию. Доля --test-fraction тогда не используется"
        ),
    )
    parser.add_argument(
        "--placement-modes",
        nargs="*",
        default=list(DEFAULT_TRAIN_PLACEMENT_MODES),
        help=(
            "Режимы размещения для выборки (по умолчанию "
            f"{', '.join(DEFAULT_TRAIN_PLACEMENT_MODES)}). Доступны: "
            f"{', '.join(PLACEMENT_MODES)}. Режимы чередуются между сэмплами, "
            "поэтому каждый покрывает весь диапазон размеров"
        ),
    )
    parser.add_argument(
        "--holdout-placement",
        default=None,
        help=(
            "Режим размещения, который целиком уходит в контроль: проверка переноса "
            "на незнакомую геометрию. Требует, чтобы режим был в --placement-modes"
        ),
    )
    parser.add_argument(
        "--holdout-library",
        default=None,
        help=(
            "Имя библиотеки (имя Liberty-файла без расширения), чьи схемы целиком "
            "уходят в контроль: проверка переноса на незнакомую библиотеку ячеек. "
            "Требует, чтобы библиотека была в --library и получила хотя бы одну схему; "
            "взаимоисключающ с --holdout-circuit и --holdout-placement"
        ),
    )
    parser.add_argument(
        "--congestion-alpha",
        type=float,
        default=DEFAULT_CONGESTION_ALPHA,
        help=(
            "Detour от загруженности трассировки: L_eff = L * (1 + alpha * congestion). "
            f"По умолчанию {DEFAULT_CONGESTION_ALPHA}; 0 — трассировка выключена. "
            "Имеет смысл только с ненулевыми --placement-modes"
        ),
    )
    parser.add_argument(
        "--placement-scales",
        nargs="*",
        type=float,
        default=None,
        help=(
            "Масштабы стороны die (целевая плотность) — аналог однородных масштабов "
            f"размеров. По умолчанию 1.0. Края для покрытия: {PLACEMENT_DIE_SCALES}. "
            "Каждый режим размещения покрывает все масштабы"
        ),
    )
    parser.add_argument(
        "--legalize-placement",
        action="store_true",
        help="Легализовать размещения: снап в сайты/ряды и упаковка без перекрытий",
    )
    parser.add_argument(
        "--wire-length-model",
        choices=list(WIRE_LENGTH_MODELS),
        default="hpwl",
        help=(
            "Модель длины цепи: hpwl — полупериметр bbox; steiner — оценка Штейнера "
            "(точна для ≤3 пинов, MST сверху для ≥4). Влияет на цели и признак критика"
        ),
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.15,
        help="Доля обучающей части для выбора лучшей эпохи (0 — отключить)",
    )
    parser.add_argument(
        "--weight-ema",
        type=float,
        default=DEFAULT_WEIGHT_EMA,
        help=(
            "Сглаживание весов EMA: контроль и выбор лучшей эпохи идут на "
            f"сглаженных весах (по умолчанию {DEFAULT_WEIGHT_EMA}, 0 — выключить). "
            "Гасит колебания контроля между соседними эпохами: шаг Adam не ограничен "
            "клипом градиента, а задержка накапливается по уровням"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Зерно выборки, перемешивания и инициализации весов",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Куда сохранить веса")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Устройство обучения (cpu или cuda). На CPU быстрее: обход идёт по уровням, а не по вентилям",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Процессов для точного STA при сборке выборки (1 — последовательно)",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help="Каталог кэша выборки; готовый кэш переиспользуется",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Не читать и не писать кэш выборки"
    )
    parser.add_argument(
        "--max-mape", type=float, default=0.15, help="Порог средней относительной ошибки (0.15 = 15 %%)"
    )
    parser.add_argument(
        "--max-worst",
        type=float,
        default=0.30,
        help="Порог худшей относительной ошибки (0.30 = 30 %%). Средняя ошибка его не заменяет",
    )
    parser.add_argument(
        "--max-tns-error",
        type=float,
        default=DEFAULT_MAX_TNS_ERROR,
        help=(
            "Порог средней абсолютной ошибки головы TNS в нс на один endpoint "
            f"(по умолчанию {DEFAULT_MAX_TNS_ERROR}). Относительная ошибка не годится: "
            "у выполненных схем TNS равен нулю"
        ),
    )
    parser.add_argument(
        "--no-strict",
        dest="strict",
        action="store_false",
        help=(
            "Не возвращать код 1, если пороги точности не достигнуты: по умолчанию "
            "пороги обязательны, флаг нужен для смоук-прогонов"
        ),
    )
    parser.add_argument("--quiet", action="store_true", help="Не печатать прогресс по эпохам")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Полный отчёт: baseline, разбивки по схемам/размерам, худшие предсказания",
    )
    return parser


def measure_sample(sample: CriticSample) -> Dict[str, float]:
    """Точные метрики сэмпла с его собственным размещением."""
    apply_sample_placement(sample.graph, sample.placement)
    return measure(sample.graph, sample.sizes)


def parse_source_weights(values: Optional[Sequence[str]]) -> Optional[Dict[str, float]]:
    """Разобрать ``имя=значение`` в таблицу весов источников целей."""
    if not values:
        return None
    weights: Dict[str, float] = {}
    for item in values:
        name, separator, raw = str(item).partition("=")
        if not separator or not name.strip():
            raise ValueError(f"--source-weights: ожидалось имя=значение, получено {item!r}")
        try:
            weights[name.strip()] = float(raw)
        except ValueError:
            raise ValueError(f"--source-weights: вес {raw!r} не число") from None
    return weights


def count_sources(samples: Sequence[CriticSample]) -> Dict[str, int]:
    """Сколько сэмплов дал каждый источник целей (аналитика, измеренные данные)."""
    counts: Dict[str, int] = {}
    for sample in samples:
        counts[sample.source] = counts.get(sample.source, 0) + 1
    return counts


def load_libraries(paths: Sequence[str]) -> List[CellLibrary]:
    """Прочитать Liberty-файлы библиотек; имена (стемы файлов) должны различаться.

    Имя библиотеки — часть выборки: по нему работает holdout, поэтому два файла
    с одинаковым стемом сделали бы разбиение неоднозначным.
    """
    libraries: List[CellLibrary] = []
    for path in paths:
        library = parse_liberty_file(path)
        if any(existing.name == library.name for existing in libraries):
            raise ValueError(
                f"Две библиотеки с именем {library.name!r}: переименуйте файл, "
                "иначе --holdout-library не сможет выбрать одну из них"
            )
        libraries.append(library)
        print(
            f"Библиотека ячеек: {path} -> {library.name}, "
            f"{len(library.cells)} ячеек, хеш {library.hash[:12]}"
        )
    return libraries


def assign_libraries(
    graphs: Sequence[CircuitGraph], libraries: Sequence[CellLibrary]
) -> None:
    """Раздать библиотеки схемам по кругу: у каждой библиотеки свои схемы.

    Раздача, а не одна библиотека на прогон, нужна для проверки переноса: часть
    схем считается по одной библиотеке, часть — по другой, и контроль по
    библиотеке показывает качество на незнакомых ячейках.
    """
    if not libraries:
        return
    if len(libraries) > len(graphs):
        raise ValueError(
            f"Библиотек ({len(libraries)}) больше, чем схем ({len(graphs)}): "
            "каждая библиотека должна получить хотя бы одну схему"
        )
    for index, graph in enumerate(graphs):
        graph.library = libraries[index % len(libraries)]


def describe_libraries(graphs: Sequence[CircuitGraph]) -> List[Dict[str, Any]]:
    """Библиотеки прогона: имя, хеш и схемы, цели которых по ней посчитаны."""
    described: Dict[str, Dict[str, Any]] = {}
    for graph in graphs:
        entry = described.setdefault(
            graph.library.name,
            {"name": graph.library.name, "hash": graph.library.hash, "circuits": []},
        )
        entry["circuits"].append(graph.name)
    return list(described.values())


def collect_errors(predict: Predictor, samples: Sequence[CriticSample]) -> List[Dict[str, Any]]:
    """Относительные ошибки по каждому контрольному примеру."""
    records: List[Dict[str, Any]] = []
    for sample in samples:
        predicted = predict(sample.graph, sample.sizes, sample.placement)
        errors = {
            name: abs(predicted[name] - float(sample.targets[name]))
            / max(abs(float(sample.targets[name])), 1e-9)
            for name in METRIC_NAMES
        }
        records.append(
            {
                "circuit": sample.graph.name,
                "placement": sample.placement_mode,
                "mean_size": float(np.mean(sample.sizes)),
                "predicted": predicted,
                "targets": {name: float(sample.targets[name]) for name in METRIC_NAMES},
                "errors": errors,
            }
        )
    return records


def collect_tns_errors(model: Critic, samples: Sequence[CriticSample]) -> List[float]:
    """Абсолютная ошибка головы TNS на один endpoint, нс.

    Эталон — TNS из плотной цели и требуемых времён endpoints (как в точном STA).
    """
    errors: List[float] = []
    for sample in samples:
        arrivals = np.asarray(sample.endpoint_arrivals, dtype=float)
        required = np.asarray(sample.endpoint_required, dtype=float)
        if arrivals.size == 0 or arrivals.shape != required.shape:
            continue
        exact_tns = tns_wns_from_arrivals(arrivals, required)["tns"]
        predicted = model.predict_tns(sample.graph, sample.sizes, sample.placement)
        errors.append(abs(float(predicted) - float(exact_tns)) / float(arrivals.size))
    return errors


def summarize(records: Sequence[Dict[str, Any]]) -> Dict[str, Tuple[float, float]]:
    """Средняя и худшая относительная ошибка по каждой метрике."""
    return {
        name: (
            float(np.mean([record["errors"][name] for record in records])),
            float(np.max([record["errors"][name] for record in records])),
        )
        for name in METRIC_NAMES
    }


def weighted_absolute_error(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """WAPE — доля суммарной абсолютной ошибки в суммарной величине метрики."""
    totals: Dict[str, float] = {}
    for name in METRIC_NAMES:
        error_sum = sum(
            abs(record["predicted"][name] - record["targets"][name]) for record in records
        )
        value_sum = sum(abs(record["targets"][name]) for record in records)
        totals[name] = error_sum / value_sum if value_sum else 0.0
    return totals


def _group_targets(samples: Sequence[CriticSample]) -> Dict[str, List[Dict[str, float]]]:
    """Сгруппировать цели по схемам — обе baseline учатся отдельно на каждой."""
    groups: Dict[str, List[Dict[str, float]]] = {}
    for sample in samples:
        groups.setdefault(sample.graph.name, []).append(
            {name: float(sample.targets[name]) for name in METRIC_NAMES}
        )
    return groups


def fit_mean_baseline(train: Sequence[CriticSample]) -> Predictor:
    """Baseline «среднее по схеме»: нижняя граница качества."""
    groups = _group_targets(train)
    pooled = [target for items in groups.values() for target in items]
    fallback = {name: float(np.mean([target[name] for target in pooled])) for name in METRIC_NAMES}
    means = {
        circuit: {name: float(np.mean([target[name] for target in items])) for name in METRIC_NAMES}
        for circuit, items in groups.items()
    }

    def predict(graph: CircuitGraph, sizes: np.ndarray, placement: np.ndarray) -> Dict[str, float]:
        return dict(means.get(graph.name, fallback))

    return predict


def fit_linear_baseline(train: Sequence[CriticSample]) -> Predictor:
    """Baseline «линейная регрессия метрик на средний размер ячеек»."""
    groups: Dict[str, List[CriticSample]] = {}
    for sample in train:
        groups.setdefault(sample.graph.name, []).append(sample)

    fallback = fit_mean_baseline(train)
    coefficients: Dict[str, np.ndarray] = {}
    for circuit, items in groups.items():
        mean_sizes = np.array([float(np.mean(sample.sizes)) for sample in items], dtype=float)
        targets = np.array(
            [[float(sample.targets[name]) for name in METRIC_NAMES] for sample in items], dtype=float
        )
        # Вырожденная регрессия (нет разброса размеров) заменяется средним.
        if len(items) < 2 or float(np.std(mean_sizes)) < 1e-9:
            continue
        coefficients[circuit] = np.array(
            [np.polyfit(mean_sizes, targets[:, index], 1) for index in range(len(METRIC_NAMES))]
        )

    def predict(graph: CircuitGraph, sizes: np.ndarray, placement: np.ndarray) -> Dict[str, float]:
        fitted = coefficients.get(graph.name)
        if fitted is None:
            return fallback(graph, sizes, placement)
        mean_size = float(np.mean(np.asarray(sizes, dtype=float)))
        values = fitted[:, 0] * mean_size + fitted[:, 1]
        return {name: float(values[index]) for index, name in enumerate(METRIC_NAMES)}

    return predict


def print_baseline_comparison(
    critic_errors: Dict[str, Tuple[float, float]],
    baseline_errors: Dict[str, Dict[str, Tuple[float, float]]],
    analytic_prior: bool = False,
) -> None:
    """Сравнить критика с baseline по средней относительной ошибке.

    При аналитических целях area/power воспроизводятся физическим prior голов
    (лог-поправка ≈ 0), поэтому из вердикта они исключаются: нулевая ошибка —
    воспроизведение формулы цели, а не результат обучения.
    """
    print()
    print("Сравнение с baseline, MAPE, %:")
    print(f"{'Модель':<24}{'Delay':>10}{'Area':>10}{'Power':>10}")
    print("-" * 54)
    rows = [("Критик", critic_errors)]
    rows += [(BASELINE_LABELS[key], value) for key, value in baseline_errors.items()]
    for label, metrics in rows:
        cells = "".join(f"{metrics[name][0] * 100:>10.2f}" for name in METRIC_NAMES)
        print(f"{label:<24}{cells}")

    compared = [
        name
        for name in METRIC_NAMES
        if not (analytic_prior and name in ("area", "power"))
    ]
    better: List[str] = []
    worse: List[str] = []
    for name in compared:
        critic_mape = critic_errors[name][0]
        best_baseline = min(metrics[name][0] for metrics in baseline_errors.values())
        if critic_mape < best_baseline:
            better.append(f"{name}: лучше на {(best_baseline - critic_mape) * 100:.2f} п.п.")
        else:
            worse.append(f"{name}: хуже на {(critic_mape - best_baseline) * 100:.2f} п.п.")

    print()
    if analytic_prior:
        print(
            "Area/power: цели — точная аналитика, головы воспроизводят её физическим\n"
            "  prior (лог-поправка ≈ 0); сравнение с baseline по ним не показательно."
        )
    if not worse:
        print("Диагноз: критик обходит обе baseline по всем сравниваемым метрикам.")
    elif not better:
        print("Диагноз: критик не лучше baseline ни по одной сравниваемой метрике.")
    else:
        print("Диагноз: результат смешанный, критик обходит baseline лишь частично.")
    for item in better + worse:
        print(f"  {item}")


def mean_by_circuit(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Средняя относительная ошибка по каждой схеме — видно, ломается ли одна из них."""
    groups: Dict[str, List[Dict[str, float]]] = {}
    for record in records:
        groups.setdefault(record["circuit"], []).append(record["errors"])
    return {
        circuit: {
            name: float(np.mean([errors[name] for errors in items])) for name in METRIC_NAMES
        }
        for circuit, items in groups.items()
    }


def mean_by_placement(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Средняя относительная ошибка по режиму размещения."""
    groups: Dict[str, List[Dict[str, float]]] = {}
    for record in records:
        groups.setdefault(record["placement"], []).append(record["errors"])
    return {
        mode: {
            name: float(np.mean([errors[name] for errors in items])) for name in METRIC_NAMES
        }
        for mode, items in groups.items()
    }


def bucket_label(value: float) -> str:
    """Название интервала среднего размера, в который попало значение."""
    for index, (low, high) in enumerate(SIZE_BUCKETS):
        is_last = index == len(SIZE_BUCKETS) - 1
        if low <= value < high or (is_last and value == high):
            return f"{low:.1f}-{high:.1f}"
    return "вне границ"


def mean_by_size_bucket(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Средняя ошибка в зависимости от среднего размера ячеек."""
    groups: Dict[str, List[Dict[str, float]]] = {}
    for record in records:
        groups.setdefault(bucket_label(record["mean_size"]), []).append(record["errors"])
    labels = [f"{low:.1f}-{high:.1f}" for low, high in SIZE_BUCKETS]
    return {
        label: {name: float(np.mean([errors[name] for errors in groups[label]])) for name in METRIC_NAMES}
        for label in labels
        if label in groups
    }


def worst_examples(
    records: Sequence[Dict[str, Any]], metric: str = "delay", count: int = 5
) -> List[Dict[str, Any]]:
    """Самые неудачные предсказания по выбранной метрике."""
    return sorted(records, key=lambda record: record["errors"][metric], reverse=True)[:count]


def print_worst_predictions(records: Sequence[Dict[str, Any]], count: int = 5) -> None:
    """Худшие предсказания по каждой метрике отдельно."""
    for name in METRIC_NAMES:
        unit = METRIC_UNITS[name]
        print()
        print(f"Худшие предсказания {name}:")
        print(
            f"{'Схема':<10}{'Ср. размер':>12}"
            f"{'Факт, ' + unit:>16}{'Прогноз, ' + unit:>18}{'Ошибка, %':>12}"
        )
        print("-" * 68)
        for record in worst_examples(records, metric=name, count=count):
            print(
                f"{record['circuit']:<10}{record['mean_size']:>12.2f}"
                f"{record['targets'][name]:>16.4f}{record['predicted'][name]:>18.4f}"
                f"{record['errors'][name] * 100:>12.1f}"
            )


def time_per_call(
    function: Callable[[CriticSample], object], samples: Sequence[CriticSample], repeats: int = 3
) -> float:
    """Среднее время одного вызова в миллисекундах (лучший из повторов)."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for sample in samples:
            function(sample)
        best = min(best, time.perf_counter() - start)
    return best / max(1, len(samples)) * 1000.0


# Интервалы по числу ячеек для разбивки скорости.
SPEED_BUCKETS: Tuple[Tuple[int, int, str], ...] = (
    (0, 200, "< 200"),
    (200, 2000, "200-2k"),
    (2000, 10000, "2k-10k"),
    (10000, 10**9, "> 10k"),
)


def print_speed_breakdown(
    samples: Sequence[CriticSample],
    critic: Predictor,
    repeats: int = 2,
) -> None:
    """Скорость STA и критика по группам схем (справочно, не критерий приёмки)."""
    print()
    print("Скорость по размеру схемы, мс на вызов:")
    print(f"{'Ячеек':<12}{'Примеров':>10}{'STA':>10}{'Критик':>10}{'STA/критик':>12}")
    print("-" * 54)
    for low, high, label in SPEED_BUCKETS:
        group = [sample for sample in samples if low <= sample.graph.num_gates < high]
        if not group:
            continue
        sta_ms = time_per_call(measure_sample, group, repeats)
        critic_ms = time_per_call(
            lambda sample: critic(sample.graph, sample.sizes, sample.placement), group, repeats
        )
        ratio = sta_ms / critic_ms if critic_ms else float("inf")
        print(
            f"{label:<12}{len(group):>10}{sta_ms:>10.2f}{critic_ms:>10.2f}{ratio:>12.2f}"
        )


def print_breakdown(records: Sequence[Dict[str, Any]]) -> None:
    """Разбивки ошибки: по схемам, по размещению, по среднему размеру и худшие случаи."""
    print()
    print("MAPE по схемам, %:")
    print(f"{'Схема':<12}{'Delay':>10}{'Area':>10}{'Power':>10}")
    print("-" * 42)
    for circuit, metrics in mean_by_circuit(records).items():
        print(
            f"{circuit:<12}{metrics['delay'] * 100:>10.2f}"
            f"{metrics['area'] * 100:>10.2f}{metrics['power'] * 100:>10.2f}"
        )

    placement_metrics = mean_by_placement(records)
    if len(placement_metrics) > 1:
        print()
        print("MAPE по режиму размещения, %:")
        print(f"{'Режим':<12}{'Delay':>10}{'Area':>10}{'Power':>10}")
        print("-" * 42)
        for mode, metrics in placement_metrics.items():
            print(
                f"{mode:<12}{metrics['delay'] * 100:>10.2f}"
                f"{metrics['area'] * 100:>10.2f}{metrics['power'] * 100:>10.2f}"
            )

    print()
    print("MAPE по среднему размеру ячеек, %:")
    print(f"{'Интервал':<12}{'Delay':>10}{'Area':>10}{'Power':>10}")
    print("-" * 42)
    for label, metrics in mean_by_size_bucket(records).items():
        print(
            f"{label:<12}{metrics['delay'] * 100:>10.2f}"
            f"{metrics['area'] * 100:>10.2f}{metrics['power'] * 100:>10.2f}"
        )

    print_worst_predictions(records)


def print_report(
    names: Sequence[str],
    train_size: int,
    test_size: int,
    samples_per_graph: int,
    epochs: int,
    losses: Sequence[float],
    validation_losses: Sequence[float],
    best_epoch: int,
    errors: Dict[str, Tuple[float, float]],
    wape: Dict[str, float],
    records: Sequence[Dict[str, Any]],
    baseline_errors: Dict[str, Dict[str, Tuple[float, float]]],
    sta_ms: float,
    critic_ms: float,
    max_mape: float,
    max_worst: float,
    tns_errors: Sequence[float],
    max_tns_error: float,
    output: Path,
    holdout_circuit: Optional[str] = None,
    placement_modes: Sequence[str] = DEFAULT_TRAIN_PLACEMENT_MODES,
    holdout_placement: Optional[str] = None,
    holdout_library: Optional[str] = None,
    libraries: Sequence[str] = (),
    best_validation: Optional[float] = None,
    validation_mape: Optional[Mapping[str, float]] = None,
    validation_breakdown: Optional[Mapping[str, float]] = None,
    weight_ema: float = 0.0,
    analytic_prior: bool = False,
    verbose: bool = False,
) -> bool:
    print()
    print(f"Схемы: {', '.join(names)}")
    if libraries:
        print(f"Библиотеки ячеек: {', '.join(libraries)}")
    print(f"Режимы размещения: {', '.join(placement_modes)}")
    if holdout_circuit:
        print(f"Разбиение: {holdout_circuit} целиком в контроле — перенос на незнакомую топологию.")
    if holdout_placement:
        print(
            f"Разбиение: размещение '{holdout_placement}' целиком в контроле — "
            "перенос на незнакомую геометрию."
        )
    if holdout_library:
        print(
            f"Разбиение: библиотека '{holdout_library}' целиком в контроле — "
            "перенос на незнакомую библиотеку ячеек."
        )
    print(
        f"Выборка: {train_size} обучение / {test_size} контроль"
        f" (по {samples_per_graph} случайных наборов на схему плюс однородные масштабы)"
    )
    if losses:
        # Печатаются минимум и сглаженный хвост: последняя эпоха шумная.
        tail = list(losses)[-min(10, len(losses)) :]
        print(
            f"Обучение: {epochs} эпох, относительная RMS-ошибка "
            f"{relative_rmse_percent(losses[0]):.3f} % -> "
            f"{relative_rmse_percent(losses[-1]):.3f} %"
        )
        print(
            f"  минимум {relative_rmse_percent(min(losses)):.3f} %, "
            f"среднее последних {len(tail)} эпох"
            f" {relative_rmse_percent(sum(tail) / len(tail)):.3f} %"
        )
    if validation_losses:
        # Число берётся с той эпохи, чьи веса сохранены: минимум истории и
        # best_epoch — разные эпохи, если критерий выбора не равен лоссу.
        chosen_loss = min(validation_losses)
        if best_validation is not None:
            chosen_loss = best_validation
        elif 0 < best_epoch <= len(validation_losses):
            chosen_loss = validation_losses[best_epoch - 1]
        print(
            f"  внутренний контроль {relative_rmse_percent(chosen_loss):.3f} %"
            f" на эпохе {best_epoch} — веса взяты с неё"
        )
        if validation_mape:
            print(
                "  критерий выбора эпохи: худшая MAPE контроля"
                f" {max(validation_mape.values()) * 100:.2f} %"
            )
        if validation_breakdown:
            cells = ", ".join(
                f"{name} {value:.1f} %" for name, value in validation_breakdown.items()
            )
            print(f"  разложение контроля: {cells}")
        if weight_ema:
            print(f"  сглаживание весов: EMA {weight_ema:.2f}")
    print()
    print(f"{'Метрика':<14}{'MAPE, %':>10}{'Худшая, %':>12}{'WAPE, %':>10}")
    print("-" * 46)
    for name in METRIC_NAMES:
        mean_error, worst_error = errors[name]
        print(
            f"{METRIC_LABELS[name]:<14}{mean_error * 100:>10.2f}"
            f"{worst_error * 100:>12.2f}{wape[name] * 100:>10.2f}"
        )
    if analytic_prior:
        print(
            "Area/power на аналитических целях заданы физическим prior голов\n"
            "(лог-поправка ≈ 0): нулевая ошибка — воспроизведение аналитики,\n"
            "а не результат обучения; поправка учится только на измеренных целях P&R."
        )
    if verbose:
        print_baseline_comparison(errors, baseline_errors, analytic_prior=analytic_prior)
        print_breakdown(records)

    worst_mape = max(mean for mean, _ in errors.values())
    worst_single = max(worst for _, worst in errors.values())
    mean_ok = worst_mape <= max_mape
    worst_ok = worst_single <= max_worst
    # Порог TNS задан в нс на endpoint: относительная ошибка у выполненных схем
    # не определена (TNS = 0), а абсолютная сумма зависит от числа endpoints.
    mean_tns_error = float(np.mean(tns_errors)) if tns_errors else 0.0
    tns_ok = (not tns_errors) or mean_tns_error <= max_tns_error

    print()
    if tns_errors:
        print(
            f"Голова TNS: средняя ошибка {mean_tns_error:.4f} нс/endpoint, "
            f"худшая {float(np.max(tns_errors)):.4f} нс/endpoint "
            f"по {len(tns_errors)} примерам."
        )
    else:
        print("Голова TNS: не проверялась — у контрольных примеров нет endpoints.")

    print()
    print("Критерии точности:")
    print(
        f"  MAPE ≤ {max_mape * 100:.0f} %:          {'выполнен' if mean_ok else 'НЕ выполнен'}"
        f" (фактически {worst_mape * 100:.2f} %)"
    )
    print(
        f"  Худшая ошибка ≤ {max_worst * 100:.0f} %: {'выполнен' if worst_ok else 'НЕ выполнен'}"
        f" (фактически {worst_single * 100:.2f} %)"
    )
    if tns_errors:
        print(
            f"  Ошибка TNS ≤ {max_tns_error:.4f} нс/endpoint: "
            f"{'выполнен' if tns_ok else 'НЕ выполнен'}"
            f" (фактически {mean_tns_error:.4f} нс/endpoint)"
        )
    else:
        print("  Ошибка TNS: нет данных для проверки")
    print(f"  Итог: {'выполнен' if (mean_ok and worst_ok and tns_ok) else 'НЕ выполнен'}")

    speedup = sta_ms / critic_ms if critic_ms else float("inf")
    if critic_ms < sta_ms:
        ratio = f"критик быстрее в {speedup:.1f} раза"
    else:
        ratio = f"критик медленнее в {critic_ms / sta_ms:.1f} раза"
    print()
    print(f"Скорость (справочно): STA {sta_ms:.3f} мс, критик {critic_ms:.3f} мс — {ratio}.")

    print()
    print(f"Веса сохранены: {output}")
    return mean_ok and worst_ok and tns_ok


def print_progress(done: int, total: int, step: int = 500) -> None:
    """Печать прогресса сборки выборки: точный STA на крупных схемах долгий."""
    if done % step == 0 or done == total:
        print(f"  точный STA: {done}/{total}")


# ------------------------------------------------------------ паспорт обучения
#
# Паспорт рядом с весами фиксирует их происхождение: выборка, зерно, пороги, метрики.


def passport_path(output: Path) -> Path:
    """Паспорт рядом с весами: ``models/critic.pt`` -> ``models/critic.json``."""
    return output.with_suffix(".json")


def git_commit() -> Optional[str]:
    """Короткий хеш коммита прогона; ``None``, если git недоступен."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = completed.stdout.strip()
    return commit if completed.returncode == 0 and commit else None


def write_passport(output: Path, passport: Dict[str, Any]) -> Path:
    """Записать паспорт обучения рядом с весами и вернуть его путь."""
    path = passport_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(passport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        source_weights = parse_source_weights(args.source_weights)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    placement_modes = tuple(args.placement_modes or DEFAULT_TRAIN_PLACEMENT_MODES)
    placement_scales = tuple(args.placement_scales or (1.0,))
    smoothing = f"EMA {args.weight_ema}" if args.weight_ema else "выключено"

    print(
        f"Пайплайн: Critic, устройство {args.device}, "
        f"{args.epochs} эпох, {args.samples_per_graph} сэмплов на схему "
        f"(+{args.edge_samples_per_graph} краевых), seed={args.seed}, "
        f"{args.workers} процессов, режимы размещения: {', '.join(placement_modes)}, "
        f"масштабы die: {placement_scales}, легализация: {args.legalize_placement}, "
        f"модель длины: {args.wire_length_model}, "
        f"congestion alpha={args.congestion_alpha}, "
        f"сглаживание весов: {smoothing}, "
        f"кэш выборки: {'выключен' if args.no_cache else args.cache_dir}"
    )

    # Фиксация зерна PyTorch: --seed не управляет инициализацией весов сам по себе.
    torch.manual_seed(args.seed)

    names = list(args.benchmarks) if args.benchmarks else available_benchmarks()
    if not names:
        print("Не найдено ни одного .blif бенчмарка в benchmarks/", file=sys.stderr)
        return 1

    graphs = []
    try:
        libraries = load_libraries(args.library or ())
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    for name in names:
        graph, _resolved = load_benchmark(name)
        # Режим трассировки и модель длины задаются до сборки выборки: от них зависят цели.
        graph.congestion_alpha = float(args.congestion_alpha)
        graph.wire_length_model = args.wire_length_model
        graphs.append(graph)
    print(
        f"Загружено схем: {len(graphs)} "
        f"({sum(g.num_gates for g in graphs)} ячеек, {sum(g.num_edges for g in graphs)} связей)"
    )
    try:
        assign_libraries(graphs, libraries)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    for library in libraries:
        circuits = [graph.name for graph in graphs if graph.library.name == library.name]
        print(f"Библиотека {library.name}: схемы {', '.join(circuits)}")

    # Выборка собирается параллельно и кэшируется.
    graphs, dataset, from_cache = load_or_build_dataset(
        graphs,
        samples_per_graph=args.samples_per_graph,
        seed=args.seed,
        workers=args.workers,
        cache_dir=None if args.no_cache else args.cache_dir,
        edge_samples_per_graph=args.edge_samples_per_graph,
        placement_modes=placement_modes,
        placement_scales=placement_scales,
        legalize_placements=args.legalize_placement,
        progress=print_progress,
    )
    print(
        f"Выборка: {'из кэша' if from_cache else 'собрана'}, "
        f"{len(dataset)} сэмплов, {args.workers} процессов"
    )

    # Измеренные цели P&R добавляются после кэша: кэш аналитики переиспользуется.
    measured_samples: List[CriticSample] = []
    for path in args.measured or ():
        loaded = load_measured_samples(path, graphs)
        measured_samples.extend(loaded)
        print(f"Измеренные цели: {path} -> {len(loaded)} сэмплов")
    if measured_samples:
        dataset = list(dataset) + measured_samples
        print(
            f"Выборка с измеренными целями: {len(dataset)} сэмплов, "
            f"источники: {count_sources(dataset)}"
        )

    # Все цели аналитические: area/power воспроизводятся физическим prior голов,
    # и отчёт не должен выдавать это за результат обучения.
    analytic_prior = all(sample.source == "analytic" for sample in dataset)

    train, test = split_dataset(
        dataset,
        test_fraction=args.test_fraction,
        seed=args.seed,
        holdout_circuit=args.holdout_circuit,
        holdout_placement=args.holdout_placement,
        holdout_library=args.holdout_library,
    )

    model = Critic(device=args.device)
    if args.init_from:
        # Старт с весов первой ступени: схему признаков проверяет тот же load.
        model.load_state_dict(Critic.load(args.init_from).state_dict())
        print(f"Старт с весов первой ступени: {args.init_from}")
    print(f"Модель: {type(model).__name__}, устройство {model.device}")
    losses = model.fit(
        train,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        verbose=not args.quiet,
        validation_fraction=args.validation_fraction,
        source_weights=source_weights,
        weight_ema=args.weight_ema,
    )

    records = collect_errors(
        lambda graph, sizes, placement: model.predict(graph, sizes, placement), test
    )
    errors = summarize(records)
    wape = weighted_absolute_error(records)
    # Голова TNS проверяется отдельно: в METRIC_NAMES её нет.
    tns_errors = collect_tns_errors(model, test)

    # Baseline учатся на той же обучающей части и проверяются на той же контрольной.
    baseline_errors = {
        key: summarize(collect_errors(predict, test))
        for key, predict in (
            ("mean", fit_mean_baseline(train)),
            ("linear", fit_linear_baseline(train)),
        )
    }
    sta_ms = time_per_call(measure_sample, test)
    critic_ms = time_per_call(
        lambda sample: model.predict(sample.graph, sample.sizes, sample.placement), test
    )

    output = Path(args.output)
    model.save(output)

    # Разложение контроля берётся с той эпохи, чьи веса сохранены, а не с последней.
    best_index = model.best_epoch - 1 if model.best_epoch else -1
    best_mape = model.validation_mape[best_index] if model.validation_mape else None
    best_breakdown = (
        model.validation_breakdown[best_index] if model.validation_breakdown else None
    )

    passed = print_report(
        names=names,
        train_size=len(train),
        test_size=len(test),
        samples_per_graph=args.samples_per_graph,
        epochs=args.epochs,
        losses=losses,
        validation_losses=model.validation_losses,
        best_epoch=model.best_epoch,
        errors=errors,
        wape=wape,
        records=records,
        baseline_errors=baseline_errors,
        sta_ms=sta_ms,
        critic_ms=critic_ms,
        max_mape=args.max_mape,
        max_worst=args.max_worst,
        tns_errors=tns_errors,
        max_tns_error=args.max_tns_error,
        output=output,
        holdout_circuit=args.holdout_circuit,
        placement_modes=placement_modes,
        holdout_placement=args.holdout_placement,
        holdout_library=args.holdout_library,
        libraries=[library.name for library in libraries],
        best_validation=model.best_validation,
        validation_mape=best_mape,
        validation_breakdown=best_breakdown,
        weight_ema=args.weight_ema,
        analytic_prior=analytic_prior,
        verbose=args.verbose,
    )

    # Паспорт пишется всегда, даже если пороги не пройдены.
    described_libraries = describe_libraries(graphs)
    passport = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "model": type(model).__name__,
        "device": str(getattr(model, "device", "cpu")),
        "torch": torch.__version__,
        # Ключ library — первая библиотека, для прежних потребителей паспорта.
        "library": described_libraries[0],
        "libraries": described_libraries,
        # Схема признаков и порядок столбцов: load их сверяет.
        "feature_schema": FEATURE_SCHEMA,
        "physical_columns": list(PHYSICAL_COLUMNS),
        "seed": args.seed,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "samples_per_graph": args.samples_per_graph,
        "edge_samples_per_graph": args.edge_samples_per_graph,
        "test_fraction": args.test_fraction,
        "validation_fraction": args.validation_fraction,
        "holdout_circuit": args.holdout_circuit,
        "placement_modes": list(placement_modes),
        "placement_scales": list(placement_scales),
        "legalize_placements": bool(args.legalize_placement),
        "wire_length_model": args.wire_length_model,
        "holdout_placement": args.holdout_placement,
        "holdout_library": args.holdout_library,
        "congestion_alpha": float(args.congestion_alpha),
        "benchmarks": list(names),
        # Двухступенчатое обучение: стартовые веса, измеренные данные, веса источников.
        "init_from": args.init_from,
        "measured": list(args.measured or ()),
        "source_weights": source_weights,
        # Аналитические цели: area/power воспроизводятся prior голов, не обучением.
        "analytic_prior_metrics": ["area", "power"] if analytic_prior else [],
        "dataset": {
            "fingerprint": dataset_fingerprint(
                graphs,
                samples_per_graph=args.samples_per_graph,
                seed=args.seed,
                edge_samples_per_graph=args.edge_samples_per_graph,
                placement_modes=placement_modes,
                placement_scales=placement_scales,
                legalize_placements=args.legalize_placement,
            ),
            "samples": len(dataset),
            "train": len(train),
            "test": len(test),
            "from_cache": bool(from_cache),
            "sources": count_sources(dataset),
        },
        "best_epoch": model.best_epoch,
        # Внутренний контроль: критерий выбора, история и разложение по членам.
        # Без истории по логу нельзя понять, какой член лосса дал разброс.
        "validation": {
            "criterion": "worst_mape",
            "best_epoch": model.best_epoch,
            "best_loss": model.best_validation,
            "best_mape": model.best_mape,
            "weight_ema": float(args.weight_ema),
            "history": list(model.validation_losses),
            "mape": list(model.validation_mape),
            "breakdown": list(model.validation_breakdown),
        },
        "metrics": {
            name: {
                "mape": errors[name][0],
                "worst": errors[name][1],
                "wape": wape[name],
            }
            for name in METRIC_NAMES
        },
        "baselines": {
            key: {name: values[name][0] for name in METRIC_NAMES}
            for key, values in baseline_errors.items()
        },
        # Голова TNS: абсолютная ошибка, нс/endpoint.
        "tns": {
            "mean_abs_error": float(np.mean(tns_errors)) if tns_errors else None,
            "worst_abs_error": float(np.max(tns_errors)) if tns_errors else None,
            "samples": len(tns_errors),
            "unit": "ns/endpoint",
        },
        "speed": {"sta_ms": sta_ms, "critic_ms": critic_ms},
        "thresholds": {
            "max_mape": args.max_mape,
            "max_worst": args.max_worst,
            "max_tns_error": args.max_tns_error,
        },
        "passed": bool(passed),
    }
    print(f"Паспорт обучения: {write_passport(output, passport)}")

    if args.verbose:
        print_speed_breakdown(
            test, lambda graph, sizes, placement: model.predict(graph, sizes, placement)
        )

    return 0 if (passed or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
