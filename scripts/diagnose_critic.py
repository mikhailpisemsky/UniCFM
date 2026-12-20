#!/usr/bin/env python3
"""Диагностика ошибки критика на сохранённых весах: четыре проверки."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from unicfm.level1 import (
    DEFAULT_PLACEMENT_MODES,
    METRIC_NAMES,
    Critic,
    apply_sample_placement,
    load_or_build_dataset,
    split_dataset,
)
from unicfm.level2.differentiable_sta import DifferentiableSTA
from unicfm.level2.geometry import PLACEMENT_DIE_SCALES, PLACEMENT_MODES, WIRE_LENGTH_MODELS
from unicfm.level2.graph import CircuitGraph
from unicfm.utils import available_benchmarks, load_benchmark

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "critic.pt"
# Кэш общий с train_critic.py.
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "models" / "cache"

# Как в train_critic.py: та же выборка тем же числом процессов.
DEFAULT_WORKERS = max(1, min(os.cpu_count() or 1, 8))

METRIC_LABELS = {"delay": "Delay, нс", "area": "Area, мкм2", "power": "Power, мВт"}

# Признаки критического пути для регрессий проверки 4.
PATH_FEATURES: Tuple[str, ...] = (
    "mean_size",
    "path_min_size",
    "path_mean_size",
    "path_inv_size_sum",
)

FEATURE_LABELS = {
    "mean_size": "ср. размер",
    "path_min_size": "min по пути",
    "path_mean_size": "ср. по пути",
    "path_inv_size_sum": "Σ 1/s по пути",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Диагностика ошибки критика UniCFM")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Путь к весам критика")
    parser.add_argument(
        "--benchmarks", nargs="*", default=None, help="Схемы (по умолчанию все из benchmarks/)"
    )
    parser.add_argument(
        "--samples-per-graph",
        type=int,
        default=64,
        help="Наборов размеров на схему — должно совпадать с обучением",
    )
    parser.add_argument(
        "--test-fraction", type=float, default=0.2, help="Доля контрольной выборки, как при обучении"
    )
    parser.add_argument(
        "--holdout-circuit",
        default=None,
        help=(
            "Схема, целиком ушедшая в контроль при обучении. Должна совпадать с "
            "--holdout-circuit у train_critic.py, иначе контрольная часть другая"
        ),
    )
    parser.add_argument(
        "--placement-modes",
        nargs="*",
        default=None,
        help=(
            "Режимы размещения выборки — должны совпадать с --placement-modes у "
            f"train_critic.py, иначе выборка другая. Доступны: {', '.join(PLACEMENT_MODES)}"
        ),
    )
    parser.add_argument(
        "--holdout-placement",
        default=None,
        help=(
            "Режим размещения, целиком ушедший в контроль при обучении. Должен "
            "совпадать с --holdout-placement у train_critic.py"
        ),
    )
    parser.add_argument(
        "--congestion-alpha",
        type=float,
        default=0.0,
        help=(
            "Detour от загруженности трассировки. Должен совпадать с "
            "--congestion-alpha у train_critic.py, иначе цели и отпечаток кэша другие"
        ),
    )
    parser.add_argument(
        "--placement-scales",
        nargs="*",
        type=float,
        default=None,
        help=(
            "Масштабы стороны die — должны совпадать с --placement-scales у "
            f"train_critic.py. Края для покрытия: {PLACEMENT_DIE_SCALES}"
        ),
    )
    parser.add_argument(
        "--legalize-placement",
        action="store_true",
        help="Легализация размещений — должна совпадать с --legalize-placement у train_critic.py",
    )
    parser.add_argument(
        "--wire-length-model",
        choices=list(WIRE_LENGTH_MODELS),
        default="hpwl",
        help="Модель длины цепи — должна совпадать с --wire-length-model у train_critic.py",
    )
    parser.add_argument("--seed", type=int, default=0, help="Зерно генератора и разбиения")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Процессов для точного STA при сборке выборки (1 — последовательно)",
    )
    parser.add_argument(
        "--cache-dir", default=str(DEFAULT_CACHE_DIR), help="Каталог кэша выборки"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Не читать и не писать кэш выборки"
    )
    return parser


# --------------------------------------------------------------------- выборка


def base_records(samples: Sequence[Any]) -> List[Dict[str, Any]]:
    """Записи без предсказаний: схема, размеры, цели, размещение (для регрессий проверки 4)."""
    return [
        {
            "circuit": sample.graph.name,
            "graph": sample.graph,
            "sizes": np.asarray(sample.sizes, dtype=float),
            "placement": np.asarray(sample.placement, dtype=float),
            "placement_mode": sample.placement_mode,
            **{f"target_{name}": float(sample.targets[name]) for name in METRIC_NAMES},
        }
        for sample in samples
    ]


def collect_records(
    model: Critic, samples: Sequence[Any]
) -> List[Dict[str, Any]]:
    """Предсказание, цель, относительная и знаковая ошибки; размещение передаётся явно."""
    records: List[Dict[str, Any]] = []
    for sample in samples:
        placement = np.asarray(sample.placement, dtype=float)
        predicted = model.predict(sample.graph, sample.sizes, placement)
        record: Dict[str, Any] = {
            "circuit": sample.graph.name,
            "graph": sample.graph,
            "sizes": np.asarray(sample.sizes, dtype=float),
            "placement": placement,
            "placement_mode": sample.placement_mode,
        }
        for name in METRIC_NAMES:
            target = float(sample.targets[name])
            value = float(predicted[name])
            scale = max(abs(target), 1e-9)
            record[f"pred_{name}"] = value
            record[f"target_{name}"] = target
            record[f"error_{name}"] = abs(value - target) / scale
            record[f"signed_{name}"] = (value - target) / scale
        records.append(record)
    return records


def add_path_features(records: Sequence[Dict[str, Any]]) -> None:
    """Признаки критического пути из точного STA при размещении сэмпла."""
    sta_by_graph: Dict[int, DifferentiableSTA] = {}
    for record in records:
        graph: CircuitGraph = record["graph"]
        sta = sta_by_graph.get(id(graph))
        if sta is None:
            sta = DifferentiableSTA(graph)
            sta_by_graph[id(graph)] = sta

        apply_sample_placement(graph, record["placement"])
        sta.set_sizes(record["sizes"])
        path = sta.critical_path()
        logic = [gate_id for gate_id in path if not graph.gates[gate_id].is_primary_input]
        sizes = record["sizes"]

        record["mean_size"] = float(sizes.mean())
        record["path_depth"] = float(len(logic))
        if logic:
            path_sizes = np.array([sizes[gate_id] for gate_id in logic], dtype=float)
            record["path_min_size"] = float(path_sizes.min())
            record["path_mean_size"] = float(path_sizes.mean())
            record["path_inv_size_sum"] = float((1.0 / path_sizes).sum())
        else:
            # Путь из одних входов возможен только на вырожденной схеме.
            record["path_min_size"] = 0.0
            record["path_mean_size"] = 0.0
            record["path_inv_size_sum"] = 0.0


# ------------------------------------------------------------------ статистика


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """Коэффициент корреляции Пирсона; NaN, если разброса нет."""
    left = np.asarray(x, dtype=float)
    right = np.asarray(y, dtype=float)
    if left.size < 2:
        return float("nan")
    left_std = float(left.std())
    right_std = float(right.std())
    if left_std < 1e-12 or right_std < 1e-12:
        return float("nan")
    return float(((left - left.mean()) * (right - right.mean())).mean() / (left_std * right_std))


def rankdata(values: Sequence[float]) -> np.ndarray:
    """Ранги со средним значением для совпадающих элементов."""
    array = np.asarray(values, dtype=float)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(array.size, dtype=float)
    ranks[order] = np.arange(1, array.size + 1, dtype=float)
    sorted_values = array[order]
    start = 0
    for index in range(1, array.size + 1):
        if index == array.size or sorted_values[index] != sorted_values[start]:
            if index - start > 1:
                ranks[order[start:index]] = (start + 1 + index) / 2.0
            start = index
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Ранговая корреляция — устойчива к тяжёлому хвосту относительных ошибок."""
    return pearson(rankdata(x), rankdata(y))


def circuit_names(records: Sequence[Dict[str, Any]]) -> List[str]:
    return sorted({record["circuit"] for record in records})


def subset(records: Sequence[Dict[str, Any]], circuit: str) -> List[Dict[str, Any]]:
    return [record for record in records if record["circuit"] == circuit]


def mape(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    return {
        name: float(np.mean([record[f"error_{name}"] for record in records]))
        for name in METRIC_NAMES
    }


# ------------------------------------------------------- 1. знаковая ошибка


def print_signed_bias(records: Sequence[Dict[str, Any]]) -> None:
    print()
    print("1. Знаковая ошибка: (прогноз - факт) / факт, %")
    print(
        f"{'Схема':<12}{'Delay':>10}{'Area':>10}{'Power':>10}"
        f"{'Занижено delay':>16}"
    )
    print("-" * 60)
    for circuit in circuit_names(records):
        group = subset(records, circuit)
        cells = ""
        for name in METRIC_NAMES:
            bias = float(np.mean([record[f"signed_{name}"] for record in group]))
            cells += f"{bias * 100:>10.2f}"
        underpredict = float(np.mean([record["signed_delay"] < 0 for record in group]))
        print(f"{circuit:<12}{cells}{underpredict * 100:>15.0f}%")

    delay_bias = [record["signed_delay"] for record in records]
    mean_bias = float(np.mean(delay_bias))
    print()
    if abs(mean_bias) > 0.02:
        direction = "занижает" if mean_bias < 0 else "завышает"
        print(f"По задержке модель систематически {direction} задержку: {mean_bias * 100:+.2f} %.")
        print("  Значит это не шум, а смещение — его нельзя убрать усреднением.")
    else:
        print(f"По задержке смещение близко к нулю: {mean_bias * 100:+.2f} %.")
        print("  Ошибка симметрична, и причина в разбросе, а не в сдвиге.")


# ---------------------------------------------------- 2. сжатие диапазона


def print_range_compression(records: Sequence[Dict[str, Any]]) -> None:
    print()
    print("2. Сжатие диапазона: std(прогноз) / std(факт) и наклон регрессии прогноз~факт")
    print(
        f"{'Схема':<12}{'Delay':>10}{'Area':>10}{'Power':>10}"
        f"{'Наклон delay':>15}"
    )
    print("-" * 60)
    for circuit in circuit_names(records):
        group = subset(records, circuit)
        cells = ""
        for name in METRIC_NAMES:
            predicted = np.array([record[f"pred_{name}"] for record in group])
            targets = np.array([record[f"target_{name}"] for record in group])
            target_std = float(targets.std())
            cells += f"{float(predicted.std()) / target_std:>10.2f}" if target_std > 1e-12 else f"{float('nan'):>10.2f}"

        predicted = np.array([record["pred_delay"] for record in group])
        targets = np.array([record["target_delay"] for record in group])
        variance = float(((targets - targets.mean()) ** 2).mean())
        slope = (
            float(((predicted - predicted.mean()) * (targets - targets.mean())).mean() / variance)
            if variance > 1e-12
            else float("nan")
        )
        print(f"{circuit:<12}{cells}{slope:>15.2f}")

    print()
    print("  Отношение и наклон заметно меньше 1 означают, что предсказания не")
    print("  воспроизводят разброс: верхний хвост задержки срезается.")


# ------------------------------------------- 3. связь с критическим путём


def print_path_correlation(records: Sequence[Dict[str, Any]]) -> None:
    print()
    print("3. Связь ошибки с критическим путём (корреляции по всем примерам)")
    print(f"{'Признак':<18}{'Delay: |err|':>14}{'Delay: signed':>15}{'Area: |err|':>14}")
    print("-" * 61)
    for feature in ("path_depth", "path_min_size", "path_mean_size", "path_inv_size_sum", "mean_size"):
        label = "глубина пути" if feature == "path_depth" else FEATURE_LABELS.get(feature, feature)
        values = [record[feature] for record in records]
        print(
            f"{label:<18}"
            f"{spearman(values, [record['error_delay'] for record in records]):>14.2f}"
            f"{spearman(values, [record['signed_delay'] for record in records]):>15.2f}"
            f"{spearman(values, [record['error_area'] for record in records]):>14.2f}"
        )

    print()
    print("MAPE задержки по глубине критического пути, %:")
    print(f"{'Глубина':<12}{'Примеров':>10}{'MAPE':>10}{'Факт, нс':>12}{'Прогноз, нс':>14}")
    print("-" * 58)
    for depth in sorted({record["path_depth"] for record in records}):
        group = [record for record in records if record["path_depth"] == depth]
        print(
            f"{depth:<12.0f}{len(group):>10}"
            f"{float(np.mean([record['error_delay'] for record in group])) * 100:>10.2f}"
            f"{float(np.mean([record['target_delay'] for record in group])):>12.4f}"
            f"{float(np.mean([record['pred_delay'] for record in group])):>14.4f}"
        )

    print()
    print("MAPE задержки по минимальному размеру ячейки на пути, %:")
    print(f"{'Интервал':<12}{'Примеров':>10}{'MAPE':>10}{'Факт, нс':>12}{'Прогноз, нс':>14}")
    print("-" * 58)
    values = np.array([record["path_min_size"] for record in records])
    edges = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    for index in range(len(edges) - 1):
        low, high = float(edges[index]), float(edges[index + 1])
        is_last = index == len(edges) - 2
        group = [
            record
            for record in records
            if (low <= record["path_min_size"] < high)
            or (is_last and record["path_min_size"] == high)
        ]
        if not group:
            continue
        print(
            f"{f'{low:.2f}-{high:.2f}':<12}{len(group):>10}"
            f"{float(np.mean([record['error_delay'] for record in group])) * 100:>10.2f}"
            f"{float(np.mean([record['target_delay'] for record in group])):>12.4f}"
            f"{float(np.mean([record['pred_delay'] for record in group])):>14.4f}"
        )


# ------------------------------------- 4. есть ли информация в размерах


def design_matrix(
    records: Sequence[Dict[str, Any]],
    features: Sequence[str],
    circuits: Sequence[str] | None = None,
) -> np.ndarray:
    """Матрица регрессии: константа, признаки, one-hot схем (без одного уровня)."""
    columns = [np.ones(len(records))]
    for feature in features:
        columns.append(np.array([record[feature] for record in records], dtype=float))
    if circuits is not None:
        for circuit in circuits[1:]:
            columns.append(
                np.array([1.0 if record["circuit"] == circuit else 0.0 for record in records])
            )
    return np.column_stack(columns)


def fit_least_squares(matrix: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """МНК с крошечной гребневой добавкой — только чтобы не вырождаться."""
    size = matrix.shape[1]
    regularizer = 1e-8 * np.eye(size)
    regularizer[0, 0] = 0.0
    return np.linalg.solve(matrix.T @ matrix + regularizer, matrix.T @ targets)


def regression_mape(
    train: Sequence[Dict[str, Any]],
    test: Sequence[Dict[str, Any]],
    features: Sequence[str],
    pooled: bool = False,
) -> Dict[str, float]:
    """MAPE модели, обученной на ``train`` и проверенной на ``test``."""
    circuits = circuit_names(train)
    groups: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    if pooled:
        groups.append(("*", list(train), list(test)))
    else:
        for circuit in circuits:
            groups.append((circuit, subset(train, circuit), subset(test, circuit)))

    errors: Dict[str, List[float]] = {name: [] for name in METRIC_NAMES}
    for _, train_group, test_group in groups:
        if not train_group or not test_group:
            continue
        one_hot = circuits if pooled else None
        matrix = design_matrix(train_group, features, one_hot)
        test_matrix = design_matrix(test_group, features, one_hot)
        for name in METRIC_NAMES:
            targets = np.array([record[f"target_{name}"] for record in train_group])
            predicted = test_matrix @ fit_least_squares(matrix, targets)
            for record, value in zip(test_group, predicted):
                target = record[f"target_{name}"]
                errors[name].append(abs(float(value) - target) / max(abs(target), 1e-9))

    return {name: float(np.mean(values)) if values else float("nan") for name, values in errors.items()}


def print_information_check(
    train: Sequence[Dict[str, Any]],
    test: Sequence[Dict[str, Any]],
    critic: Dict[str, float],
) -> None:
    print()
    print("4. Есть ли информация в размерах: MAPE регрессий на тех же данных, %")
    print(f"{'Модель':<34}{'Delay':>10}{'Area':>10}{'Power':>10}")
    print("-" * 64)

    rows: List[Tuple[str, Dict[str, float]]] = [
        ("Среднее по схеме", regression_mape(train, test, (), pooled=False)),
        ("Ср. размер", regression_mape(train, test, ("mean_size",), pooled=False)),
        ("Признаки пути (своя на схему)", regression_mape(train, test, PATH_FEATURES, pooled=False)),
        (
            "Признаки пути + схема (общая)",
            regression_mape(train, test, PATH_FEATURES, pooled=True),
        ),
        ("Критик (из отчёта)", critic),
    ]
    for label, metrics in rows:
        cells = "".join(f"{metrics[name] * 100:>10.2f}" for name in METRIC_NAMES)
        print(f"{label:<34}{cells}")

    baseline = rows[1][1]
    path_model = rows[2][1]
    print()
    gain = (baseline["delay"] - path_model["delay"]) * 100
    if gain > 0.5:
        print(f"  Признаки пути объясняют задержку лучше среднего размера на {gain:.2f} п.п.")
        print("  Значит сигнал в размерах есть, и его теряет сеть, а не данные.")
    else:
        print(f"  Признаки пути не лучше среднего размера ({gain:+.2f} п.п.).")
        print("  Значит выбранные признаки пути задержку не объясняют —")
        print("  стоит расширить набор признаков, а не менять только архитектуру.")


# ------------------------------------------------------------------- отчёт


def print_critic_summary(records: Sequence[Dict[str, Any]], model: Critic) -> Dict[str, float]:
    """Воспроизвести MAPE из отчёта обучения — проверка, что выборка та же."""
    errors = mape(records)
    print()
    print(f"Критик: обучен={model.is_trained}, контрольных примеров {len(records)}")
    print(f"{'Метрика':<14}{'MAPE, %':>10}")
    print("-" * 24)
    for name in METRIC_NAMES:
        print(f"{METRIC_LABELS[name]:<14}{errors[name] * 100:>10.2f}")
    print()
    print("  Сверьте с отчётом обучения: числа должны совпасть, иначе разбиение другое.")
    return errors


def print_progress(done: int, total: int, step: int = 500) -> None:
    """Печать прогресса сборки выборки: точный STA на крупных схемах долгий."""
    if done % step == 0 or done == total:
        print(f"  точный STA: {done}/{total}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    placement_modes = tuple(args.placement_modes or DEFAULT_PLACEMENT_MODES)
    placement_scales = tuple(args.placement_scales or (1.0,))

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"Не найдены веса: {model_path}", file=sys.stderr)
        print("Сначала обучите модель: python scripts/train_critic.py", file=sys.stderr)
        return 1

    names = list(args.benchmarks) if args.benchmarks else available_benchmarks()
    if not names:
        print("Не найдено ни одного .blif бенчмарка в benchmarks/", file=sys.stderr)
        return 1

    graphs: List[CircuitGraph] = []
    for name in names:
        graph, resolved = load_benchmark(name)
        # Те же режим трассировки и модель длины, что при обучении: иначе выборка другая.
        graph.congestion_alpha = float(args.congestion_alpha)
        graph.wire_length_model = args.wire_length_model
        graphs.append(graph)
        print(f"Загружена схема {resolved}: {graph.num_gates} ячеек, {graph.num_edges} связей")

    # То же зерно и доли, что при обучении: иначе контрольная часть другая.
    graphs, dataset, from_cache = load_or_build_dataset(
        graphs,
        samples_per_graph=args.samples_per_graph,
        seed=args.seed,
        workers=args.workers,
        cache_dir=None if args.no_cache else args.cache_dir,
        placement_modes=placement_modes,
        placement_scales=placement_scales,
        legalize_placements=args.legalize_placement,
        progress=print_progress,
    )
    print(
        f"Выборка: {'из кэша' if from_cache else 'собрана'}, {len(dataset)} сэмплов, "
        f"режимы размещения: {', '.join(placement_modes)}"
    )

    train, test = split_dataset(
        dataset,
        test_fraction=args.test_fraction,
        seed=args.seed,
        holdout_circuit=args.holdout_circuit,
        holdout_placement=args.holdout_placement,
    )

    model = Critic.load(model_path)
    records = collect_records(model, test)
    # Признаки пути нужны обеим частям выборки — считаем одним проходом.
    train_records = base_records(train)
    add_path_features(records + train_records)

    print()
    print(f"Модель: {model_path}")
    print(f"Выборка: {len(train)} обучение / {len(test)} контроль (по {args.samples_per_graph} случайных наборов на схему плюс однородные масштабы)")

    critic_errors = print_critic_summary(records, model)
    print_signed_bias(records)
    print_range_compression(records)
    print_path_correlation(records)
    print_information_check(train_records, records, critic_errors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
