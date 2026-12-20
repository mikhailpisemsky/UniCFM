"""Поиск и загрузка бенчмарков: встроенные ``.blif``, исходные ``.bench`` и генераторы.

Схемы ISCAS'89 лежат в репозитории в исходном формате ``.bench``
(``benchmarks/iscas89/bench``) и разбираются напрямую: защёлки ``q = DFF(d)``
становятся регистрами, тактовая сеть получает синтетический клок ``clk``.
Промежуточные ``.blif`` не нужны — ни на диске, ни в памяти.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from ..level2.graph import CircuitGraph
from .bench_parser import parse_bench
from .blif_parser import parse_blif
from .sample_circuits import (
    create_and_chain_graph,
    create_balanced_tree_graph,
    create_chain_graph,
    create_grid_graph,
    create_random_dag_graph,
    create_simple_test_graph,
    create_staged_chain_graph,
)

BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "benchmarks"
# Исходные .bench: последовательностные оригиналы ISCAS'89 с защёлками.
ISCAS89_BENCH_DIR = BENCHMARK_DIR / "iscas89" / "bench"
DEFAULT_BENCHMARK = "adder4"

# Генераторы схем, доступные по имени рядом с файлами.
GENERATORS = {
    "tree": create_balanced_tree_graph,
    "grid": create_grid_graph,
    "random_dag": create_random_dag_graph,
    # Длинные пути: sizing бессилен, помогают ребалансировка и retiming.
    "and_chain": create_and_chain_graph,
    "staged_chain": create_staged_chain_graph,
}


class BenchmarkNotFound(FileNotFoundError):
    """Бенчмарк с таким именем найти не удалось."""


def available_benchmarks() -> list:
    """Имена схем в репозитории: встроенные ``.blif`` и исходные ``.bench``.

    ``.bench`` возвращаются с суффиксом (``s27.bench``), потому что имя без
    суффикса может совпасть со встроенной схемой: суффикс снимает эту
    неоднозначность.
    """
    if not BENCHMARK_DIR.exists():
        return []
    names = sorted(path.stem for path in BENCHMARK_DIR.rglob("*.blif"))
    if ISCAS89_BENCH_DIR.exists():
        names.extend(
            sorted(f"{path.stem}.bench" for path in ISCAS89_BENCH_DIR.glob("*.bench"))
        )
    return names


def load_benchmark(name: str = DEFAULT_BENCHMARK) -> Tuple[CircuitGraph, str]:
    """Вернуть ``(граф, разрешённое_имя)`` по имени бенчмарка или пути к файлу.

    Имя без суффикса (``s27``) ищет встроенный ``.blif``, а затем исходный
    ``.bench`` ISCAS'89. Имя с суффиксом ``.bench`` (``s27.bench``) или путь к
    файлу разбирается напрямую и сохраняет регистры.
    """
    if name in ("simple", "simple_test"):
        return create_simple_test_graph(), "simple_test"
    if name == "chain":
        return create_chain_graph(), "chain"
    if name in GENERATORS:
        # Имя берётся из графа: в него зашиты параметры генератора.
        graph = GENERATORS[name]()
        return graph, graph.name

    candidate = Path(name)
    if candidate.suffix == ".blif" and candidate.is_file():
        return parse_blif(candidate), candidate.stem
    if candidate.suffix == ".bench" and candidate.is_file():
        return parse_bench(candidate), candidate.stem

    # Встроенные схемы лежат в корне benchmarks/.
    for directory in (BENCHMARK_DIR, BENCHMARK_DIR / "iscas89"):
        path = directory / f"{name}.blif"
        if path.is_file():
            return parse_blif(path), path.stem

    # Последовательностный оригинал: .bench корпуса ISCAS'89.
    stem = name[: -len(".bench")] if name.endswith(".bench") else name
    bench_path = ISCAS89_BENCH_DIR / f"{stem}.bench"
    if bench_path.is_file():
        return parse_bench(bench_path), stem

    raise BenchmarkNotFound(
        f"Benchmark '{name}' not found. Available: {', '.join(available_benchmarks()) or 'none'}"
    )


def load_benchmark_or_default(name: str = DEFAULT_BENCHMARK) -> Tuple[CircuitGraph, str]:
    """То же, что :func:`load_benchmark`, но при неудаче молча берёт встроенную схему."""
    try:
        return load_benchmark(name)
    except BenchmarkNotFound:
        return create_simple_test_graph(), "simple_test"
