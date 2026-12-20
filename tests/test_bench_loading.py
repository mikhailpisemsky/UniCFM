"""Загрузка схем: встроенные ``.blif`` и исходные ``.bench`` ISCAS'89.

``.bench`` разбирается напрямую, без промежуточного ``.blif``: защёлки
становятся регистрами с синтетическим клоком ``clk``.
"""

from pathlib import Path

import numpy as np
import pytest

from unicfm.level2 import DEFAULT_CLOCK_NAME, DFF_SETUP, run_exact_sta
from unicfm.utils import available_benchmarks, load_benchmark
from unicfm.utils.benchmarks import ISCAS89_BENCH_DIR, BenchmarkNotFound

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _dffs(graph):
    return [gate for gate in graph.gates.values() if gate.is_sequential]


def test_builtin_blif_stays_combinational():
    """Встроенный .blif читается прежним парсером: регистров и клоков нет."""
    graph, name = load_benchmark("adder4")

    assert name == "adder4"
    assert _dffs(graph) == []
    assert graph.clocks == {}


def test_bench_original_loads_by_name_with_and_without_suffix():
    """Имя с суффиксом и без него ведут к одному .bench: .blif для s27 нет."""
    graph, name = load_benchmark("s27.bench")
    bare, bare_name = load_benchmark("s27")

    assert name == bare_name == "s27"
    assert bare.num_gates == graph.num_gates
    dffs = _dffs(graph)
    assert len(dffs) == 3
    # Синтетический клок: имя clk, в clocks не регистрируется.
    assert {gate.clock for gate in dffs} == {DEFAULT_CLOCK_NAME}
    assert graph.clocks == {}
    graph.clock_period = 3.5
    assert graph.default_clock().period == 3.5
    # Q-сети драйвятся регистрами и не попали во входы схемы.
    pi_names = {gate.name for gate in graph.gates.values() if gate.is_primary_input}
    assert all(gate.name not in pi_names for gate in dffs)


def test_bench_path_loads_same_graph_as_suffix_name():
    path = ISCAS89_BENCH_DIR / "s27.bench"
    assert path.is_file()

    by_name, _ = load_benchmark("s27.bench")
    by_path, resolved = load_benchmark(str(path))

    assert resolved == "s27"
    assert by_path.num_gates == by_name.num_gates
    assert by_path.num_edges == by_name.num_edges
    assert len(_dffs(by_path)) == len(_dffs(by_name))


def test_available_benchmarks_lists_builtins_and_bench_originals():
    names = available_benchmarks()

    assert "adder4" in names
    assert "s27.bench" in names
    # Сгенерированных .blif в корпусе больше нет: имя ISCAS'89 идёт с суффиксом.
    assert "s27" not in names
    assert all(name.endswith(".bench") or "." not in name for name in names)


def test_sequential_bench_has_register_endpoints():
    """Плотная цель и тайминг видят D-пины: endpoints = выходы + регистры."""
    graph, _ = load_benchmark("s344.bench")
    dffs = _dffs(graph)
    assert dffs

    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    assert exact.endpoint_ids.size == len(graph.primary_outputs) + len(dffs)
    assert exact.hold_slacks.size == len(dffs)
    assert np.isfinite(exact.tns) and np.isfinite(exact.wns)
    # Регистр захватывает за setup до фронта: required D-пина меньше периода.
    assert (exact.endpoint_required[-len(dffs) :] < graph.clock_period).all()
    assert exact.endpoint_required[-len(dffs) :] == pytest.approx(
        graph.clock_period - DFF_SETUP
    )


def test_unknown_bench_name_raises():
    with pytest.raises(BenchmarkNotFound):
        load_benchmark("no_such_circuit_ever.bench")


def test_missing_bench_path_raises():
    """Несуществующий путь к .bench не должен молча откатываться на .blif."""
    with pytest.raises(BenchmarkNotFound):
        load_benchmark(str(_PROJECT_ROOT / "benchmarks" / "no_such.bench"))
