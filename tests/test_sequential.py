"""Последовательностный контракт: граф (Clock, DFF, разрез D→Q) и разбор .bench.

Фазы 1–2: граф, библиотека и прямой разбор .bench: ``q = DFF(d)`` становится
регистром. Тайминговая семантика (arrival/required, TNS по endpoints с их
клоками) появляется в STA на следующих фазах.
"""

from pathlib import Path

import pytest
import torch

from unicfm.level2 import (
    DEFAULT_CLOCK_NAME,
    DFF_CLK_TO_Q,
    DFF_HOLD,
    DFF_SETUP,
    CircuitGraph,
    Clock,
    Gate,
)
from unicfm.utils import (
    BenchParseError,
    NotABenchFile,
    load_benchmark,
    parse_bench,
    parse_bench_text,
)


def _register_loop_graph(clock_period: float = 2.0) -> CircuitGraph:
    """PI → AND → DFF → BUF → (обратно в AND): цикл замкнут через регистр."""
    graph = CircuitGraph(name="reg_loop", clock_period=clock_period)
    pi = graph.add_gate(Gate(id=0, type="INPUT", name="pi"))
    graph.mark_primary_input(pi.id)
    graph.add_gate(Gate(id=1, type="AND", name="comb"))
    graph.add_gate(Gate(id=2, type="DFF", name="q", clock=DEFAULT_CLOCK_NAME))
    buf = graph.add_gate(Gate(id=3, type="BUF", name="po"))
    graph.add_edge(0, 1)
    graph.add_edge(3, 1)  # обратная связь через регистр
    graph.add_edge(1, 2)  # D-пин
    graph.add_edge(2, 3)  # Q-сеть
    graph.mark_primary_output(buf.id)
    return graph


# ------------------------------------------------------------- библиотека


def test_is_sequential_flag():
    assert Gate(id=0, type="DFF").is_sequential is True
    assert Gate(id=1, type="BUF").is_sequential is False
    assert Gate(id=2, type="AND").is_sequential is False


# --------------------------------------------------------------- топология


def test_register_breaks_cycle_in_topological_order():
    """Цикл через DFF разрешён: регистр — исток, обход по уровням сохраняется."""
    graph = _register_loop_graph()

    order = graph.topological_order

    assert sorted(order) == [0, 1, 2, 3]
    # Регистр обходится раньше своей Q-логики; AND ждёт и PI, и обратную связь.
    assert order.index(2) < order.index(3) < order.index(1)
    assert order[0] == 0


def test_register_keeps_connectivity_edges():
    """Разрез D→Q — только тайминговый: fanin/fanout и рёбра тензоров на месте."""
    graph = _register_loop_graph()
    graph.topological_order

    assert graph.gates[2].fanin == [1]
    assert graph.gates[2].fanout == [3]
    data = graph.tensor_data()
    edges = set(zip(data["edge_src"].tolist(), data["edge_dst"].tolist()))
    assert edges == {(0, 1), (3, 1), (1, 2), (2, 3)}


def test_combinational_cycle_without_register_still_rejected():
    """Цикл, не разрезанный регистром, — по-прежнему ошибка."""
    graph = CircuitGraph(name="comb_loop")
    graph.add_gate(Gate(id=0, type="AND"))
    graph.add_gate(Gate(id=1, type="AND"))
    graph.add_edge(0, 1)
    graph.add_edge(1, 0)

    with pytest.raises(ValueError, match="cycle"):
        graph.topological_order


def test_combinational_order_is_unchanged_without_registers():
    """Без DFF порядок — прежний Кан по fanin: каждый вход обходится раньше вентиля."""
    graph, _ = load_benchmark("adder4")

    order = graph.topological_order
    position = {gate_id: index for index, gate_id in enumerate(order)}

    assert sorted(order) == list(range(graph.num_gates))
    for gate in graph.gates.values():
        for source in gate.fanin:
            assert position[source] < position[gate.id]
    # Детерминизм: повторный расчёт на свежем графе даёт тот же порядок.
    fresh, _ = load_benchmark("adder4")
    assert fresh.topological_order == order


# ------------------------------------------------------------------- клоки


def test_default_clock_follows_clock_period():
    """Синтетический клок не хранится: смена clock_period видна сразу, без stale-копии."""
    graph = CircuitGraph(name="comb", clock_period=3.3)

    assert graph.default_clock() == Clock(name=DEFAULT_CLOCK_NAME, period=3.3)
    graph.clock_period = 2.0
    assert graph.default_clock().period == 2.0


def test_explicit_clock_overrides_default_and_resolution():
    graph = CircuitGraph(name="comb", clock_period=3.3)
    explicit = Clock(name=DEFAULT_CLOCK_NAME, period=5.0, phase=0.5, skew=0.1)
    graph.clocks[DEFAULT_CLOCK_NAME] = explicit
    fast = Clock(name="fast", period=1.0)
    graph.clocks["fast"] = fast

    assert graph.default_clock() is explicit
    assert graph.clock_for("fast") is fast
    # Пустое и неизвестное имя — клок по умолчанию.
    assert graph.clock_for("") is explicit
    assert graph.clock_for("no_such_clock") is explicit


# ------------------------------------------------------- тайминговые векторы


def test_tensor_data_sequential_vectors_single_clock():
    """DFF: launch = фаза + skew, capture = фаза + период − skew − setup."""
    graph = _register_loop_graph(clock_period=2.0)

    data = graph.tensor_data(dtype=torch.float64)

    assert data["is_sequential"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert data["clk_to_q"].tolist() == [0.0, 0.0, DFF_CLK_TO_Q, 0.0]
    assert data["setup"].tolist() == [0.0, 0.0, DFF_SETUP, 0.0]
    assert data["hold"].tolist() == [0.0, 0.0, DFF_HOLD, 0.0]
    assert data["launch_time"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert data["capture_time"].tolist() == pytest.approx(
        [2.0, 2.0, 2.0 - DFF_SETUP, 2.0]
    )


def test_tensor_data_multi_clock_vectors():
    """Регистр на своём клоке: фаза и skew входят в launch и capture."""
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks[DEFAULT_CLOCK_NAME] = Clock(name=DEFAULT_CLOCK_NAME, period=2.0)
    graph.clocks["fast"] = Clock(name="fast", period=1.0, phase=0.25, skew=0.05)
    graph.gates[2].clock = "fast"

    data = graph.tensor_data(dtype=torch.float64)

    assert float(data["launch_time"][2]) == pytest.approx(0.25 + 0.05)
    assert float(data["capture_time"][2]) == pytest.approx(0.25 + 1.0 - 0.05 - DFF_SETUP)
    # Комбинационные ячейки остаются на клоке по умолчанию.
    assert float(data["capture_time"][3]) == pytest.approx(2.0)


def test_combinational_graph_keeps_previous_numbers():
    """Якорь совместимости: без регистров capture_time = clock_period, остальные векторы нулевые."""
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 2.5

    data = graph.tensor_data(dtype=torch.float64)

    assert torch.all(data["capture_time"] == 2.5)
    for column in ("is_sequential", "clk_to_q", "setup", "hold", "launch_time"):
        assert torch.all(data[column] == 0.0)


# -------------------------------------------------------------------- кэш


def test_tensor_cache_tracks_every_clock_input():
    """Смена периода, зарегистрированного клока или привязки вентиля видна в кэше."""
    graph = _register_loop_graph(clock_period=2.0)

    base = graph.tensor_data()["capture_time"].clone()

    graph.clock_period = 3.0
    shifted = graph.tensor_data()["capture_time"]
    assert not torch.equal(base, shifted)

    graph.clocks[DEFAULT_CLOCK_NAME] = Clock(name=DEFAULT_CLOCK_NAME, period=4.0)
    registered = graph.tensor_data()["capture_time"]
    assert not torch.equal(shifted, registered)

    graph.clocks["fast"] = Clock(name="fast", period=1.0)
    graph.gates[2].clock = "fast"
    assigned = graph.tensor_data()["capture_time"]
    assert not torch.equal(registered, assigned)

    # Повторный запрос без изменений отдаёт тот же кэш.
    assert graph.tensor_data() is graph.tensor_data()


# --------------------------------------------------------- разбор .bench

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

_FIXTURE_BENCH = """INPUT(a)
OUTPUT(y)
n1 = AND(a, q)
q = DFF(n1)
y = BUF(q)
"""


def _fixture_graph() -> CircuitGraph:
    return parse_bench_text(_FIXTURE_BENCH, name="fixture")


def test_bench_parses_latch_as_register():
    """``q = DFF(d)`` становится регистром: Q драйвится им, D — обычная связь."""
    graph = _fixture_graph()

    dffs = [gate for gate in graph.gates.values() if gate.type == "DFF"]
    assert len(dffs) == 1
    dff = dffs[0]
    assert dff.name == "q"
    assert dff.clock == DEFAULT_CLOCK_NAME
    # Синтетический clk не регистрируется: период следует за clock_period.
    assert graph.clocks == {}
    graph.clock_period = 1.5
    assert graph.default_clock().period == 1.5
    # D-сеть — fanin регистра; Q-сеть питает и обратную связь (n1), и буфер
    # выхода (y): разрез D→Q только тайминговый, связность сохраняется.
    assert [graph.gates[src].name for src in dff.fanin] == ["n1"]
    assert sorted(graph.gates[dst].name for dst in dff.fanout) == ["n1", "y"]


def test_bench_primary_io_and_cycle_through_register():
    """PI/PO размечаются по INPUT/OUTPUT, цикл через регистр разрезан."""
    graph = _fixture_graph()

    assert [graph.gates[i].name for i in graph.primary_inputs] == ["a"]
    assert [graph.gates[i].name for i in graph.primary_outputs] == ["y"]
    assert sorted(graph.topological_order) == list(range(graph.num_gates))


def test_bench_implicit_d_net_becomes_input():
    """Неразрешённая D-сеть защёлки — внешний первичный вход."""
    graph = parse_bench_text(
        "INPUT(a)\nOUTPUT(y)\nq = DFF(ext)\ny = AND(a, q)\n", name="fixture"
    )

    pi_names = {graph.gates[i].name for i in graph.primary_inputs}
    assert pi_names == {"a", "ext"}
    dff = next(gate for gate in graph.gates.values() if gate.type == "DFF")
    assert [graph.gates[src].name for src in dff.fanin] == ["ext"]


def test_bench_rejects_unknown_element():
    with pytest.raises(BenchParseError, match="неизвестный элемент"):
        parse_bench_text("INPUT(a)\nOUTPUT(y)\ny = MUX(a, a)\n")


def test_bench_rejects_html_instead_of_circuit():
    """Файл, скачанный как 404-страница, не должен молча стать схемой."""
    with pytest.raises(NotABenchFile):
        parse_bench_text("<!DOCTYPE HTML><html><body>Not Found</body></html>")


def test_s27_bench_preserves_all_registers():
    """Реальный ISCAS'89: каждый ``= DFF(`` из файла стал регистром графа."""
    source = _PROJECT_ROOT / "benchmarks" / "iscas89" / "bench" / "s27.bench"
    dff_lines = sum(
        1
        for line in source.read_text(encoding="utf-8").splitlines()
        if "= DFF(" in line.split("#", 1)[0]
    )
    assert dff_lines > 0

    graph = parse_bench(source)

    dffs = [gate for gate in graph.gates.values() if gate.type == "DFF"]
    assert len(dffs) == dff_lines
    # Q-сети драйвятся регистрами и не попадают во входы схемы.
    pi_names = {graph.gates[i].name for i in graph.primary_inputs}
    assert all(dff.name not in pi_names for dff in dffs)
    assert sorted(graph.topological_order) == list(range(graph.num_gates))
