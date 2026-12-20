"""Фаза 3: точный STA с регистрами — startpoints/endpoint'ы, клоки, hold-отчёт.

Якорь совместимости: без регистров и явных клоков числа бит-в-бит совпадают
с прежним скалярным алгоритмом (воспроизведён в _legacy_sta ниже).
"""

from pathlib import Path

import numpy as np
import pytest

from unicfm.level2 import (
    DEFAULT_CLOCK_NAME,
    DFF_CLK_TO_Q,
    DFF_HOLD,
    DFF_SETUP,
    CircuitGraph,
    Clock,
    ElmoreDelayModel,
    Gate,
    run_exact_sta,
)
from unicfm.utils import load_benchmark, parse_bench

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _register_loop_graph(clock_period: float = 2.0) -> CircuitGraph:
    """PI → AND → DFF → BUF → (обратно в AND): цикл замкнут через регистр."""
    graph = CircuitGraph(name="reg_loop", clock_period=clock_period)
    graph.add_gate(Gate(id=0, type="INPUT", name="pi"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="AND", name="comb"))
    graph.add_gate(Gate(id=2, type="DFF", name="q", clock=DEFAULT_CLOCK_NAME))
    graph.add_gate(Gate(id=3, type="BUF", name="po"))
    graph.add_edge(0, 1)
    graph.add_edge(3, 1)  # обратная связь через регистр
    graph.add_edge(1, 2)  # D-пин
    graph.add_edge(2, 3)  # Q-сеть
    graph.mark_primary_output(3)
    return graph


def _legacy_sta(graph: CircuitGraph, sizes: np.ndarray, clock: float):
    """Прежний скалярный алгоритм — эталон для бит-в-бит сравнения."""
    data = graph.tensor_data()
    c_in = data["c_in"].numpy()
    wire_length = data["wire_length"].numpy().astype(float)
    loads = data["c_wire"].numpy() + graph.c_wire_per_length * wire_length
    for gate in graph.gates.values():
        for fanout_id in gate.fanout:
            loads[gate.id] += c_in[fanout_id] * sizes[fanout_id]
    delays = ElmoreDelayModel.numpy_delays(
        sizes,
        loads,
        data["r_on"].numpy(),
        data["c_out"].numpy(),
        data["d_int"].numpy(),
        wire_length=wire_length,
        wire_resistance_per_length=data["wire_r_per_length"].numpy().astype(float),
        wire_capacitance_per_length=graph.c_wire_per_length,
        wire_delay_coefficient=graph.wire_delay_coefficient,
    )
    order = graph.topological_order
    arrival = np.zeros(graph.num_gates)
    for gate_id in order:
        gate = graph.gates[gate_id]
        if gate.is_primary_input:
            continue
        if gate.fanin:
            arrival[gate_id] = max(arrival[j] for j in gate.fanin) + delays[gate_id]
        else:
            arrival[gate_id] = delays[gate_id]
    required = np.full(graph.num_gates, clock)
    for gate_id in reversed(order):
        gate = graph.gates[gate_id]
        if gate.is_primary_output or not gate.fanout:
            required[gate_id] = clock
        else:
            required[gate_id] = min(required[k] - delays[k] for k in gate.fanout)
    slacks = required - arrival
    endpoints = graph.primary_outputs or order
    endpoint_slacks = slacks[endpoints]
    return {
        "arrival": arrival,
        "required": required,
        "slacks": slacks,
        "delays": delays,
        "tns": float(np.maximum(0.0, -endpoint_slacks).sum()),
        "wns": float(endpoint_slacks.min()),
    }


# ------------------------------------------------------- якорь совместимости


@pytest.mark.parametrize("clock", [2.5, 0.9])
def test_combinational_numbers_match_elmore_reference(clock):
    """Без регистров числа совпадают с моделью Элмора с точностью до float32.

    Задержка синтетики теперь читается из NLDM-таблицы, которая построена по тем
    же коэффициентам Элмора, но из точных литералов, а модель Элмора берёт
    коэффициенты из ``tensor_data`` (float32). Отсюда расхождение порядка 1e-8
    относительной величины, поэтому сравнение с rtol=1e-6. Период 0.9 не
    представим в float32: проверяет, что тайминговые векторы считаются в
    float64, а не берутся из tensor_data.
    """
    graph, _ = load_benchmark("adder4")
    graph.clock_period = clock
    sizes = np.linspace(0.7, 1.9, graph.num_gates)

    exact = run_exact_sta(graph, sizes)
    legacy = _legacy_sta(graph, sizes, clock)

    for field_name, legacy_key in (
        ("arrival_times", "arrival"),
        ("required_times", "required"),
        ("slacks", "slacks"),
        ("delays", "delays"),
    ):
        assert np.allclose(
            getattr(exact, field_name), legacy[legacy_key], rtol=1e-6, atol=0.0
        ), field_name
    assert exact.tns == pytest.approx(legacy["tns"], rel=1e-6)
    assert exact.wns == pytest.approx(legacy["wns"], rel=1e-6)
    assert exact.endpoint_ids.tolist() == graph.primary_outputs
    assert np.array_equal(exact.endpoint_required, np.full(len(graph.primary_outputs), clock))
    assert exact.hold_slacks.size == 0


def test_clock_period_override_matches_elmore_reference():
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 2.5
    sizes = np.linspace(0.7, 1.9, graph.num_gates)

    exact = run_exact_sta(graph, sizes, clock_period=0.9)
    legacy = _legacy_sta(graph, sizes, 0.9)

    assert np.allclose(exact.required_times, legacy["required"], rtol=1e-6, atol=0.0)
    assert np.allclose(exact.arrival_times, legacy["arrival"], rtol=1e-6, atol=0.0)
    assert exact.tns == pytest.approx(legacy["tns"], rel=1e-6)
    assert exact.wns == pytest.approx(legacy["wns"], rel=1e-6)
    assert exact.clock_period == 0.9


# ------------------------------------------------------ семантика регистра


def test_dff_q_is_a_startpoint():
    graph = _register_loop_graph()
    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    # Без размещения проводной член нулевой: приход на Q = launch + clk_to_q.
    assert exact.arrival_times[2] == pytest.approx(DFF_CLK_TO_Q + exact.delays[2])
    assert exact.arrival_times[3] == pytest.approx(
        exact.arrival_times[2] + exact.delays[3]
    )


def test_d_pin_is_an_endpoint_with_setup():
    graph = _register_loop_graph(clock_period=2.0)
    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    capture = 2.0 - DFF_SETUP
    assert exact.required_times[2] == pytest.approx(capture)
    # Драйвер D-сети обязан уложиться в захват регистра, а не в такт выхода.
    assert exact.required_times[1] == pytest.approx(capture)
    assert exact.required_times[3] == pytest.approx(2.0)
    # Слак регистра — setup-слак D-пина: приход D, не приход Q.
    assert exact.slacks[2] == pytest.approx(capture - exact.arrival_times[1])
    assert exact.endpoint_ids.tolist() == [3, 2]
    assert exact.endpoint_arrivals[1] == pytest.approx(exact.arrival_times[1])
    assert exact.endpoint_required.tolist() == pytest.approx([2.0, capture])


def test_tns_wns_cover_register_endpoints():
    graph = _register_loop_graph(clock_period=0.1)
    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    endpoint_slacks = exact.endpoint_required - exact.endpoint_arrivals
    assert (endpoint_slacks < 0).all()
    assert exact.tns == pytest.approx(float(-endpoint_slacks.sum()))
    assert exact.wns == pytest.approx(float(endpoint_slacks.min()))
    # D-пин вносит свой вклад: TNS не равен нарушению только на выходе схемы.
    po_only = max(0.0, -(endpoint_slacks[0]))
    assert exact.tns > po_only


def test_dff_without_d_driver_has_zero_arrival():
    graph = CircuitGraph(name="floating_d", clock_period=2.0)
    graph.add_gate(Gate(id=0, type="INPUT", name="a"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="DFF", name="q"))
    graph.add_gate(Gate(id=2, type="BUF", name="y"))
    graph.add_edge(1, 2)
    graph.mark_primary_output(2)

    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    assert exact.endpoint_ids.tolist() == [2, 1]
    assert exact.endpoint_arrivals[1] == 0.0
    assert exact.slacks[1] == pytest.approx(2.0 - DFF_SETUP)


# ------------------------------------------------------------------- клоки


def test_named_clock_launch_and_capture():
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks["fast"] = Clock(name="fast", period=1.0, phase=0.25, skew=0.05)
    graph.gates[2].clock = "fast"

    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    assert exact.arrival_times[2] == pytest.approx(
        0.25 + 0.05 + DFF_CLK_TO_Q + exact.delays[2]
    )
    assert exact.required_times[2] == pytest.approx(0.25 + 1.0 - 0.05 - DFF_SETUP)
    # Выход схемы остаётся на клоке по умолчанию.
    assert exact.required_times[3] == pytest.approx(2.0)


def test_clock_period_override_shifts_only_default_clock():
    graph = _register_loop_graph(clock_period=2.0)
    graph.clocks["fast"] = Clock(name="fast", period=1.0, phase=0.25, skew=0.05)
    graph.gates[2].clock = "fast"
    sizes = np.ones(graph.num_gates)

    base = run_exact_sta(graph, sizes)
    overridden = run_exact_sta(graph, sizes, clock_period=3.0)

    assert overridden.required_times[3] == pytest.approx(3.0)
    assert overridden.required_times[2] == pytest.approx(base.required_times[2])
    assert np.array_equal(overridden.arrival_times, base.arrival_times)
    assert overridden.clock_period == 3.0


def test_cross_clock_path_uses_absolute_times():
    """MVP без общего периода: приход абсолютен, required — от клока захвата."""
    graph = CircuitGraph(name="cdc", clock_period=2.0)
    graph.add_gate(Gate(id=0, type="INPUT", name="a"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="DFF", name="q1", clock="fast"))
    graph.add_gate(Gate(id=2, type="BUF", name="mid"))
    graph.add_gate(Gate(id=3, type="DFF", name="q2"))
    graph.add_gate(Gate(id=4, type="BUF", name="y"))
    for src, dst in ((0, 1), (1, 2), (2, 3), (3, 4)):
        graph.add_edge(src, dst)
    graph.mark_primary_output(4)
    graph.clocks["fast"] = Clock(name="fast", period=1.0, phase=0.25, skew=0.05)

    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    launch = 0.25 + 0.05 + DFF_CLK_TO_Q + exact.delays[1]
    assert exact.arrival_times[1] == pytest.approx(launch)
    d_arrival = launch + exact.delays[2]
    assert exact.slacks[3] == pytest.approx((2.0 - DFF_SETUP) - d_arrival)
    assert exact.endpoint_ids.tolist() == [4, 1, 3]


# -------------------------------------------------------------------- hold


def test_hold_is_reported_with_opposite_skew_corner():
    """Регистр-в-регистр: hold-слак = (phase − skew + clk_to_q) − (phase + skew + hold)."""
    graph = CircuitGraph(name="hold_chain", clock_period=2.0)
    graph.add_gate(Gate(id=0, type="INPUT", name="a"))
    graph.mark_primary_input(0)
    graph.add_gate(Gate(id=1, type="DFF", name="q1"))
    graph.add_gate(Gate(id=2, type="DFF", name="q2"))
    graph.add_gate(Gate(id=3, type="BUF", name="y"))
    for src, dst in ((0, 1), (1, 2), (2, 3)):
        graph.add_edge(src, dst)
    graph.mark_primary_output(3)
    graph.clocks[DEFAULT_CLOCK_NAME] = Clock(name=DEFAULT_CLOCK_NAME, period=2.0, skew=0.1)

    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    # hold_slacks выровнен с регистрами в endpoint_ids: [q1, q2].
    assert exact.hold_slacks.size == 2
    expected_q2 = (0.0 - 0.1 + DFF_CLK_TO_Q + exact.delays[2]) - (0.0 + 0.1 + DFF_HOLD)
    assert exact.hold_slacks[1] == pytest.approx(expected_q2)
    # D-пин q1 кормится входом схемы (приход 0): нарушение hold видно в отчёте.
    assert exact.hold_slacks[0] == pytest.approx(0.0 - (0.0 + 0.1 + DFF_HOLD))
    # Hold не участвует в TNS/WNS: setup-слаки считаются по своему углу skew.
    setup_slacks = exact.endpoint_required - exact.endpoint_arrivals
    assert exact.tns == pytest.approx(float(np.maximum(0.0, -setup_slacks).sum()))
    assert exact.wns == pytest.approx(float(setup_slacks.min()))


# ------------------------------------------------------------- интеграция


def test_s27_exact_sta_sequential():
    source = _PROJECT_ROOT / "benchmarks" / "iscas89" / "bench" / "s27.bench"
    graph = parse_bench(source)

    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    dff_count = sum(1 for gate in graph.gates.values() if gate.is_sequential)
    assert dff_count > 0
    assert exact.endpoint_ids.size == len(graph.primary_outputs) + dff_count
    assert exact.hold_slacks.size == dff_count
    for array in (exact.arrival_times, exact.required_times, exact.slacks):
        assert np.isfinite(array).all()
    assert exact.tns >= 0.0
    assert np.isfinite(exact.wns)