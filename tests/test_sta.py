"""Тесты дифференцируемого STA: точность сглаживания и корректность градиентов."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from unicfm.level2 import (
    DEFAULT_INPUT_SLEW,
    NLDM_LOAD_AXIS,
    NLDM_SLEW_AXIS,
    DifferentiableSTA,
    ElmoreDelayModel,
    builtin_library,
    linear_table,
    run_exact_sta,
)
from unicfm.utils import create_chain_graph, create_simple_test_graph, load_benchmark


def test_forward_shapes_and_keys():
    graph = create_simple_test_graph()
    sta = DifferentiableSTA(graph, tau=1000.0)

    result = sta()
    num_gates = graph.num_gates

    for key in ("arrival_times", "required_times", "slacks", "delays"):
        assert result[key].shape == (num_gates,)
    for key in ("tns", "wns", "tns_smooth", "wns_smooth", "total_area", "total_power"):
        assert result[key].shape == ()
    assert float(result["tns"].detach()) >= 0.0


def test_lse_is_exact_for_a_single_operand():
    graph = create_simple_test_graph()
    sta = DifferentiableSTA(graph, tau=10.0)
    value = torch.tensor([0.37])

    assert float(sta.smooth_max(value)) == pytest.approx(0.37)
    assert float(sta.smooth_min(value)) == pytest.approx(0.37)


def test_smoothing_error_shrinks_with_temperature():
    graph = create_simple_test_graph()
    values = torch.tensor([0.1, 0.9, 0.4])

    coarse = float(DifferentiableSTA(graph, tau=10.0).smooth_max(values))
    fine = float(DifferentiableSTA(graph, tau=10_000.0).smooth_max(values))

    assert coarse >= fine >= float(values.max())
    assert fine - float(values.max()) < 1e-3


def test_smoothed_timing_matches_classic_sta():
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 2.0
    sta = DifferentiableSTA(graph, tau=10_000.0, clock_period=2.0)

    exact = run_exact_sta(graph, sta.current_sizes())
    smoothed = sta.smooth_metrics()

    assert smoothed["tns"] == pytest.approx(exact.tns, rel=0.02, abs=1e-3)
    assert smoothed["wns"] == pytest.approx(exact.wns, abs=0.02)
    assert smoothed["delay"] == pytest.approx(exact.arrival_times.max(), abs=0.02)


def test_reported_metrics_are_exact():
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 2.0
    sta = DifferentiableSTA(graph, tau=50.0, clock_period=2.0)  # намеренно грубая tau

    exact = run_exact_sta(graph, sta.current_sizes())
    metrics = sta.metrics()

    assert metrics["tns"] == pytest.approx(exact.tns, abs=1e-9)
    assert metrics["wns"] == pytest.approx(exact.wns, abs=1e-9)


def test_path_delay_equals_sum_of_cell_delays():
    """Задержка пути равна сумме задержек его ячеек, а не удвоенной сумме."""
    graph = create_chain_graph(levels=6, clock_period=10.0)
    sta = DifferentiableSTA(graph, tau=10_000.0, clock_period=10.0)

    result = sta()
    path = sta.critical_path()
    delays = result["delays"].detach().numpy()
    expected = float(delays[path].sum())

    # Точный STA обязан дать ровно сумму задержек вдоль пути.
    exact = run_exact_sta(graph, sta.current_sizes())
    assert float(exact.arrival_times[path[-1]]) == pytest.approx(expected, abs=1e-5)

    # Допуск зависит от длины пути: до log(k)/tau на одну операцию max.
    tolerance = len(path) * np.log(2.0) / 10_000.0 + 1e-4
    assert float(result["arrival_times"][path[-1]].detach()) == pytest.approx(expected, abs=tolerance)


def test_gradients_are_finite_and_non_zero():
    graph = create_chain_graph(levels=8, clock_period=1.0)
    sta = DifferentiableSTA(graph, tau=1000.0)

    info = sta.get_gradients("tns_smooth")
    gradients = info["gradients"]

    assert gradients.shape == (graph.num_gates,)
    assert np.isfinite(gradients).all()
    assert info["max_abs_gradient"] > 0.0


def test_delay_model_gradient_is_analytic():
    model = ElmoreDelayModel().double()
    sizes = torch.tensor([1.0, 2.5], dtype=torch.float64, requires_grad=True)
    loads = torch.tensor([4.0, 3.0], dtype=torch.float64)
    r_on = torch.tensor([0.05, 0.08], dtype=torch.float64)
    c_out = torch.tensor([1.1, 1.3], dtype=torch.float64)
    d_int = torch.tensor([0.014, 0.022], dtype=torch.float64)

    assert torch.autograd.gradcheck(
        lambda s: model(s, loads, r_on, c_out, d_int), (sizes,), eps=1e-6, atol=1e-8
    )


def test_objective_gradient_matches_finite_differences():
    """Сквозная проверка: автоград по графу тайминга против численного градиента."""
    graph = create_chain_graph(levels=6, clock_period=1.0)
    sta = DifferentiableSTA(graph, tau=500.0, dtype=torch.float64)

    analytic = torch.autograd.grad(sta.loss(area_weight=0.3), sta.sizes)[0].numpy()

    def loss_at(values: np.ndarray) -> float:
        sta.set_sizes(values)
        return float(sta.loss(area_weight=0.3).detach())

    base = sta.current_sizes()
    step = 1e-6
    numeric = np.zeros_like(base)
    for index in range(base.size):
        delta = np.zeros_like(base)
        delta[index] = step
        numeric[index] = (loss_at(base + delta) - loss_at(base - delta)) / (2 * step)

    assert np.allclose(analytic, numeric, rtol=1e-4, atol=1e-6)


def test_critical_path_starts_at_input_and_ends_at_output():
    graph, _ = load_benchmark("adder4")
    graph.clock_period = 2.0
    sta = DifferentiableSTA(graph, clock_period=2.0)

    path = sta.critical_path()

    assert path[0] in graph.primary_inputs
    assert path[-1] in graph.primary_outputs
    for source, target in zip(path, path[1:]):
        assert source in graph.gates[target].fanin


# ------------------------------------------------------------------- NLDM


def _table_library(offset: float):
    """Библиотека, где задержка каждой ячейки — константа ``offset`` из таблицы.

    Таблица с нулевым сопротивлением: зависимость от нагрузки исчезает, поэтому
    вклад таблицы виден напрямую и легко проверяется.
    """
    library = builtin_library()
    table = linear_table(
        NLDM_SLEW_AXIS, NLDM_LOAD_AXIS, offset=offset, resistance=0.0
    )
    return library.with_cells(
        *(replace(cell, cell_rise=table, cell_fall=table) for cell in library.cells)
    )


def test_builtin_tables_reproduce_elmore_delays():
    """Таблицы синтетики выведены из коэффициентов Элмора — числа те же.

    Расхождение ограничено точностью коэффициентов: таблица построена из точных
    литералов библиотеки, а модель Элмора берёт их из ``tensor_data`` (float32).
    """
    graph, _ = load_benchmark("adder4")
    sizes = np.linspace(0.7, 1.9, graph.num_gates)
    data = graph.tensor_data()
    loads = graph.compute_loads(torch.as_tensor(sizes, dtype=torch.float64)).numpy()

    exact = run_exact_sta(graph, sizes)
    reference = ElmoreDelayModel.numpy_delays(
        sizes,
        loads,
        data["r_on"].numpy(),
        data["c_out"].numpy(),
        data["d_int"].numpy(),
        wire_length=data["wire_length"].numpy().astype(float),
        wire_resistance_per_length=data["wire_r_per_length"].numpy().astype(float),
        wire_capacitance_per_length=graph.c_wire_per_length,
        wire_delay_coefficient=graph.wire_delay_coefficient,
    )

    assert np.allclose(exact.delays, reference, rtol=1e-6, atol=0.0)


def test_nldm_tables_override_elmore_delays():
    """Таблица из библиотеки заменяет формулу Элмора в точном STA."""
    graph = create_chain_graph(levels=4, clock_period=10.0)
    sizes = np.ones(graph.num_gates)

    base = run_exact_sta(graph, sizes)
    graph.library = _table_library(0.5)
    tabulated = run_exact_sta(graph, sizes)

    # Таблица задаёт 0.5 нс на ячейку — заметно больше формулы Элмора.
    assert (tabulated.delays > base.delays).all()
    assert (tabulated.delays >= 0.5).all()


def test_slew_propagates_from_inputs_through_cells():
    graph = create_chain_graph(levels=4, clock_period=10.0)
    exact = run_exact_sta(graph, np.ones(graph.num_gates))

    # У первичных входов фронт задан извне.
    assert exact.slew[0] == pytest.approx(DEFAULT_INPUT_SLEW)
    # Первый вентиль получает фронт входов без изменений, дальше фронт растёт:
    # таблица переходов синтетики t = base + slope·load/s.
    assert exact.slew[2] == pytest.approx(DEFAULT_INPUT_SLEW)
    assert exact.slew[3] > exact.slew[2]
