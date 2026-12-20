"""Точный STA на NumPy (max/min) — эталон целей, отчётов и тестов.

Семантика регистров, endpoints и hold — в README («Клоки и регистры»).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .delay_models import DEFAULT_INPUT_SLEW, NldmDelayModel
from .graph import (
    DEFAULT_CLOCK_NAME,
    CircuitGraph,
    Clock,
)
from .library import delay_table, transition_table


def _empty_int() -> np.ndarray:
    return np.empty(0, dtype=int)


def _empty_float() -> np.ndarray:
    return np.empty(0, dtype=float)


@dataclass
class ExactTiming:
    """Полный результат точного расчёта: приходы, required, слаки, endpoints, hold, slew.

    Семантика полей регистра — в README («Клоки и регистры»).
    """

    arrival_times: np.ndarray
    required_times: np.ndarray
    slacks: np.ndarray
    delays: np.ndarray
    tns: float
    wns: float
    clock_period: float
    endpoint_ids: np.ndarray = field(default_factory=_empty_int)
    endpoint_arrivals: np.ndarray = field(default_factory=_empty_float)
    endpoint_required: np.ndarray = field(default_factory=_empty_float)
    hold_slacks: np.ndarray = field(default_factory=_empty_float)
    # Входной фронт ячеек (нс): по нему выбирается строка NLDM-таблицы.
    slew: np.ndarray = field(default_factory=_empty_float)


def run_exact_sta(
    graph: CircuitGraph,
    sizes: np.ndarray,
    clock_period: Optional[float] = None,
) -> ExactTiming:
    """Посчитать времена прихода и требуемые времена через обычные max/min.

    clock_period переопределяет период клока по умолчанию; именованные клоки
    сохраняют свои периоды.
    """
    sizes = np.asarray(sizes, dtype=float)
    data = graph.tensor_data()

    r_on = data["r_on"].numpy()
    c_in = data["c_in"].numpy()
    c_out = data["c_out"].numpy()
    c_wire = data["c_wire"].numpy()
    d_int = data["d_int"].numpy()
    wire_length = data["wire_length"].numpy().astype(float)

    # Нагрузка: ёмкость цепи («пол + длина») плюс входные ёмкости потребителей.
    # D-пин регистра нагружает драйвер через c_in как обычный вход.
    loads = c_wire + graph.c_wire_per_length * wire_length
    for gate in graph.gates.values():
        for fanout_id in gate.fanout:
            loads[gate.id] += c_in[fanout_id] * sizes[fanout_id]

    # Ячейки библиотеки по типам вентилей: оттуда берутся NLDM-таблицы, а у
    # регистров — ещё и clk_to_q/setup/hold.
    cells = [graph.cell_for(graph.gates[i].type) for i in range(graph.num_gates)]
    order = graph.topological_order

    # Фронт распространяется по топологии и считается до задержек: строка
    # NLDM-таблицы выбирается по входному фронту. У первичных входов и на Q
    # регистра фронт задан извне (DEFAULT_INPUT_SLEW); у остальных входной фронт —
    # худший из фронтов драйверов, выходной — из таблицы переходов. Ячейка без
    # таблицы перехода фронт не меняет (fallback на модель Элмора).
    transition_tables = [transition_table(cell) for cell in cells]
    input_slew = float(DEFAULT_INPUT_SLEW)
    slew_in = np.full(graph.num_gates, input_slew)
    slew_out = np.full(graph.num_gates, input_slew)
    for gate_id in order:
        gate = graph.gates[gate_id]
        if gate.is_sequential or gate.is_primary_input:
            continue
        if gate.fanin:
            slew_in[gate_id] = max(slew_out[j] for j in gate.fanin)
        table = transition_tables[gate_id]
        if table is None:
            slew_out[gate_id] = slew_in[gate_id]
            continue
        slew_out[gate_id] = float(
            table.evaluate(
                np.asarray([slew_in[gate_id]], dtype=float),
                np.asarray([loads[gate_id] / sizes[gate_id]], dtype=float),
            )[0]
        )

    # Задержка провода входит в задержку драйвера: arrival остаётся суммой
    # delays вдоль пути. Ячейка с NLDM-таблицей считается по ней, ячейка без
    # таблицы — по модели Элмора (fallback), поэтому частичный Liberty работает.
    delays = NldmDelayModel.numpy_delays(
        sizes,
        loads,
        r_on,
        c_out,
        d_int,
        tables=[delay_table(cell) for cell in cells],
        slew=slew_in,
        wire_length=wire_length,
        wire_resistance_per_length=data["wire_r_per_length"].numpy().astype(float),
        wire_capacitance_per_length=graph.c_wire_per_length,
        wire_delay_coefficient=graph.wire_delay_coefficient,
    )

    default = graph.default_clock()
    if clock_period is not None:
        default = Clock(
            name=default.name,
            period=float(clock_period),
            phase=default.phase,
            skew=default.skew,
        )

    def clock_for(name: str) -> Clock:
        # Как graph.clock_for, но с учётом override периода клока по умолчанию.
        if name and name in graph.clocks and name != DEFAULT_CLOCK_NAME:
            return graph.clocks[name]
        return default

    num_gates = graph.num_gates
    sequential = np.array(
        [graph.gates[i].is_sequential for i in range(num_gates)], dtype=bool
    )
    # Тайминг регистров — свойства ячейки библиотеки: в Liberty это дуги, в
    # синтетической библиотеке — прежние константы. float64, чтобы бит-в-бит
    # совпадать с прежними числами.
    clk_to_q = np.array([cell.clk_to_q for cell in cells], dtype=float)
    setup = np.array([cell.setup for cell in cells], dtype=float)
    hold = np.array([cell.hold for cell in cells], dtype=float)

    # Тайминговые векторы — в float64 из клоков, а не из tensor_data (float32):
    # иначе период вроде 0.9 потерял бы точность и бит-в-бит якорь сломался бы.
    launch = np.zeros(num_gates)
    capture = np.empty(num_gates)
    for gate_id in range(num_gates):
        gate = graph.gates[gate_id]
        clock = clock_for(gate.clock)
        if gate.is_sequential:
            launch[gate_id] = clock.phase + clock.skew
            capture[gate_id] = clock.phase + clock.period - clock.skew - setup[gate_id]
        else:
            capture[gate_id] = clock.phase + clock.period - clock.skew

    # Прямой проход. Регистр — исток: его приход не зависит от D-сети.
    # arrival[j] уже включает задержку ячейки j, поэтому delays[j] не прибавляем.
    arrival = np.zeros(num_gates)
    for gate_id in order:
        gate = graph.gates[gate_id]
        if gate.is_sequential:
            arrival[gate_id] = launch[gate_id] + clk_to_q[gate_id] + delays[gate_id]
            continue
        if gate.is_primary_input:
            continue
        if gate.fanin:
            arrival[gate_id] = max(arrival[j] for j in gate.fanin) + delays[gate_id]
        else:
            arrival[gate_id] = delays[gate_id]

    # Приход на D-пин — после прямого прохода: драйвер D-сети может обходиться
    # позже регистра (Кан считает регистр истоком). D-пин не добавляет задержки.
    d_arrival = np.zeros(num_gates)
    for gate_id in order:
        gate = graph.gates[gate_id]
        if gate.is_sequential and gate.fanin:
            d_arrival[gate_id] = max(arrival[j] for j in gate.fanin)

    # Обратный проход. Endpoint'ы (PO, висячие выходы, D-пины) уже стоят на
    # capture своего клока; у комбинационного вентиля требуемое время — минимум
    # по потребителям, где D-пин регистра не вносит задержки.
    required = capture.copy()
    for gate_id in reversed(order):
        gate = graph.gates[gate_id]
        if gate.is_sequential or gate.is_primary_output or not gate.fanout:
            continue
        required[gate_id] = min(
            capture[k] if graph.gates[k].is_sequential else required[k] - delays[k]
            for k in gate.fanout
        )

    slacks = required - arrival
    # У регистра слак — setup-слак D-пина: arrival_times хранит приход на Q.
    slacks[sequential] = capture[sequential] - d_arrival[sequential]

    # Endpoints: выходы схемы, затем D-пины регистров (по возрастанию id).
    dff_ids = [gate_id for gate_id in range(num_gates) if sequential[gate_id]]
    endpoint_list = list(graph.primary_outputs) + dff_ids
    if not endpoint_list:
        endpoint_list = list(order)
    endpoint_ids = np.array(endpoint_list, dtype=int)
    endpoint_arrivals = np.where(
        sequential[endpoint_ids], d_arrival[endpoint_ids], arrival[endpoint_ids]
    )
    endpoint_required = capture[endpoint_ids]
    endpoint_slacks = endpoint_required - endpoint_arrivals

    # Hold — только отчёт, не оптимизируется. Противоположный угол skew:
    # запуск ранний (phase − skew), захват поздний (phase + skew + hold);
    # приход — по кратчайшим путям (min вместо max).
    hold_slacks = np.empty(0, dtype=float)
    if dff_ids:
        min_arrival = np.zeros(num_gates)
        for gate_id in order:
            gate = graph.gates[gate_id]
            if gate.is_sequential:
                clock = clock_for(gate.clock)
                min_arrival[gate_id] = (
                    clock.phase - clock.skew + clk_to_q[gate_id] + delays[gate_id]
                )
                continue
            if gate.is_primary_input:
                continue
            if gate.fanin:
                min_arrival[gate_id] = (
                    min(min_arrival[j] for j in gate.fanin) + delays[gate_id]
                )
            else:
                min_arrival[gate_id] = delays[gate_id]

        hold_values = []
        for gate_id in dff_ids:
            gate = graph.gates[gate_id]
            clock = clock_for(gate.clock)
            earliest = (
                min(min_arrival[j] for j in gate.fanin) if gate.fanin else 0.0
            )
            hold_values.append(earliest - (clock.phase + clock.skew + hold[gate_id]))
        hold_slacks = np.array(hold_values, dtype=float)

    return ExactTiming(
        arrival_times=arrival,
        required_times=required,
        slacks=slacks,
        delays=delays,
        tns=float(np.maximum(0.0, -endpoint_slacks).sum()),
        wns=float(endpoint_slacks.min()),
        clock_period=float(default.period),
        endpoint_ids=endpoint_ids,
        endpoint_arrivals=endpoint_arrivals,
        endpoint_required=endpoint_required,
        hold_slacks=hold_slacks,
        slew=slew_in,
    )