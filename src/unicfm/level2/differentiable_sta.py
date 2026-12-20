"""Дифференцируемый STA: ``max``/``min`` заменены гладким Log-Sum-Exp."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .delay_models import DEFAULT_INPUT_SLEW, NldmDelayModel
from .exact_sta import run_exact_sta
from .geometry import DEFAULT_WIRE_TAU, smooth_net_wire_lengths
from .graph import CircuitGraph
from .library import delay_table, transition_table
from .nldm import DelayTable
from .routing import effective_wire_lengths, estimate_congestion


class DifferentiableSTA(nn.Module):
    """Анализ таймингов с размерами ячеек в виде ``nn.Parameter``."""

    def __init__(
        self,
        graph: CircuitGraph,
        tau: float = 1000.0,
        tns_tau: Optional[float] = None,
        wns_tau: Optional[float] = None,
        clock_period: Optional[float] = None,
        size_bounds: Tuple[float, float] = (0.5, 4.0),
        init_size: float = 1.0,
        dtype: torch.dtype = torch.float32,
        delay_model: Optional[nn.Module] = None,
        wire_length_mode: str = "exact",
        wire_tau: float = DEFAULT_WIRE_TAU,
    ) -> None:
        super().__init__()
        graph.validate_ids()

        self.graph = graph
        if clock_period is not None:
            graph.clock_period = float(clock_period)

        self.tau = float(tau)
        # Разные температуры для TNS (сумма по выходам) и WNS (один минимум).
        self.tns_tau = float(tns_tau if tns_tau is not None else tau)
        self.wns_tau = float(wns_tau if wns_tau is not None else tau)
        self.size_bounds = (float(size_bounds[0]), float(size_bounds[1]))
        self.delay_model = delay_model if delay_model is not None else NldmDelayModel()
        # Длины цепей: точные (геометрия постоянна) или LSE-сглаженные — второй
        # режим нужен, когда координаты сами являются переменными оптимизации.
        if wire_length_mode not in ("exact", "smooth"):
            raise ValueError("wire_length_mode must be 'exact' or 'smooth'")
        self.wire_length_mode = wire_length_mode
        self.wire_tau = float(wire_tau)

        self.sizes = nn.Parameter(
            torch.full((graph.num_gates,), float(init_size), dtype=dtype)
        )
        # Топологию и выходы фиксируем один раз: за время оптимизации они не меняются.
        self._topological_order: Tuple[int, ...] = tuple(graph.topological_order)
        self._primary_outputs: Tuple[int, ...] = tuple(graph.primary_outputs) or self._topological_order
        # Регистры: Q — startpoint, D-пин — endpoint; размер — переменная поиска.
        self._sequential: Tuple[bool, ...] = tuple(
            graph.gates[i].is_sequential for i in range(graph.num_gates)
        )
        self._dff_ids: Tuple[int, ...] = tuple(
            i for i in range(graph.num_gates) if self._sequential[i]
        )
        self._endpoints: Tuple[int, ...] = (
            tuple(graph.primary_outputs) + self._dff_ids
        ) or self._topological_order
        # NLDM-таблицы задержки и фронта по id вентиля — для прямого прохода.
        cells = [graph.cell_for(graph.gates[i].type) for i in range(graph.num_gates)]
        self._delay_tables: Tuple[Optional[DelayTable], ...] = tuple(
            delay_table(cell) for cell in cells
        )
        self._transition_tables: Tuple[Optional[DelayTable], ...] = tuple(
            transition_table(cell) for cell in cells
        )
        self._input_slew = float(DEFAULT_INPUT_SLEW)
        # Hold: ранний запуск (phase − skew) и поздний захват (phase + skew + hold);
        # от размеров не зависят, считаются один раз.
        early_launch = np.zeros(graph.num_gates, dtype=np.float64)
        late_capture = np.zeros(graph.num_gates, dtype=np.float64)
        for gate_id, gate in graph.gates.items():
            if not gate.is_sequential:
                continue
            clock = graph.clock_for(gate.clock)
            early_launch[gate_id] = float(clock.phase) - float(clock.skew)
            late_capture[gate_id] = (
                float(clock.phase)
                + float(clock.skew)
                + float(graph.cell_for(gate.type).hold)
            )
        self._early_launch = torch.as_tensor(
            early_launch, dtype=dtype, device=self.sizes.device
        )
        self._late_capture = torch.as_tensor(
            late_capture, dtype=dtype, device=self.sizes.device
        )

    # ------------------------------------------------------------ сглаживание

    def smooth_max(self, values: torch.Tensor) -> torch.Tensor:
        """Гладкий аналог ``values.max()`` (LSE); производная — веса softmax."""
        return torch.logsumexp(self.tau * values, dim=0) / self.tau

    def smooth_min(self, values: torch.Tensor) -> torch.Tensor:
        """Гладкий аналог ``values.min()`` — снизу от настоящего минимума."""
        return -torch.logsumexp(-self.tau * values, dim=0) / self.tau

    # -------------------------------------------------------------- служебное

    def _index(self, gate_ids: Sequence[int]) -> torch.Tensor:
        return torch.as_tensor(list(gate_ids), dtype=torch.long, device=self.sizes.device)

    def compute_delays(self, sizes: torch.Tensor) -> torch.Tensor:
        data = self.graph.tensor_data(sizes.dtype, sizes.device)
        loads = self.graph.compute_loads(sizes)
        # NLDM-модели нужны таблицы и входной фронт; у модели Элмора таких
        # аргументов нет, поэтому набор дополняется только для неё.
        extra = {}
        if isinstance(self.delay_model, NldmDelayModel):
            extra = {
                "tables": self._delay_tables,
                "slew": self.compute_input_slew(sizes, loads),
            }
        return self.delay_model(
            sizes,
            loads,
            data["r_on"],
            data["c_out"],
            data["d_int"],
            wire_length=self._wire_lengths(sizes),
            wire_resistance_per_length=data["wire_r_per_length"],
            wire_capacitance_per_length=self.graph.c_wire_per_length,
            wire_delay_coefficient=self.graph.wire_delay_coefficient,
            **extra,
        )

    def compute_input_slew(
        self, sizes: torch.Tensor, loads: torch.Tensor
    ) -> torch.Tensor:
        """Входной фронт каждой ячейки: распространение slew по топологии.

        Истоки — DEFAULT_INPUT_SLEW; вход — гладкий max фронтов драйверов,
        выход — из таблицы переходов (без таблицы фронт не меняется).
        """
        input_slew = torch.full(
            (), self._input_slew, dtype=sizes.dtype, device=sizes.device
        )
        slew_in: List[torch.Tensor] = [input_slew] * self.graph.num_gates
        slew_out: List[torch.Tensor] = [input_slew] * self.graph.num_gates
        for gate_id in self._topological_order:
            gate = self.graph.gates[gate_id]
            if gate.is_sequential or gate.is_primary_input:
                continue
            if gate.fanin:
                slew_in[gate_id] = self.smooth_max(
                    torch.stack([slew_out[j] for j in gate.fanin])
                )
            table = self._transition_tables[gate_id]
            if table is None:
                slew_out[gate_id] = slew_in[gate_id]
                continue
            slew_out[gate_id] = table.evaluate_torch(
                slew_in[gate_id].reshape(1),
                (loads[gate_id] / sizes[gate_id]).reshape(1),
            ).reshape(())
        return torch.stack(slew_in)

    def _wire_lengths(self, sizes: torch.Tensor) -> torch.Tensor:
        """Длины цепей (N,): точные или LSE-сглаженные по координатам, с detour."""
        if self.wire_length_mode == "smooth":
            lengths = smooth_net_wire_lengths(
                self.graph,
                tau=self.wire_tau,
                dtype=sizes.dtype,
                device=sizes.device,
            )
            if self.graph.congestion_alpha:
                # Загруженность — константа по координатам (биннинг недифференцируем):
                # градиент по координатам идёт через сглаженную длину.
                routing = estimate_congestion(self.graph)
                lengths = effective_wire_lengths(
                    lengths, routing.per_net, self.graph.congestion_alpha
                )
            return lengths
        # Точный режим: tensor_data уже применяет detour к длинам.
        return self.graph.wire_lengths(dtype=sizes.dtype, device=sizes.device)

    # ------------------------------------------------------------ прямой ход

    def forward(self) -> Dict[str, torch.Tensor]:
        sizes = self.sizes
        delays = self.compute_delays(sizes)
        data = self.graph.tensor_data(sizes.dtype, sizes.device)
        launch_time = data["launch_time"]
        capture_time = data["capture_time"]
        clk_to_q = data["clk_to_q"]
        zero = torch.zeros((), dtype=sizes.dtype, device=sizes.device)

        # Прямой проход: время прихода на выход каждой ячейки. Регистр — исток:
        # приход на Q = launch + clk_to_q (+ проводной член Q-сети в delays).
        # Параллельно считается ранний приход (min вместо max) — он нужен hold.
        arrival: List[torch.Tensor] = [zero] * self.graph.num_gates
        earliest: List[torch.Tensor] = [zero] * self.graph.num_gates
        for gate_id in self._topological_order:
            gate = self.graph.gates[gate_id]
            if gate.is_sequential:
                arrival[gate_id] = launch_time[gate_id] + clk_to_q[gate_id] + delays[gate_id]
                # Ранний запуск: фаза − skew (противоположный угол skew).
                earliest[gate_id] = (
                    self._early_launch[gate_id] + clk_to_q[gate_id] + delays[gate_id]
                )
            elif gate.is_primary_input:
                # На входе схемы сигнал есть с нулевого момента.
                arrival[gate_id] = zero
                earliest[gate_id] = zero
            elif gate.fanin:
                # arrival[j] уже включает задержку ячейки j.
                fanin_arrival = torch.stack([arrival[gate_id_] for gate_id_ in gate.fanin])
                arrival[gate_id] = self.smooth_max(fanin_arrival) + delays[gate_id]
                fanin_earliest = torch.stack(
                    [earliest[gate_id_] for gate_id_ in gate.fanin]
                )
                earliest[gate_id] = self.smooth_min(fanin_earliest) + delays[gate_id]
            else:
                # Источник без входов (константа): время прихода равно его задержке.
                arrival[gate_id] = delays[gate_id]
                earliest[gate_id] = delays[gate_id]

        # Приход на D-пин — после прямого прохода: драйвер D-сети может обходиться
        # позже регистра (Кан считает регистр истоком). D-пин не добавляет задержки.
        d_arrival: Dict[int, torch.Tensor] = {}
        for gate_id in self._dff_ids:
            fanin = self.graph.gates[gate_id].fanin
            d_arrival[gate_id] = (
                self.smooth_max(torch.stack([arrival[j] for j in fanin]))
                if fanin
                else zero
            )

        # Hold: ранний приход на D минус поздний захват (phase + skew + hold).
        # Сглаженный min занижает ранний приход, поэтому слак консервативен.
        hold_slacks = torch.zeros(0, dtype=sizes.dtype, device=sizes.device)
        if self._dff_ids:
            hold_values = []
            for gate_id in self._dff_ids:
                fanin = self.graph.gates[gate_id].fanin
                earliest_d = (
                    self.smooth_min(torch.stack([earliest[j] for j in fanin]))
                    if fanin
                    else zero
                )
                hold_values.append(earliest_d - self._late_capture[gate_id])
            hold_slacks = torch.stack(hold_values)

        # Обратный проход: endpoint'ы стоят на capture своего клока; у комбинационного
        # вентиля required — минимум по потребителям, D-пин регистра без задержки.
        required: List[torch.Tensor] = [
            capture_time[i] for i in range(self.graph.num_gates)
        ]
        for gate_id in reversed(self._topological_order):
            gate = self.graph.gates[gate_id]
            if gate.is_sequential or gate.is_primary_output or not gate.fanout:
                continue
            fanout_required = torch.stack(
                [
                    capture_time[k] if self._sequential[k] else required[k] - delays[k]
                    for k in gate.fanout
                ]
            )
            required[gate_id] = self.smooth_min(fanout_required)

        arrival_times = torch.stack(arrival)
        required_times = torch.stack(required)
        slacks = required_times - arrival_times
        if self._dff_ids:
            dff_index = self._index(self._dff_ids)
            d_arrivals = torch.stack([d_arrival[i] for i in self._dff_ids])
            # Слак регистра — setup-слак D-пина: arrival_times хранит приход на Q.
            slacks = slacks.index_copy(
                0, dff_index, capture_time[dff_index] - d_arrivals
            )

        # TNS/WNS по всем endpoints: выходы схемы и D-пины регистров.
        endpoints = self._index(self._endpoints)
        endpoint_arrivals = torch.stack(
            [
                d_arrival[i] if self._sequential[i] else arrival[i]
                for i in self._endpoints
            ]
        )
        endpoint_required = capture_time[endpoints]
        endpoint_slacks = endpoint_required - endpoint_arrivals

        tns = torch.relu(-endpoint_slacks).sum()
        wns = endpoint_slacks.min()
        # Softplus — гладкий аналог relu для TNS.
        tns_smooth = F.softplus(-self.tns_tau * endpoint_slacks).sum() / self.tns_tau
        wns_smooth = -torch.logsumexp(-self.wns_tau * endpoint_slacks, dim=0) / self.wns_tau

        return {
            "delays": delays,
            "arrival_times": arrival_times,
            "required_times": required_times,
            "slacks": slacks,
            "endpoint_slacks": endpoint_slacks,
            "endpoint_arrivals": endpoint_arrivals,
            "endpoint_required": endpoint_required,
            "tns": tns,
            "wns": wns,
            "tns_smooth": tns_smooth,
            "wns_smooth": wns_smooth,
            "hold_slacks": hold_slacks,
            "hold_wns": (
                hold_slacks.min() if hold_slacks.numel() else zero
            ),
            "delay": endpoint_arrivals.max(),
            "total_area": self.graph.area(sizes),
            "total_power": self.graph.power(sizes),
        }

    # ------------------------------------------------------------- функция потерь

    def loss(
        self,
        area_weight: float = 0.1,
        hold_weight: float = 0.0,
        target_area: Optional[float] = None,
        mu_area: float = 0.0,
        target_power: Optional[float] = None,
        mu_power: float = 0.0,
    ) -> torch.Tensor:
        """J = TNS_smooth + w_hold · Hold + w_area · Area и необязательные штрафы.

        Hold-член — softplus от отрицательных hold-слаков.
        """
        result = self()
        value = result["tns_smooth"] + area_weight * result["total_area"]
        if hold_weight and result["hold_slacks"].numel():
            value = value + float(hold_weight) * (
                F.softplus(-self.tns_tau * result["hold_slacks"]).sum() / self.tns_tau
            )
        if target_area is not None and mu_area:
            value = value + mu_area * (result["total_area"] - target_area) ** 2
        if target_power is not None and mu_power:
            value = value + mu_power * (result["total_power"] - target_power) ** 2
        return value

    # ---------------------------------------------------------------- отчётность

    @torch.no_grad()
    def metrics(self) -> Dict[str, float]:
        """Точные метрики по классическому STA — то, что попадает в отчёт."""
        exact = run_exact_sta(self.graph, self.current_sizes())
        sizes = self.sizes
        # Задержка — по всем endpoints (выходы и D-пины), как в forward().
        return {
            "tns": exact.tns,
            "wns": exact.wns,
            "delay": float(exact.endpoint_arrivals.max()),
            "area": float(self.graph.area(sizes)),
            "power": float(self.graph.power(sizes)),
            "clock_period": float(self.graph.clock_period),
            # Hold: худший слак по D-пинам (точный STA); без регистров — 0.
            "hold_wns": float(exact.hold_slacks.min()) if exact.hold_slacks.size else 0.0,
        }

    @torch.no_grad()
    def smooth_metrics(self) -> Dict[str, float]:
        """Сглаженные TNS/WNS — нужны, чтобы измерять погрешность аппроксимации."""
        result = self()
        return {
            "tns": float(result["tns"]),
            "wns": float(result["wns"]),
            "delay": float(result["delay"]),
        }

    def get_gradients(self, objective: str = "tns_smooth") -> Dict[str, object]:
        """Градиенты метрики по размерам и топ-10 самых влиятельных ячеек."""
        result = self()
        grad = torch.autograd.grad(result[objective], self.sizes)[0]
        gradients = grad.detach().cpu().numpy().astype(float)
        order = np.argsort(np.abs(gradients))[::-1]
        return {
            "gradients": gradients,
            "top_gates": [int(i) for i in order[:10]],
            "max_abs_gradient": float(np.abs(gradients).max()),
            "mean_abs_gradient": float(np.abs(gradients).mean()),
        }

    def critical_path(self) -> List[int]:
        """Критический путь по точному STA (не зависит от температуры).

        Путь идёт от худшего endpoint (выход или D-пин регистра) назад к истоку —
        входу схемы или Q регистра; разрез D→Q не пересекается.
        """
        exact = run_exact_sta(self.graph, self.current_sizes())

        endpoint_slacks = exact.endpoint_required - exact.endpoint_arrivals
        current = int(exact.endpoint_ids[int(np.argmin(endpoint_slacks))])

        # Идём назад по входам, выбирая самый поздний по времени прихода.
        path = [current]
        while self.graph.gates[current].fanin:
            fanin = self.graph.gates[current].fanin
            scores = [float(exact.arrival_times[j]) for j in fanin]
            current = fanin[int(np.argmax(scores))]
            path.append(current)
            if self.graph.gates[current].is_sequential:
                break  # Q регистра — исток таймингового пути

        return list(reversed(path))

    # -------------------------------------------------------------- утилиты

    def set_temperature(self, tau: float) -> None:
        self.tau = float(tau)

    def reset_sizes(self, value: float = 1.0) -> None:
        with torch.no_grad():
            self.sizes.fill_(float(value))
        self.sizes.grad = None

    def set_sizes(self, sizes: np.ndarray) -> None:
        # Это «переставить параметр», а не часть вычислительного графа.
        with torch.no_grad():
            self.sizes.copy_(
                torch.as_tensor(sizes, dtype=self.sizes.dtype, device=self.sizes.device)
            )
        self.sizes.grad = None

    def current_sizes(self) -> np.ndarray:
        return self.sizes.detach().cpu().numpy().astype(float).copy()
