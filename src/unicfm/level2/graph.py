"""Граф схемы: вентили, клоки, геометрия, тензорные данные и доступ к библиотеке."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .geometry import (
    DEFAULT_WIRE_LENGTH_MODEL,
    WIRE_CAPACITANCE_PER_LENGTH,
    WIRE_DELAY_COEFFICIENT,
    WIRE_RESISTANCE_PER_LENGTH,
    net_wire_lengths,
)
from .library import (
    DFF_CLK_TO_Q,
    DFF_HOLD,
    DFF_SETUP,
    LIBRARY_COLUMNS,
    Cell,
    CellLibrary,
    builtin_library,
)
from .routing import effective_wire_lengths, estimate_congestion

# Имя клока по умолчанию: синтетический клок ISCAS'89 и комбинационных выходов.
DEFAULT_CLOCK_NAME = "clk"


@dataclass(frozen=True)
class Clock:
    """Клок: период, фаза стартового фронта и оценка skew (нс).

    skew — константная оценка на клок: прибавляется к launch и вычитается
    из capture. Propagated CTS в MVP нет.
    """

    name: str
    period: float
    phase: float = 0.0
    skew: float = 0.0


@dataclass
class Gate:
    """Один логический вентиль; fanin/fanout хранят id. Нулевая геометрия — размещения нет."""

    id: int
    type: str
    fanin: List[int] = field(default_factory=list)
    fanout: List[int] = field(default_factory=list)
    is_primary_input: bool = False
    is_primary_output: bool = False
    name: str = ""
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0
    region: str = ""
    # Слой металла цепи, которую драйвит эта ячейка: r на длину делится на номер.
    metal_layer: int = 1
    # Имя клока регистра (DFF); у комбинационных ячеек пустое.
    clock: str = ""
    # Кубы BLIF для LOGIC/CONST: у канонических типов семантика точна по имени,
    # а нераспознанная функция и значение константы восстановимы только из таблицы.
    truth_table: Optional[List[str]] = None

    @property
    def is_sink(self) -> bool:
        """Вентиль без потребителей — то есть выход схемы."""
        return not self.fanout

    @property
    def is_sequential(self) -> bool:
        """Регистр: D-пин — endpoint, Q — startpoint (тайминговый разрез D→Q)."""
        return self.type == "DFF"


@dataclass
class CircuitGraph:
    """DAG вентилей; id идут подряд ``0..N-1`` и используются как индексы тензоров."""

    name: str = "circuit"
    clock_period: float = 10.0
    gates: Dict[int, Gate] = field(default_factory=dict)
    primary_inputs: List[int] = field(default_factory=list)
    primary_outputs: List[int] = field(default_factory=list)
    # Геометрия: явные границы die (если не заданы — считаются по ячейкам),
    # именованные регионы и запрещённые области в формате (x0, y0, x1, y1).
    die_bounds: Optional[Tuple[float, float, float, float]] = None
    regions: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)
    blockages: List[Tuple[float, float, float, float]] = field(default_factory=list)
    # Именованные клоки; "clk" по умолчанию строится из clock_period.
    clocks: Dict[str, Clock] = field(default_factory=dict)
    placement_mode: str = "flat"
    # Физика межсоединений: базовые коэффициенты провода; сопротивление на длину
    # делится на номер слоя металла цепи (Gate.metal_layer), ёмкость общая.
    c_wire_per_length: float = WIRE_CAPACITANCE_PER_LENGTH
    r_wire_per_length: float = WIRE_RESISTANCE_PER_LENGTH
    wire_delay_coefficient: float = WIRE_DELAY_COEFFICIENT
    # Модель длины цепи: hpwl (полупериметр bbox) или steiner (оценка Штейнера).
    wire_length_model: str = DEFAULT_WIRE_LENGTH_MODEL
    # Detour от загруженности трассировки: L_eff = L * (1 + alpha * congestion).
    # Ноль — трассировка выключена, длины цепей остаются геометрическими.
    congestion_alpha: float = 0.0
    # Библиотека ячеек; поле в конце, чтобы не сдвигать позиционные аргументы.
    library: CellLibrary = field(default_factory=builtin_library)
    _topological_order: Optional[List[int]] = field(default=None, init=False, repr=False)
    _tensor_cache: Dict[
        Tuple[torch.dtype, str, float, tuple, str, tuple, float, tuple, tuple, str],
        Dict[str, torch.Tensor],
    ] = field(default_factory=dict, init=False, repr=False)

    # ------------------------------------------------------------- построение

    def add_gate(self, gate: Gate) -> Gate:
        if gate.id in self.gates:
            raise ValueError(f"Gate id {gate.id} already exists")
        self.gates[gate.id] = gate
        if gate.is_primary_input:
            self.primary_inputs.append(gate.id)
        if gate.is_primary_output:
            self.primary_outputs.append(gate.id)
        self._invalidate()
        return gate

    def add_edge(self, from_id: int, to_id: int) -> None:
        if from_id not in self.gates or to_id not in self.gates:
            raise ValueError(f"Cannot connect {from_id} -> {to_id}: unknown gate")
        # Повторная связь того же направления — не ошибка, просто ничего не делаем.
        if to_id in self.gates[from_id].fanout:
            return
        self.gates[from_id].fanout.append(to_id)
        self.gates[to_id].fanin.append(from_id)
        self._invalidate()

    def cell_for(self, gate_type: str) -> Cell:
        """Ячейка библиотеки для типа вентиля; неизвестный тип — ``LOGIC``."""
        cell = self.library.find(gate_type)
        if cell is not None:
            return cell
        fallback = self.library.find("LOGIC")
        if fallback is None:
            raise ValueError(
                f"Library {self.library.name!r} has no cell for {gate_type!r} "
                "and no LOGIC fallback"
            )
        return fallback

    def gate_parameters(self, gate_type: str) -> Tuple[float, ...]:
        """Параметры физики ячейки в порядке :data:`LIBRARY_COLUMNS`."""
        return self.cell_for(gate_type).parameters()

    def mark_primary_input(self, gate_id: int) -> None:
        gate = self.gates[gate_id]
        gate.is_primary_input = True
        if gate_id not in self.primary_inputs:
            self.primary_inputs.append(gate_id)

    def mark_primary_output(self, gate_id: int) -> None:
        gate = self.gates[gate_id]
        gate.is_primary_output = True
        if gate_id not in self.primary_outputs:
            self.primary_outputs.append(gate_id)

    def default_clock(self) -> Clock:
        """Клок по умолчанию: явный "clk", если зарегистрирован, иначе из clock_period."""
        explicit = self.clocks.get(DEFAULT_CLOCK_NAME)
        if explicit is not None:
            return explicit
        return Clock(name=DEFAULT_CLOCK_NAME, period=float(self.clock_period))

    def clock_for(self, name: str) -> Clock:
        """Клок по имени; пустое или неизвестное имя — клок по умолчанию."""
        if name and name in self.clocks:
            return self.clocks[name]
        return self.default_clock()

    def _invalidate(self) -> None:
        """Сбросить зависящие от топологии кэши."""
        self._topological_order = None
        self._tensor_cache.clear()

    # --------------------------------------------------------------- структура

    def validate_ids(self) -> None:
        if sorted(self.gates) != list(range(len(self.gates))):
            raise ValueError("Gate ids must form a contiguous range 0..N-1")

    @property
    def topological_order(self) -> List[int]:
        """Порядок, в котором вентили можно обходить по одному разу."""
        if self._topological_order is None:
            self._topological_order = self._compute_topological_order()
        return self._topological_order

    def _compute_topological_order(self) -> List[int]:
        """Алгоритм Кана (детерминированный); регистры рвут циклы разрезом D→Q."""
        in_degree = {
            gate_id: 0 if gate.is_sequential else len(gate.fanin)
            for gate_id, gate in self.gates.items()
        }
        ready = sorted(gate_id for gate_id, degree in in_degree.items() if degree == 0)
        order: List[int] = []

        while ready:
            gate_id = ready.pop(0)
            order.append(gate_id)
            for fanout_id in sorted(self.gates[gate_id].fanout):
                # D-пин регистра не ждёт драйверов: его приход — endpoint.
                if self.gates[fanout_id].is_sequential:
                    continue
                in_degree[fanout_id] -= 1
                if in_degree[fanout_id] == 0:
                    ready.append(fanout_id)
            ready.sort()

        # Если обошли не все вентили, значит часть застряла в цикле.
        if len(order) != len(self.gates):
            raise ValueError("Graph contains a cycle - not a DAG")
        return order

    @property
    def num_gates(self) -> int:
        return len(self.gates)

    @property
    def num_edges(self) -> int:
        return sum(len(gate.fanout) for gate in self.gates.values())

    # ------------------------------------------------ данные для автограда

    def tensor_data(
        self, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None
    ) -> Dict[str, torch.Tensor]:
        """Параметры библиотеки, рёбра, длины цепей и тайминг регистров тензорами.

        Кэшируется по всему, что меняет эти векторы на том же графе.
        """
        layers = tuple(self.gates[i].metal_layer for i in range(self.num_gates))
        gate_clocks = tuple(self.gates[i].clock for i in range(self.num_gates))
        clocks_snapshot = tuple(
            sorted(
                (clock.name, float(clock.period), float(clock.phase), float(clock.skew))
                for clock in self.clocks.values()
            )
        )
        key = (
            dtype,
            str(device),
            float(self.congestion_alpha),
            tuple(self.blockages),
            str(self.wire_length_model),
            layers,
            float(self.clock_period),
            gate_clocks,
            clocks_snapshot,
            self.library.hash,
        )
        cached = self._tensor_cache.get(key)
        if cached is not None:
            return cached

        self.validate_ids()
        params = [self.gate_parameters(self.gates[i].type) for i in range(self.num_gates)]
        data = {
            column: torch.tensor([p[index] for p in params], dtype=dtype, device=device)
            for index, column in enumerate(LIBRARY_COLUMNS)
        }

        # Рёбра храним двумя массивами «откуда -> куда»: так загрузку ёмкостей
        # можно посчитать одним index_add вместо цикла по вентилям.
        src: List[int] = []
        dst: List[int] = []
        for gate in self.gates.values():
            for fanout_id in gate.fanout:
                src.append(gate.id)
                dst.append(fanout_id)

        data["edge_src"] = torch.tensor(src, dtype=torch.long, device=device)
        data["edge_dst"] = torch.tensor(dst, dtype=torch.long, device=device)

        # Длина цепи на выходе каждого вентиля: HPWL по её пинам, с detour от
        # загруженности при включённой трассировке. Кладётся в тот же кэш,
        # поэтому смена размещения обязана его сбрасывать (_invalidate).
        lengths = net_wire_lengths(self, dtype=dtype, device=device, model=self.wire_length_model)
        congestion = torch.zeros(self.num_gates, dtype=dtype, device=device)
        if self.congestion_alpha:
            routing = estimate_congestion(self)
            lengths = effective_wire_lengths(lengths, routing.per_net, self.congestion_alpha)
            congestion = torch.as_tensor(routing.per_gate, dtype=dtype, device=device)
        data["wire_length"] = lengths
        data["congestion"] = congestion

        # Слой металла цепи и сопротивление на длину: r_ℓ = r_base / ℓ (ёмкость общая).
        metal_layer = torch.tensor(layers, dtype=dtype, device=device)
        data["metal_layer"] = metal_layer
        data["wire_r_per_length"] = self.r_wire_per_length / metal_layer.clamp_min(1.0)

        # Тайминг регистров: Q — startpoint (launch + clk_to_q), D-пин — endpoint
        # (capture − setup); у комбинационных ячеек capture — фронт их клока.
        sequential = [self.gates[i].is_sequential for i in range(self.num_gates)]
        gate_clock = [self.clock_for(self.gates[i].clock) for i in range(self.num_gates)]
        cells = [self.cell_for(self.gates[i].type) for i in range(self.num_gates)]
        data["is_sequential"] = torch.tensor(
            [float(flag) for flag in sequential], dtype=dtype, device=device
        )
        data["clk_to_q"] = torch.tensor(
            [cell.clk_to_q if flag else 0.0 for cell, flag in zip(cells, sequential)],
            dtype=dtype,
            device=device,
        )
        data["setup"] = torch.tensor(
            [cell.setup if flag else 0.0 for cell, flag in zip(cells, sequential)],
            dtype=dtype,
            device=device,
        )
        data["hold"] = torch.tensor(
            [cell.hold if flag else 0.0 for cell, flag in zip(cells, sequential)],
            dtype=dtype,
            device=device,
        )
        data["launch_time"] = torch.tensor(
            [
                clock.phase + clock.skew if flag else 0.0
                for flag, clock in zip(sequential, gate_clock)
            ],
            dtype=dtype,
            device=device,
        )
        data["capture_time"] = torch.tensor(
            [
                clock.phase + clock.period - clock.skew - (cell.setup if flag else 0.0)
                for flag, clock, cell in zip(sequential, gate_clock, cells)
            ],
            dtype=dtype,
            device=device,
        )

        self._tensor_cache[key] = data
        return data

    def wire_lengths(
        self, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Длины цепей по текущему размещению (N,); без размещения — нули."""
        return self.tensor_data(dtype=dtype, device=device)["wire_length"]

    def gate_congestion(
        self, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Локальная загруженность по ячейкам (N,); без трассировки — нули."""
        return self.tensor_data(dtype=dtype, device=device)["congestion"]

    def compute_loads(self, sizes: torch.Tensor) -> torch.Tensor:
        """Нагрузка выходов: ёмкость цепи («пол + длина») плюс входные ёмкости потребителей."""
        data = self.tensor_data(sizes.dtype, sizes.device)
        loads = data["c_wire"] + self.c_wire_per_length * data["wire_length"]
        if data["edge_src"].numel():
            fanout_load = data["c_in"][data["edge_dst"]] * sizes[data["edge_dst"]]
            loads = loads.index_add(0, data["edge_src"], fanout_load)
        return loads

    def area(self, sizes: torch.Tensor) -> torch.Tensor:
        data = self.tensor_data(sizes.dtype, sizes.device)
        return torch.sum(data["area_per_unit"] * sizes)

    def power(self, sizes: torch.Tensor) -> torch.Tensor:
        # Квадратичный член — грубая модель динамической мощности.
        data = self.tensor_data(sizes.dtype, sizes.device)
        return torch.sum(data["power_beta"] * sizes + data["power_gamma"] * sizes * sizes)

    def __repr__(self) -> str:  # pragma: no cover - вспомогательное для отладки
        return (
            f"CircuitGraph(name={self.name!r}, gates={self.num_gates}, "
            f"edges={self.num_edges}, clock_period={self.clock_period})"
        )
