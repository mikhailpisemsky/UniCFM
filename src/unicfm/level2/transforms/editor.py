"""Транзакционный редактор графа: правки на копии, сборка нового графа.

Трансформации не мутируют исходный ``CircuitGraph``: редактор работает на
глубокой копии вентилей, а ``finalize`` собирает новый граф с непрерывными
id ``0..N-1`` (контракт тензорных индексов), переносит конфигурацию схемы
и проверяет ацикличность. Исходные id сохраняются до финализации, поэтому
карта «старый id → новый id» возвращается вместе с результатом.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..graph import CircuitGraph, Gate


@dataclass
class TransformResult:
    """Новый граф плюс метаданные, нужные приёмке кандидата.

    ``gate_map`` — id выживших вентилей *исходного* графа в новые id
    (созданные редактором вентили в карту не входят: перенос размеров
    исходного графа должен покрываться картой без лишних ключей);
    ``register_map`` — соответствие регистров (для retiming удалённый
    регистр отображается в ближайший по смыслу новый); ``latency_change`` —
    добавленная латентность в тактах (конвейеризация: +1 на стадию,
    retiming: 0).
    """

    graph: CircuitGraph
    gate_map: Dict[int, int]
    register_map: Dict[int, int]
    latency_change: int
    name: str
    details: str = ""


class GraphEditor:
    """Правки на копии графа; рёбра меняются только методами редактора.

    Поля вентиля (тип, имя, таблицу истинности) допускается менять напрямую
    через ``gates`` — например, при сворачивании в константу; связность
    (fanin/fanout) — только через ``add_edge``/``remove_edge``/``set_fanin``.
    """

    def __init__(self, graph: CircuitGraph) -> None:
        self.source = graph
        self.gates: Dict[int, Gate] = copy.deepcopy(graph.gates)
        self._next_id = max(graph.gates, default=-1) + 1
        self._primary_inputs: List[int] = list(graph.primary_inputs)
        self._primary_outputs: List[int] = list(graph.primary_outputs)

    # ------------------------------------------------------------------ рёбра

    def add_edge(self, from_id: int, to_id: int) -> None:
        if from_id not in self.gates or to_id not in self.gates:
            raise ValueError(f"Cannot connect {from_id} -> {to_id}: unknown gate")
        if to_id in self.gates[from_id].fanout:
            return
        self.gates[from_id].fanout.append(to_id)
        self.gates[to_id].fanin.append(from_id)

    def remove_edge(self, from_id: int, to_id: int) -> None:
        if to_id not in self.gates[from_id].fanout:
            return
        self.gates[from_id].fanout.remove(to_id)
        self.gates[to_id].fanin.remove(from_id)

    def set_fanin(self, gate_id: int, sources: Sequence[int]) -> None:
        """Полностью заменить входы вентиля, аккуратно сняв старые рёбра."""
        for src in list(self.gates[gate_id].fanin):
            self.remove_edge(src, gate_id)
        for src in sources:
            self.add_edge(src, gate_id)

    # ---------------------------------------------------------------- вентили

    def add_gate(
        self,
        gate_type: str,
        fanin: Sequence[int] = (),
        name: str = "",
        clock: str = "",
        truth_table: Optional[List[str]] = None,
        geometry_from: Optional[int] = None,
    ) -> int:
        """Добавить вентиль с новым id; геометрию можно унаследовать от образца."""
        gate = Gate(
            id=self._next_id,
            type=gate_type,
            name=name,
            clock=clock,
            truth_table=list(truth_table) if truth_table is not None else None,
        )
        if geometry_from is not None:
            sample = self.gates[geometry_from]
            gate.x, gate.y = sample.x, sample.y
            gate.width, gate.height = sample.width, sample.height
            gate.region = sample.region
            gate.metal_layer = sample.metal_layer
        self.gates[gate.id] = gate
        self._next_id += 1
        for src in fanin:
            self.add_edge(src, gate.id)
        return gate.id

    def remove_gate(self, gate_id: int) -> None:
        """Удалить вентиль без потребителей, сняв его входные рёбра."""
        gate = self.gates[gate_id]
        if gate.fanout:
            raise ValueError(
                f"Gate {gate_id} still drives {gate.fanout}: rewire consumers first"
            )
        for src in list(gate.fanin):
            self.remove_edge(src, gate_id)
        del self.gates[gate_id]
        if gate_id in self._primary_inputs:
            self._primary_inputs.remove(gate_id)
        if gate_id in self._primary_outputs:
            self._primary_outputs.remove(gate_id)

    def bypass_gate(self, gate_id: int) -> None:
        """Выкинуть одно-входовой вентиль: потребители получают его драйвер."""
        gate = self.gates[gate_id]
        if len(gate.fanin) != 1:
            raise ValueError(f"Gate {gate_id} is not single-input: cannot bypass")
        driver = gate.fanin[0]
        for consumer in list(gate.fanout):
            self.remove_edge(gate_id, consumer)
            self.add_edge(driver, consumer)
        if gate.is_primary_output:
            self.set_primary_output(gate_id, False)
            self.set_primary_output(driver, True)
        self.remove_gate(gate_id)

    def merge_gate(self, gate_id: int, into_id: int) -> None:
        """Слить дубликат в канонический вентиль: потребители и флаг выхода."""
        gate = self.gates[gate_id]
        for consumer in list(gate.fanout):
            self.remove_edge(gate_id, consumer)
            self.add_edge(into_id, consumer)
        if gate.is_primary_output:
            self.set_primary_output(gate_id, False)
            self.set_primary_output(into_id, True)
        self.remove_gate(gate_id)

    def set_primary_output(self, gate_id: int, flag: bool) -> None:
        gate = self.gates[gate_id]
        gate.is_primary_output = flag
        if flag and gate_id not in self._primary_outputs:
            self._primary_outputs.append(gate_id)
        if not flag and gate_id in self._primary_outputs:
            self._primary_outputs.remove(gate_id)

    # ----------------------------------------------------------------- сборка

    def finalize(self) -> Tuple[CircuitGraph, Dict[int, int]]:
        """Собрать новый граф с непрерывными id и полной картой id редактора в новые."""
        src = self.source
        graph = CircuitGraph(
            name=src.name,
            clock_period=src.clock_period,
            die_bounds=src.die_bounds,
            regions=dict(src.regions),
            blockages=list(src.blockages),
            clocks=dict(src.clocks),
            placement_mode=src.placement_mode,
            c_wire_per_length=src.c_wire_per_length,
            r_wire_per_length=src.r_wire_per_length,
            wire_delay_coefficient=src.wire_delay_coefficient,
            wire_length_model=src.wire_length_model,
            congestion_alpha=src.congestion_alpha,
            library=src.library,
        )
        gate_map = {old: new for new, old in enumerate(sorted(self.gates))}
        for old in sorted(self.gates):
            gate = self.gates[old]
            graph.add_gate(
                Gate(
                    id=gate_map[old],
                    type=gate.type,
                    name=gate.name,
                    x=gate.x,
                    y=gate.y,
                    width=gate.width,
                    height=gate.height,
                    region=gate.region,
                    metal_layer=gate.metal_layer,
                    clock=gate.clock,
                    truth_table=list(gate.truth_table) if gate.truth_table is not None else None,
                )
            )
        for gate_id in self._primary_inputs:
            graph.mark_primary_input(gate_map[gate_id])
        for gate_id in self._primary_outputs:
            graph.mark_primary_output(gate_map[gate_id])
        for old, gate in self.gates.items():
            for dst in gate.fanout:
                graph.add_edge(gate_map[old], gate_map[dst])
        # Проверка контракта: DAG (регистры рвут циклы) и непрерывные id.
        graph.validate_ids()
        graph.topological_order
        return graph, gate_map


def make_result(
    editor: GraphEditor,
    name: str,
    details: str = "",
    latency_change: int = 0,
    register_map: Optional[Dict[int, int]] = None,
) -> TransformResult:
    """Финализировать правки и собрать результат с картами соответствия.

    ``register_map`` при явной передаче — «id регистра исходного графа →
    id регистра в редакторе»; по умолчанию — выжившие регистры сами в себя.
    В результат попадает только карта исходных вентилей: полная карта
    (включая созданные редактором) нужна лишь для трансляции регистров.
    """
    graph, full_map = editor.finalize()
    gate_map = {old: new for old, new in full_map.items() if old in editor.source.gates}
    if register_map is None:
        register_map = {
            old: full_map[old]
            for old, gate in editor.source.gates.items()
            if gate.is_sequential
            and old in full_map
            and graph.gates[full_map[old]].is_sequential
        }
    else:
        register_map = {old: full_map[new] for old, new in register_map.items()}
    return TransformResult(
        graph=graph,
        gate_map=gate_map,
        register_map=register_map,
        latency_change=latency_change,
        name=name,
        details=details,
    )
