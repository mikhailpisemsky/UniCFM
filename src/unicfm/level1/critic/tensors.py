"""Статические тензоры схемы: признаки, рёбра, уровни обхода, геометрия, кэш."""

from __future__ import annotations

import hashlib
import weakref
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ...level2.geometry import wire_lengths_from_placement
from ...level2.graph import CircuitGraph
from ...level2.routing import effective_wire_lengths, estimate_congestion
from .features import NODE_FEATURE_DIM, node_features


def circuit_endpoints(graph: CircuitGraph) -> Tuple[int, ...]:
    """Endpoints: выходы схемы, затем D-пины регистров (порядок как в exact_sta).

    Без выходов и регистров — стоки схемы.
    """
    outputs = tuple(graph.primary_outputs)
    dffs = tuple(
        gate_id for gate_id, gate in graph.gates.items() if gate.is_sequential
    )
    if outputs or dffs:
        return outputs + dffs
    return tuple(gate_id for gate_id, gate in graph.gates.items() if not gate.fanout)


def tns_wns_from_arrivals(
    arrivals: Union[np.ndarray, Sequence[float]],
    clock_period: Union[float, np.ndarray, Sequence[float]],
) -> Dict[str, float]:
    """TNS и WNS из времён прихода на endpoints.

    clock_period — скалярный такт или вектор требуемых времён по endpoints.
    """
    values = np.asarray(arrivals, dtype=float)
    required = np.asarray(clock_period, dtype=float)
    if values.size == 0:
        if required.ndim == 0:
            return {"tns": 0.0, "wns": float(required)}
        return {"tns": 0.0, "wns": float(required.min()) if required.size else 0.0}
    if required.ndim == 0:
        required = np.full(values.shape, float(required))
    if required.shape != values.shape:
        raise ValueError(
            f"Required times shape {required.shape} does not match arrivals {values.shape}"
        )
    violations = values - required
    return {
        "tns": float(np.maximum(0.0, violations).sum()),
        "wns": float(-violations.max()),
    }


def tns_from_arrivals(arrivals: torch.Tensor, required: torch.Tensor) -> torch.Tensor:
    """Эталон TNS: ``Σ max(0, arrival − required)`` — цель и проверка головы TNS."""
    return torch.relu(arrivals - required).sum()


def _placement_digest(placement: Optional[np.ndarray]) -> bytes:
    """Хеш размещения — ключ кэша статических тензоров."""
    if placement is None:
        return b""
    values = np.ascontiguousarray(np.asarray(placement, dtype=float))
    if values.size == 0:
        return b""
    return hashlib.sha1(values.tobytes()).digest()


# Отпечаток статических тензоров схемы (топология, трассировка, клоки, библиотека).
_GraphFingerprint = Tuple[
    int, int, float, tuple, tuple, str, tuple, float, tuple, tuple, str
]


def _graph_fingerprint(graph: CircuitGraph) -> _GraphFingerprint:
    """Отпечаток кэша: всё, что меняет статические тензоры на том же графе."""
    return (
        graph.num_gates,
        graph.num_edges,
        float(graph.congestion_alpha),
        tuple(graph.blockages),
        tuple(sorted(graph.regions.items())),
        str(graph.wire_length_model),
        tuple(graph.gates[i].metal_layer for i in range(graph.num_gates)),
        float(graph.clock_period),
        tuple(graph.gates[i].clock for i in range(graph.num_gates)),
        tuple(
            sorted(
                (clock.name, float(clock.period), float(clock.phase), float(clock.skew))
                for clock in graph.clocks.values()
            )
        ),
        str(graph.library.hash),
    )


def _geometry_tensors(
    graph: CircuitGraph, placement: Optional[np.ndarray]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Длины цепей и локальная загруженность сэмпла; detour уже применён к длинам."""
    if placement is None:
        congestion = graph.gate_congestion() if graph.congestion_alpha else torch.zeros(0)
        return graph.wire_lengths(), congestion
    lengths = wire_lengths_from_placement(graph, placement, model=graph.wire_length_model)
    if not graph.congestion_alpha:
        return lengths, torch.zeros(0)
    routing = estimate_congestion(graph, placement)
    lengths = effective_wire_lengths(lengths, routing.per_net, graph.congestion_alpha)
    return lengths, torch.as_tensor(routing.per_gate, dtype=torch.float32)


@dataclass(frozen=True)
class CircuitTensors:
    """Статическая часть схемы: признаки узлов, рёбра, входы, порядок обхода, выходы.

    Пустые тензоры геометрии/регистров означают, что соответствующей части нет.
    """

    node_features: torch.Tensor
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    fanin: Tuple[Tuple[int, ...], ...]
    is_primary_input: Tuple[bool, ...]
    order: Tuple[int, ...]
    endpoints: Tuple[int, ...]
    wire_lengths: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    congestion: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    metal_layer: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    is_sequential: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.bool))
    # Тайминг регистров: launch = фаза + skew, clk_to_q — константа типа.
    launch_time: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    clk_to_q: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    # Требуемые времена endpoints: capture их клоков, для D-пинов — минус setup.
    endpoint_required: torch.Tensor = field(default_factory=lambda: torch.zeros(0))


@dataclass(frozen=True)
class VectorCircuit:
    """Статическая часть схемы, разложенная по уровням топологического порядка."""

    node_features: torch.Tensor
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    fanin_index: torch.Tensor  # (N, K), дополнено нулями
    fanin_mask: torch.Tensor  # (N, K), True — реальный вход вентиля
    levels: Tuple[torch.Tensor, ...]  # id вентилей по возрастанию уровня
    is_primary_input: torch.Tensor  # (N,)
    endpoints: torch.Tensor
    wire_lengths: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    congestion: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    metal_layer: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    is_sequential: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.bool))
    launch_time: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    clk_to_q: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    endpoint_required: torch.Tensor = field(default_factory=lambda: torch.zeros(0))


def build_static_tensors(
    graph: CircuitGraph,
    node_feature_dim: int = NODE_FEATURE_DIM,
    placement: Optional[np.ndarray] = None,
) -> CircuitTensors:
    """Собрать статические тензоры без кэша (промежуточное представление)."""
    features = node_features(graph, node_feature_dim, placement)

    # Рёбра «драйвер -> потребитель»: в этом направлении складывается нагрузка.
    edge_src: List[int] = []
    edge_dst: List[int] = []
    for gate in graph.gates.values():
        for fanout_id in gate.fanout:
            edge_src.append(gate.id)
            edge_dst.append(fanout_id)

    endpoints = circuit_endpoints(graph)
    lengths, congestion = _geometry_tensors(graph, placement)
    timing = graph.tensor_data()

    return CircuitTensors(
        node_features=torch.tensor(features, dtype=torch.float32),
        edge_src=torch.tensor(edge_src, dtype=torch.long),
        edge_dst=torch.tensor(edge_dst, dtype=torch.long),
        fanin=tuple(tuple(graph.gates[i].fanin) for i in range(graph.num_gates)),
        is_primary_input=tuple(
            graph.gates[i].is_primary_input for i in range(graph.num_gates)
        ),
        order=tuple(graph.topological_order),
        endpoints=endpoints,
        wire_lengths=lengths,
        congestion=congestion,
        metal_layer=torch.tensor(
            [graph.gates[i].metal_layer for i in range(graph.num_gates)],
            dtype=torch.float32,
        ),
        is_sequential=timing["is_sequential"].bool(),
        launch_time=timing["launch_time"].clone(),
        clk_to_q=timing["clk_to_q"].clone(),
        endpoint_required=timing["capture_time"][list(endpoints)].clone(),
    )


def build_vector_circuit(
    graph: CircuitGraph,
    node_feature_dim: int = NODE_FEATURE_DIM,
    device: Union[str, torch.device] = "cpu",
    placement: Optional[np.ndarray] = None,
) -> VectorCircuit:
    """Собрать статические тензоры схемы, разложенные по уровням."""
    base = build_static_tensors(graph, node_feature_dim, placement)
    num_gates = base.node_features.shape[0]
    max_fanin = max((len(fanins) for fanins in base.fanin), default=0) or 1

    fanin_index = np.zeros((num_gates, max_fanin), dtype=np.int64)
    fanin_mask = np.zeros((num_gates, max_fanin), dtype=bool)
    for gate_id, fanins in enumerate(base.fanin):
        if fanins:
            fanin_index[gate_id, : len(fanins)] = fanins
            fanin_mask[gate_id, : len(fanins)] = True

    # Уровень = 1 + максимум по входам; входы схемы и регистры (Q — исток) — уровень 0.
    level_of = [0] * num_gates
    for gate_id in base.order:
        fanins = base.fanin[gate_id]
        if base.is_primary_input[gate_id] or base.is_sequential[gate_id] or not fanins:
            level_of[gate_id] = 0
        else:
            level_of[gate_id] = 1 + max(level_of[source] for source in fanins)

    buckets: Dict[int, List[int]] = {}
    for gate_id in range(num_gates):
        buckets.setdefault(level_of[gate_id], []).append(gate_id)

    return VectorCircuit(
        node_features=base.node_features.to(device),
        edge_src=base.edge_src.to(device),
        edge_dst=base.edge_dst.to(device),
        fanin_index=torch.tensor(fanin_index, device=device),
        fanin_mask=torch.tensor(fanin_mask, device=device),
        levels=tuple(
            torch.tensor(buckets[level], dtype=torch.long, device=device)
            for level in sorted(buckets)
        ),
        is_primary_input=torch.tensor(
            base.is_primary_input, dtype=torch.bool, device=device
        ),
        endpoints=torch.as_tensor(base.endpoints, dtype=torch.long, device=device),
        wire_lengths=base.wire_lengths.to(device),
        congestion=base.congestion.to(device),
        metal_layer=base.metal_layer.to(device),
        is_sequential=base.is_sequential.to(device),
        launch_time=base.launch_time.to(device),
        clk_to_q=base.clk_to_q.to(device),
        endpoint_required=base.endpoint_required.to(device),
    )


def graph_to_tensors(
    graph: CircuitGraph,
    sizes: np.ndarray,
    node_feature_dim: int = NODE_FEATURE_DIM,
    placement: Optional[np.ndarray] = None,
) -> Tuple[VectorCircuit, torch.Tensor]:
    """Схема и размеры в виде тензоров без кэша (для проверок и разовых вызовов)."""
    circuit = build_vector_circuit(graph, node_feature_dim, "cpu", placement)
    return circuit, torch.as_tensor(np.asarray(sizes, dtype=np.float32), dtype=torch.float32)


# Сколько вариантов размещения держать в кэше.
_PLACEMENT_CACHE_LIMIT = 256


class CircuitTensorCache:
    """Кэш статических тензоров: по топологии схемы и по варианту размещения.

    Слабая ссылка на граф и его отпечаток защищают от устаревшего кэша.
    """

    def __init__(
        self,
        node_feature_dim: int,
        device: Union[str, torch.device],
    ) -> None:
        self.node_feature_dim = node_feature_dim
        self.device = torch.device(device)
        self._static: Dict[
            int, Tuple["weakref.ReferenceType", _GraphFingerprint, VectorCircuit]
        ] = {}
        self._placement: Dict[
            Tuple[int, bytes],
            Tuple["weakref.ReferenceType", _GraphFingerprint, VectorCircuit],
        ] = {}

    def topology_tensors(self, graph: CircuitGraph) -> VectorCircuit:
        """Статическая часть схемы без привязки к размещению."""
        key = id(graph)
        cached = self._static.get(key)
        if cached is not None:
            reference, fingerprint, circuit = cached
            if reference() is graph and fingerprint == _graph_fingerprint(graph):
                return circuit

        circuit = build_vector_circuit(graph, self.node_feature_dim, self.device)
        self._static[key] = (weakref.ref(graph), _graph_fingerprint(graph), circuit)
        return circuit

    def static_tensors(
        self, graph: CircuitGraph, placement: Optional[np.ndarray] = None
    ) -> VectorCircuit:
        """Статические тензоры с учётом размещения сэмпла."""
        base = self.topology_tensors(graph)
        if placement is None:
            return base

        digest = _placement_digest(placement)
        if not digest:
            return base

        key = (id(graph), digest)
        cached = self._placement.get(key)
        if cached is not None:
            reference, fingerprint, circuit = cached
            if reference() is graph and fingerprint == _graph_fingerprint(graph):
                return circuit

        lengths, congestion = _geometry_tensors(graph, placement)
        # Признаки узлов зависят от размещения — вариант собирает их заново.
        circuit = replace(
            base,
            node_features=torch.tensor(
                node_features(graph, self.node_feature_dim, placement),
                dtype=torch.float32,
                device=self.device,
            ),
            wire_lengths=lengths.to(self.device),
            congestion=congestion.to(self.device),
        )
        if len(self._placement) >= _PLACEMENT_CACHE_LIMIT:
            self._placement.pop(next(iter(self._placement)))
        self._placement[key] = (weakref.ref(graph), _graph_fingerprint(graph), circuit)
        return circuit
