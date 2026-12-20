"""Небольшие встроенные схемы для демонстрации, интерфейса и тестов."""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

from ..level2.graph import CircuitGraph, Gate


def create_simple_test_graph(clock_period: float = 10.0) -> CircuitGraph:
    """``(PI0 & PI1) | PI2`` — минимальный граф, задевающий все ветки кода."""
    graph = CircuitGraph(name="simple_test", clock_period=clock_period)

    for gate_id in range(3):
        gate = graph.add_gate(Gate(id=gate_id, type="INPUT", name=f"pi{gate_id}"))
        graph.mark_primary_input(gate.id)

    and_gate = graph.add_gate(Gate(id=3, type="AND", name="and1"))
    or_gate = graph.add_gate(Gate(id=4, type="OR", name="or1"))
    graph.mark_primary_output(or_gate.id)

    graph.add_edge(0, and_gate.id)
    graph.add_edge(1, and_gate.id)
    graph.add_edge(and_gate.id, or_gate.id)
    graph.add_edge(2, or_gate.id)

    return graph


def create_chain_graph(levels: int = 12, clock_period: float = 10.0) -> CircuitGraph:
    """Цепочка из чередующихся NAND/NOR — намеренно длинный критический путь."""
    graph = CircuitGraph(name=f"chain{levels}", clock_period=clock_period)

    first = graph.add_gate(Gate(id=0, type="INPUT", name="pi0"))
    graph.mark_primary_input(first.id)
    second = graph.add_gate(Gate(id=1, type="INPUT", name="pi1"))
    graph.mark_primary_input(second.id)

    previous: List[int] = [first.id, second.id]
    next_id = 2
    for level in range(levels):
        gate_type = "NAND" if level % 2 == 0 else "NOR"
        gate = graph.add_gate(Gate(id=next_id, type=gate_type, name=f"g{level}"))
        for source in previous:
            graph.add_edge(source, gate.id)
        previous = [gate.id]
        next_id += 1

    graph.mark_primary_output(previous[0])
    return graph


def create_balanced_tree_graph(
    branching: int = 2,
    depth: int = 4,
    gate_type: str = "AND",
    clock_period: float = 10.0,
) -> CircuitGraph:
    """Сбалансированное дерево: все пути от входа до выхода одной длины."""
    if branching < 2 or depth < 1:
        raise ValueError("branching must be >= 2 and depth >= 1")

    graph = CircuitGraph(name=f"tree{depth}x{branching}", clock_period=clock_period)

    next_id = 0
    level: List[int] = []
    for _ in range(branching**depth):
        gate = graph.add_gate(Gate(id=next_id, type="INPUT", name=f"pi{next_id}"))
        graph.mark_primary_input(gate.id)
        level.append(gate.id)
        next_id += 1

    while len(level) > 1:
        parents: List[int] = []
        for start in range(0, len(level), branching):
            group = level[start : start + branching]
            if len(group) < branching:
                # Неполную группу переносим наверх как есть.
                parents.extend(group)
                continue
            gate = graph.add_gate(Gate(id=next_id, type=gate_type, name=f"g{next_id}"))
            for source in group:
                graph.add_edge(source, gate.id)
            parents.append(gate.id)
            next_id += 1
        level = parents

    graph.mark_primary_output(level[0])
    return graph


def create_grid_graph(
    rows: int = 4,
    cols: int = 4,
    gate_type: str = "NAND",
    clock_period: float = 10.0,
) -> CircuitGraph:
    """Сетка: ячейка ``(r, c)`` питается от ``(r-1, c)`` и ``(r, c-1)``."""
    if rows < 2 or cols < 2:
        raise ValueError("rows and cols must be >= 2")

    graph = CircuitGraph(name=f"grid{rows}x{cols}", clock_period=clock_period)
    ids: Dict[Tuple[int, int], int] = {}
    next_id = 0

    for row in range(rows):
        for col in range(cols):
            if row == 0 or col == 0:
                gate = graph.add_gate(Gate(id=next_id, type="INPUT", name=f"pi{next_id}"))
                graph.mark_primary_input(gate.id)
            else:
                gate = graph.add_gate(Gate(id=next_id, type=gate_type, name=f"g{row}_{col}"))
                graph.add_edge(ids[(row - 1, col)], gate.id)
                graph.add_edge(ids[(row, col - 1)], gate.id)
            ids[(row, col)] = gate.id
            next_id += 1

    graph.mark_primary_output(ids[(rows - 1, cols - 1)])
    return graph


def create_and_chain_graph(num_inputs: int = 8, clock_period: float = 10.0) -> CircuitGraph:
    """Цепочка двухвходовых AND глубины ``num_inputs - 1``.

    Ассоциативная цепочка — мишень ребалансировки: сбалансированное дерево
    над теми же листьями имеет глубину ceil(log2(num_inputs)).
    """
    if num_inputs < 3:
        raise ValueError("num_inputs must be >= 3")
    graph = CircuitGraph(name=f"and_chain{num_inputs}", clock_period=clock_period)

    next_id = 0
    inputs: List[int] = []
    for index in range(num_inputs):
        gate = graph.add_gate(Gate(id=next_id, type="INPUT", name=f"pi{index}"))
        graph.mark_primary_input(gate.id)
        inputs.append(gate.id)
        next_id += 1

    current = inputs[0]
    for index in range(1, num_inputs):
        gate = graph.add_gate(Gate(id=next_id, type="AND", name=f"a{index}"))
        graph.add_edge(current, gate.id)
        graph.add_edge(inputs[index], gate.id)
        current = gate.id
        next_id += 1

    graph.mark_primary_output(current)
    return graph


def create_staged_chain_graph(depth: int = 4, clock_period: float = 10.0) -> CircuitGraph:
    """Входные регистры → цепочка AND → выходной регистр.

    Мишень retiming: перенос выходного регистра на входы последнего вентиля
    (backward) укорачивает критический путь; при depth=1 доступен и forward —
    слияние входных регистров в один после вентиля. Пути «вход → D» входных
    регистров требуют ненулевого max_hold в цели (см. README).
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    graph = CircuitGraph(name=f"regchain{depth}", clock_period=clock_period)

    next_id = 0
    for name in ("a", "b"):
        gate = graph.add_gate(Gate(id=next_id, type="INPUT", name=name))
        graph.mark_primary_input(gate.id)
        next_id += 1
    reg_a = graph.add_gate(Gate(id=next_id, type="DFF", name="ra", clock="clk"))
    graph.add_edge(0, reg_a.id)
    next_id += 1
    reg_b = graph.add_gate(Gate(id=next_id, type="DFF", name="rb", clock="clk"))
    graph.add_edge(1, reg_b.id)
    next_id += 1

    current = reg_a.id
    for level in range(depth):
        gate = graph.add_gate(Gate(id=next_id, type="AND", name=f"g{level}"))
        graph.add_edge(current, gate.id)
        graph.add_edge(reg_b.id, gate.id)
        current = gate.id
        next_id += 1

    out = graph.add_gate(Gate(id=next_id, type="DFF", name="q", clock="clk"))
    graph.add_edge(current, out.id)
    graph.mark_primary_output(out.id)
    return graph


def create_random_dag_graph(
    num_gates: int = 40,
    num_inputs: int = 8,
    num_outputs: int = 3,
    seed: int = 0,
    gate_types: Sequence[str] = ("NAND", "NOR", "AND", "OR", "XOR"),
    clock_period: float = 10.0,
) -> CircuitGraph:
    """Случайный DAG: входы ячейки выбираются только среди более ранних id."""
    if num_inputs < 2:
        raise ValueError("num_inputs must be >= 2")
    if num_gates <= num_inputs:
        raise ValueError("num_gates must be greater than num_inputs")

    graph = CircuitGraph(name=f"dag{num_gates}s{seed}", clock_period=clock_period)
    rng = random.Random(seed)

    for gate_id in range(num_inputs):
        gate = graph.add_gate(Gate(id=gate_id, type="INPUT", name=f"pi{gate_id}"))
        graph.mark_primary_input(gate.id)

    for gate_id in range(num_inputs, num_gates):
        gate = graph.add_gate(Gate(id=gate_id, type=rng.choice(gate_types), name=f"g{gate_id}"))
        fanin_count = rng.choice((2, 2, 2, 3))
        sources = rng.sample(range(gate_id), min(fanin_count, gate_id))
        for source in sorted(sources):
            graph.add_edge(source, gate.id)

    # Выходы — стоки: их время прихода не перекрывается потребителем.
    sinks = [gate_id for gate_id, gate in graph.gates.items() if not gate.fanout]
    if not sinks:
        raise ValueError("Generated graph has no sinks")
    for gate_id in sinks[: max(1, num_outputs)]:
        graph.mark_primary_output(gate_id)

    return graph
