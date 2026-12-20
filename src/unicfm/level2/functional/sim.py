"""Бит-параллельная логическая симуляция графа вентилей.

Значение сигнала — Python int: бит ``t`` — значение сигнала на тестовом
векторе ``t``. Один проход по топологическому порядку считает сразу весь
пакет векторов. Регистры симулируются состоянием: Q — текущее состояние,
D — следующее; начальное состояние нулевое (сброс в графе не моделируется).

Семантика канонических функций точна по имени типа; ``LOGIC`` считается по
кубам BLIF (``Gate.truth_table``), ``CONST`` — по таблице или имени "0"/"1".
Ячейка с неизвестной семантикой — ошибка построения симулятора: лучше
отвергнуть проверку, чем молча посчитать не ту функцию.
"""

from __future__ import annotations

import random
from typing import Dict, Iterable, List, Optional, Tuple

from ..graph import CircuitGraph, Gate

# Канонические функции, вычислимые напрямую над битовыми векторами.
_SYMMETRIC = frozenset({"AND", "NAND", "OR", "NOR", "XOR", "XNOR"})
_UNARY = frozenset({"BUF", "NOT"})


def parse_cube(row: str) -> Tuple[str, str]:
    """Разобрать строку таблицы BLIF на (входной куб, значение выхода)."""
    parts = row.split()
    if len(parts) == 1:
        # Константа: куб пустой, есть только значение выхода.
        return "", parts[0]
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValueError(f"Некорректный куб BLIF: {row!r}")


def constant_value(gate: Gate) -> Optional[int]:
    """Значение CONST-ячейки: из таблицы кубов, иначе из имени "0"/"1".

    ``None`` — значение неизвестно (нет ни таблицы, ни говорящего имени).
    """
    if gate.truth_table is not None:
        return int(any(parse_cube(row)[1] == "1" for row in gate.truth_table))
    if gate.name == "1":
        return 1
    if gate.name == "0":
        return 0
    return None


class LogicSimulator:
    """Симулятор одного графа; пакет тестовых векторов — битовые позиции int."""

    def __init__(self, graph: CircuitGraph) -> None:
        self.graph = graph
        # Заодно проверяем, что граф — DAG (регистры рвут циклы разрезом D→Q).
        self._order = list(graph.topological_order)
        self._cubes: Dict[int, List[str]] = {}
        self._constants: Dict[int, int] = {}
        for gate_id, gate in graph.gates.items():
            if gate.type == "CONST":
                value = constant_value(gate)
                if value is None:
                    raise ValueError(
                        f"CONST id={gate_id} name={gate.name!r}: значение константы "
                        "неизвестно (нет таблицы кубов и имени '0'/'1')"
                    )
                self._constants[gate_id] = value
            elif gate.type == "LOGIC":
                if gate.truth_table is None:
                    raise ValueError(
                        f"LOGIC id={gate_id} name={gate.name!r}: нет таблицы "
                        "истинности — функциональная семантика неизвестна"
                    )
                ones: List[str] = []
                for row in gate.truth_table:
                    pattern, value = parse_cube(row)
                    if len(pattern) != len(gate.fanin):
                        raise ValueError(
                            f"LOGIC id={gate_id}: куб {row!r} не соответствует "
                            f"числу входов {len(gate.fanin)}"
                        )
                    if value == "1":
                        ones.append(pattern)
                self._cubes[gate_id] = ones
            elif gate.type == "DFF":
                if len(gate.fanin) != 1:
                    raise ValueError(
                        f"DFF id={gate_id}: ожидается ровно одна D-сеть, "
                        f"получено {len(gate.fanin)}"
                    )
            elif gate.type in _UNARY:
                if len(gate.fanin) != 1:
                    raise ValueError(
                        f"{gate.type} id={gate_id}: ожидается ровно один вход"
                    )
            elif gate.type in _SYMMETRIC:
                if not gate.fanin:
                    raise ValueError(f"{gate.type} id={gate_id}: нет входов")
            elif gate.type != "INPUT":
                raise ValueError(
                    f"Неизвестный тип ячейки {gate.type!r} (id={gate_id})"
                )

    # ------------------------------------------------------------------ проход

    def evaluate(
        self,
        inputs: Dict[int, int],
        num_vectors: int,
        state: Optional[Dict[int, int]] = None,
    ) -> Dict[int, int]:
        """Значения всех вентилей на пакете векторов.

        ``inputs`` — битовые векторы первичных входов, ``state`` — состояние
        регистров (Q); отсутствующий регистр считается нулевым.
        """
        mask = (1 << num_vectors) - 1
        values: Dict[int, int] = {}
        for gate_id in self.graph.primary_inputs:
            if gate_id not in inputs:
                raise ValueError(f"Не задан вектор для входа id={gate_id}")
            values[gate_id] = inputs[gate_id] & mask
        for gate_id, gate in self.graph.gates.items():
            if gate.is_sequential:
                values[gate_id] = (state or {}).get(gate_id, 0) & mask
        for gate_id in self._order:
            gate = self.graph.gates[gate_id]
            if gate.type == "INPUT" or gate.is_sequential:
                continue
            if gate.type == "CONST":
                values[gate_id] = mask if self._constants[gate_id] else 0
                continue
            fanin = [values[src] for src in gate.fanin]
            values[gate_id] = self._apply(gate, fanin, mask)
        return values

    def _apply(self, gate: Gate, fanin: List[int], mask: int) -> int:
        kind = gate.type
        if kind == "BUF":
            return fanin[0]
        if kind == "NOT":
            return mask ^ fanin[0]
        if kind == "LOGIC":
            # Выход 1, если сработал хоть один куб с выходом 1; иначе 0.
            result = 0
            for pattern in self._cubes[gate.id]:
                term = mask
                for bit, value in zip(pattern, fanin):
                    if bit == "1":
                        term &= value
                    elif bit == "0":
                        term &= mask ^ value
                result |= term
            return result
        acc = fanin[0]
        if kind in ("AND", "NAND"):
            for value in fanin[1:]:
                acc &= value
            return acc if kind == "AND" else mask ^ acc
        if kind in ("OR", "NOR"):
            for value in fanin[1:]:
                acc |= value
            return acc if kind == "OR" else mask ^ acc
        # XOR / XNOR
        for value in fanin[1:]:
            acc ^= value
        return acc if kind == "XOR" else mask ^ acc

    def next_state(self, values: Dict[int, int]) -> Dict[int, int]:
        """Следующее состояние регистров: значение на D-сети."""
        return {
            gate_id: values[gate.fanin[0]]
            for gate_id, gate in self.graph.gates.items()
            if gate.is_sequential
        }

    def outputs(self, values: Dict[int, int]) -> Dict[int, int]:
        """Значения первичных выходов."""
        return {gate_id: values[gate_id] for gate_id in self.graph.primary_outputs}

    def run_sequential(
        self,
        input_stream: List[Dict[int, int]],
        num_vectors: int,
        initial_state: Optional[Dict[int, int]] = None,
    ) -> List[Dict[int, int]]:
        """Трасса выходов по тактам: один элемент списка — один такт."""
        state = dict(initial_state or {})
        trace: List[Dict[int, int]] = []
        for inputs in input_stream:
            values = self.evaluate(inputs, num_vectors, state)
            trace.append(self.outputs(values))
            state = self.next_state(values)
        return trace


# ------------------------------------------------------------- наборы векторов


def random_inputs(
    input_ids: Iterable[int], num_vectors: int, rng: random.Random
) -> Dict[int, int]:
    """Случайные битовые векторы для каждого входа."""
    return {gate_id: rng.getrandbits(num_vectors) for gate_id in input_ids}


def exhaustive_inputs(input_ids: List[int]) -> Tuple[Dict[int, int], int]:
    """Все 2^n назначений n входов: бит t — назначение с номером t.

    Колонка входа k — чередующиеся блоки по 2^k нулей и единиц; строится
    удвоением, без цикла по всем векторам.
    """
    num_vectors = 1 << len(input_ids)
    columns: Dict[int, int] = {}
    for k, gate_id in enumerate(input_ids):
        block = 1 << k
        pattern = ((1 << block) - 1) << block
        width = block * 2
        while width < num_vectors:
            pattern |= pattern << width
            width *= 2
        columns[gate_id] = pattern
    return columns, num_vectors


def directed_inputs(input_ids: List[int]) -> Tuple[Dict[int, int], int]:
    """Направленные векторы: все нули, все единицы, one-hot и one-cold."""
    n = len(input_ids)
    num_vectors = 2 * n + 2
    columns: Dict[int, int] = {gate_id: 1 << 1 for gate_id in input_ids}
    for k, gate_id in enumerate(input_ids):
        columns[gate_id] |= 1 << (2 + 2 * k)
        for j, other in enumerate(input_ids):
            if j != k:
                columns[other] |= 1 << (3 + 2 * k)
    return columns, num_vectors
