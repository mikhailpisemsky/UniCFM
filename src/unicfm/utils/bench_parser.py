"""Разбор ``.bench``: вентили и защёлки прямо в граф, без промежуточного BLIF.

``.bench`` — родной формат ISCAS'89, EPFL и ABC, поэтому корпус схем читается
как есть: ``dst = AND(a, b)`` становится ячейкой с fanin ``a``, ``b``, а
``q = DFF(d)`` — регистром, у которого D-сеть это fanin, а Q-сеть — имя самого
регистра.

Тактовой сети в ``.bench`` нет: все защёлки тактируются одним фронтом, поэтому
они получают синтетический клок ``clk``. Он намеренно не регистрируется в
``graph.clocks`` — период живёт в ``graph.clock_period`` и следует за
``--clock-period`` без устаревшей копии.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple, Union

from ..level2.graph import DEFAULT_CLOCK_NAME, CircuitGraph, Gate

_INPUT_RE = re.compile(r"^INPUT\s*\((?P<names>[^)]*)\)$")
_OUTPUT_RE = re.compile(r"^OUTPUT\s*\((?P<names>[^)]*)\)$")
_LATCH_RE = re.compile(r"^(?P<dst>\S+)\s*=\s*DFF\s*\((?P<src>[^,)]+)\)$")
_GATE_RE = re.compile(r"^(?P<dst>\S+)\s*=\s*(?P<kind>[A-Z]+)\s*\((?P<args>[^)]*)\)$")

# Вентили .bench, для которых в библиотеке есть ячейка с таймингом и площадью.
SUPPORTED_GATES = frozenset({"AND", "NAND", "OR", "NOR", "XOR", "XNOR", "NOT", "BUF"})

# (Q-сеть, D-сеть) одной защёлки.
Latch = Tuple[str, str]
# (выходная цепь, тип вентиля, входные цепи) одного вентиля.
BenchGate = Tuple[str, str, List[str]]


class BenchParseError(ValueError):
    """Ошибка разбора .bench."""


class NotABenchFile(ValueError):
    """Содержимое файла не похоже на .bench (например, HTML вместо схемы)."""


def _split_names(text: str) -> List[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _dedupe(names: List[str]) -> List[str]:
    seen: set = set()
    result: List[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result


def looks_like_bench(text: str) -> bool:
    """Есть ли в тексте хоть одно объявление входа или выхода.

    Отсекает файлы, скачанные не тем, чем должны (HTML вместо схемы): у них нет
    ни ``INPUT``, ни ``OUTPUT``.
    """
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if _INPUT_RE.match(line) or _OUTPUT_RE.match(line):
            return True
    return False


def _scan(
    text: str, source: str = ""
) -> Tuple[List[str], List[str], List[Latch], List[BenchGate]]:
    """Разобрать текст .bench на входы, выходы, защёлки и вентили."""
    prefix = f"{source}: " if source else ""
    if not looks_like_bench(text):
        raise NotABenchFile(f"{prefix}нет объявлений INPUT/OUTPUT — это не .bench")

    inputs: List[str] = []
    outputs: List[str] = []
    latches: List[Latch] = []
    gates: List[BenchGate] = []

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if match := _INPUT_RE.match(line):
            inputs.extend(_split_names(match["names"]))
        elif match := _OUTPUT_RE.match(line):
            outputs.extend(_split_names(match["names"]))
        elif match := _LATCH_RE.match(line):
            latches.append((match["dst"], match["src"].strip()))
        elif match := _GATE_RE.match(line):
            kind = match["kind"]
            if kind not in SUPPORTED_GATES:
                raise BenchParseError(
                    f"{prefix}строка {lineno}: неизвестный элемент «{kind}»"
                )
            gates.append((match["dst"], kind, _split_names(match["args"])))
        else:
            raise BenchParseError(f"{prefix}строка {lineno}: не разобрана строка {line!r}")

    if not inputs:
        raise BenchParseError(f"{prefix}не найдено ни одного INPUT")
    if not outputs:
        raise BenchParseError(f"{prefix}не найдено ни одного OUTPUT")
    return inputs, outputs, latches, gates


def parse_bench(path: Union[str, Path]) -> CircuitGraph:
    """Прочитать ``.bench`` файл и вернуть граф схемы с регистрами."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_bench_text(text, name=path.stem, source=str(path))


def parse_bench_text(
    text: str, name: str = "circuit", source: str = ""
) -> CircuitGraph:
    """Разобрать содержимое .bench из строки.

    Порядок ячеек повторяет прежний путь «.bench → .blif → граф»: входы, затем
    вентили в порядке файла, затем регистры, затем буферы-развязки. Это держит
    идентификаторы ячеек стабильными.
    """
    inputs, outputs, latches, gates = _scan(text, source=source)

    graph = CircuitGraph(name=name)
    driver: Dict[str, int] = {}  # имя цепи -> id ячейки, которая её формирует
    pending: List[Tuple[int, List[str]]] = []  # (ячейка, имена её входов)
    next_id = 0

    driven = {dst for dst, _, _ in gates} | {q_net for q_net, _ in latches}
    primary_inputs = _dedupe(inputs)
    prefix = f"{source}: " if source else ""
    clash = sorted(set(primary_inputs) & driven)
    if clash:
        raise BenchParseError(
            f"{prefix}имена объявлены входом и одновременно выходом ячейки: "
            f"{', '.join(clash[:10])}"
        )

    # Внешний сигнал без драйвера (например, Phi1H в s400) — первичный вход.
    # D-сети защёлок участвуют так же: неразрешённая D-сеть — внешний вход.
    used = {arg for _, _, args in gates for arg in args} | {d for _, d in latches}
    implicit_inputs = sorted(used - set(primary_inputs) - driven)
    primary_inputs = _dedupe(primary_inputs + implicit_inputs)

    # Шаг 1. Входы схемы становятся ячейками INPUT.
    for net in primary_inputs:
        gate = graph.add_gate(Gate(id=next_id, type="INPUT", name=net))
        graph.mark_primary_input(gate.id)
        driver[net] = gate.id
        next_id += 1

    # Шаг 2. Вентили: тип известен из .bench, таблица истинности не нужна.
    for dst, kind, args in gates:
        gate = graph.add_gate(Gate(id=next_id, type=kind, name=dst))
        driver[dst] = gate.id
        pending.append((gate.id, args))
        next_id += 1

    # Шаг 3. Защёлки становятся регистрами: D-сеть — fanin, Q-сеть — драйвер.
    # Тайминговый разрез D→Q делает комбинационную часть ациклической.
    for q_net, d_net in latches:
        gate = graph.add_gate(
            Gate(id=next_id, type="DFF", name=q_net, clock=DEFAULT_CLOCK_NAME)
        )
        driver[q_net] = gate.id
        pending.append((gate.id, [d_net]))
        next_id += 1

    # Имя объявлено и входом, и выходом — разводим буфером, иначе выход схемы
    # совпал бы с первичным входом.
    input_set = set(primary_inputs)
    resolved_outputs: List[str] = []
    overlap_buffers: List[Tuple[str, str]] = []
    for net in _dedupe(outputs):
        if net in input_set:
            buffer_name = f"{net}__out"
            overlap_buffers.append((net, buffer_name))
            resolved_outputs.append(buffer_name)
        else:
            resolved_outputs.append(net)

    for src, dst in overlap_buffers:
        gate = graph.add_gate(Gate(id=next_id, type="BUF", name=dst))
        driver[dst] = gate.id
        pending.append((gate.id, [src]))
        next_id += 1

    # Шаг 4. Размечаем выходы; если выход — вход схемы, вставляем буфер.
    for net in resolved_outputs:
        gate_id = driver.get(net)
        if gate_id is None:
            gate = graph.add_gate(Gate(id=next_id, type="INPUT", name=net))
            graph.mark_primary_input(gate.id)
            driver[net] = gate.id
            gate_id = gate.id
            next_id += 1

        if graph.gates[gate_id].is_primary_input:
            buffer_gate = graph.add_gate(Gate(id=next_id, type="BUF", name=f"{net}__po"))
            graph.add_edge(gate_id, buffer_gate.id)
            gate_id = buffer_gate.id
            next_id += 1

        graph.mark_primary_output(gate_id)

    # Шаг 5. Соединяем ячейки по именам цепей.
    for gate_id, fanin_nets in pending:
        for net in fanin_nets:
            source_id = driver.get(net)
            if source_id is None:
                source_id = _create_source_net(graph, driver, net, next_id)
                next_id += 1
            graph.add_edge(source_id, gate_id)

    # Проверка на цикл: регистры рвут циклы (разрез D→Q), комбинационная
    # часть обязана быть ациклической.
    graph.topological_order
    return graph


def _create_source_net(
    graph: CircuitGraph, driver: Dict[str, int], net: str, next_id: int
) -> int:
    """Создать источник для цепи, которую никто не формирует: CONST для 0/1, иначе INPUT."""
    gate_type = "CONST" if net in ("0", "1") else "INPUT"
    gate = graph.add_gate(Gate(id=next_id, type=gate_type, name=net))
    if gate_type == "INPUT":
        graph.mark_primary_input(gate.id)
    driver[net] = gate.id
    return gate.id
