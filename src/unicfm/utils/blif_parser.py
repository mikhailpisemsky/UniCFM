"""Разбор BLIF: комбинационные ``.names`` и регистры ``.latch`` в граф вентилей."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Union

from ..level2.graph import DEFAULT_CLOCK_NAME, CircuitGraph, Clock, Gate


@dataclass
class NamesBlock:
    """Один блок ``.names``: входные цепи, выходная цепь и таблица истинности."""

    inputs: List[str] = field(default_factory=list)
    output: str = ""
    table: List[str] = field(default_factory=list)


@dataclass
class LatchBlock:
    """Один блок ``.latch``: D-сеть, Q-сеть и имя тактового сигнала."""

    input: str = ""
    output: str = ""
    control: str = ""


def parse_blif(path: Union[str, Path]) -> CircuitGraph:
    """Прочитать ``.blif`` файл и вернуть граф схемы."""
    path = Path(path)
    graph = parse_blif_text(path.read_text(encoding="utf-8"))
    graph.name = graph.name or path.stem
    return graph


def parse_blif_text(text: str) -> CircuitGraph:
    """Разобрать содержимое BLIF из строки."""
    model, inputs, outputs, blocks, latches = _scan(text)

    graph = CircuitGraph(name=model or "circuit")
    driver: Dict[str, int] = {}  # имя цепи -> id вентиля, который её формирует
    pending: List[Tuple[int, List[str]]] = []  # (вентиль, имена его входов)
    next_id = 0

    # Шаг 1. Входы схемы становятся ячейками INPUT.
    for net in inputs:
        gate = graph.add_gate(Gate(id=next_id, type="INPUT", name=net))
        graph.mark_primary_input(gate.id)
        driver[net] = gate.id
        next_id += 1

    # Шаг 2. Каждый блок .names становится логической ячейкой; связи — позже.
    for block in blocks:
        gate_type = infer_gate_type(block.inputs, block.table)
        # LOGIC и CONST сохраняют таблицу истинности: их семантика по имени
        # типа не восстановима, а функциональной симуляции она нужна.
        table = list(block.table) if gate_type in ("LOGIC", "CONST") else None
        gate = graph.add_gate(
            Gate(id=next_id, type=gate_type, name=block.output, truth_table=table)
        )
        driver[block.output] = gate.id
        pending.append((gate.id, block.inputs))
        next_id += 1

    # Шаг 2'. Защёлки становятся регистрами DFF: D-сеть — обычный fanin,
    # Q-сеть драйвится регистром. Тайминговый разрез D→Q делает граф ациклическим.
    for latch in latches:
        gate = graph.add_gate(
            Gate(id=next_id, type="DFF", name=latch.output, clock=latch.control)
        )
        driver[latch.output] = gate.id
        pending.append((gate.id, [latch.input]))
        next_id += 1
        # Клок по умолчанию ("clk") не регистрируется: его период живёт в
        # clock_period схемы и следует за --clock-period без устаревшей копии.
        # Именованные клоки — явные сущности со своим периодом.
        if latch.control != DEFAULT_CLOCK_NAME and latch.control not in graph.clocks:
            graph.clocks[latch.control] = Clock(
                name=latch.control, period=graph.clock_period
            )

    # Шаг 3. Размечаем выходы; если выход — вход схемы, вставляем буфер.
    for net in outputs:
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

    # Шаг 4. Соединяем ячейки по именам цепей.
    for gate_id, fanin_nets in pending:
        for net in fanin_nets:
            source = driver.get(net)
            if source is None:
                source = _create_source_net(graph, driver, net, next_id)
                next_id += 1
            graph.add_edge(source, gate_id)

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


def _scan(
    text: str,
) -> Tuple[str, List[str], List[str], List[NamesBlock], List[LatchBlock]]:
    """Разбить файл на имя модели, входы, выходы, блоки ``.names`` и ``.latch``."""
    # Первый проход: убираем комментарии и склеиваем строки с обратным слешем.
    lines: List[str] = []
    buffer = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        lines.append(buffer + line)
        buffer = ""

    model = ""
    inputs: List[str] = []
    outputs: List[str] = []
    blocks: List[NamesBlock] = []
    latches: List[LatchBlock] = []

    index = 0
    while index < len(lines):
        tokens = lines[index].split()
        directive = tokens[0]

        if directive == ".model":
            model = tokens[1] if len(tokens) > 1 else ""
            index += 1
        elif directive == ".inputs":
            inputs.extend(tokens[1:])
            index += 1
        elif directive == ".outputs":
            outputs.extend(tokens[1:])
            index += 1
        elif directive == ".names":
            if len(tokens) < 2:
                raise ValueError(".names without an output net")
            # Последнее имя — выходная цепь, все предыдущие — входные.
            block = NamesBlock(inputs=tokens[1:-1], output=tokens[-1])
            index += 1
            # Всё до следующей директивы — таблица истинности этого блока.
            while index < len(lines) and not lines[index].startswith("."):
                block.table.append(lines[index])
                index += 1
            blocks.append(block)
        elif directive == ".latch":
            # .latch <input> <output> <type> <control> [init-val]
            if len(tokens) < 5:
                raise ValueError(
                    ".latch requires a type and a control signal: "
                    "the MVP parser supports only synchronous rising-edge 're' latches"
                )
            latch_type, control = tokens[3], tokens[4]
            if latch_type != "re":
                raise ValueError(
                    f".latch type '{latch_type}' is not supported: "
                    "the MVP models only rising-edge 're' registers"
                )
            # init-val (0/1/2/3) игнорируется: начальное состояние и сброс
            # в тайминговом MVP не моделируются.
            latches.append(LatchBlock(input=tokens[1], output=tokens[2], control=control))
            index += 1
        elif directive == ".gate":
            raise ValueError(
                "Generic .gate cells are not supported by the MVP parser; use .names"
            )
        else:
            index += 1

    return model, inputs, outputs, blocks, latches


def _is_disjunction(cubes: Dict[str, str]) -> bool:
    """Проверить, что таблица задаёт дизъюнкцию (по одному кубу на вход)."""
    if len(cubes) < 2 or len(set(cubes.values())) != 1:
        return False
    return all(pattern.count("1") == 1 and "0" not in pattern for pattern in cubes)


def infer_gate_type(inputs: List[str], table: List[str]) -> str:
    """Определить тип ячейки по таблице истинности; неопознанное — ``LOGIC``."""
    if not inputs:
        return "CONST"

    cubes: Dict[str, str] = {}
    for row in table:
        parts = row.split()
        if len(parts) == 2:
            cubes[parts[0]] = parts[1]

    if len(inputs) == 1:
        if cubes.get("0") == "1" and cubes.get("1") != "1":
            return "NOT"
        if cubes.get("1") == "1" and cubes.get("0") != "1":
            return "BUF"
        return "LOGIC"

    n = len(inputs)
    # On-set покрытие NAND (формат писателя): по кубу на вход, в каждом
    # единственный 0 и нет единиц — дизъюнкция инверсий входов. Единицы в
    # кубах запрещены, поэтому XOR {"10", "01"} сюда не попадает.
    if len(cubes) == n and set(cubes.values()) == {"1"}:
        nand_cover = {"-" * i + "0" + "-" * (n - i - 1) for i in range(n)}
        if set(cubes) == nand_cover:
            return "NAND"
    # On-set NOR: единственный куб — все входы 0.
    if cubes == {"0" * n: "1"}:
        return "NOR"

    if len(inputs) == 2:
        if cubes == {"11": "1"}:
            return "AND"
        if cubes == {"11": "0"}:
            return "NAND"
        if cubes == {"10": "1", "01": "1"}:
            return "XOR"
        if cubes == {"00": "1", "11": "1"}:
            return "XNOR"
        # Дизъюнкция задаётся двумя кубами с безразличными битами.
        if set(cubes) == {"1-", "-1"}:
            return "OR" if set(cubes.values()) == {"1"} else "NOR"
        return "LOGIC"

    # Многовходовые вентили распознаём только при таблице из одного куба.
    if len(cubes) == 1:
        ((pattern, value),) = cubes.items()
        if set(pattern) == {"1"}:
            return "AND" if value == "1" else "NAND"

    # Дизъюнкция любой арности.
    if _is_disjunction(cubes):
        return "OR" if set(cubes.values()) == {"1"} else "NOR"

    return "LOGIC"
