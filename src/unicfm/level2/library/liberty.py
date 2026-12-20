"""Разбор Liberty-подмножества в библиотеку ячеек.

Поддерживаются area, capacitance пинов, NLDM-таблицы и константные дуги
регистров; недостающие коэффициенты выводятся по соглашению (см. README,
«Библиотека ячеек»). Разбор — дерево групп ``name (args) { ... }``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from ..nldm import DelayTable
from .builtin import builtin_library
from .cells import (
    SERVICE_FUNCTIONS,
    Cell,
    CellLibrary,
    LibraryParseError,
    canonical_function,
)

# Условная нагрузка для перевода cell_rise в r_on.
LIBERTY_REFERENCE_LOAD = 1.0

_TOKEN_RE = re.compile(
    r"""
      (?P<space>\s+)
    | (?P<comment>/\*.*?\*/|//[^\n]*)
    | (?P<string>"[^"]*")
    | (?P<punct>[{}();:,])
    | (?P<word>[^\s{}();:,"]+)
    """,
    re.VERBOSE | re.DOTALL,
)


def _tokenize(text: str) -> List[str]:
    """Разложить текст Liberty на токены без пробелов и комментариев."""
    tokens: List[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise LibraryParseError(
                f"неразобранный символ в позиции {position}: {text[position]!r}"
            )
        position = match.end()
        if match.lastgroup in ("space", "comment"):
            continue
        tokens.append(match.group())
    return tokens


def _unquote(token: str) -> str:
    """Снять кавычки строкового токена."""
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        return token[1:-1]
    return token


def _convert(token: str) -> Union[float, str]:
    """Значение атрибута: число, если разбирается как число, иначе строка."""
    text = _unquote(token)
    try:
        return float(text)
    except ValueError:
        return text


def _parse_arguments(tokens: List[str], index: int) -> Tuple[List[str], int]:
    """Прочитать аргументы группы до закрывающей скобки."""
    arguments: List[str] = []
    while index < len(tokens):
        token = tokens[index]
        if token == ")":
            return arguments, index + 1
        if token == ",":
            index += 1
            continue
        if token in ("{", "}", "(", ";"):
            raise LibraryParseError(f"неожиданный символ «{token}» в аргументах")
        arguments.append(_unquote(token))
        index += 1
    raise LibraryParseError("не закрыта скобка аргументов")


def _parse_value(tokens: List[str], index: int) -> Tuple[Union[float, str], int]:
    """Прочитать значение простого атрибута."""
    if index >= len(tokens):
        raise LibraryParseError("незавершённое значение атрибута")
    token = tokens[index]
    if token in ("{", "}", "(", ")", ";", ":", ","):
        raise LibraryParseError(f"неожиданный символ «{token}» вместо значения")
    return _convert(token), index + 1


def _parse_body(tokens: List[str], index: int) -> Tuple[Dict[str, Any], int]:
    """Разобрать последовательность операторов до закрывающей фигурной скобки."""
    node: Dict[str, Any] = {}
    while index < len(tokens):
        token = tokens[index]
        if token == "}":
            return node, index + 1
        if token in (";", "{", "(", ")", ":", ","):
            raise LibraryParseError(f"неожиданный символ «{token}»")

        name = token
        index += 1
        if index >= len(tokens):
            raise LibraryParseError(f"незавершённый оператор «{name}»")

        if tokens[index] == ":":
            value, index = _parse_value(tokens, index + 1)
            if index >= len(tokens) or tokens[index] != ";":
                raise LibraryParseError(f"ожидалась «;» после «{name}»")
            index += 1
            node[name] = value
            continue

        if tokens[index] != "(":
            raise LibraryParseError(f"ожидалась «(» после «{name}»")
        arguments, index = _parse_arguments(tokens, index + 1)
        if index >= len(tokens):
            raise LibraryParseError(f"незавершённая группа «{name}»")

        if tokens[index] == "{":
            body, index = _parse_body(tokens, index + 1)
            node.setdefault(name, []).append({"args": arguments, "body": body})
            continue
        if tokens[index] == ";":
            # Сложный атрибут без тела: values("0.25"), scalar и подобное.
            node.setdefault(name, []).append({"args": arguments, "body": {}})
            index += 1
            continue
        raise LibraryParseError(f"ожидалась «{{» или «;» после «{name}»")

    return node, index


def _scalar_value(body: Dict[str, Any]) -> Optional[float]:
    """Первое число из группы ``values("...")``."""
    for entry in body.get("values", []):
        for argument in entry["args"]:
            try:
                return float(argument)
            except (TypeError, ValueError):
                continue
    return None


def _pin_capacitance(body: Dict[str, Any], direction: str, keys: Tuple[str, ...]) -> Optional[float]:
    """Ёмкость пинов нужного направления: максимум по пинам (не сумма)."""
    values: List[float] = []
    for pin in body.get("pin", []):
        pin_body = pin["body"]
        if str(pin_body.get("direction", "")).strip().lower() != direction:
            continue
        for key in keys:
            value = pin_body.get(key)
            if value is None:
                continue
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                raise LibraryParseError(
                    f"нечисловое значение {key!r} у пина {pin['args']!r}"
                )
            break
    return max(values) if values else None


def _arc_value(
    body: Dict[str, Any], timing_type: str, keys: Tuple[str, ...]
) -> Optional[float]:
    """Значение дуги нужного типа: первое из перечисленных полей."""
    for timing in body.get("timing", []):
        timing_body = timing["body"]
        if str(timing_body.get("timing_type", "")).strip().lower() != timing_type:
            continue
        for key in keys:
            for entry in timing_body.get(key, []):
                value = _scalar_value(entry["body"])
                if value is not None:
                    return value
    return None


def _axis_values(body: Dict[str, Any], key: str) -> Optional[Tuple[float, ...]]:
    """Числовая ось NLDM-таблицы из ``index_1``/``index_2``."""
    for entry in body.get(key, []):
        numbers: List[float] = []
        for argument in entry["args"]:
            for piece in str(argument).split(","):
                piece = piece.strip()
                if not piece:
                    continue
                try:
                    numbers.append(float(piece))
                except ValueError:
                    raise LibraryParseError(
                        f"нечисловое значение в оси {key}: {piece!r}"
                    ) from None
        if numbers:
            return tuple(numbers)
    return None


def _matrix_values(body: Dict[str, Any]) -> Optional[Tuple[Tuple[float, ...], ...]]:
    """Строки NLDM-таблицы из ``values(...)``: по строке на точку первой оси."""
    rows: List[Tuple[float, ...]] = []
    for entry in body.get("values", []):
        for argument in entry["args"]:
            pieces = [piece.strip() for piece in str(argument).split(",") if piece.strip()]
            if not pieces:
                continue
            try:
                rows.append(tuple(float(piece) for piece in pieces))
            except ValueError:
                raise LibraryParseError(
                    f"нечисловое значение в таблице values: {argument!r}"
                ) from None
    return tuple(rows) if rows else None


def _table_arc(
    body: Dict[str, Any], timing_type: str, key: str
) -> Optional[DelayTable]:
    """Таблица NLDM из дуги нужного типа; скалярная дуга таблицей не считается."""
    for timing in body.get("timing", []):
        timing_body = timing["body"]
        if str(timing_body.get("timing_type", "")).strip().lower() != timing_type:
            continue
        for entry in timing_body.get(key, []):
            slew_axis = _axis_values(entry["body"], "index_1")
            load_axis = _axis_values(entry["body"], "index_2")
            rows = _matrix_values(entry["body"])
            if slew_axis is None or load_axis is None or rows is None:
                continue
            try:
                return DelayTable(slew=slew_axis, load=load_axis, values=rows)
            except ValueError as error:
                raise LibraryParseError(
                    f"некорректная NLDM-таблица {key}: {error}"
                ) from None
    return None


def _derive_cell(
    name: str,
    function: str,
    body: Dict[str, Any],
    default: Cell,
) -> Cell:
    """Собрать ячейку из Liberty-группы, дополнив недостающее соглашением.

    Соглашение о выводимых коэффициентах — в README («Библиотека ячеек»).
    """
    area = body.get("area")
    area_value = float(area) if area is not None else float(default.area_per_unit)

    c_in = _pin_capacitance(body, "input", ("capacitance",))
    c_out = _pin_capacitance(body, "output", ("capacitance", "max_capacitance"))

    cell_rise = _arc_value(body, "rising_edge", ("cell_rise",))
    clk_to_q = _arc_value(body, "rising_edge", ("cell_rise", "cell_fall"))
    setup = _arc_value(body, "setup_rising", ("rise_constraint", "fall_constraint"))
    hold = _arc_value(body, "hold_rising", ("rise_constraint", "fall_constraint"))

    if cell_rise is None:
        r_on = float(default.r_on)
        d_int = float(default.d_int)
    else:
        r_on = float(cell_rise) / LIBERTY_REFERENCE_LOAD
        d_int = max(float(cell_rise) - r_on * float(c_out or 0.0), 0.0)

    area_ratio = (
        area_value / float(default.area_per_unit) if default.area_per_unit > 0 else 1.0
    )

    # Без NLDM-таблиц остаётся модель Элмора (fallback).
    tables = {
        "cell_rise": _table_arc(body, "rising_edge", "cell_rise"),
        "cell_fall": _table_arc(body, "falling_edge", "cell_fall"),
        "rise_transition": _table_arc(body, "rising_edge", "rise_transition"),
        "fall_transition": _table_arc(body, "falling_edge", "fall_transition"),
    }

    return Cell(
        name=name,
        function=function,
        area_per_unit=area_value,
        c_in=float(c_in if c_in is not None else default.c_in),
        c_out=float(c_out if c_out is not None else default.c_out),
        c_wire=float(default.c_wire),
        r_on=r_on,
        d_int=d_int,
        power_beta=float(default.power_beta) * area_ratio,
        power_gamma=float(default.power_gamma) * area_ratio,
        clk_to_q=float(clk_to_q if clk_to_q is not None else default.clk_to_q),
        setup=float(setup if setup is not None else default.setup),
        hold=float(hold if hold is not None else default.hold),
        **tables,
    )


def parse_liberty(
    text: str,
    name: Optional[str] = None,
    overrides: Optional[Mapping[str, str]] = None,
    defaults: Optional[CellLibrary] = None,
) -> CellLibrary:
    """Разобрать Liberty-подмножество и вернуть библиотеку ячеек.

    ``defaults`` — библиотека-донор дефолтов физики и служебных функций.
    """
    donor = defaults if defaults is not None else builtin_library()
    tree, _ = _parse_body(_tokenize(text), 0)

    libraries = tree.get("library") or []
    if not libraries:
        raise LibraryParseError("в тексте нет группы library — это не Liberty")
    library_group = libraries[0]
    library_name = (
        name
        or (library_group["args"][0] if library_group["args"] else "")
        or "liberty"
    )

    cells: List[Cell] = []
    for group in library_group["body"].get("cell", []):
        if not group["args"]:
            raise LibraryParseError("ячейка без имени")
        cell_name = group["args"][0]
        function = canonical_function(cell_name, overrides)
        cells.append(
            _derive_cell(cell_name, function, group["body"], donor.base(function))
        )
    if not cells:
        raise LibraryParseError(f"в библиотеке {library_name!r} нет ни одной ячейки")

    library = CellLibrary(name=library_name, cells=tuple(cells))
    missing = [
        function for function in SERVICE_FUNCTIONS if not library.variants(function)
    ]
    if missing:
        library = library.with_cells(*(donor.base(function) for function in missing))
    return library


def parse_liberty_file(
    path: Union[str, Path],
    overrides: Optional[Mapping[str, str]] = None,
    defaults: Optional[CellLibrary] = None,
    name: Optional[str] = None,
) -> CellLibrary:
    """Прочитать Liberty-файл и вернуть библиотеку ячеек."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_liberty(
        text, name=name or path.stem, overrides=overrides, defaults=defaults
    )
