"""Функциональное ядро: логическая симуляция и проверка эквивалентности."""

from .equivalence import (
    EQUIVALENT,
    NOT_EQUIVALENT,
    UNKNOWN,
    EquivalenceResult,
    check_combinational_equivalence,
    check_sequential_equivalence,
)
from .sim import (
    LogicSimulator,
    constant_value,
    directed_inputs,
    exhaustive_inputs,
    parse_cube,
    random_inputs,
)

__all__ = [
    "LogicSimulator",
    "constant_value",
    "parse_cube",
    "random_inputs",
    "exhaustive_inputs",
    "directed_inputs",
    "EquivalenceResult",
    "EQUIVALENT",
    "NOT_EQUIVALENT",
    "UNKNOWN",
    "check_combinational_equivalence",
    "check_sequential_equivalence",
]
