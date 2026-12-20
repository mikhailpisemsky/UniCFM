"""Библиотека ячеек: канонические функции, физика, Liberty-подмножество.

Модули: cells — ячейки и библиотека, builtin — синтетическая библиотека,
liberty — разбор Liberty. Публичный API реэкспортируется здесь
для совместимости импортов.
"""

from .builtin import (
    NLDM_LOAD_AXIS,
    NLDM_SLEW_AXIS,
    NLDM_TRANSITION_BASE,
    NLDM_TRANSITION_SLOPE,
    builtin_library,
)
from .cells import (
    CANONICAL_FUNCTIONS,
    DFF_CLK_TO_Q,
    DFF_HOLD,
    DFF_SETUP,
    LIBRARY_COLUMNS,
    SERVICE_FUNCTIONS,
    Cell,
    CellLibrary,
    LibraryParseError,
    canonical_function,
    delay_table,
    transition_table,
)
from .liberty import LIBERTY_REFERENCE_LOAD, parse_liberty, parse_liberty_file

__all__ = [
    "CANONICAL_FUNCTIONS",
    "LIBRARY_COLUMNS",
    "DFF_CLK_TO_Q",
    "DFF_SETUP",
    "DFF_HOLD",
    "SERVICE_FUNCTIONS",
    "NLDM_SLEW_AXIS",
    "NLDM_LOAD_AXIS",
    "NLDM_TRANSITION_BASE",
    "NLDM_TRANSITION_SLOPE",
    "LIBERTY_REFERENCE_LOAD",
    "Cell",
    "CellLibrary",
    "LibraryParseError",
    "builtin_library",
    "canonical_function",
    "delay_table",
    "transition_table",
    "parse_liberty",
    "parse_liberty_file",
]
