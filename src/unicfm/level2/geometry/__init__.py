"""Геометрия размещения: координаты, длины цепей, плотность, блокировки.

Модули: placement — размещение и легализация, wire_length — длины цепей
(HPWL/Штейнер/LSE), density — плотность и blockages.
Публичный API реэкспортируется здесь для совместимости импортов.
"""

from .density import (
    blockage_violations,
    cell_density_from_coords,
    density_map,
    die_bounds,
)
from .placement import (
    DEFAULT_PLACEMENT_MODE,
    PLACEMENT_DIE_SCALES,
    PLACEMENT_MODES,
    SITE_SIZE,
    Placement,
    Rect,
    _region_name,
    apply_placement,
    apply_placement_array,
    empty_placement,
    legalize_placement,
    make_placement,
    placement_from_graph,
)
from .wire_length import (
    DEFAULT_WIRE_LENGTH_MODEL,
    DEFAULT_WIRE_TAU,
    WIRE_CAPACITANCE_PER_LENGTH,
    WIRE_DELAY_COEFFICIENT,
    WIRE_LENGTH_MODELS,
    WIRE_RESISTANCE_PER_LENGTH,
    _pin_pairs,
    net_wire_lengths,
    net_wire_lengths_from_coords,
    smooth_net_wire_lengths,
    smooth_net_wire_lengths_from_coords,
    steiner_net_wire_lengths_from_coords,
    wire_delay,
    wire_lengths_from_placement,
)

__all__ = [
    "Placement",
    "Rect",
    "SITE_SIZE",
    "PLACEMENT_MODES",
    "DEFAULT_PLACEMENT_MODE",
    "PLACEMENT_DIE_SCALES",
    "WIRE_LENGTH_MODELS",
    "DEFAULT_WIRE_LENGTH_MODEL",
    "WIRE_RESISTANCE_PER_LENGTH",
    "WIRE_CAPACITANCE_PER_LENGTH",
    "WIRE_DELAY_COEFFICIENT",
    "DEFAULT_WIRE_TAU",
    "empty_placement",
    "placement_from_graph",
    "apply_placement",
    "apply_placement_array",
    "legalize_placement",
    "make_placement",
    "die_bounds",
    "density_map",
    "cell_density_from_coords",
    "blockage_violations",
    "net_wire_lengths",
    "net_wire_lengths_from_coords",
    "steiner_net_wire_lengths_from_coords",
    "wire_lengths_from_placement",
    "smooth_net_wire_lengths",
    "smooth_net_wire_lengths_from_coords",
    "wire_delay",
]
