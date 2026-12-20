"""Критик (Level 1): обучаемый STA — задержка, площадь, мощность и TNS.

Модули: features — признаки узлов, tensors — статические тензоры и кэш,
model — сеть и инференс, training — обучение, persistence — веса.
Публичный API реэкспортируется здесь для совместимости импортов.
"""

from .features import (
    DELAY_BASIS,
    FEATURE_SCHEMA,
    GATE_TYPES,
    METRIC_NAMES,
    NODE_FEATURE_DIM,
    PHYSICAL_COLUMNS,
    PHYSICAL_FEATURES,
    PHYSICAL_SCALES,
)
from .model import Critic
from .tensors import (
    CircuitTensors,
    VectorCircuit,
    circuit_endpoints,
    tns_from_arrivals,
    tns_wns_from_arrivals,
)
from .training import relative_rmse_percent

__all__ = [
    "Critic",
    "CircuitTensors",
    "VectorCircuit",
    "GATE_TYPES",
    "METRIC_NAMES",
    "NODE_FEATURE_DIM",
    "PHYSICAL_COLUMNS",
    "PHYSICAL_SCALES",
    "PHYSICAL_FEATURES",
    "FEATURE_SCHEMA",
    "DELAY_BASIS",
    "circuit_endpoints",
    "relative_rmse_percent",
    "tns_from_arrivals",
    "tns_wns_from_arrivals",
]
