"""UniCFM MVP — дифференцируемая оптимизация схем с агентным оркестратором."""

from .level1 import Critic
from .level2 import (
    CircuitGraph,
    DifferentiableSTA,
    ElmoreDelayModel,
    Gate,
    GateSizingOptimizer,
    OptimizationResult,
    run_exact_sta,
)
from .level3 import AgentState, GoalSpecification, PPAMetrics, Strategy, ToolDeps, UniCFMAgent
from .utils import (
    available_benchmarks,
    create_chain_graph,
    create_simple_test_graph,
    load_benchmark,
    parse_bench,
    parse_bench_text,
    parse_blif,
    parse_blif_text,
)

__version__ = "0.1.0"

__all__ = [
    "CircuitGraph",
    "Gate",
    "ElmoreDelayModel",
    "DifferentiableSTA",
    "run_exact_sta",
    "GateSizingOptimizer",
    "OptimizationResult",
    "Critic",
    "UniCFMAgent",
    "AgentState",
    "GoalSpecification",
    "PPAMetrics",
    "Strategy",
    "ToolDeps",
    "parse_blif",
    "parse_blif_text",
    "parse_bench",
    "parse_bench_text",
    "load_benchmark",
    "available_benchmarks",
    "create_simple_test_graph",
    "create_chain_graph",
    "__version__",
]
