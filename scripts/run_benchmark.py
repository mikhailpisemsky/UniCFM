#!/usr/bin/env python3
"""Точка входа командной строки: запуск агента UniCFM MVP на схеме."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unicfm import (
    Critic,
    DifferentiableSTA,
    GateSizingOptimizer,
    GoalSpecification,
    UniCFMAgent,
)
from unicfm.utils import available_benchmarks, load_benchmark_or_default  # noqa: E402

# Тактовый период по умолчанию, нс: подобран так, чтобы схема нарушала тайминг.
DEFAULT_CLOCKS = {"adder4": 2.2, "simple_test": 10.0, "chain": 3.0}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Подбор размеров ячеек UniCFM для схемы")
    parser.add_argument(
        "--benchmark",
        default="adder4",
        help=f"Имя бенчмарка или путь к .blif файлу (доступны: "
        f"{', '.join(available_benchmarks()) or 'нет'})",
    )
    parser.add_argument("--clock-period", type=float, default=None, help="Целевой тактовый период, нс")
    parser.add_argument("--area-weight", type=float, default=0.1, help="Вес площади в целевой функции")
    parser.add_argument("--max-iterations", type=int, default=10, help="Бюджет итераций агента")
    parser.add_argument(
        "--optimizer-iterations", type=int, default=50, help="Итераций L-BFGS на один вызов инструмента"
    )
    parser.add_argument(
        "--tau", type=float, default=1000.0, help="Температура LSE (больше — ближе к max/min)"
    )
    parser.add_argument("--max-tns", type=float, default=0.0, help="Цель по TNS, нс")
    parser.add_argument(
        "--max-hold", type=float, default=0.0, help="Допустимое нарушение hold, нс"
    )
    parser.add_argument(
        "--hold-weight", type=float, default=1.0, help="Вес hold-члена в целевой функции"
    )
    parser.add_argument(
        "--model", default="claude-3-5-sonnet", help="Имя LLM-модели для опционального бэкенда"
    )
    parser.add_argument(
        "--critic-model",
        default=None,
        help="Путь к весам критика; без флага в решениях участвует точный STA",
    )
    parser.add_argument("--use-llm", action="store_true", help="Использовать опциональный бэкенд Pydantic AI")
    parser.add_argument(
        "--no-rearchitecting",
        action="store_true",
        help="Запретить архитектурные шаги: при исчезновении градиентов только эскалация",
    )
    parser.add_argument(
        "--max-latency-cycles",
        type=int,
        default=None,
        help="Допустимая добавленная латентность в тактах (конвейеризация); без флага менять нельзя",
    )
    parser.add_argument(
        "--architecture-candidates",
        type=int,
        default=6,
        help="Максимум архитектурных кандидатов на один шаг",
    )
    parser.add_argument(
        "--architecture-sizing-iterations",
        type=int,
        default=30,
        help="Итераций sizing на каждом принятом архитектурном кандидате",
    )
    parser.add_argument("--quiet", action="store_true", help="Не печатать лог рассуждений агента")
    return parser


def print_summary(name: str, graph, clock: float, result: dict) -> None:
    initial, final = result["initial"], result["final"]
    print()
    print(f"Схема: {name} ({graph.num_gates} ячеек, {graph.num_edges} связей)")
    print(f"Целевой такт: {clock} нс")
    print(f"Статус: success={result['success']} reason={result['reason']} итераций={result['iterations']}")
    print()
    print(f"{'Метрика':<12}{'До':>12}{'После':>12}")
    print("-" * 36)
    for key, label, unit in (
        ("tns", "TNS", "нс"),
        ("wns", "WNS", "нс"),
        ("hold_wns", "Hold WNS", "нс"),
        ("delay", "Delay", "нс"),
        ("area", "Area", "мкм2"),
        ("power", "Power", "мВт"),
    ):
        print(f"{label + ', ' + unit:<12}{initial[key]:>12.4f}{final[key]:>12.4f}")
    print()

    path = final.get("critical_path", [])
    print(f"Критический путь ({len(path)} ячеек): " + " -> ".join(str(gate_id) for gate_id in path))

    critic = result.get("critic") or {}
    if critic.get("active"):
        error = critic.get("mean_error")
        error_text = f"{error:.1%}" if error is not None else "нет данных"
        # Ошибка slack — в долях такта: это второй порог доверия, без него
        # «доверенный=False» при малой ошибке метрик не объяснить.
        slack_error = critic.get("mean_slack_error")
        slack_text = f"{slack_error:.1%}" if slack_error is not None else "нет данных"
        print(
            f"Критик: сверок={critic.get('checks', 0)} ошибка метрик={error_text} "
            f"ошибка slack={slack_text} такта "
            f"решений={critic.get('decisions', 0)} доверенный={critic.get('trusted')}"
        )
    else:
        print("Критик: не обучен, решения принимал точный STA")

    if result.get("rearchitected"):
        steps = [step for step in result["history"] if "architecture" in step]
        final_graph = result.get("graph", graph)
        transforms = ", ".join(step["architecture"]["transform"] for step in steps)
        print(
            f"Архитектура: шагов={len(steps)} ({transforms}); "
            f"итого ячеек={final_graph.num_gates}, "
            f"добавленная латентность={result.get('latency_added', 0)} тактов"
        )
    print()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    graph, resolved = load_benchmark_or_default(args.benchmark)
    clock = args.clock_period if args.clock_period is not None else DEFAULT_CLOCKS.get(
        resolved, graph.clock_period
    )

    sta = DifferentiableSTA(graph, tau=args.tau, clock_period=clock)
    optimizer = GateSizingOptimizer(sta, area_weight=args.area_weight, hold_weight=args.hold_weight)
    # Без весов критик не обучен, решения принимает точный STA.
    encoder = Critic.load(args.critic_model) if args.critic_model else Critic()
    agent = UniCFMAgent(
        model=args.model,
        max_iterations=args.max_iterations,
        optimizer_iterations=args.optimizer_iterations,
        verbose=not args.quiet,
        use_llm=args.use_llm,
        use_rearchitecting=not args.no_rearchitecting,
        max_architecture_candidates=args.architecture_candidates,
        architecture_sizing_iterations=args.architecture_sizing_iterations,
    )

    result = agent.run(
        task=f"Optimise {resolved} for a {clock} ns clock period",
        sta=sta,
        optimizer=optimizer,
        encoder=encoder,
        goal=GoalSpecification(
            clock_period=clock,
            max_tns=args.max_tns,
            max_hold=args.max_hold,
            max_latency_cycles=args.max_latency_cycles,
        ),
    )

    print_summary(resolved, graph, clock, result)
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
