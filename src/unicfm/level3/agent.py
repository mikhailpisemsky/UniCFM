"""Агент-оркестратор (Level 3): цикл «наблюдение → стратегия → действие → оценка»."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..level1 import (
    METRIC_NAMES,
    Critic,
    candidates_from_results,
    propose_candidates,
    propose_with_llm,
    rank_candidates,
    screen_candidates,
    tns_wns_from_arrivals,
    topology_fingerprint,
    verify_candidates,
)
from ..level2 import (
    EQUIVALENT,
    CircuitGraph,
    DifferentiableSTA,
    GateSizingOptimizer,
)
from ..level2.transforms import retime_candidates
from .llm_backend import run_with_llm
from .state import AgentState, GoalSpecification, Strategy
from .tools import (
    ToolDeps,
    adjust_temperature,
    analyze_timing,
    compute_gradients,
    endpoint_clock_periods,
    endpoint_required,
    fast_evaluate,
    optimize_sizes,
    screen_sizes,
)


class UniCFMAgent:
    """Оркестратор на правилах с опциональным подключением языковой модели."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet",
        max_iterations: int = 10,
        optimizer_iterations: int = 50,
        verbose: bool = True,
        use_llm: bool = False,
        area_tolerance: float = 1e-3,
        gradient_threshold: float = 1e-4,
        hold_weight: float = 1.0,
        critical_path_threshold: int = 15,
        max_escalations: int = 2,
        use_critic: bool = True,
        critic_trust_threshold: float = 0.10,
        critic_slack_threshold: float = 0.05,
        critic_min_checks: int = 2,
        critic_shrink_factor: float = 0.9,
        use_rearchitecting: bool = True,
        max_architecture_candidates: int = 6,
        architecture_sizing_iterations: int = 30,
    ) -> None:
        self.model = model
        self.max_iterations = int(max_iterations)
        self.optimizer_iterations = int(optimizer_iterations)
        self.verbose = verbose
        self.use_llm = bool(use_llm)
        # Насколько площадь должна улучшиться, чтобы это считалось прогрессом.
        self.area_tolerance = float(area_tolerance)
        # Ниже этого порога градиент считается нулевым: дальше двигать размеры бессмысленно.
        self.gradient_threshold = float(gradient_threshold)
        # Вес hold-члена в целевой функции оптимизатора.
        self.hold_weight = float(hold_weight)
        self.critical_path_threshold = int(critical_path_threshold)
        self.max_escalations = int(max_escalations)
        # Критик (Level 1) участвует в решениях только при загруженных весах и
        # только если его предсказания сошлись с точным STA на этой схеме.
        self.use_critic = bool(use_critic)
        self.critic_trust_threshold = float(critic_trust_threshold)
        # Порог ошибки TNS/WNS из предсказанных arrivals, в долях самого
        # строгого такта endpoints (для одного клока — просто такт).
        self.critic_slack_threshold = float(critic_slack_threshold)
        self.critic_min_checks = int(critic_min_checks)
        self.critic_shrink_factor = float(critic_shrink_factor)
        # Архитектурные шаги: при исчезновении градиентов агент меняет граф
        # (retiming, затем полный каталог), а не только сообщает об эскалации.
        self.use_rearchitecting = bool(use_rearchitecting)
        self.max_architecture_candidates = int(max_architecture_candidates)
        # Короткий sizing-прогон на каждом принятом кандидате (тёплый старт).
        self.architecture_sizing_iterations = int(architecture_sizing_iterations)

    # -------------------------------------------------------------- служебное

    def _log(self, log: List[str], message: str) -> None:
        log.append(message)
        if self.verbose:
            print(message)

    def _retiming_available(self, graph: CircuitGraph, state: AgentState) -> bool:
        """Retiming имеет смысл только с регистрами и до первой неудачи.

        Без регистров каталог переноса заведомо пуст: такая попытка не даёт
        ничего, но тратит бюджет эскалаций и может закрыть дорогу к ребалансу.
        """
        return Strategy.RETIMING not in state.failed_strategies and any(
            gate.is_sequential for gate in graph.gates.values()
        )

    def _select_strategy(
        self,
        gradients: Dict[str, Any],
        timing: Dict[str, Any],
        goal: GoalSpecification,
        state: AgentState,
        graph: CircuitGraph,
    ) -> Strategy:
        """Выбрать стратегию шага по таймингу, градиентам и длине критического пути."""
        if timing["tns"] > goal.max_tns:
            if gradients["max_abs_gradient"] < self.gradient_threshold:
                # Сначала дешёвый retiming (латентность сохраняется); полный
                # каталог — только после его неудачи или если переносить нечего.
                if self.use_rearchitecting and self._retiming_available(graph, state):
                    return Strategy.RETIMING
                return Strategy.REARCHITECTING
            if timing["critical_path_length"] > self.critical_path_threshold:
                return Strategy.JOINT_OPTIMIZATION
            return Strategy.LOCAL_SIZING
        return Strategy.AREA_REDUCTION

    def _timing_met(self, timing: Dict[str, Any], goal: GoalSpecification) -> bool:
        """Уложились ли и в setup (TNS), и в hold (допуск goal.max_hold)."""
        hold_violation = max(0.0, -float(timing.get("hold_wns", 0.0)))
        return float(timing["tns"]) <= goal.max_tns and hold_violation <= goal.max_hold

    # ---------------------------------------------------------------- критик

    def _observe_critic(
        self, deps: ToolDeps, timing: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Сверить предсказание критика с точными метриками и slack на endpoints."""
        predicted = fast_evaluate(deps)
        relative_errors = {
            name: abs(predicted[name] - float(timing[name])) / max(abs(float(timing[name])), 1e-9)
            for name in METRIC_NAMES
        }
        # TNS/WNS — по требуемым временам каждого endpoint (клок захвата, setup).
        slack = tns_wns_from_arrivals(
            predicted["endpoint_arrivals"], predicted["endpoint_required"]
        )
        # Ошибка slack — в долях самого строгого такта endpoints: при нулевом
        # TNS относительная ошибка не определена. Один клок — прежний clock_period.
        periods = endpoint_clock_periods(deps)
        scale = max(
            float(periods.min()) if periods.size else float(deps.sta.graph.clock_period),
            1e-9,
        )
        slack_error = max(
            abs(slack["tns"] - float(timing["tns"])) / scale,
            abs(slack["wns"] - float(timing["wns"])) / scale,
        )
        return {
            "predicted": {name: predicted[name] for name in METRIC_NAMES},
            "predicted_tns": slack["tns"],
            "predicted_wns": slack["wns"],
            "relative_errors": relative_errors,
            "mean_error": float(np.mean(list(relative_errors.values()))),
            "slack_error": float(slack_error),
        }

    def _critic_trusted(self, errors: List[float], slack_errors: List[float]) -> bool:
        """Доверие: несколько сверок, ошибка метрик и ошибка slack в пределах порогов."""
        return (
            len(errors) >= self.critic_min_checks
            and float(np.mean(errors)) <= self.critic_trust_threshold
            and float(np.mean(slack_errors)) <= self.critic_slack_threshold
        )

    def _screen_area_step(
        self, deps: ToolDeps, sta: DifferentiableSTA, goal: GoalSpecification
    ) -> Dict[str, Any]:
        """Спросить критика, не выйдет ли за такт сжатие не-критических ячеек."""
        sizes = sta.current_sizes()
        # Регистр — граница путей, а не звено задержки: его clk-to-q от размера
        # не зависит, поэтому в критический путь он не засчитывается и сжимается.
        critical = {
            gate_id
            for gate_id in sta.critical_path()
            if not sta.graph.gates[gate_id].is_sequential
        }
        low, high = sta.size_bounds
        candidate = np.clip(
            np.array(
                [
                    sizes[gate_id]
                    if gate_id in critical
                    else sizes[gate_id] * self.critic_shrink_factor
                    for gate_id in range(sizes.size)
                ]
            ),
            low,
            high,
        )
        predicted = screen_sizes(deps, candidate)
        clock = float(goal.clock_period)
        # TNS из предсказанных arrivals по required каждого endpoint: нарушение
        # любого выхода или D-пина, а не только худшего. Goal-такт переопределяет
        # только клок по умолчанию; именованные клоки живут своей жизнью.
        required = endpoint_required(deps, clock_period=clock)
        slack = tns_wns_from_arrivals(predicted["endpoint_arrivals"], required)
        # Голова TNS предсказывает то же нарушение без required-вектора. Доверяем
        # ей только там, где нарушение уже есть по расчёту, и только если оценки
        # согласуются в пределах десятой доли такта: иначе берём расчёт.
        computed_tns = slack["tns"]
        head_tns = float(predicted["predicted_tns"])
        tolerance = 0.1 * max(abs(clock), 1e-9)
        candidate_tns = (
            head_tns
            if computed_tns > 0.0 and abs(head_tns - computed_tns) <= tolerance
            else computed_tns
        )
        return {
            "candidate_delay": predicted["delay"],
            "candidate_tns": candidate_tns,
            "candidate_wns": slack["wns"],
            "candidate_sizes": candidate,
            "clock_period": clock,
            "violates": slack["tns"] > float(goal.max_tns),
        }

    # ------------------------------------------------------------ архитектура

    def _rebuild(
        self, graph: CircuitGraph, sizes: np.ndarray, template: DifferentiableSTA
    ) -> Tuple[DifferentiableSTA, GateSizingOptimizer]:
        """Пересобрать STA и оптимизатор на новом графе (топология фиксирована
        в конструкторе STA, поэтому смена графа требует нового объекта).

        Температуры и границы размеров наследуются от текущего STA; новые
        ячейки уже несут геометрию своих прототипов (наследование в редакторе).
        """
        sta = DifferentiableSTA(
            graph,
            tau=template.tau,
            tns_tau=template.tns_tau,
            wns_tau=template.wns_tau,
            size_bounds=template.size_bounds,
        )
        sta.set_sizes(sizes)
        optimizer = GateSizingOptimizer(sta, hold_weight=self.hold_weight)
        return sta, optimizer

    def _state_key(
        self, timing: Dict[str, Any], goal: GoalSpecification
    ) -> Tuple[int, float, float]:
        """Лексикографический ключ качества: выполнимость, затем TNS, затем площадь."""
        return (
            0 if self._timing_met(timing, goal) else 1,
            float(timing["tns"]),
            float(timing["area"]),
        )

    def _architecture_step(
        self,
        deps: ToolDeps,
        state: AgentState,
        goal: GoalSpecification,
        strategy: Strategy,
        task: str,
        critic_active: bool,
        critic_errors: List[float],
        critic_slack_errors: List[float],
        log: List[str],
        iteration: int,
    ) -> Dict[str, Any]:
        """Один архитектурный шаг: генерация → скрининг → приёмка → sizing.

        Возвращает ``{"success": True, sta, optimizer, candidate, timing, loss}``
        либо ``{"success": False, "reason": ...}``. Исходный граф не мутируется.
        """
        graph = deps.sta.graph
        sizes = deps.sta.current_sizes()
        current = analyze_timing(deps)

        def latency_allowed(latency_change: int) -> bool:
            if latency_change == 0:
                return True
            return (
                goal.max_latency_cycles is not None
                and state.latency_added + latency_change <= goal.max_latency_cycles
            )

        if strategy is Strategy.RETIMING:
            candidates = candidates_from_results(
                retime_candidates(graph),
                sizes,
                max_candidates=self.max_architecture_candidates,
            )
        else:
            candidates = None
            if self.use_llm:
                candidates = propose_with_llm(
                    graph,
                    sizes,
                    self.model,
                    tns=current["tns"],
                    task=task,
                    max_candidates=self.max_architecture_candidates,
                )
                if candidates is not None:
                    self._log(
                        log,
                        f"[{iteration}] LLM-планировщик предложил {len(candidates)} кандидатов.",
                    )
            if candidates is None:
                candidates = propose_candidates(
                    graph,
                    sizes,
                    tns=current["tns"],
                    allow_latency_change=latency_allowed(1),
                    max_candidates=self.max_architecture_candidates,
                )
        # Фильтр латентности — для всех источников, включая LLM-план.
        candidates = [c for c in candidates if latency_allowed(c.latency_change)]
        if not candidates:
            self._log(log, f"[{iteration}] {strategy.value}: каталог не дал кандидатов.")
            return {"success": False, "reason": "no_candidates"}

        screen_candidates(candidates, deps.encoder, clock_period=goal.clock_period)
        trusted = critic_active and self._critic_trusted(critic_errors, critic_slack_errors)
        candidates = rank_candidates(candidates, critic_trusted=trusted)
        verify_candidates(
            candidates, graph, clock_period=goal.clock_period, max_hold=goal.max_hold
        )
        accepted = [c for c in candidates if c.accepted]
        if not accepted:
            reasons = "; ".join(sorted({c.rejection_reason for c in candidates}))
            self._log(
                log,
                f"[{iteration}] {strategy.value}: все {len(candidates)} кандидатов "
                f"отклонены приёмкой ({reasons}).",
            )
            all_equivalence = all(
                c.equivalence is not None and c.equivalence.verdict != EQUIVALENT
                for c in candidates
            )
            return {
                "success": False,
                "reason": "equivalence_failed" if all_equivalence else "rejected",
            }

        # Короткий sizing на каждом принятом кандидате; побеждает лучший ключ.
        current_key = self._state_key(current, goal)
        best: Optional[Dict[str, Any]] = None
        for candidate in accepted:
            new_sta, new_optimizer = self._rebuild(candidate.graph, candidate.sizes, deps.sta)
            new_deps = ToolDeps(
                sta=new_sta, optimizer=new_optimizer, encoder=deps.encoder, state=state
            )
            sizing = optimize_sizes(
                new_deps,
                area_weight=0.01,
                max_iterations=self.architecture_sizing_iterations,
                hold_weight=self.hold_weight,
            )
            after = analyze_timing(new_deps)
            key = self._state_key(after, goal)
            if key < current_key and (best is None or key < best["key"]):
                best = {
                    "key": key,
                    "sta": new_sta,
                    "optimizer": new_optimizer,
                    "candidate": candidate,
                    "timing": after,
                    "loss": sizing["loss"],
                }
        if best is None:
            self._log(
                log,
                f"[{iteration}] {strategy.value}: {len(accepted)} принятых кандидатов "
                "не улучшили состояние.",
            )
            return {"success": False, "reason": "no_improvement"}
        best["success"] = True
        return best

    # ------------------------------------------------------------------ запуск

    def run(
        self,
        task: str,
        sta: DifferentiableSTA,
        optimizer: GateSizingOptimizer,
        encoder: Optional[Critic] = None,
        goal: Optional[GoalSpecification] = None,
    ) -> Dict[str, Any]:
        encoder = encoder if encoder is not None else Critic()
        goal = goal if goal is not None else GoalSpecification(clock_period=sta.graph.clock_period)

        deps = ToolDeps(sta=sta, optimizer=optimizer, encoder=encoder)
        state = AgentState(task_id=f"task-{uuid.uuid4().hex[:8]}", goal=goal)
        deps.state = state
        state.topology_fingerprint = topology_fingerprint(sta.graph)

        log: List[str] = []
        history: List[Dict[str, Any]] = []

        initial = analyze_timing(deps)
        state.update_ppa(initial)
        self._log(
            log,
            f"Старт: TNS={initial['tns']:.4f} WNS={initial['wns']:.4f} "
            f"Area={initial['area']:.3f} (clock={initial['clock_period']} нс)",
        )

        # Критик влияет на решения только при загруженных весах.
        critic_active = self.use_critic and encoder.is_trained
        critic_errors: List[float] = []
        critic_slack_errors: List[float] = []
        critic_decisions = 0
        if not self.use_critic:
            self._log(log, "Критик отключён (use_critic=False) — решения принимает точный STA.")
        elif not critic_active:
            self._log(
                log,
                "Критик без весов — решения принимает точный STA "
                "(обучить: python scripts/train_critic.py).",
            )
        else:
            self._log(
                log,
                "Критик активен: его оценка учитывается после сверки с точным STA "
                f"(порог ошибки метрик {self.critic_trust_threshold:.0%}, "
                f"slack — {self.critic_slack_threshold:.0%} такта).",
            )

        # LLM-бэкенд: при любой проблеме возвращаемся к детерминированному циклу.
        if self.use_llm:
            llm_result = run_with_llm(task, deps, self.model)
            if llm_result and "error" not in llm_result:
                final = analyze_timing(deps)
                return {
                    "success": final["tns"] <= goal.max_tns,
                    "iterations": 1,
                    "reason": "llm_backend",
                    "initial": initial,
                    "final": final,
                    "history": [],
                    "log": log + llm_result.get("log", []),
                    "sizes": sta.current_sizes(),
                    "graph": sta.graph,
                    "latency_added": state.latency_added,
                    "rearchitected": False,
                    "state": state,
                    "critic": {
                        "active": critic_active,
                        "checks": 0,
                        "mean_error": None,
                        "mean_slack_error": None,
                        "trusted": False,
                        "decisions": 0,
                    },
                }
            self._log(log, "LLM backend недоступен — переключаюсь на детерминированный цикл.")

        best: Optional[Dict[str, Any]] = None
        # Лучшее решение и точка отката — снапшоты «граф + размеры + латентность»:
        # архитектурные шаги меняют граф, одного вектора размеров уже мало.
        best_snapshot: Optional[Tuple[CircuitGraph, np.ndarray, int]] = None
        improved = False
        rearchitected = False
        last_arch_failure = "needs_escalation"
        reason = "max_iterations"
        tau_start, tau_end = 50.0, 1000.0
        # Вес площади на шаге сокращения: вдвое снижается, если шаг сломал тайминг.
        area_reduction_weight = 0.5
        min_area_weight = 0.05
        # Последнее выполнимое по таймингу состояние — точка отката.
        feasible_snapshot: Optional[Tuple[CircuitGraph, np.ndarray, int]] = None
        # Откаты подряд: после второго останавливаемся.
        consecutive_rollbacks = 0

        for iteration in range(1, self.max_iterations + 1):
            timing = analyze_timing(deps)
            state.update_ppa(timing)
            state.topology_fingerprint = topology_fingerprint(sta.graph)

            # Вернулись в уже пройденное состояние. Если тайминг ещё нарушен,
            # это sizing упёрся в неподвижную точку (например, все размеры на
            # границах): ходить по кругу бессмысленно, а сменить архитектуру — нет.
            sizing_stalled = state.is_in_tabu()
            if sizing_stalled and (
                self._timing_met(timing, goal)
                or not self.use_rearchitecting
                or state.escalations >= self.max_escalations
            ):
                reason = "tabu"
                self._log(log, f"[{iteration}] Состояние уже посещено (tabu) — остановка.")
                break

            # Цель достигнута и площадь не улучшается — остановка.
            can_retry_area_step = consecutive_rollbacks == 1
            if (
                self._timing_met(timing, goal)
                and best is not None
                and not improved
                and not can_retry_area_step
            ):
                reason = "converged"
                self._log(log, f"[{iteration}] Цель достигнута, площадь больше не улучшается.")
                break

            # Запоминаем выполнимое состояние как точку отката.
            if self._timing_met(timing, goal):
                feasible_snapshot = (sta.graph, sta.current_sizes(), state.latency_added)

            gradients = compute_gradients(deps)
            strategy = self._select_strategy(gradients, timing, goal, state, sta.graph)
            if sizing_stalled and strategy not in (Strategy.RETIMING, Strategy.REARCHITECTING):
                # Неподвижная точка при живом градиенте (лимит итераций
                # оптимизатора, температура): повтор шага даст то же самое
                # состояние — эскалируем, а не ходим по кругу.
                strategy = (
                    Strategy.RETIMING
                    if self._retiming_available(sta.graph, state)
                    else Strategy.REARCHITECTING
                )
            state.current_strategy = strategy

            if strategy in (Strategy.RETIMING, Strategy.REARCHITECTING):
                state.escalations += 1
                if not self.use_rearchitecting:
                    state.mark_strategy_failed(strategy)
                    self._log(
                        log,
                        f"[{iteration}] Градиенты исчезли (max|dTNS/ds|={gradients['max_abs_gradient']:.2e}), "
                        "sizing не поможет: нужна смена микроархитектуры (use_rearchitecting=False).",
                    )
                    if state.escalations >= self.max_escalations:
                        reason = "needs_escalation"
                        break
                else:
                    trigger = (
                        "sizing вернулся в посещённое состояние"
                        if sizing_stalled
                        else f"градиенты исчезли (max|dTNS/ds|={gradients['max_abs_gradient']:.2e})"
                    )
                    self._log(
                        log,
                        f"[{iteration}] {trigger} — архитектурный шаг {strategy.value} "
                        f"(попытка {state.escalations}/{self.max_escalations}).",
                    )
                    outcome = self._architecture_step(
                        deps,
                        state,
                        goal,
                        strategy,
                        task,
                        critic_active,
                        critic_errors,
                        critic_slack_errors,
                        log,
                        iteration,
                    )
                    if not outcome["success"]:
                        state.mark_strategy_failed(strategy)
                        last_arch_failure = outcome["reason"]
                        if state.escalations >= self.max_escalations:
                            reason = (
                                "equivalence_failed"
                                if last_arch_failure == "equivalence_failed"
                                else "needs_escalation"
                            )
                            break
                        continue

                    # Помечаем состояние, из которого вышли (до смены графа).
                    state.add_to_tabu()
                    candidate = outcome["candidate"]
                    # Смена графа: новые STA/оптимизатор, отпечаток и латентность.
                    deps.sta = outcome["sta"]
                    deps.optimizer = outcome["optimizer"]
                    sta = deps.sta
                    optimizer = deps.optimizer
                    state.latency_added += candidate.latency_change
                    state.topology_fingerprint = topology_fingerprint(sta.graph)
                    state.update_ppa(outcome["timing"])
                    state.record_action(
                        strategy.value,
                        {
                            "transform": candidate.transform.name,
                            "details": candidate.transform.details,
                            "latency_change": candidate.latency_change,
                        },
                        {
                            "tns": outcome["timing"]["tns"],
                            "wns": outcome["timing"]["wns"],
                            "area": outcome["timing"]["area"],
                        },
                    )
                    after = outcome["timing"]
                    history.append(
                        {
                            "iteration": iteration,
                            "strategy": strategy.value,
                            "area_weight": 0.01,
                            "tau": sta.tau,
                            "tns": after["tns"],
                            "wns": after["wns"],
                            "area": after["area"],
                            "power": after["power"],
                            "loss": outcome["loss"],
                            "critic": None,
                            "architecture": {
                                "transform": candidate.transform.name,
                                "details": candidate.transform.details,
                                "latency_change": candidate.latency_change,
                                "num_gates": sta.graph.num_gates,
                            },
                        }
                    )
                    self._log(
                        log,
                        f"[{iteration}] архитектура изменена: {candidate.transform.name} "
                        f"({candidate.transform.details}); TNS={after['tns']:.4f} "
                        f"WNS={after['wns']:.4f} Area={after['area']:.3f} "
                        f"(латентность +{candidate.latency_change}, всего +{state.latency_added})",
                    )
                    rearchitected = True
                    consecutive_rollbacks = 0
                    if self._timing_met(after, goal):
                        feasible_snapshot = (
                            sta.graph,
                            sta.current_sizes(),
                            state.latency_added,
                        )
                        if best is None or after["area"] < best["area"] - self.area_tolerance:
                            best = dict(after)
                            best_snapshot = feasible_snapshot
                            improved = True
                    continue

            # Критик получает слово только после сверки с точным STA.
            critic_observation: Optional[Dict[str, Any]] = None
            if critic_active:
                critic_observation = self._observe_critic(deps, timing)
                critic_errors.append(critic_observation["mean_error"])
                critic_slack_errors.append(critic_observation["slack_error"])
                if strategy is Strategy.AREA_REDUCTION and self._critic_trusted(
                    critic_errors, critic_slack_errors
                ):
                    verdict = self._screen_area_step(deps, sta, goal)
                    if verdict["violates"]:
                        critic_decisions += 1
                        self._log(
                            log,
                            f"[{iteration}] Критик: сжатие не-критических ячеек даст TNS "
                            f"{verdict['candidate_tns']:.4f} нс (задержка "
                            f"{verdict['candidate_delay']:.4f} нс против такта "
                            f"{verdict['clock_period']:.4f} нс) — шаг сокращения площади пропущен.",
                        )
                        reason = "critic_no_headroom"
                        break

            # Пока тайминг нарушен, площадь почти не штрафуем.
            if timing["tns"] > goal.max_tns:
                area_weight = 0.01
            else:
                area_weight = area_reduction_weight
            # Температура растёт от итерации к итерации.
            tau = tau_start + (tau_end - tau_start) * (iteration - 1) / max(1, self.max_iterations - 1)
            adjust_temperature(deps, tau)
            self._log(
                log,
                f"[{iteration}] стратегия={strategy.value} area_weight={area_weight} tau={tau:.0f}",
            )

            area_before_step = timing["area"]
            result = optimize_sizes(
                deps,
                area_weight=area_weight,
                max_iterations=self.optimizer_iterations,
                hold_weight=self.hold_weight,
            )
            # Помечаем состояние, из которого вышли.
            state.add_to_tabu()

            after = analyze_timing(deps)
            # Шаг сокращения площади не имеет права ломать починенный тайминг.
            if (
                strategy is Strategy.AREA_REDUCTION
                and not self._timing_met(after, goal)
                and feasible_snapshot is not None
            ):
                snap_graph, snap_sizes, snap_latency = feasible_snapshot
                if snap_graph is sta.graph:
                    sta.set_sizes(snap_sizes)
                else:
                    # Выполнимое состояние жило на другом графе — возвращаем и его.
                    sta, optimizer = self._rebuild(snap_graph, snap_sizes, deps.sta)
                    deps.sta, deps.optimizer = sta, optimizer
                    state.latency_added = snap_latency
                    state.topology_fingerprint = topology_fingerprint(sta.graph)
                area_reduction_weight = max(area_reduction_weight / 2.0, min_area_weight)
                after = analyze_timing(deps)
                state.update_ppa(after)
                # Вернулись осознанно — снимаем запрет tabu.
                state.forget_current_state()
                consecutive_rollbacks += 1
                self._log(
                    log,
                    f"[{iteration}] Сокращение площади нарушило тайминг — откат, "
                    f"следующий area_weight={area_reduction_weight:.2f}",
                )
            state.update_ppa(after)
            history.append(
                {
                    "iteration": iteration,
                    "strategy": strategy.value,
                    "area_weight": area_weight,
                    "tau": tau,
                    "tns": after["tns"],
                    "wns": after["wns"],
                    "area": after["area"],
                    "power": after["power"],
                    "loss": result["loss"],
                    "critic": critic_observation,
                }
            )
            self._log(
                log,
                f"[{iteration}] результат: TNS={after['tns']:.4f} WNS={after['wns']:.4f} "
                f"Area={after['area']:.3f} (Δarea={after['area'] - area_before_step:+.3f})",
            )

            # Лучшим считаем только выполнимое по таймингу решение с наименьшей площадью.
            improved = False
            if self._timing_met(after, goal):
                if best is None or after["area"] < best["area"] - self.area_tolerance:
                    best = dict(after)
                    best_snapshot = (sta.graph, sta.current_sizes(), state.latency_added)
                    improved = True
            if improved:
                consecutive_rollbacks = 0

        # Возвращаем схему в лучшее найденное состояние (возможно, на другом графе).
        if best_snapshot is not None:
            snap_graph, snap_sizes, snap_latency = best_snapshot
            if snap_graph is sta.graph:
                sta.set_sizes(snap_sizes)
            else:
                sta, optimizer = self._rebuild(snap_graph, snap_sizes, deps.sta)
                deps.sta, deps.optimizer = sta, optimizer
                state.latency_added = snap_latency
                state.topology_fingerprint = topology_fingerprint(sta.graph)
        final = best if best is not None else analyze_timing(deps)
        success = best is not None
        if success and reason == "max_iterations":
            reason = "best_feasible_found"

        self._log(
            log,
            f"Итог: success={success} reason={reason} TNS={final['tns']:.4f} Area={final['area']:.3f}",
        )

        return {
            "success": success,
            "iterations": len(history),
            "reason": reason,
            "initial": initial,
            "final": final,
            "history": history,
            "log": log,
            "sizes": sta.current_sizes(),
            # Итоговый граф может отличаться от исходного (архитектурные шаги);
            # вызывающий пересобирает STA по нему, а не по исходному объекту.
            "graph": sta.graph,
            "latency_added": state.latency_added,
            "rearchitected": rearchitected,
            "state": state,
            "critic": {
                "active": critic_active,
                "checks": len(critic_errors),
                "mean_error": float(np.mean(critic_errors)) if critic_errors else None,
                "mean_slack_error": (
                    float(np.mean(critic_slack_errors)) if critic_slack_errors else None
                ),
                "trusted": self._critic_trusted(critic_errors, critic_slack_errors),
                "decisions": critic_decisions,
            },
        }

    async def run_async(
        self,
        task: str,
        sta: DifferentiableSTA,
        optimizer: GateSizingOptimizer,
        encoder: Optional[Critic] = None,
        goal: Optional[GoalSpecification] = None,
    ) -> Dict[str, Any]:
        """Асинхронная обёртка: сама работа синхронная, выносим её в поток."""
        return await asyncio.to_thread(self.run, task, sta, optimizer, encoder, goal)
