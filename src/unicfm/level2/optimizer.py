"""Оптимизатор размеров ячеек: L-BFGS-B и Adam поверх дифференцируемого STA."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize

from .differentiable_sta import DifferentiableSTA


@dataclass
class OptimizationResult:
    """Итог запуска: точные метрики и сглаженное значение loss."""

    sizes: np.ndarray
    tns: float
    wns: float
    area: float
    power: float
    loss: float
    iterations: int
    history: List[Dict[str, float]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "tns": self.tns,
            "wns": self.wns,
            "area": self.area,
            "power": self.power,
            "loss": self.loss,
            "iterations": self.iterations,
            "sizes": self.sizes,
        }


class GateSizingOptimizer:
    """Минимизирует ``TNS_smooth + hold_weight · Hold + area_weight · Area``."""

    def __init__(
        self,
        sta: DifferentiableSTA,
        area_weight: float = 0.1,
        hold_weight: float = 1.0,
        size_bounds: Optional[Tuple[float, float]] = None,
        target_area: Optional[float] = None,
        mu_area: float = 0.0,
        target_power: Optional[float] = None,
        mu_power: float = 0.0,
    ) -> None:
        self.sta = sta
        self.area_weight = float(area_weight)
        # Вес hold-члена: положительный слак бесплатен, нарушение штрафуется.
        self.hold_weight = float(hold_weight)
        self.size_bounds = tuple(size_bounds or sta.size_bounds)
        self.target_area = target_area
        self.mu_area = float(mu_area)
        self.target_power = target_power
        self.mu_power = float(mu_power)
        self.history: List[Dict[str, float]] = []

    # ------------------------------------------------------------ внутреннее

    def _loss(self) -> torch.Tensor:
        return self.sta.loss(
            area_weight=self.area_weight,
            hold_weight=self.hold_weight,
            target_area=self.target_area,
            mu_area=self.mu_area,
            target_power=self.target_power,
            mu_power=self.mu_power,
        )

    def _evaluate(self, sizes: np.ndarray) -> Tuple[float, np.ndarray]:
        """Значение функции и её градиент (автоград, не конечные разности)."""
        self.sta.set_sizes(np.asarray(sizes, dtype=float))
        loss = self._loss()
        grad = torch.autograd.grad(loss, self.sta.sizes)[0]
        # .detach() обязателен: без него float() предупреждает, что тензор
        # участвует в графе автограда, и это предупреждение попадает в вывод CLI.
        grad_np = grad.detach().cpu().numpy().astype(np.float64)
        return float(loss.detach()), grad_np

    def _record(self, loss: float) -> None:
        metrics = self.sta.metrics()
        self.history.append(
            {
                "iteration": len(self.history) + 1,
                "loss": float(loss),
                "tns": metrics["tns"],
                "wns": metrics["wns"],
                "area": metrics["area"],
                "power": metrics["power"],
            }
        )

    def _result(self, loss: float) -> OptimizationResult:
        metrics = self.sta.metrics()
        return OptimizationResult(
            sizes=self.sta.current_sizes(),
            tns=metrics["tns"],
            wns=metrics["wns"],
            area=metrics["area"],
            power=metrics["power"],
            loss=float(loss),
            iterations=len(self.history),
            history=list(self.history),
        )

    # ------------------------------------------------------------ оптимизаторы

    def optimize(
        self,
        initial_sizes: Optional[np.ndarray] = None,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
        verbose: bool = False,
    ) -> OptimizationResult:
        """L-BFGS-B с ограничениями на размер."""
        lower, upper = self.size_bounds
        start = self.sta.current_sizes() if initial_sizes is None else np.asarray(initial_sizes, float)
        x0 = np.clip(start, lower, upper)
        bounds = [(lower, upper)] * len(x0)

        self.history = []
        # SciPy зовёт fun и jac в одной точке — кэш экономит один проход из двух.
        cache: Dict[bytes, Tuple[float, np.ndarray]] = {}

        def evaluate(x: np.ndarray) -> Tuple[float, np.ndarray]:
            key = np.asarray(x, dtype=float).tobytes()
            if key not in cache:
                cache[key] = self._evaluate(x)
            return cache[key]

        def callback(intermediate) -> None:
            # Разные версии SciPy передают сюда то массив, то OptimizeResult.
            x = intermediate.x if hasattr(intermediate, "x") else intermediate
            self.sta.set_sizes(np.asarray(x, dtype=float))
            self._record(evaluate(x)[0])
            if verbose:
                last = self.history[-1]
                print(
                    f"[{last['iteration']:3d}] loss={last['loss']:.4f} "
                    f"TNS={last['tns']:.4f} WNS={last['wns']:.4f} area={last['area']:.3f}"
                )

        result = minimize(
            fun=lambda x: evaluate(x)[0],
            x0=x0,
            jac=lambda x: evaluate(x)[1],
            method="L-BFGS-B",
            bounds=bounds,
            callback=callback,
            options={"maxiter": int(max_iterations), "ftol": float(tolerance)},
        )

        # Границы соблюдаем сами: L-BFGS-B может выйти за них на округлении.
        final = np.clip(result.x, lower, upper)
        self.sta.set_sizes(final)
        self._record(float(result.fun))
        return self._result(float(result.fun))

    def optimize_adam(
        self,
        learning_rate: float = 0.05,
        num_steps: int = 100,
        verbose: bool = False,
    ) -> OptimizationResult:
        """Градиентный спуск (Adam) — на случай, когда L-BFGS неудобен."""
        lower, upper = self.size_bounds
        torch_optimizer = torch.optim.Adam([self.sta.sizes], lr=learning_rate)

        self.history = []
        loss = torch.zeros(())
        for step in range(int(num_steps)):
            torch_optimizer.zero_grad()
            loss = self._loss()
            loss.backward()
            torch_optimizer.step()
            # Adam не умеет в границы, поэтому обрезаем размер вручную.
            with torch.no_grad():
                self.sta.sizes.clamp_(lower, upper)
            self._record(float(loss.detach()))
            if verbose and (step % 10 == 0 or step == num_steps - 1):
                last = self.history[-1]
                print(
                    f"[{last['iteration']:3d}] loss={last['loss']:.4f} "
                    f"TNS={last['tns']:.4f} area={last['area']:.3f}"
                )

        return self._result(float(loss.detach()))

    # ---------------------------------------------------------------- история

    def get_optimization_history(self) -> List[Dict[str, float]]:
        return list(self.history)
