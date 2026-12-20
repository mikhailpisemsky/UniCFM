"""Критик (Level 1): обучаемый STA ``(схема, размеры) -> (delay, area, power, TNS)``.

Обход топологии — по уровням; головы — общие функции физики ячейки.
Архитектура и формулы — в README («Технические детали»).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...level2.graph import CircuitGraph
from .features import (
    DELAY_BASIS,
    METRIC_NAMES,
    NODE_FEATURE_DIM,
    PHYSICAL_COLUMNS,
    PHYSICAL_FEATURES,
    PHYSICAL_SCALES,
    _DENSITY_COLUMN,
    node_features,
)
from .tensors import (
    CircuitTensorCache,
    CircuitTensors,
    VectorCircuit,
    build_static_tensors,
    build_vector_circuit,
    graph_to_tensors,
)

# Температура гладкого максимума: больше — ближе к max, но градиент острее.
_SMOOTH_TAU = 1000.0
# Защитный floor при делении на размер: убирает inf из градиента.
_SIZE_FLOOR = 1e-6
# Паддинг матрицы fanin: exp(tau * -1e9) = 0 в float32.
_PAD_VALUE = -1e9
# Веса плотного члена лосса (приходы на endpoints) и члена головы TNS.
_DEFAULT_ENDPOINT_LOSS_WEIGHT = 1.0
_DEFAULT_TNS_LOSS_WEIGHT = 1.0
# Вес члена на худшую относительную ошибку батча: критерий приёмки «худшая
# ошибка ≤ 30 %» не оптимизируется средним лоссом, поэтому худший остаток
# батча выделяется в отдельный член (гладкий максимум, см. training).
_DEFAULT_WORST_LOSS_WEIGHT = 1.0
# Столбцы физического prior аддитивных метрик: точные формулы линейны по ним.
_AREA_COLUMN = PHYSICAL_COLUMNS.index("area_per_unit")
_POWER_BETA_COLUMN = PHYSICAL_COLUMNS.index("power_beta")
_POWER_GAMMA_COLUMN = PHYSICAL_COLUMNS.index("power_gamma")
# Предел лог-поправки: exp без него переполняется при неудачном шаге Adam.
_LOG_CORRECTION_LIMIT = 20.0


class Critic(nn.Module):
    """Обучаемый STA: ``(схема, размеры) -> (задержка, площадь, мощность, TNS)``."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cpu",
        node_feature_dim: int = NODE_FEATURE_DIM,
        hidden_dim: int = 64,
        num_layers: int = 3,
        smooth_temperature: float = _SMOOTH_TAU,
        endpoint_loss_weight: float = _DEFAULT_ENDPOINT_LOSS_WEIGHT,
        tns_loss_weight: float = _DEFAULT_TNS_LOSS_WEIGHT,
        worst_loss_weight: float = _DEFAULT_WORST_LOSS_WEIGHT,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.smooth_temperature = float(smooth_temperature)
        self.endpoint_loss_weight = float(endpoint_loss_weight)
        self.tns_loss_weight = float(tns_loss_weight)
        self.worst_loss_weight = float(worst_loss_weight)
        self.physical_dim = PHYSICAL_FEATURES

        # Головы — общие функции физики: новая библиотека не требует переобучения.
        self.cell_capacitance = self._make_head(3)
        self.delay_head = self._make_head(len(DELAY_BASIS))
        self.area_head = self._make_head(1)
        self.power_head = self._make_head(2)
        # Голова TNS: безразмерный множитель к нарушению на endpoint, взвешенная
        # сумма max(0, arrival − required) — TNS.
        self.tns_head = self._make_violation_head()

        # Глобальная статистика целей: по ней определяется is_trained.
        self.register_buffer("target_mean", torch.zeros(len(METRIC_NAMES)))
        self.register_buffer("target_std", torch.ones(len(METRIC_NAMES)))

        self._circuit_cache = CircuitTensorCache(node_feature_dim, self.device)

        # История последнего fit(): контрольный loss по эпохам и лучшая эпоха.
        # Лучшая эпоха выбирается по MAPE контроля (метрика приёмки), поэтому
        # рядом с loss хранятся MAPE и разложение контроля по членам лосса.
        self.validation_losses: List[float] = []
        self.validation_mape: List[Dict[str, float]] = []
        self.validation_breakdown: List[Dict[str, float]] = []
        self.best_epoch: int = 0
        self.best_validation: Optional[float] = None
        self.best_mape: Optional[float] = None

        self.to(self.device)

    # ------------------------------------------------------------- устройство

    def _make_head(self, out_dim: int) -> nn.Sequential:
        """Общая для всех ячеек сеть «физика → коэффициенты»."""
        layers: List[nn.Module] = []
        in_dim = self.physical_dim
        for _ in range(max(1, int(self.num_layers))):
            layers.append(nn.Linear(in_dim, self.hidden_dim))
            layers.append(nn.Tanh())
            in_dim = self.hidden_dim
        layers.append(nn.Linear(in_dim, out_dim))
        return nn.Sequential(*layers)

    def _make_violation_head(self) -> nn.Sequential:
        """Сеть «относительное нарушение endpoint → множитель вклада в TNS».

        Вход безразмерный: ``(arrival − required) / required`` — один вектор
        весов годится для любого такта. Выход проходит softplus и умножается на
        само нарушение в наносекундах.
        """
        layers: List[nn.Module] = []
        in_dim = 1
        for _ in range(max(1, int(self.num_layers))):
            layers.append(nn.Linear(in_dim, self.hidden_dim))
            layers.append(nn.Tanh())
            in_dim = self.hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    def _smooth_max(self, values: torch.Tensor) -> torch.Tensor:
        """Гладкий максимум с коррекцией смещения ``log(k)/tau``."""
        if values.numel() == 1:
            return values.reshape(())
        correction = math.log(values.numel()) / self.smooth_temperature
        return (
            torch.logsumexp(self.smooth_temperature * values, dim=0) / self.smooth_temperature
            - correction
        )

    # ---------------------------------------------------------- подготовка входа

    @staticmethod
    def _node_features(
        graph: CircuitGraph,
        node_feature_dim: int = NODE_FEATURE_DIM,
        placement: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Матрица признаков узлов (см. :mod:`.features`)."""
        return node_features(graph, node_feature_dim, placement)

    @staticmethod
    def _build_static_tensors(
        graph: CircuitGraph,
        node_feature_dim: int = NODE_FEATURE_DIM,
        placement: Optional[np.ndarray] = None,
    ) -> CircuitTensors:
        """Статические тензоры без кэша (см. :mod:`.tensors`)."""
        return build_static_tensors(graph, node_feature_dim, placement)

    @staticmethod
    def build_vector_circuit(
        graph: CircuitGraph,
        node_feature_dim: int = NODE_FEATURE_DIM,
        device: Union[str, torch.device] = "cpu",
        placement: Optional[np.ndarray] = None,
    ) -> VectorCircuit:
        """Статические тензоры схемы по уровням (см. :mod:`.tensors`)."""
        return build_vector_circuit(graph, node_feature_dim, device, placement)

    @staticmethod
    def graph_to_tensors(
        graph: CircuitGraph,
        sizes: np.ndarray,
        node_feature_dim: int = NODE_FEATURE_DIM,
        placement: Optional[np.ndarray] = None,
    ) -> Tuple[VectorCircuit, torch.Tensor]:
        """Схема и размеры тензорами без кэша (см. :mod:`.tensors`)."""
        return graph_to_tensors(graph, sizes, node_feature_dim, placement)

    def _topology_tensors(self, graph: CircuitGraph) -> VectorCircuit:
        """Статическая часть схемы без привязки к размещению (кэш)."""
        return self._circuit_cache.topology_tensors(graph)

    def _static_tensors(
        self, graph: CircuitGraph, placement: Optional[np.ndarray] = None
    ) -> VectorCircuit:
        """Статические тензоры с учётом размещения сэмпла (кэш)."""
        return self._circuit_cache.static_tensors(graph, placement)

    # ------------------------------------------------------------ прямой ход

    def forward(self, circuit: VectorCircuit, sizes: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Посчитать метрики: нагрузка, задержки, времена прихода, TNS."""
        sizes = sizes.clamp_min(_SIZE_FLOOR)
        physical = circuit.node_features[:, : self.physical_dim]

        capacitances = F.softplus(self.cell_capacitance(physical))
        input_capacitance = capacitances[:, 0]
        wire_floor = capacitances[:, 1]
        wire_per_length = capacitances[:, 2]

        # Ёмкость цепи — «пол + длина»: c_net = c_floor + c_per_length · L_eff.
        wire_lengths = circuit.wire_lengths.to(sizes.dtype)
        if wire_lengths.numel() == 0:
            wire_lengths = torch.zeros_like(wire_floor)
        net_capacitance = wire_floor + wire_per_length * wire_lengths

        # Нагрузка выхода — сумма входных ёмкостей потребителей с их размерами.
        if circuit.edge_src.numel():
            consumer_load = input_capacitance[circuit.edge_dst] * sizes[circuit.edge_dst]
            load = torch.zeros_like(net_capacitance).index_add(
                0, circuit.edge_src, consumer_load
            )
            load = load + net_capacitance
        else:
            load = net_capacitance

        congestion = circuit.congestion.to(sizes.dtype)
        if congestion.numel() == 0:
            congestion = torch.zeros_like(sizes)

        density = circuit.node_features[:, _DENSITY_COLUMN].to(sizes.dtype)

        inverse_sizes = 1.0 / sizes
        # RC-задержка провода — член L²; слой металла делит сопротивление: L²/ℓ.
        metal_layer = circuit.metal_layer.to(sizes.dtype)
        if metal_layer.numel() == 0:
            metal_layer = torch.ones_like(sizes)
        wire_squared = wire_lengths * wire_lengths / metal_layer.clamp_min(1.0)
        # Базис Элмора; коэффициенты при нём — общая функция физики ячейки.
        basis = torch.stack(
            [
                torch.ones_like(sizes),
                load * inverse_sizes,
                sizes,
                congestion,
                wire_squared,
                density,
            ],
            dim=1,
        )
        delays = (self.delay_head(physical) * basis).sum(dim=1)

        sequential = circuit.is_sequential
        if sequential.numel() == 0:
            sequential = torch.zeros_like(circuit.is_primary_input)
        launch_time = circuit.launch_time.to(sizes.dtype)
        if launch_time.numel() == 0:
            launch_time = torch.zeros_like(delays)
        clk_to_q = circuit.clk_to_q.to(sizes.dtype)
        if clk_to_q.numel() == 0:
            clk_to_q = torch.zeros_like(delays)

        # Время прихода по уровням; LSE с поправкой log(k)/tau по числу входов.
        tau = self.smooth_temperature
        arrival = torch.zeros_like(delays)
        for ids in circuit.levels:
            gathered = arrival[circuit.fanin_index[ids]].masked_fill(
                ~circuit.fanin_mask[ids], _PAD_VALUE
            )
            counts = circuit.fanin_mask[ids].sum(dim=1)
            smooth = (
                torch.logsumexp(tau * gathered, dim=1) / tau
                - torch.log(counts.clamp_min(1).to(delays.dtype)) / tau
            )
            candidate = smooth + delays[ids]
            # Сначала истоки, затем входы схемы: иначе вход затрётся своей задержкой.
            candidate = torch.where(counts == 0, delays[ids], candidate)
            candidate = torch.where(
                circuit.is_primary_input[ids], torch.zeros_like(candidate), candidate
            )
            # Регистр — исток: приход на Q = launch + clk_to_q (+ провод Q в delays).
            candidate = torch.where(
                sequential[ids], launch_time[ids] + clk_to_q[ids] + delays[ids], candidate
            )
            arrival = arrival.index_copy(0, ids, candidate)

        # Приход на D-пин — после всех уровней: драйвер D может быть глубже регистра.
        endpoint_source = arrival
        if bool(sequential.any()):
            dff_ids = torch.nonzero(sequential).squeeze(1)
            gathered = arrival[circuit.fanin_index[dff_ids]].masked_fill(
                ~circuit.fanin_mask[dff_ids], _PAD_VALUE
            )
            counts = circuit.fanin_mask[dff_ids].sum(dim=1)
            d_smooth = (
                torch.logsumexp(tau * gathered, dim=1) / tau
                - torch.log(counts.clamp_min(1).to(delays.dtype)) / tau
            )
            d_values = torch.where(counts == 0, torch.zeros_like(d_smooth), d_smooth)
            endpoint_source = arrival.index_copy(0, dff_ids, d_values)

        endpoint_arrivals = endpoint_source[circuit.endpoints]
        delay = self._smooth_max(endpoint_arrivals)

        # TNS = Σ max(0, arrival − required) · g: g ≥ 0 — безразмерный множитель
        # головы, он же несёт поправку к формуле точного STA.
        required = circuit.endpoint_required.to(sizes.dtype)
        if required.numel() == 0:
            required = torch.zeros_like(endpoint_arrivals)
        required_scale = required.abs().clamp_min(1e-6)
        violation = (endpoint_arrivals - required) / required_scale
        # Нуль при нулевом нарушении даёт relu, а не сдвиг softplus: сдвиг делал
        # вклад равным нулю ТОЧНО, а clamp_min(0) в этой же точке обнулял
        # производную — голова оставалась в нуле навсегда и предсказывала TNS = 0.
        slack = F.relu(endpoint_arrivals - required)
        scale_factor = F.softplus(self.tns_head(violation.unsqueeze(-1))).squeeze(1)
        # Вклад каждого endpoint отдаётся отдельно: лосс считает покомпонентную
        # ошибку в нс/endpoint, а не одну сумму, где ошибки взаимно гасятся.
        endpoint_tns = slack * scale_factor
        tns = endpoint_tns.sum()

        # Площадь и мощность: коэффициент = физический prior · exp(MLP-поправка).
        # Нулевой остаток даёт точную аналитику (area_per_unit·s, β·s + γ·s²);
        # поправка — для измеренных целей P&R.
        area_correction = torch.exp(
            self.area_head(physical).clamp(-_LOG_CORRECTION_LIMIT, _LOG_CORRECTION_LIMIT)
        ).squeeze(1)
        area_prior = physical[:, _AREA_COLUMN] * PHYSICAL_SCALES[_AREA_COLUMN]
        area = (area_prior * area_correction * sizes).sum()
        power_correction = torch.exp(
            self.power_head(physical).clamp(-_LOG_CORRECTION_LIMIT, _LOG_CORRECTION_LIMIT)
        )
        power_prior = torch.stack(
            [
                physical[:, _POWER_BETA_COLUMN] * PHYSICAL_SCALES[_POWER_BETA_COLUMN],
                physical[:, _POWER_GAMMA_COLUMN] * PHYSICAL_SCALES[_POWER_GAMMA_COLUMN],
            ],
            dim=1,
        )
        power = (
            power_prior * power_correction * torch.stack([sizes, sizes * sizes], dim=1)
        ).sum()
        return {
            "delay": delay,
            "area": area,
            "power": power,
            "tns": tns,
            "endpoint_arrivals": endpoint_arrivals,
            "endpoint_tns": endpoint_tns,
        }

    # -------------------------------------------------------------- инференс

    @torch.no_grad()
    def predict_bundle(
        self,
        graph: CircuitGraph,
        sizes: np.ndarray,
        placement: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, float], np.ndarray, float]:
        """Метрики, приходы на endpoints и предсказанный TNS за один прямой ход."""
        self.eval()
        circuit = self._static_tensors(graph, placement)
        sizes_tensor = torch.as_tensor(
            np.asarray(sizes, dtype=np.float32), dtype=torch.float32, device=self.device
        )
        output = self.forward(circuit, sizes_tensor)
        metrics = {name: float(output[name]) for name in METRIC_NAMES}
        arrivals = output["endpoint_arrivals"].detach().cpu().numpy().astype(float)
        return metrics, arrivals, float(output["tns"])

    @torch.no_grad()
    def predict_with_arrivals(
        self,
        graph: CircuitGraph,
        sizes: np.ndarray,
        placement: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, float], np.ndarray]:
        """Метрики и приходы на endpoints (осмысленны только после обучения)."""
        metrics, arrivals, _tns = self.predict_bundle(graph, sizes, placement)
        return metrics, arrivals

    @torch.no_grad()
    def predict_tns(
        self,
        graph: CircuitGraph,
        sizes: np.ndarray,
        placement: Optional[np.ndarray] = None,
    ) -> float:
        """TNS из отдельной головы (нс); в METRIC_NAMES не входит."""
        return self.predict_bundle(graph, sizes, placement)[2]

    @torch.no_grad()
    def predict(
        self,
        graph: CircuitGraph,
        sizes: np.ndarray,
        placement: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Оценка метрик в физических единицах (осмысленна только после обучения)."""
        return self.predict_with_arrivals(graph, sizes, placement)[0]

    # --------------------------------------------------------------- обучение

    def set_target_stats(self, mean: Sequence[float], std: Sequence[float]) -> None:
        """Зафиксировать статистику целевых метрик (std ограничен снизу)."""
        mean_tensor = torch.as_tensor(list(mean), dtype=self.target_mean.dtype)
        std_tensor = torch.as_tensor(list(std), dtype=self.target_std.dtype)
        if mean_tensor.numel() != len(METRIC_NAMES) or std_tensor.numel() != len(METRIC_NAMES):
            raise ValueError(f"Expected {len(METRIC_NAMES)} values per metric statistic")
        with torch.no_grad():
            self.target_mean.copy_(mean_tensor)
            self.target_std.copy_(std_tensor.clamp_min(1e-6))

    def _batch_loss(
        self,
        batch: Sequence[Tuple[VectorCircuit, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Суммарная робастная ошибка по батчу в относительных единицах (см. :mod:`.training`)."""
        from .training import batch_loss

        return batch_loss(self, batch)

    def fit(
        self,
        samples: List[object],
        epochs: int = 50,
        learning_rate: float = 1e-3,
        batch_size: int = 8,
        shuffle: bool = True,
        seed: int = 0,
        verbose: bool = False,
        validation_fraction: float = 0.15,
        source_weights: Optional[Mapping[str, float]] = None,
        weight_ema: float = 0.0,
    ) -> List[float]:
        """Обучить критик на выборке ``(схема, размеры, цели)``; возвращает ошибку по эпохам."""
        from .training import fit_critic

        return fit_critic(
            self,
            samples,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            verbose=verbose,
            validation_fraction=validation_fraction,
            source_weights=source_weights,
            weight_ema=weight_ema,
        )

    # ------------------------------------------------------------- сохранение

    def save(self, path: Union[str, Path]) -> Path:
        """Сохранить веса вместе с конфигурацией и схемой признаков."""
        from .persistence import save_critic

        return save_critic(self, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Critic":
        """Загрузить веса, сохранённые :meth:`save`."""
        from .persistence import load_critic

        return load_critic(cls, path)

    @property
    def is_trained(self) -> bool:
        """Отличает обученную модель от свежей заглушки (по статистике целей)."""
        return bool(torch.any(self.target_mean != 0) or torch.any(self.target_std != 1))

    def extra_repr(self) -> str:  # pragma: no cover - вспомогательное для отладки
        return (
            f"trained={self.is_trained}, device={self.device}, "
            f"metrics={', '.join(METRIC_NAMES)}"
        )
