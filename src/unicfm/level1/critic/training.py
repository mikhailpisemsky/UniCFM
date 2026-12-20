"""Обучение критика: лосс, расписание шага обучения, цикл fit.

Состав лосса и нормировки — в README («Критик: обучение»).
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ...level2.graph import CircuitGraph
from .features import DELAY_BASIS, METRIC_NAMES
from .tensors import VectorCircuit

# Линейный разогрев шага обучения: фиксированные шаги, не доля расписания.
_WARMUP_STEPS = 50
# Доля базового шага, до которой опускается косинусный распад.
_LR_FLOOR_RATIO = 0.01
# Максимальная норма градиента (клип).
_GRAD_CLIP_NORM = 0.5
# Потолок разогрева как доли расписания — для коротких прогонов.
_WARMUP_MAX_RATIO = 0.1
# L2-штраф AdamW.
_WEIGHT_DECAY = 1e-4
# Потолок EMA весов: 1.0 означал бы, что веса не обновляются вовсе.
_WEIGHT_EMA_LIMIT = 1.0
# Порог перехода хуберова лосса с квадратичной ветви на линейную,
# в относительных единицах (1.0 — остаток в 100 % цели).
_ROBUST_BETA = 1.0
# Масштаб члена TNS, нс на endpoint — единицы порога приёмки.
_TNS_ABS_SCALE_NS = 1.0
# Ветвь Хубера члена TNS, нс; равна порогу приёмки (обоснование — в README).
_TNS_ROBUST_BETA = 0.05
# Пол лог-таргета задержки, нс: защита log от нулевых целей.
_LOG_TARGET_FLOOR = 1e-6
# Температура гладкого максимума худших остатков батча.
_WORST_TAU = 20.0


def _robust_loss(residual: torch.Tensor, beta: float = _ROBUST_BETA) -> torch.Tensor:
    """Хуберова ошибка по относительному остатку: MSE вблизи нуля, линейная в хвосте.

    Масштаб ×2 к ``0.5 * huber``: квадратичная ветвь совпадает с MSE.
    """
    magnitude = residual.abs()
    quadratic = residual * residual
    # В точке |residual| = beta ветви смыкаются (beta²), поэтому переход гладкий.
    linear = beta * (2.0 * magnitude - beta)
    return torch.where(magnitude <= beta, quadratic, linear).mean()


def _metric_residuals(
    predicted: torch.Tensor, expected: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Остатки скалярных метрик: delay — лог-таргет, area/power — относительные.

    Лог-таргет сильнее штрафует недооценку задержки (обоснование — в README).
    """
    residuals = []
    for index, name in enumerate(METRIC_NAMES):
        if name == "delay":
            residuals.append(
                torch.log(predicted[index].clamp_min(_LOG_TARGET_FLOOR))
                - torch.log(expected[index].clamp_min(_LOG_TARGET_FLOOR))
            )
        else:
            residuals.append(
                predicted[index] / scale[index] - expected[index] / scale[index]
            )
    return torch.stack(residuals)


def _step_lr_factor(step: int, total_steps: int) -> float:
    """Множитель шага обучения: линейный разогрев, затем косинус до _LR_FLOOR_RATIO."""
    total_steps = max(1, int(total_steps))
    warmup_steps = min(_WARMUP_STEPS, max(1, int(round(_WARMUP_MAX_RATIO * total_steps))))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return _LR_FLOOR_RATIO + (1.0 - _LR_FLOOR_RATIO) * cosine


def _ema_update(
    ema: Dict[str, torch.Tensor], model: "torch.nn.Module", decay: float
) -> None:
    """Сдвинуть EMA весов: ``ema = decay · ema + (1 − decay) · weights``.

    Усредняются только обучаемые тензоры: буферы (статистика целей) берутся из
    модели как есть — их усреднение смысла не имеет.
    """
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            value = parameter.detach()
            if name in ema:
                ema[name].mul_(decay).add_(value, alpha=1.0 - decay)
            else:
                ema[name] = value.clone()


def _swap_parameters(
    model: "torch.nn.Module", weights: Mapping[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """Подменить обучаемые тензоры модели и вернуть их прежние значения.

    Вызов симметричен: им же EMA ставится на место текущих весов, им же
    текущие веса возвращаются после контроля.
    """
    parameters = dict(model.named_parameters())
    backup: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, value in weights.items():
            parameter = parameters.get(name)
            if parameter is None:
                continue
            backup[name] = parameter.detach().clone()
            parameter.copy_(value)
    return backup


def relative_rmse_percent(value: float) -> float:
    """Лосс в относительную ошибку, %: ``sqrt(loss) · 100``."""
    return math.sqrt(max(float(value), 0.0)) * 100.0


def _softplus_inverse(value: float) -> float:
    """Обратный softplus: ``log(expm1(v))``; нуль и большие значения ограничены."""
    if value <= 1e-6:
        return -14.0
    return float(math.log(math.expm1(min(float(value), 20.0))))


def _apply_head_prior(
    head: torch.nn.Module, values: Sequence[float], positive: bool = True
) -> None:
    """Выставить выход головы на заданные коэффициенты.

    Веса выходного слоя обнуляются, bias задаёт значение; при ``positive=True``
    bias переводится обратным softplus (выход головы проходит через softplus).
    """
    with torch.no_grad():
        head[-1].weight.zero_()
        bias = [_softplus_inverse(value) if positive else float(value) for value in values]
        head[-1].bias.copy_(torch.tensor(bias, dtype=head[-1].bias.dtype))


def init_head_priors(model: "torch.nn.Module", samples: Sequence) -> None:
    """Стартовые коэффициенты голов из целей обучающей выборки.

    Area/power — нулевая лог-поправка (точная аналитика на старте);
    задержка — оценка по средним целям; TNS — единичный множитель (тоже
    точная аналитика на старте).
    """
    delay_rows: List[Tuple[float, float]] = []

    for circuit, sizes_tensor, target, *_rest in samples:
        sizes = np.asarray(sizes_tensor.detach().cpu(), dtype=np.float64)
        values = np.asarray(target.detach().cpu(), dtype=np.float64)
        delay = float(values[METRIC_NAMES.index("delay")])
        # Задержка ячейки ≈ delay / число уровней, но зависит от размера:
        # размеры 0.5…4 меняют задержку вентиля в разы, поэтому пара (s̄, ratio).
        delay_rows.append((float(sizes.mean()), delay / max(1, len(circuit.levels))))

    if not delay_rows:
        return

    # Нулевая лог-поправка: exp(0) = 1, коэффициент равен физическому prior.
    _apply_head_prior(model.area_head, [0.0], positive=False)
    _apply_head_prior(model.power_head, [0.0, 0.0], positive=False)

    # Задержка ячейки: ratio ≈ d0 + c_size·s̄ — МНК со свободным членом.
    delay_design = np.array([[1.0, row[0]] for row in delay_rows], dtype=np.float64)
    delay_values = np.array([row[1] for row in delay_rows], dtype=np.float64)
    try:
        delay_coefficients, *_ = np.linalg.lstsq(delay_design, delay_values, rcond=None)
    except np.linalg.LinAlgError:
        delay_coefficients = np.array([float(delay_values.mean()), 0.0], dtype=np.float64)
    delay_const, delay_size = (float(value) for value in delay_coefficients)

    delay_basis = [0.0] * len(DELAY_BASIS)
    # Отрицательная константа дала бы отрицательную задержку у мелких ячеек.
    delay_basis[DELAY_BASIS.index("const")] = max(delay_const, 1e-6)
    delay_basis[DELAY_BASIS.index("size")] = delay_size
    _apply_head_prior(model.delay_head, delay_basis, positive=False)
    # Голова TNS: множитель стартует с единицы — точная формула STA на старте.
    _apply_head_prior(model.tns_head, [_softplus_inverse(1.0)], positive=False)


def _unpack(
    sample: Union[object, Tuple[CircuitGraph, np.ndarray, Dict[str, float]]]
) -> Tuple[CircuitGraph, np.ndarray, Dict[str, float]]:
    """Принять и объект выборки, и кортеж ``(схема, размеры, цели)``."""
    if hasattr(sample, "targets"):
        return sample.graph, sample.sizes, sample.targets
    graph, sizes, targets = sample  # type: ignore[misc]
    return graph, sizes, targets


def _placement_mode(sample: object) -> str:
    """Режим размещения сэмпла; у кортежных сэмплов режима нет — пустая строка."""
    return str(getattr(sample, "placement_mode", ""))


def _sample_weights(
    samples: Sequence[object], source_weights: Optional[Mapping[str, float]]
) -> np.ndarray:
    """Вес источника у каждого сэмпла; без таблицы весов все источники равны 1."""
    sources = [str(getattr(sample, "source", "analytic")) for sample in samples]
    if source_weights is None:
        return np.ones(len(samples), dtype=np.float64)

    table: Dict[str, float] = {}
    for name, value in source_weights.items():
        weight = float(value)
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                f"Source weight for '{name}' must be positive and finite, got {value!r}"
            )
        table[str(name)] = weight
    unknown = sorted(set(table) - set(sources))
    if unknown:
        raise ValueError(
            f"source_weights names unknown sources {unknown}: samples come from "
            f"{sorted(set(sources))}"
        )
    return np.array([table.get(source, 1.0) for source in sources], dtype=np.float64)


def batch_loss(
    model: "torch.nn.Module",
    batch: Sequence[Tuple[VectorCircuit, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Робастная ошибка по батчу плюс член на худшую ошибку (состав — в README).

    Delay — лог-таргет, area/power — относительные, TNS — покомпонентно
    в нс/endpoint. Расширенный кортеж добавляет плотный член приходов и член
    головы TNS; седьмой элемент — вес источника сэмпла (по умолчанию 1).
    """
    total = torch.zeros((), dtype=torch.float32)
    worst_residuals: List[torch.Tensor] = []
    for item in batch:
        circuit, sizes_tensor, expected, scale = item[:4]
        weight = float(item[6]) if len(item) > 6 else 1.0
        sizes_tensor = sizes_tensor.to(model.device)
        expected = expected.to(model.device)
        scale = scale.to(model.device)
        output = model.forward(circuit, sizes_tensor)
        predicted = torch.stack([output[name] for name in METRIC_NAMES])
        loss = _robust_loss(_metric_residuals(predicted, expected, scale))
        # Худшая относительная ошибка сэмпла — для члена на худшую ошибку батча.
        worst_residuals.append(
            ((predicted - expected).abs() / expected.abs().clamp_min(1e-9)).max()
        )
        # Кортеж из четырёх полей считается без плотной цели.
        if len(item) > 4 and "endpoint_arrivals" in output:
            endpoint_expected = item[4].to(model.device)
            endpoint_scale = item[5].to(model.device)
            if endpoint_expected.numel():
                loss = loss + model.endpoint_loss_weight * _robust_loss(
                    output["endpoint_arrivals"] / endpoint_scale
                    - endpoint_expected / endpoint_scale
                )
                # Цель головы TNS — relu(приход − required) по каждому endpoint.
                required = circuit.endpoint_required.to(model.device)
                if required.numel() and "endpoint_tns" in output:
                    tns_target = torch.relu(endpoint_expected - required)
                    loss = loss + model.tns_loss_weight * _robust_loss(
                        (output["endpoint_tns"] - tns_target) / _TNS_ABS_SCALE_NS,
                        beta=_TNS_ROBUST_BETA,
                    )
        total = total + weight * loss
    if worst_residuals and model.worst_loss_weight:
        stacked = torch.stack(worst_residuals)
        # Гладкий максимум худших остатков батча (поправка log(k)/tau).
        worst = torch.logsumexp(_WORST_TAU * stacked, dim=0) / _WORST_TAU - math.log(
            stacked.numel()
        ) / _WORST_TAU
        total = total + model.worst_loss_weight * _robust_loss(worst.reshape(1))
    return total


def validation_report(
    model: "torch.nn.Module", samples: Sequence
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Контроль одним проходом: MAPE по метрикам и разложение лосса по членам.

    MAPE — в единицах порогов приёмки; разложение повторяет члены batch_loss.
    """
    mape_totals: Dict[str, float] = {}
    loss_totals: Dict[str, float] = {}
    count = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for item in samples:
            circuit, sizes_tensor, expected, scale = item[:4]
            sizes_tensor = sizes_tensor.to(model.device)
            expected = expected.to(model.device)
            scale = scale.to(model.device)
            output = model.forward(circuit, sizes_tensor)
            predicted = torch.stack([output[name] for name in METRIC_NAMES])
            for index, name in enumerate(METRIC_NAMES):
                residual = predicted[index] - expected[index]
                target = expected[index].abs().clamp_min(1e-9)
                mape_totals[name] = mape_totals.get(name, 0.0) + float(
                    residual.abs() / target
                )
                # Разложение считает те же остатки, что и batch_loss:
                # delay — лог-таргет, остальные метрики — относительные.
                if name == "delay":
                    loss_residual = torch.log(
                        predicted[index].clamp_min(_LOG_TARGET_FLOOR)
                    ) - torch.log(expected[index].clamp_min(_LOG_TARGET_FLOOR))
                else:
                    loss_residual = residual / scale[index]
                loss_totals[name] = loss_totals.get(name, 0.0) + float(
                    _robust_loss(loss_residual)
                )
            if len(item) > 4 and "endpoint_arrivals" in output:
                endpoint_expected = item[4].to(model.device)
                endpoint_scale = item[5].to(model.device)
                if endpoint_expected.numel():
                    loss_totals["endpoints"] = loss_totals.get("endpoints", 0.0) + float(
                        _robust_loss(
                            output["endpoint_arrivals"] / endpoint_scale
                            - endpoint_expected / endpoint_scale
                        )
                    )
                    required = circuit.endpoint_required.to(model.device)
                    if required.numel() and "endpoint_tns" in output:
                        # Та же покомпонентная нормировка и β, что в batch_loss.
                        tns_target = torch.relu(endpoint_expected - required)
                        loss_totals["tns"] = loss_totals.get("tns", 0.0) + float(
                            _robust_loss(
                                (output["endpoint_tns"] - tns_target) / _TNS_ABS_SCALE_NS,
                                beta=_TNS_ROBUST_BETA,
                            )
                        )
            count += 1
    if was_training:
        model.train()
    if not count:
        return {}, {}
    return (
        {name: value / count for name, value in mape_totals.items()},
        {name: relative_rmse_percent(value / count) for name, value in loss_totals.items()},
    )


def loss_breakdown(model: "torch.nn.Module", samples: Sequence) -> Dict[str, float]:
    """Робастная ошибка по членам лосса отдельно: метрики, приходы, TNS, %."""
    return validation_report(model, samples)[1]


def reference_scales(
    entries: Sequence[Tuple[str, str, torch.Tensor]],
) -> Tuple[Dict[Tuple[str, str], torch.Tensor], Dict[str, torch.Tensor]]:
    """Эталоны масштаба area/power: медиана |целей| по (схема, режим) и по схеме.

    Вторая таблица — резерв для режимов, которых не было в обучении (holdout).
    Delay и плотная цель нормируются на собственную цель сэмпла (см. attach);
    обоснование нормировок — в README.
    """
    by_mode: Dict[Tuple[str, str], List[torch.Tensor]] = {}
    by_circuit: Dict[str, List[torch.Tensor]] = {}
    for circuit, mode, target in entries:
        by_mode.setdefault((circuit, mode), []).append(target)
        by_circuit.setdefault(circuit, []).append(target)

    mode_scales = {
        key: torch.stack(items).abs().median(dim=0).values.clamp_min(1e-6)
        for key, items in by_mode.items()
    }
    circuit_scales = {
        key: torch.stack(items).abs().median(dim=0).values.clamp_min(1e-6)
        for key, items in by_circuit.items()
    }
    return mode_scales, circuit_scales


def fit_critic(
    model: "torch.nn.Module",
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
    """Обучить критик; возвращает робастную ошибку по эпохам.

    Лучшая эпоха выбирается по худшей MAPE контроля (величина порога приёмки).
    ``weight_ema`` > 0 — контроль и выбор эпохи на сглаженных весах;
    ``source_weights`` — вклад источников целей. Подробности — в README.
    """
    unpacked = [_unpack(sample) for sample in samples]
    if not unpacked:
        raise ValueError("Cannot fit on an empty sample list")
    # EMA весов: 0 — сглаживание выключено, контроль идёт на текущих весах.
    # Проверка до изменения модели: при ошибке веса и буферы остаются прежними.
    ema_decay = float(weight_ema)
    if not 0.0 <= ema_decay < _WEIGHT_EMA_LIMIT:
        raise ValueError(f"weight_ema must be in [0, 1), got {weight_ema!r}")
    raw_weights = _sample_weights(samples, source_weights)

    # Тензоры и цели готовятся один раз на всю выборку.
    prepared: List[
        Tuple[VectorCircuit, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = []
    for sample, (graph, sizes, target) in zip(samples, unpacked):
        endpoint_arrivals = getattr(sample, "endpoint_arrivals", None)
        if endpoint_arrivals is None:
            endpoint_arrivals = np.zeros(0, dtype=float)
        placement = getattr(sample, "placement", None)
        prepared.append(
            (
                model._static_tensors(graph, placement),
                torch.as_tensor(np.asarray(sizes, dtype=np.float32), dtype=torch.float32),
                torch.tensor(
                    [float(target[name]) for name in METRIC_NAMES], dtype=torch.float32
                ),
                torch.as_tensor(
                    np.asarray(endpoint_arrivals, dtype=np.float32), dtype=torch.float32
                ),
            )
        )

    # Внутренний контроль: разбиение воспроизводимо по seed.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(prepared))
    validation_size = 0
    if validation_fraction > 0 and len(prepared) >= 4:
        validation_size = max(
            1, min(int(round(len(prepared) * validation_fraction)), len(prepared) - 1)
        )
    validation_indices = [int(index) for index in order[:validation_size]]
    training_indices = [int(index) for index in order[validation_size:]]

    # Эталон масштаба — медиана целей по (схема, режим размещения), резерв — по схеме.
    mode_scales, circuit_scales = reference_scales(
        [
            (unpacked[index][0].name, _placement_mode(samples[index]), prepared[index][2])
            for index in training_indices
        ]
    )

    # Нормировка на средний вес обучающих сэмплов сохраняет масштаб лосса.
    training_mean_weight = (
        float(raw_weights[training_indices].mean()) if training_indices else 1.0
    )
    sample_weights = raw_weights / (training_mean_weight or 1.0)

    def attach(
        indices: Sequence[int], weighted: bool
    ) -> List[
        Tuple[
            VectorCircuit,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            float,
        ]
    ]:
        """Приписать каждому сэмплу эталон масштаба его схемы и вес источника."""
        attached = []
        for index in indices:
            circuit, sizes_tensor, target, endpoint_target = prepared[index]
            name = unpacked[index][0].name
            # Схема или режим только в контроле берут эталон более крупной группы,
            # а схема, которой нет в обучении, — собственные цели.
            scale = mode_scales.get((name, _placement_mode(samples[index])))
            if scale is None:
                scale = circuit_scales.get(name)
            if scale is None:
                scale = target.abs().clamp_min(1e-6)
            # Delay и плотная цель — на собственную цель сэмпла,
            # area/power — на медиану эталона (обоснование — в README).
            delay_scale = target[0].abs().clamp_min(1e-6)
            scale = torch.cat([delay_scale.reshape(1), scale[1:]])
            endpoint_scale = delay_scale
            # Контроль меряет качество, а не приоритет источника: вес 1.
            weight = float(sample_weights[index]) if weighted else 1.0
            attached.append(
                (
                    circuit,
                    sizes_tensor,
                    target,
                    scale,
                    endpoint_target,
                    endpoint_scale,
                    weight,
                )
            )
        return attached

    validation = attach(validation_indices, weighted=False)
    training = attach(training_indices, weighted=True)

    # Глобальная статистика — в буферы (по ней определяется is_trained).
    train_targets = torch.stack([item[2] for item in training]).numpy()
    model.set_target_stats(train_targets.mean(axis=0), train_targets.std(axis=0))

    # Стартовые коэффициенты голов (см. init_head_priors).
    init_head_priors(model, training)

    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=_WEIGHT_DECAY
    )
    step = max(1, int(batch_size))
    steps_per_epoch = max(1, math.ceil(len(training) / step))
    total_steps = steps_per_epoch * int(epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda current: _step_lr_factor(current, total_steps)
    )
    shuffle_rng = np.random.default_rng(seed + 1)
    losses: List[float] = []
    model.validation_losses = []
    model.validation_mape = []
    model.validation_breakdown = []
    model.best_epoch = 0
    model.best_validation = None
    model.best_mape = None
    best_mape = float("inf")
    best_state = None
    ema_weights: Dict[str, torch.Tensor] = {}

    for epoch in range(int(epochs)):
        epoch_order = (
            shuffle_rng.permutation(len(training)) if shuffle else np.arange(len(training))
        )
        epoch_loss = 0.0

        for start in range(0, len(epoch_order), step):
            batch = [training[i] for i in epoch_order[start : start + step]]
            optimizer.zero_grad()
            loss_value = model._batch_loss(batch) / len(batch)
            loss_value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), _GRAD_CLIP_NORM)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss_value.detach()) * len(batch)

        losses.append(epoch_loss / len(training))

        if validation:
            # Контроль и выбор эпохи идут на EMA весов, если сглаживание включено.
            if ema_decay > 0.0:
                _ema_update(ema_weights, model, ema_decay)
                backup = _swap_parameters(model, ema_weights)
            else:
                backup = None
            was_training = model.training
            model.eval()
            with torch.no_grad():
                validation_loss = float(model._batch_loss(validation)) / len(validation)
            validation_mape, validation_breakdown = validation_report(model, validation)
            # Снимок именно тех весов, на которых измерен контроль: при EMA это
            # сглаженные веса, а не текущие.
            evaluated_state = copy.deepcopy(model.state_dict())
            if was_training:
                model.train()
            if backup is not None:
                _swap_parameters(model, backup)

            model.validation_losses.append(validation_loss)
            model.validation_mape.append(validation_mape)
            model.validation_breakdown.append(validation_breakdown)
            # Критерий выбора эпохи — худшая MAPE контроля (величина порога приёмки).
            worst_mape = max(validation_mape.values()) if validation_mape else float("inf")
            if worst_mape < best_mape:
                best_mape = worst_mape
                model.best_epoch = epoch + 1
                model.best_validation = validation_loss
                model.best_mape = worst_mape
                best_state = evaluated_state

        # Прогресс — раз в 10 эпох и на последней; разложение контроля — в паспорте.
        if verbose and ((epoch + 1) % 10 == 0 or epoch + 1 == epochs):
            suffix = ""
            if validation:
                suffix = f" val={relative_rmse_percent(model.validation_losses[-1]):.3f} %"
                if model.validation_mape[-1]:
                    suffix += f" mape={max(model.validation_mape[-1].values()) * 100:.2f} %"
            print(
                f"эпоха {epoch + 1:>4}/{epochs}: loss={losses[-1]:.3e} "
                f"({relative_rmse_percent(losses[-1]):.3f} %){suffix}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    return losses
