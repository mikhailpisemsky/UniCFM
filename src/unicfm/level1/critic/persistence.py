"""Сохранение и загрузка весов критика с проверкой схемы признаков."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Type, TypeVar, Union

import torch

from .features import FEATURE_SCHEMA, PHYSICAL_COLUMNS

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from .model import Critic

_CriticT = TypeVar("_CriticT", bound="Critic")


def save_critic(model: "Critic", path: Union[str, Path]) -> Path:
    """Сохранить веса вместе с конфигурацией и схемой признаков.

    Библиотека в веса не входит: головы — функции параметров ячейки.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {
                "node_feature_dim": model.node_feature_dim,
                "hidden_dim": model.hidden_dim,
                "num_layers": model.num_layers,
                "smooth_temperature": model.smooth_temperature,
                "endpoint_loss_weight": model.endpoint_loss_weight,
                "tns_loss_weight": model.tns_loss_weight,
                "worst_loss_weight": model.worst_loss_weight,
            },
            "feature_schema": FEATURE_SCHEMA,
            "physical_columns": list(PHYSICAL_COLUMNS),
            "state_dict": model.state_dict(),
        },
        path,
    )
    return path


def load_critic(cls: Type[_CriticT], path: Union[str, Path]) -> _CriticT:
    """Загрузить веса; несовместимая схема признаков или архитектура — ошибка."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    saved_schema = payload.get("feature_schema")
    if saved_schema != FEATURE_SCHEMA:
        raise ValueError(
            f"Weights use feature schema {saved_schema!r}, current {FEATURE_SCHEMA}: "
            "heads are functions of cell physics and TNS has its own head, so the "
            "saved tensors mean something else; retrain with scripts/train_critic.py"
        )
    saved_columns = list(payload.get("physical_columns") or [])
    if saved_columns != list(PHYSICAL_COLUMNS):
        raise ValueError(
            "Weights were trained on a different physical feature layout: "
            f"saved {saved_columns}, current {list(PHYSICAL_COLUMNS)}; "
            "retrain with scripts/train_critic.py"
        )
    model = cls(**payload["config"])
    try:
        model.load_state_dict(payload["state_dict"])
    except RuntimeError as error:
        raise ValueError(
            "Weights are incompatible with the current Critic architecture "
            "(heads are shared functions of cell physics plus a TNS head); "
            "retrain with scripts/train_critic.py"
        ) from error
    model.eval()
    return model
