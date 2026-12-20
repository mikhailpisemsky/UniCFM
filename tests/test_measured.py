"""Второй этап обучения: измеренные цели P&R и взвешивание источников."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from unicfm.level1 import (
    Critic,
    MeasuredTargetsError,
    build_dataset,
    load_measured_samples,
)
from unicfm.level1.critic import circuit_endpoints
from unicfm.utils import load_benchmark


def _write(tmp_path, payload, name="measured.json"):
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _payload(graph, **overrides):
    """Минимальный валидный файл измеренных целей для схемы."""
    sample = {
        "circuit": graph.name,
        "sizes": [1.0] * graph.num_gates,
        "targets": {"delay": 1.5, "area": 40.0, "power": 2.0},
    }
    sample.update(overrides)
    return {"source": "pnr", "samples": [sample]}


def test_load_measured_samples_reads_targets(tmp_path):
    graph, _ = load_benchmark("mux4")
    sizes = np.linspace(0.5, 4.0, graph.num_gates)

    samples = load_measured_samples(
        _write(tmp_path, _payload(graph, sizes=sizes.tolist())), [graph]
    )

    assert len(samples) == 1
    sample = samples[0]
    assert sample.graph is graph
    assert np.allclose(sample.sizes, sizes)
    assert sample.targets == {"delay": 1.5, "area": 40.0, "power": 2.0}
    # Источник берётся из файла и отличает измеренные цели от аналитики.
    assert sample.source == "pnr"
    assert sample.placement_mode == "measured"
    # Незаданные части сэмпла остаются пустыми, а не нулями неверной формы.
    assert sample.endpoint_arrivals.size == 0
    assert sample.placement.size == 0


def test_load_measured_samples_accepts_placement_and_arrivals(tmp_path):
    graph, _ = load_benchmark("mux4")
    endpoints = len(circuit_endpoints(graph))
    placement = [[float(i), 0.0, 1.0, 2.0] for i in range(graph.num_gates)]
    arrivals = [0.1 * (index + 1) for index in range(endpoints)]

    sample = load_measured_samples(
        _write(
            tmp_path,
            _payload(graph, placement=placement, endpoint_arrivals=arrivals),
        ),
        [graph],
    )[0]

    assert sample.placement.shape == (graph.num_gates, 4)
    assert np.allclose(sample.endpoint_arrivals, arrivals)


def test_load_measured_samples_source_comes_from_file_or_argument(tmp_path):
    """Источник: из файла, из явного аргумента, иначе — "measured"."""
    graph, _ = load_benchmark("adder4")

    overridden = load_measured_samples(
        _write(tmp_path, _payload(graph)), [graph], source="pnr_2024"
    )[0]
    assert overridden.source == "pnr_2024"

    payload = _payload(graph)
    payload.pop("source")
    default = load_measured_samples(_write(tmp_path, payload, name="no_source.json"), [graph])[0]
    assert default.source == "measured"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (lambda graph: {"circuit": "no_such_circuit"}, "неизвестная схема"),
        (lambda graph: {"sizes": [1.0, 1.0]}, "sizes"),
        (lambda graph: {"sizes": [0.0] + [1.0] * (graph.num_gates - 1)}, "положительными"),
        (lambda graph: {"targets": {"delay": 1.0, "area": 2.0}}, "power"),
        (lambda graph: {"placement": [[0.0, 0.0, 1.0, 1.0]]}, "placement"),
        (lambda graph: {"endpoint_arrivals": [0.1, 0.2]}, "endpoint_arrivals"),
    ],
    ids=["circuit", "sizes-shape", "sizes-positive", "metric", "placement", "arrivals"],
)
def test_load_measured_samples_rejects_bad_sample(tmp_path, overrides, message):
    """Испорченный сэмпл отвергается с указанием, что именно не так."""
    graph, _ = load_benchmark("adder4")
    payload = _payload(graph, **overrides(graph))

    with pytest.raises(MeasuredTargetsError, match=message):
        load_measured_samples(_write(tmp_path, payload), [graph])


def test_load_measured_samples_rejects_empty_and_broken_files(tmp_path):
    graph, _ = load_benchmark("adder4")

    with pytest.raises(MeasuredTargetsError, match="сэмпла"):
        load_measured_samples(_write(tmp_path, {"samples": []}), [graph])

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(MeasuredTargetsError, match="не JSON"):
        load_measured_samples(broken, [graph])


# ------------------------------------------------- источники в обучении


def _two_source_samples():
    """Выборка аналитики и два измеренных сэмпла по тем же схемам."""
    graph, _ = load_benchmark("mux4")
    analytic = build_dataset([graph], samples_per_graph=4, seed=0)
    measured = [dataclasses.replace(sample, source="measured") for sample in analytic[:2]]
    return list(analytic) + measured


def test_uniform_source_weights_change_nothing():
    """Единичные веса нормируются в единицу: лосс совпадает с обучением без таблицы."""
    samples = _two_source_samples()

    # Два прогона должны стартовать с одинаковых весов: иначе сравнение лоссов
    # меряет разброс инициализации, а не действие таблицы весов.
    torch.manual_seed(0)
    plain = Critic(hidden_dim=8, num_layers=1).fit(samples, epochs=3, batch_size=4, seed=0)
    torch.manual_seed(0)
    uniform = Critic(hidden_dim=8, num_layers=1).fit(
        samples,
        epochs=3,
        batch_size=4,
        seed=0,
        source_weights={"analytic": 1.0, "measured": 1.0},
    )

    assert uniform == pytest.approx(plain, rel=1e-6)


def test_source_weights_change_the_loss():
    """Вес источника меняет вклад его сэмплов, а не только масштаб лосса."""
    samples = _two_source_samples()

    # Одинаковый старт: различие лоссов — действие таблицы весов, а не инициализации.
    torch.manual_seed(0)
    light = Critic(hidden_dim=8, num_layers=1).fit(
        samples, epochs=2, batch_size=4, seed=0, source_weights={"measured": 1.0}
    )
    torch.manual_seed(0)
    heavy = Critic(hidden_dim=8, num_layers=1).fit(
        samples, epochs=2, batch_size=4, seed=0, source_weights={"measured": 20.0}
    )

    assert heavy[0] != pytest.approx(light[0], rel=1e-6)


def test_fit_rejects_unknown_or_invalid_source_weights():
    samples = _two_source_samples()

    with pytest.raises(ValueError, match="unknown sources"):
        Critic(hidden_dim=8, num_layers=1).fit(
            samples, epochs=1, seed=0, source_weights={"no_such_source": 2.0}
        )

    with pytest.raises(ValueError, match="positive"):
        Critic(hidden_dim=8, num_layers=1).fit(
            samples, epochs=1, seed=0, source_weights={"analytic": 0.0}
        )
