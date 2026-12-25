from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from app.ui import matched_evidence_page as page


def _evidence(architecture: str = "siamese_tcn") -> SimpleNamespace:
    seeds = (42, 43, 44)
    models = {
        condition: {
            metric: {
                "point": 0.4 + 0.05 * condition_index + 0.01 * metric_index,
                "spread_lower_95": 0.2 + 0.05 * condition_index + 0.01 * metric_index,
                "spread_upper_95": 0.6 + 0.05 * condition_index + 0.01 * metric_index,
            }
            for metric_index, metric in enumerate(page._MODEL_METRICS)
        }
        for condition_index, condition in enumerate(page._CONDITIONS)
    }
    policies = {
        policy: {
            metric: {"point": 0.1 * (index + 1) + 0.01 * metric_index}
            for metric_index, metric in enumerate(page._POLICY_METRICS)
        }
        for index, policy in enumerate(page._POLICIES)
    }
    interval = {
        "point": 0.3, "lower_95": -0.2, "upper_95": 0.1,
        "replicates_requested": 500, "replicates_used": 498, "replicates_missing_class": 2,
    }
    model_deltas = {
        str(seed): {
            comparison: {metric: interval for metric in page._DELTA_METRICS}
            for comparison in page._PERSONALISATION_DELTAS
        }
        for seed in seeds
    }
    policy_deltas = {
        str(seed): {
            condition: {
                comparison: {metric: interval for metric in page._DELTA_METRICS}
                for comparison in page._POLICY_DELTAS
            }
            for condition in page._CONDITIONS
        }
        for seed in seeds
    }
    bank = {
        "models": models,
        "policies": {condition: policies for condition in page._CONDITIONS},
        "paired_deltas_by_seed": model_deltas,
        "policy_paired_deltas_by_seed": policy_deltas,
    }
    return SimpleNamespace(
        summary={
            "model_type": architecture, "model_seeds": list(seeds), "split_seed": 7,
            "evaluation_split": "validation", "initialization_type": "random",
            "identity_protocol": "heldout_sessions_seen_impostor_identities",
            "banks": {"bank_a": bank, "bank_b": bank},
        },
        seed_results={
            seed: {
                "banks": {
                    bank_name: {
                        condition: {
                            metric: seed / 100 + condition_index / 100 + metric_index / 1000
                            for metric_index, metric in enumerate(page._MODEL_METRICS)
                        }
                        for condition_index, condition in enumerate(page._CONDITIONS)
                    }
                    for bank_name in ("bank_a", "bank_b")
                }
            }
            for seed in seeds
        },
        checkpoint_bytes={seed: seed * 100 for seed in seeds},
        run_configs={seed: {"heldout_validation_fraction": 0.2} for seed in seeds},
    )


def test_policy_model_and_seed_charts_use_the_selected_aggregate() -> None:
    evidence = _evidence()
    policy = page._policy_figure(evidence, "bank_b", "blend")
    assert list(policy.data[0].x) == list(page._POLICY_METRICS.values())
    assert list(policy.data[2].y) == pytest.approx([0.30, 0.31, 0.32, 0.33, 0.34])
    personal = page._personalisation_figure(evidence, "bank_b", "frr")
    assert list(personal.data[0].y) == pytest.approx([0.42, 0.47, 0.52])
    assert list(personal.data[0].error_y.array) == pytest.approx([0.2] * 3)
    assert list(personal.data[0].error_y.arrayminus) == pytest.approx([0.2] * 3)
    seeds = page._seed_figure(evidence, "bank_b", "frr")
    assert list(seeds.data[0].x) == ["42", "43", "44"]
    assert list(seeds.data[0].y) == pytest.approx([0.422, 0.432, 0.442])


def test_paired_delta_uses_reported_interval_even_if_point_is_outside() -> None:
    rows = page._delta_rows(
        _evidence(), "bank_a", "policy", "blend", "independent_anomaly", "far",
    )
    assert rows[0]["Delta"] == 0.3
    assert rows[0]["Single-class exclusions"] == 2
    figure = page._delta_figure(rows, "FAR")
    assert list(figure.data[0].x) == [-0.2, 0.1]
    assert list(figure.data[-1].x) == [0.3, 0.3, 0.3]
    assert figure.layout.shapes[0].x0 == 0


def test_checkpoint_sizes_and_source_validation() -> None:
    evidence = {"siamese_tcn": _evidence(), "bilstm_cnn": _evidence("bilstm_cnn")}
    figure = page._checkpoint_size_figure(evidence)
    assert list(figure.data[0].y) == [4200, 4300, 4400]
    assert page._seeds("42, 43,44") == (42, 43, 44)
    with pytest.raises(ValueError, match="distinct"):
        page._seeds("42,42,44")
    with pytest.raises(ValueError, match="at least one path"):
        page._paths(Path.cwd(), "  \n")


def test_streamlit_experimental_evidence_and_unavailable_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load(roots: list[Path], _: list[Path], __: tuple[int, ...]) -> SimpleNamespace:
        if "bilstm_cnn" in str(roots[0]):
            raise FileNotFoundError("missing matched run")
        return _evidence()

    monkeypatch.setattr(page, "load_evidence", fake_load)
    app = AppTest.from_string("""
from pathlib import Path
from app.ui.matched_evidence_page import render_experimental_evidence
render_experimental_evidence(Path.cwd())
""").run()
    assert not app.exception
    assert any("BiLSTM-CNN evidence not available" in item.value for item in app.warning)
    assert any("Architecture comparison not available" in item.value for item in app.info)
    assert len(app.get("plotly_chart")) == 4
    next(widget for widget in app.radio if widget.label == "Paired delta family").set_value("policy").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 4


def test_streamlit_architecture_chart_is_descriptive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load(roots: list[Path], _: list[Path], __: tuple[int, ...]) -> SimpleNamespace:
        architecture = "bilstm_cnn" if "bilstm_cnn" in str(roots[0]) else "siamese_tcn"
        return _evidence(architecture)

    monkeypatch.setattr(page, "load_evidence", fake_load)
    monkeypatch.setattr(
        page, "architecture_compatibility",
        lambda *_: (True, "Matching configuration is not proof of matching data."),
    )
    app = AppTest.from_string("""
from pathlib import Path
from app.ui.matched_evidence_page import render_experimental_evidence
render_experimental_evidence(Path.cwd())
""").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 6
    assert any("not a paired architecture comparison" in item.value for item in app.warning)
    assert any("Training time is not available" in item.value for item in app.caption)
