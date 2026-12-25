from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.matched_evidence_data import EvidenceData, architecture_compatibility, load_evidence

_ARCHITECTURES = {"siamese_tcn": "Siamese-TCN", "bilstm_cnn": "BiLSTM-CNN"}
_CONDITIONS = {"global": "Global", "blend": "Bank blend", "finetune": "Bank fine-tuned"}
_POLICIES = {
    "similarity_only": "Authentication only",
    "independent_anomaly": "Authentication + anomaly",
    "independent_three_signal": "Authentication + anomaly + quality",
}
_POLICY_METRICS = {
    "far": "FAR",
    "frr": "FRR",
    "mfa_rate": "MFA rate",
    "review_rate": "Manual review rate",
    "coverage": "Non-review coverage",
}
_MODEL_METRICS = {
    "eer": "EER",
    "far": "FAR",
    "frr": "FRR",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
}
_DELTA_METRICS = {"far": "FAR", "frr": "FRR", "f1": "F1", "accuracy": "Accuracy"}
_PERSONALISATION_DELTAS = {
    "blend_minus_global": "Bank blend minus global",
    "finetune_minus_global": "Bank fine-tuned minus global",
}
_POLICY_DELTAS = {
    "independent_anomaly": "Anomaly minus authentication only",
    "independent_three_signal": "Anomaly + quality minus authentication only",
}


def _default_paths(architecture: str) -> tuple[str, str]:
    runs = []
    results = []
    for seed in (42, 43, 44):
        run_arch = "siamese" if architecture == "siamese_tcn" and seed == 42 else architecture
        runs.append(str(Path("outputs") / f"biometric_novelty_phase1_smoke_{run_arch}_seed{seed}"))
        results.append(str(
            Path("outputs") / "biometric_novelty_phase1_smoke_results_v2"
            / f"{architecture}_seed{seed}.json"
        ))
    return "\n".join(runs), "\n".join(results)


def _paths(root: Path, text: str) -> list[Path]:
    paths = [Path(line.strip()).expanduser() for line in text.splitlines() if line.strip()]
    if not paths:
        raise ValueError("Provide at least one path.")
    return [(path if path.is_absolute() else root / path).resolve() for path in paths]


def _seeds(text: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(item.strip()) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError("Model seeds must be comma-separated integers.") from exc
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Provide at least three distinct non-negative model seeds.")
    return seeds


def _context(evidence: EvidenceData) -> str:
    summary = evidence.summary
    seeds = ", ".join(str(seed) for seed in summary["model_seeds"])
    split_fraction = evidence.run_configs[summary["model_seeds"][0]]["heldout_validation_fraction"]
    return (
        f"Model seeds: {seeds} (n={len(summary['model_seeds'])}); "
        f"split seed: {summary['split_seed']}; evaluated split: {summary['evaluation_split']}; "
        f"held-out validation fraction: {split_fraction}; "
        f"initialization: {summary['initialization_type']}; "
        f"identity protocol: {summary['identity_protocol']}."
    )


def _policy_figure(evidence: EvidenceData, bank: str, condition: str) -> go.Figure:
    values = evidence.summary["banks"][bank]["policies"][condition]
    figure = go.Figure()
    for variant, label in _POLICIES.items():
        figure.add_bar(
            name=label,
            x=list(_POLICY_METRICS.values()),
            y=[values[variant][metric]["point"] for metric in _POLICY_METRICS],
        )
    figure.update_layout(
        barmode="group", xaxis_title="Policy metric", yaxis_title="Median across model seeds",
        yaxis_range=[0, 1], legend_title_text="Policy",
    )
    return figure


def _personalisation_figure(evidence: EvidenceData, bank: str, metric: str) -> go.Figure:
    values = evidence.summary["banks"][bank]["models"]
    points = [values[condition][metric]["point"] for condition in _CONDITIONS]
    lower = [values[condition][metric]["spread_lower_95"] for condition in _CONDITIONS]
    upper = [values[condition][metric]["spread_upper_95"] for condition in _CONDITIONS]
    figure = go.Figure(go.Bar(
        x=list(_CONDITIONS.values()), y=points,
        error_y={
            "type": "data", "symmetric": False,
            "array": [hi - point for point, hi in zip(points, upper)],
            "arrayminus": [point - lo for point, lo in zip(points, lower)],
        },
        marker_color="#31638f",
    ))
    figure.update_layout(
        xaxis_title="Model condition", yaxis_title=f"Median {_MODEL_METRICS[metric]}",
        yaxis_range=[0, 1],
    )
    return figure


def _seed_figure(evidence: EvidenceData, bank: str, metric: str) -> go.Figure:
    figure = go.Figure()
    seeds = sorted(evidence.seed_results)
    for condition, label in _CONDITIONS.items():
        figure.add_scatter(
            x=[str(seed) for seed in seeds],
            y=[evidence.seed_results[seed]["banks"][bank][condition][metric] for seed in seeds],
            mode="lines+markers", name=label,
        )
    figure.update_layout(
        xaxis_title="Model seed", xaxis_type="category",
        yaxis_title=_MODEL_METRICS[metric], yaxis_range=[0, 1],
    )
    return figure


def _delta_rows(
    evidence: EvidenceData, bank: str, family: str, condition: str,
    comparison: str, metric: str,
) -> list[dict[str, Any]]:
    source = evidence.summary["banks"][bank]
    rows = []
    for seed in sorted(evidence.seed_results):
        seed_key = str(seed)
        if family == "personalisation":
            interval = source["paired_deltas_by_seed"][seed_key][comparison][metric]
        else:
            interval = source["policy_paired_deltas_by_seed"][seed_key][condition][comparison][metric]
        rows.append({
            "Model seed": seed,
            "Delta": interval["point"],
            "Lower 95%": interval["lower_95"],
            "Upper 95%": interval["upper_95"],
            "Replicates used": interval["replicates_used"],
            "Single-class exclusions": interval["replicates_missing_class"],
            "Replicates requested": interval["replicates_requested"],
        })
    return rows


def _delta_figure(rows: list[dict[str, Any]], metric_label: str) -> go.Figure:
    figure = go.Figure()
    for row in rows:
        seed = str(row["Model seed"])
        figure.add_scatter(
            x=[row["Lower 95%"], row["Upper 95%"]], y=[seed, seed],
            mode="lines", line={"color": "#31638f", "width": 4},
            showlegend=False, hoverinfo="skip",
        )
    figure.add_scatter(
        x=[row["Delta"] for row in rows],
        y=[str(row["Model seed"]) for row in rows],
        mode="markers", marker={"size": 10, "color": "#b51f2b"},
        name="Full-sample delta",
    )
    figure.add_vline(x=0, line_dash="dash", line_color="#687889")
    figure.update_layout(
        xaxis_title=f"Candidate minus baseline: {metric_label}",
        yaxis_title="Model seed", yaxis_type="category",
    )
    return figure


def _architecture_figure(
    evidence: dict[str, EvidenceData], bank: str, condition: str, metric: str,
) -> go.Figure:
    names = [_ARCHITECTURES[name] for name in evidence]
    values = [
        item.summary["banks"][bank]["models"][condition][metric]["point"]
        for item in evidence.values()
    ]
    figure = go.Figure(go.Bar(x=names, y=values, marker_color=["#31638f", "#b96843"]))
    figure.update_layout(
        xaxis_title="Architecture", yaxis_title=f"Median {_MODEL_METRICS[metric]}",
        yaxis_range=[0, 1],
    )
    return figure


def _checkpoint_size_figure(evidence: dict[str, EvidenceData]) -> go.Figure:
    figure = go.Figure()
    for architecture, item in evidence.items():
        seeds = sorted(item.checkpoint_bytes)
        figure.add_bar(
            name=_ARCHITECTURES[architecture],
            x=[str(seed) for seed in seeds],
            y=[item.checkpoint_bytes[seed] for seed in seeds],
        )
    figure.update_layout(
        barmode="group", xaxis_title="Model seed", xaxis_type="category",
        yaxis_title="Serialized global checkpoint size (bytes)",
    )
    return figure


def render_experimental_evidence(project_root: Path) -> None:
    st.subheader("Experimental evidence")
    st.caption(
        "Compare persisted aggregate results, not individual demonstration sessions. "
        "The federation is an in-process simulation; no MFA or access action is enforced."
    )
    st.warning(
        "Prefilled runs are one-round, one-epoch validation-only smoke tests. "
        "Thresholds and reported metrics use the same validation split; they are not final evidence."
    )
    st.caption(
        "In the current mouse dataset, non-target source-test identities also occur during training, "
        "and the test data has previously been inspected. This is not unseen-impostor evidence."
    )
    with st.expander("Experiment sources", expanded=True):
        st.caption(
            "Provide one source run and one per-seed result JSON in the same order. "
            "Paths may be absolute or relative to the project root."
        )
        seed_text = st.text_input("Expected model seeds", value="42,43,44")
        inputs: dict[str, tuple[str, str]] = {}
        for architecture, label in _ARCHITECTURES.items():
            default_runs, default_results = _default_paths(architecture)
            st.markdown(f"**{label}**")
            run_text = st.text_area(
                f"{label} source run directories", value=default_runs,
                key=f"evidence_runs_{architecture}",
            )
            result_text = st.text_area(
                f"{label} matched result JSON paths", value=default_results,
                key=f"evidence_results_{architecture}",
            )
            inputs[architecture] = (run_text, result_text)
    try:
        seeds = _seeds(seed_text)
    except ValueError as exc:
        st.error(f"Experimental evidence unavailable: {exc}")
        return
    evidence: dict[str, EvidenceData] = {}
    for architecture, (run_text, result_text) in inputs.items():
        try:
            item = load_evidence(
                _paths(project_root, run_text), _paths(project_root, result_text), seeds
            )
            if item.summary["model_type"] != architecture:
                raise ValueError("Architecture does not match the selected source group.")
            evidence[architecture] = item
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(f"{_ARCHITECTURES[architecture]} evidence not available: {exc}")
    if not evidence:
        st.info("Provide a complete set of compatible source and result artifacts to view evidence.")
        return
    architecture = st.selectbox(
        "Evidence architecture", list(evidence), format_func=lambda value: _ARCHITECTURES[value]
    )
    bank = st.selectbox(
        "Evidence bank", ["bank_a", "bank_b"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    selected = evidence[architecture]
    st.caption(_context(selected))
    st.caption(
        "Source run configurations and global-checkpoint hashes are checked. "
        "Dataset hashes and exact session identities are not recorded."
    )

    st.subheader("Independent anomaly and policy routing")
    condition = st.selectbox(
        "Policy model condition", list(_CONDITIONS), format_func=lambda value: _CONDITIONS[value]
    )
    st.plotly_chart(_policy_figure(selected, bank, condition), use_container_width=True)
    st.caption(
        "Bars show the median across seeds; no intervals are plotted. FAR and FRR compare immediate allow with "
        "non-allow: both MFA and review count as non-allow. Review rate counts manual "
        "review only; coverage is the non-review fraction. Recommendations are not enforced. "
        + _context(selected)
    )

    st.subheader("Bank personalisation")
    metric = st.selectbox(
        "Personalisation metric", list(_MODEL_METRICS), format_func=lambda value: _MODEL_METRICS[value]
    )
    st.plotly_chart(_personalisation_figure(selected, bank, metric), use_container_width=True)
    st.caption(
        "Bars are seed medians; whiskers show the empirical 2.5th-97.5th seed percentiles, "
        "not confidence intervals. Each condition has its own validation-calibrated threshold. "
        + _context(selected)
    )

    st.subheader("Repeated seeds and paired uncertainty")
    st.plotly_chart(_seed_figure(selected, bank, metric), use_container_width=True)
    st.caption("Each point is a separate model seed, not a confidence interval. " + _context(selected))
    family = st.radio(
        "Paired delta family", ["personalisation", "policy"], horizontal=True,
        format_func=lambda value: (
            "Personalisation versus global" if value == "personalisation"
            else "Policy versus authentication only"
        ),
    )
    options = _PERSONALISATION_DELTAS if family == "personalisation" else _POLICY_DELTAS
    comparison = st.selectbox(
        "Paired comparison", list(options), format_func=lambda value: options[value],
        key=f"evidence_delta_{family}",
    )
    delta_metric = st.selectbox(
        "Paired delta metric", list(_DELTA_METRICS), format_func=lambda value: _DELTA_METRICS[value]
    )
    rows = _delta_rows(selected, bank, family, condition, comparison, delta_metric)
    st.plotly_chart(_delta_figure(rows, _DELTA_METRICS[delta_metric]), use_container_width=True)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(
        "Lines are per-seed paired-session 95% percentile bootstrap intervals; points are "
        "full-sample candidate-minus-baseline estimates and the dashed line is zero. "
        "Replicates missing a class are excluded and counted above. Intervals condition on "
        "fixed fitted models and thresholds and do not capture between-identity uncertainty. "
        + _context(selected)
    )

    st.subheader("Architecture comparison")
    if len(evidence) != len(_ARCHITECTURES):
        st.info("Architecture comparison not available: both complete architecture results are required.")
        return
    compatible, explanation = architecture_compatibility(
        evidence["siamese_tcn"], evidence["bilstm_cnn"]
    )
    if not compatible:
        st.info(f"Architecture comparison not available: {explanation}")
        return
    st.warning(
        f"{explanation} The following side-by-side values are descriptive, not a paired "
        "architecture comparison; exact shared sessions cannot be verified without dataset hashes."
    )
    architecture_condition = st.selectbox(
        "Architecture model condition", list(_CONDITIONS),
        format_func=lambda value: _CONDITIONS[value],
    )
    st.plotly_chart(
        _architecture_figure(evidence, bank, architecture_condition, metric),
        use_container_width=True,
    )
    st.caption(
        "Bars show seed medians without intervals; they do not prove one architecture is better. "
        + " | ".join(f"{_ARCHITECTURES[name]}: {_context(item)}" for name, item in evidence.items())
    )
    st.plotly_chart(_checkpoint_size_figure(evidence), use_container_width=True)
    size_rows = [
        {
            "Architecture": _ARCHITECTURES[name],
            "Model seed": seed,
            "Serialized global checkpoint bytes": size,
        }
        for name, item in evidence.items()
        for seed, size in sorted(item.checkpoint_bytes.items())
    ]
    st.dataframe(pd.DataFrame(size_rows), use_container_width=True, hide_index=True)
    st.caption(
        "Size is the saved global checkpoint file, including its metadata, not only model weights. "
        "No intervals are plotted. Training time is not available in these matched source artifacts. "
        + " | ".join(f"{_ARCHITECTURES[name]}: {_context(item)}" for name, item in evidence.items())
    )
