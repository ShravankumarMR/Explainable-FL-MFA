from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import streamlit as st

from app.agents.federated_learning.biometric.inference_service import (
    BiometricSample,
    find_project_root,
    list_samples,
    score_sample,
)


@st.cache_data(show_spinner=False)
def _cached_samples(bank_name: str) -> list[BiometricSample]:
    return list_samples(bank_name)


def _score(
    bank_name: str,
    model_scope: str,
    model_type: str,
    user_id: str,
    session_id: str,
    run_root: str,
    explain: bool = False,
) -> dict[str, Any]:
    return score_sample(
        bank_name=bank_name,
        model_scope=model_scope,
        model_type=model_type,
        user_id=user_id,
        session_id=session_id,
        run_root=run_root,
        explain=explain,
    )


def _run_choices(model_type: str) -> dict[str, list[tuple[str, str]]]:
    project_root = find_project_root(Path(__file__))
    choices: dict[str, list[tuple[str, str]]] = {"random": [], "pretrained": [], "unknown": []}
    for summary_path in sorted(project_root.glob("outputs/biometric_fl_*/federated_run_summary.json")):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if summary.get("config", {}).get("model_type") != model_type:
            continue
        initialization_type = str(
            summary.get("initialization_type")
            or summary.get("transfer_learning", {}).get("initialization_type", "unknown")
        )
        if initialization_type not in choices:
            initialization_type = "unknown"
        choices[initialization_type].append((summary_path.parent.name, str(summary_path.parent)))
    return choices


def _demo_recommendation(
    confidence: float,
    quality_reasons: list[str],
    simulated_mfa_failed: bool,
    block_below: float,
    allow_at_or_above: float,
    simulated_low_quality: bool = False,
) -> tuple[str, str]:
    if not all(math.isfinite(value) for value in (confidence, block_below, allow_at_or_above)):
        raise ValueError("Confidence and demo thresholds must be finite")
    if not 0.0 <= confidence <= 1.0 or not 0.0 <= block_below < allow_at_or_above <= 1.0:
        raise ValueError("Demo thresholds must satisfy 0 <= block < allow <= 1")
    if simulated_mfa_failed:
        return "block", "Presenter simulated a failed MFA challenge."
    if simulated_low_quality:
        return "manual_review", "Presenter simulated insufficient session quality."
    if quality_reasons:
        return "manual_review", "Session quality is insufficient for the demo rule."
    if confidence < block_below:
        return "block", "Confidence is below the illustrative block cutoff."
    if confidence < allow_at_or_above:
        return "trigger_mfa", "Confidence is in the illustrative MFA band."
    return "allow", "Confidence is at or above the illustrative allow cutoff."


def _render_result(
    result: dict[str, Any],
    label: str,
    *,
    block_below: float = 0.5,
    allow_at_or_above: float = 0.9,
    simulated_mfa_failed: bool = False,
    simulated_low_quality: bool = False,
) -> None:
    action, reason = _demo_recommendation(
        float(result["confidence_score"]),
        result["quality_reasons"],
        simulated_mfa_failed,
        block_below,
        allow_at_or_above,
        simulated_low_quality,
    )
    result_class = "" if result["decision"] == "Authenticated" else " review"
    confidence_label = (
        "validation-calibrated confidence"
        if result["confidence_calibration"] == "platt_logistic"
        else "identity confidence (uncalibrated)"
    )
    st.markdown(
        f'<div class="bio-result{result_class}"><h2>{label}: {result["decision"]}</h2>'
        f'<p>Raw score <strong>{result["score"]:.9f}</strong> / {confidence_label} '
        f'<strong>{result["confidence_score"]:.9f}</strong>.</p>'
        f'<p>Raw-score threshold <strong>{result["threshold"]:.9f}</strong> / raw-score margin '
        f'<strong>{result["confidence_margin"]:+.9f}</strong>.</p>'
        f'<p>{result["model_type"].replace("_", " ").title()} / round {result["round"]} / '
        f'{result["initialization_type"].title()} initialization</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"**Final recommendation (demo only): `{action}`**  \n"
        f"{reason} This is separate from the biometric decision above; "
        "no MFA, account block, or transaction is enforced."
    )
    if result.get("preprocessing") == "legacy_enrollment_scaler":
        st.warning(
            "Legacy run: verification preprocessing differs from threshold calibration. "
            "Retrain and recalibrate before relying on this result."
        )
    if result.get("model_scope") in {"bank_a", "bank_b"}:
        st.warning(
            "The bank threshold was calibrated for the central model, not this local model."
        )
    st.json(
        {
            "bank_name": result["bank_name"],
            "user_id": result["user_id"],
            "session_id": result["session_id"],
            "event_count": result["event_count"],
            "confidence_calibration": result["confidence_calibration"],
            "session_quality": result["session_quality"],
            "quality_reasons": result["quality_reasons"],
            "biometric_policy_action": result["policy_action"],
            "preprocessing": result.get("preprocessing", "unknown"),
            "model_path": result["model_path"],
        }
    )
    explanation = result.get("shap_explanation")
    if explanation is not None:
        st.markdown("**SHAP: feature-channel contributions to confidence**")
        st.caption(
            "Approximate, local interventional SHAP relative to the selected user's genuine "
            "training-channel means. Positive values raise confidence from this baseline; "
            "negative values lower it. Masked feature combinations may be unrealistic; "
            "these are not causal explanations or explanations of the rule overrides."
        )
        st.write(
            f"Baseline confidence: {explanation['baseline_confidence']:.12f}; "
            f"explained confidence: {explanation['explained_confidence']:.12f}"
        )
        st.dataframe(
            [
                {"Feature": item["feature"], "SHAP contribution": f"{item['shap_value']:+.12f}"}
                for item in explanation["contributions"]
            ],
            hide_index=True,
            use_container_width=True,
        )


def _metric_card(title: str, value: str, detail: str) -> None:
    st.markdown(
        f'<div class="bio-kpi"><div class="bio-kpi-label">{title}</div>'
        f'<div class="bio-kpi-value">{value}</div><div class="bio-kpi-detail">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def render_biometric_testing_page(bank_context: str) -> None:
    st.markdown(
        """
        <style>
        .bio-hero { background: linear-gradient(135deg, #071b36, #123d68); color: white; padding: 2rem 2.2rem; border-radius: 8px; margin-bottom: 1.2rem; border-left: 5px solid #d22b2b; }
        .bio-hero-kicker { color: #f4b6b6; text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; font-weight: 700; }
        .bio-hero h1 { color: white; margin: .45rem 0 .35rem; font-size: 2.1rem; }
        .bio-hero p { color: #dbe8f4; margin: 0; max-width: 850px; }
        .bio-kpi { background: #fff; border: 1px solid #d8e0e8; border-top: 3px solid #123d68; padding: 1rem; min-height: 105px; }
        .bio-kpi-label { color: #566575; text-transform: uppercase; letter-spacing: .08em; font-size: .7rem; font-weight: 700; }
        .bio-kpi-value { color: #071b36; font-size: 1.35rem; font-weight: 700; margin-top: .35rem; }
        .bio-kpi-detail { color: #687889; font-size: .82rem; margin-top: .2rem; }
        .bio-result { padding: 1.4rem; border: 1px solid #d8e0e8; border-left: 6px solid #16845b; background: #f7fbf9; }
        .bio-result.review { border-left-color: #d22b2b; background: #fff8f8; }
        .bio-result h2 { color: #071b36; margin: 0 0 .3rem; }
        .bio-result p { color: #566575; margin: .2rem 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="bio-hero"><div class="bio-hero-kicker">Biometric federation / verification desk</div>'
        '<h1>Mouse authentication test center</h1>'
        '<p>Evaluate an existing mouse-dynamics session against the central federated model or a bank-local model. Raw biometric events remain in the selected bank partition.</p></div>',
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Test Center view",
        ["Existing verification", "Novelty comparison"],
        horizontal=True,
    )
    if mode == "Novelty comparison":
        from app.ui.matched_comparison_page import render_matched_comparison

        render_matched_comparison(bank_context, _cached_samples)
        return

    model_type = st.selectbox("Model architecture", ["siamese_tcn", "bilstm_cnn"], format_func=lambda value: value.replace("_", " ").title())
    model_scope = st.selectbox("Model to test", ["central", "bank_a", "bank_b"], format_func=lambda value: {"central": "Central federated model", "bank_a": "Bank A local model", "bank_b": "Bank B local model"}[value])
    sample_bank = st.selectbox("Biometric sample partition", ["bank_a", "bank_b"], index=0 if bank_context == "global" else ["bank_a", "bank_b"].index(bank_context))
    st.caption("Each bank threshold is calibrated for the central model and one target user; it is not validated for every user.")

    try:
        samples = _cached_samples(sample_bank)
    except Exception as exc:
        st.error(f"Unable to load {sample_bank.replace('_', ' ').title()} biometric samples: {exc}")
        return
    if not samples:
        st.warning("No usable biometric sessions are available for this bank.")
        return

    users = sorted({sample.user_id for sample in samples})
    selected_user = st.selectbox("Enrolled user", users)
    user_samples = [sample for sample in samples if sample.user_id == selected_user]
    selected_session = st.selectbox(
        "Session sample",
        user_samples,
        format_func=lambda sample: f"{sample.session_id} / {sample.split} / {sample.event_count:,} events",
    )

    run_choices = _run_choices(model_type)
    run_selections: dict[str, str | None] = {}
    for initialization_type in ("random", "pretrained"):
        options = run_choices[initialization_type]
        labels = [name for name, _ in options]
        selected = st.selectbox(
            f"{initialization_type.title()} initialization run",
            labels or ["No run available"],
            key=f"{model_type}_{initialization_type}_run",
        )
        run_selections[initialization_type] = next(
            (path for name, path in options if name == selected), None
        )
    available = any(path is not None for path in run_selections.values())
    st.subheader("Final recommendation: demonstration policy")
    st.caption(
        "Illustrative confidence bands are not validated security thresholds. "
        "This recommendation does not perform MFA, block accounts, or authorize transactions."
    )
    random_run = run_selections["random"]
    demo_preset_available = (
        model_type == "siamese_tcn"
        and model_scope == "central"
        and random_run is not None
        and Path(random_run).name == "biometric_fl_siamese_tcn_random"
    )
    use_demo_preset = False
    if demo_preset_available:
        use_demo_preset = st.checkbox(
            "Use historical round-3 demo bands for the selected bank",
            value=True,
            help=(
                "Tailored to previously inspected demo sessions, not validation-derived. "
                "May not work after retraining or for other runs."
            ),
        )
    if use_demo_preset:
        st.warning(
            "These bank-specific bands were tailored to inspected round-3 demo sessions. "
            "They are not validated, may not generalize, and also apply to any comparison run."
        )
        defaults = (0.04, 0.042561) if sample_bank == "bank_a" else (0.06, 0.0693253)
    else:
        defaults = (0.5, 0.9)
    band_cols = st.columns(2)
    band_key = f"{sample_bank}_{'demo' if use_demo_preset else 'standard'}"
    with band_cols[0]:
        block_below = st.number_input(
            "Block below confidence",
            min_value=0.0,
            max_value=1.0,
            value=defaults[0],
            step=0.000000001,
            format="%.9f",
            key=f"bio_block_{band_key}",
        )
    with band_cols[1]:
        allow_at_or_above = st.number_input(
            "Allow at or above confidence",
            min_value=0.0,
            max_value=1.0,
            value=defaults[1],
            step=0.000000001,
            format="%.9f",
            key=f"bio_allow_{band_key}",
        )
    st.caption(
        "Below the block cutoff: block; from the block cutoff to below the allow cutoff: "
        "trigger_mfa; at or above the allow cutoff: allow. Low quality overrides the bands "
        "to manual_review; simulated failed MFA overrides everything to block."
    )
    simulated_mfa_failed = st.checkbox("Simulate a failed MFA challenge", value=False)
    simulated_low_quality = st.checkbox(
        "Simulate insufficient session quality", value=False,
        help="For a manual-review demonstration; the actual quality result is unchanged.",
    )
    explain = st.checkbox(
        "Calculate SHAP feature explanations (slower)", value=False,
        help="Explains model confidence, not the simulated recommendation or MFA override.",
    )
    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        _metric_card("Sample bank", sample_bank.replace("_", " ").title(), "Selected data partition")
    with kpi_cols[1]:
        _metric_card("Sessions", f"{len(samples):,}", "Usable sessions")
    with kpi_cols[2]:
        _metric_card("Model", model_scope.replace("_", " ").title(), "Selected scoring artifact")
    with kpi_cols[3]:
        _metric_card("Comparison runs", f"{sum(path is not None for path in run_selections.values())}/2", "Random + pretrained")

    st.divider()
    if st.button("Run biometric verification", type="primary", use_container_width=True):
        if block_below >= allow_at_or_above:
            st.error("The block cutoff must be lower than the allow cutoff.")
            return
        missing = [name for name, path in run_selections.items() if path is None]
        if missing:
            st.info(
                f"No {', '.join(missing)} initialization run is available. "
                "Scoring the available run instead."
            )
        selected_runs = {
            initialization_type: run_root
            for initialization_type, run_root in run_selections.items()
            if run_root is not None
        }
        if not selected_runs:
            st.warning("No compatible biometric model runs are available for the selected architecture.")
            return
        with st.spinner("Scoring the selected biometric session..."):
            results: dict[str, dict[str, Any]] = {}
            for initialization_type, selected_run in selected_runs.items():
                try:
                    results[initialization_type] = _score(
                        sample_bank,
                        model_scope,
                        model_type,
                        selected_user,
                        selected_session.session_id,
                        selected_run or "",
                        explain,
                    )
                except Exception as exc:
                    st.error(f"{initialization_type.title()} verification failed: {exc}")
                    return
        result_cols = st.columns(2)
        for column, initialization_type in zip(result_cols, ("random", "pretrained")):
            with column:
                if initialization_type in results:
                    _render_result(
                        results[initialization_type],
                        initialization_type.title(),
                        block_below=block_below,
                        allow_at_or_above=allow_at_or_above,
                        simulated_mfa_failed=simulated_mfa_failed,
                        simulated_low_quality=simulated_low_quality,
                    )
                else:
                    st.info(f"{initialization_type.title()} initialization run is not available.")
