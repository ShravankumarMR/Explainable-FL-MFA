from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from app.agents.biometric.mouse_authentication.paths import resolve_bank_paths
from app.agents.federated_learning.biometric.inference_service import (
    BiometricSample,
    find_project_root,
)
from app.agents.federated_learning.biometric.matched_inference import score_matched_session

_CONDITIONS = {
    "global": "Global",
    "blend": "Bank blend",
    "finetune": "Bank fine-tuned",
}
_POLICIES = {
    "similarity_only": "Authentication only",
    "independent_anomaly": "Authentication + independent anomaly",
    "independent_three_signal": "Authentication + anomaly + quality",
}
_ACTIONS = {"allow": "Allow", "trigger_mfa": "Trigger MFA", "manual_review": "Manual review"}
_REASONS = {
    "quality_below_validation_cutoff": "Session quality is below the validation cutoff.",
    "similarity_below_validation_threshold": "Authentication score is below its validation threshold.",
    "independent_anomaly_above_validation_threshold": "Independent anomaly error exceeds its validation threshold.",
    "all_applicable_thresholds_met": "All applicable thresholds are met.",
}


def _demo_paths(architecture: str) -> tuple[str, str, str]:
    run = (
        "biometric_novelty_phase1_smoke_siamese_seed42"
        if architecture == "siamese_tcn"
        else "biometric_novelty_phase1_smoke_bilstm_cnn_seed42"
    )
    return (
        str(Path("outputs") / run),
        str(Path("outputs") / "biometric_novelty_phase1_smoke_results_v2" / f"{architecture}_seed42.json"),
        str(Path("outputs") / "biometric_novelty_phase1_smoke_private_v2" / f"{architecture}_seed42"),
    )


def _path(root: Path, text: str) -> Path:
    if not text.strip():
        raise ValueError("All three artifact paths are required.")
    candidate = Path(text.strip()).expanduser()
    return (candidate if candidate.is_absolute() else root / candidate).resolve()


def _target(run_root: Path, bank: str, architecture: str) -> str:
    path = run_root / "federated_run_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    config = summary["config"]
    if config["model_type"] != architecture:
        raise ValueError("Source run architecture does not match the selected architecture.")
    target = config.get(f"{bank}_target_user_id")
    if not isinstance(target, str) or not target:
        raise ValueError(f"The source run does not record a target user for {bank}.")
    return target


def _fingerprint(paths: tuple[Path, ...]) -> tuple[tuple[str, int, int], ...]:
    result = []
    for path in paths:
        stat = path.stat()
        result.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(result)


def _comparison_artifacts(
    root: Path, run_root: Path, result_path: Path, private_root: Path, bank: str,
) -> tuple[Path, ...]:
    result_metadata = json.loads(result_path.read_text(encoding="utf-8"))
    round_index = result_metadata["round"]
    if type(round_index) is not int or round_index < 1:
        raise ValueError("Matched result has an invalid round.")
    round_dir = run_root / f"round_{round_index}"
    event_path = resolve_bank_paths(bank_name=bank, project_root=root).events_path
    return (
        run_root / "federated_run_summary.json", result_path,
        round_dir / "global" / "model.pt",
        round_dir / bank / "model.pt",
        round_dir / bank / "thresholds.json",
        *(private_root / bank / f"{name}_model.pt" for name in _CONDITIONS),
        private_root / bank / "independent_anomaly.pt", event_path,
    )


def _render_matched_result(result: dict[str, Any], policy: str) -> None:
    selected = result["policy_actions"][policy]
    columns = st.columns(4)
    with columns[0]:
        st.metric("Raw authentication score", f"{result['raw_score']:.9f}")
        st.caption("Model-specific validation threshold; higher is more genuine.")
    with columns[1]:
        calibration = result["confidence_calibration"]
        label = "Calibrated confidence" if calibration == "platt_logistic" else "Uncalibrated confidence"
        st.metric(label, f"{result['confidence_score']:.9f}")
        st.caption("Validation-calibrated" if calibration == "platt_logistic" else f"{calibration} (not Platt-calibrated)")
    with columns[2]:
        st.metric("Independent anomaly", f"{result['anomaly_score']:.9f}")
        st.caption("Reconstruction error; higher is more anomalous, not a probability.")
    with columns[3]:
        st.metric("Recommendation", _ACTIONS[selected["action"]])
        st.caption("Demonstration only; no action is enforced.")
    st.markdown("**Rule trace**")
    st.write(_REASONS[selected["reason"]])
    st.write(
        f"Authentication: {result['raw_score']:.9f} versus threshold "
        f"{result['model_threshold']:.9f}."
    )
    if policy != "similarity_only":
        st.write(
            f"Independent anomaly: {result['anomaly_score']:.9f} versus threshold "
            f"{result['anomaly_threshold']:.9f}."
        )
    if policy == "independent_three_signal":
        st.write(
            f"Quality: {result['event_count']:,} events versus the validation cutoff "
            f"of {result['quality_cutoff']:,}. Low quality takes precedence."
        )
    st.caption(
        f"Condition: {_CONDITIONS[result['condition']]}. "
        f"Policy: {_POLICIES[policy]}. "
        f"Session events: {result['event_count']:,}; quality score: {result['quality_score']:.3f}."
    )
    warnings = result.get("warnings", [])
    if warnings:
        if any("Legacy" in warning for warning in warnings):
            st.warning("Legacy private artifacts have unverified provenance; review the details below.")
        with st.expander("Artifact compatibility details"):
            for warning in warnings:
                st.write(warning)


def render_matched_comparison(
    bank_context: str,
    list_bank_samples: Callable[[str], list[BiometricSample]],
) -> None:
    st.subheader("Novelty comparison")
    st.caption(
        "Compare the same bank and session across global and bank-personalised models "
        "and policy rules. This is an in-process FL simulation, not an enforced access control."
    )
    st.warning(
        "The prefilled one-round, one-epoch runs are validation-only pipeline smoke tests, "
        "not final thesis evidence. A single session cannot establish a winning model."
    )
    presentation = st.checkbox("Presentation mode", value=False)
    if presentation:
        from app.ui.biometric_presentation import (
            demo_examples,
            evidence_status,
            render_evidence_inputs,
            render_evidence_strip,
            render_presentation_intro,
        )

        render_presentation_intro()
    architecture = st.selectbox(
        "Comparison architecture", ["siamese_tcn", "bilstm_cnn"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    defaults = _demo_paths(architecture)
    with st.expander("Matched artifact paths", expanded=True):
        st.caption(
            "Choose artifacts from the same matched experiment. Paths may be absolute or "
            "relative to the project root; bank-private models remain in their bank directories."
        )
        run_text = st.text_input(
            "Source federated run directory", value=defaults[0],
            key=f"novelty_source_{architecture}",
        )
        result_text = st.text_input(
            "Matched per-seed result JSON", value=defaults[1],
            key=f"novelty_result_{architecture}",
        )
        private_text = st.text_input(
            "Bank-private artifact root", value=defaults[2],
            key=f"novelty_private_{architecture}",
        )
    bank = st.selectbox(
        "Comparison bank", ["bank_a", "bank_b"],
        index=1 if bank_context == "bank_b" else 0,
        format_func=lambda value: value.replace("_", " ").title(),
    )
    root = find_project_root(Path(__file__))
    try:
        run_root = _path(root, run_text)
        result_path = _path(root, result_text)
        private_root = _path(root, private_text)
        target = _target(run_root, bank, architecture)
        samples = list_bank_samples(bank)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        st.error(f"Cannot load the selected comparison artifacts or sessions: {exc}")
        return
    if not samples:
        st.warning("No usable sessions are available for this bank.")
        return
    st.info(f"Enrolled target from the source run: {target}. The target cannot be changed without a matching run.")
    users = sorted({sample.user_id for sample in samples})
    if target not in users:
        st.error("The source run's enrolled target has no usable sessions in the selected bank.")
        return
    if presentation:
        seeds_text, runs_text, results_text = render_evidence_inputs(architecture)
        status = evidence_status(
            root, architecture, run_root, result_path, seeds_text, runs_text, results_text,
        )
        try:
            missing = [
                path
                for path in _comparison_artifacts(root, run_root, result_path, private_root, bank)
                if not path.is_file()
            ]
            artifact_state = "Missing" if missing else "Files present"
            artifact_detail = f"{len(missing)} required files are missing."
        except (OSError, ValueError, KeyError, TypeError) as exc:
            artifact_state = "Unavailable"
            artifact_detail = str(exc)
        strip = st.empty()
        with strip.container():
            render_evidence_strip(artifact_state, artifact_detail, status, None)

        st.markdown("**Demonstration examples**")
        st.caption(
            "Deterministically selected training sessions, not evidence of generalisation or "
            "verified attack labels. Outcomes are not guaranteed."
        )
        examples = demo_examples(samples, target)
        if examples:
            example_label = st.selectbox("Curated demonstration session", list(examples))
            if st.button("Use demonstration example"):
                example = examples[example_label]
                st.session_state[f"novelty_owner_{bank}"] = example.user_id
                st.session_state[f"novelty_session_{bank}_{example.user_id}"] = example
        else:
            st.info("No training examples are available; select a session manually below.")
    sample_user = st.selectbox(
        "Session owner", users, index=users.index(target),
        key=f"novelty_owner_{bank}",
        help="Choose the enrolled user or a different session owner; recorded legality may be unknown.",
    )
    owner_samples = [sample for sample in samples if sample.user_id == sample_user]
    session = st.selectbox(
        "Comparison session", owner_samples, key=f"novelty_session_{bank}_{sample_user}",
        format_func=lambda item: f"{item.session_id} / {item.split} / {item.event_count:,} events",
    )
    if sample_user != target:
        st.caption("This session belongs to a different user than the enrolled target.")
    if session.split.lower() == "training":
        st.warning("A training session is not held-out evaluation evidence.")
    else:
        st.caption("Source-test sessions can belong to validation or previously inspected test data.")
    condition = st.selectbox("Model condition", list(_CONDITIONS), format_func=_CONDITIONS.get)
    policy = st.selectbox("Policy condition", list(_POLICIES), format_func=_POLICIES.get)
    st.caption(
        "Each model has its own validation-calibrated threshold. Quality can route to manual "
        "review; anomaly or failed authentication can recommend additional verification."
    )
    identity = (
        str(run_root), str(result_path), str(private_root), bank, target,
        sample_user, session.session_id, session.split,
    )
    if st.button("Run / refresh novelty comparison", type="primary", use_container_width=True):
        st.session_state["novelty_active"] = identity
        st.session_state["novelty_results"] = {}
    if st.session_state.get("novelty_active") != identity:
        st.info("Run the comparison for this session and artifact selection.")
        return
    try:
        fingerprint = _fingerprint(
            _comparison_artifacts(root, run_root, result_path, private_root, bank)
        )
        results = st.session_state["novelty_results"]
        if fingerprint not in results:
            with st.spinner("Scoring the selected session with the matched bank-local artifacts..."):
                results[fingerprint] = score_matched_session(
                    project_root=root, run_root=run_root, private_root=private_root,
                    result_path=result_path, bank_name=bank, target_user_id=target,
                    sample_user_id=sample_user, session_id=session.session_id,
                    split=session.split, condition=condition, policy_variant=policy,
                )
        comparison = results[fingerprint]
        selected_result = {
            **comparison,
            **comparison["condition_comparison"][condition],
            "condition": condition,
        }
        if presentation:
            with strip.container():
                render_evidence_strip(artifact_state, artifact_detail, status, selected_result)
        _render_matched_result(selected_result, policy)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        st.error(f"Matched comparison unavailable: {exc}")
