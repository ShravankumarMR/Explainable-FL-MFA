from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from app.agents.federated_learning.biometric.inference_service import BiometricSample
from app.ui.matched_evidence_data import load_evidence
from app.ui.matched_evidence_page import _default_paths, _paths, _seeds


@dataclass(frozen=True)
class EvidenceStatus:
    seed_count: int | None
    evaluation_split: str | None
    detail: str
    split_seed: int | None = None
    identity_protocol: str | None = None


def demo_examples(samples: list[BiometricSample], target: str) -> dict[str, BiometricSample]:
    """Choose deterministic training examples without claiming their outcomes or labels."""
    training = sorted(
        (sample for sample in samples if sample.split.lower() == "training"),
        key=lambda sample: (sample.user_id, sample.session_id),
    )
    examples = {}
    enrolled = next((sample for sample in training if sample.user_id == target), None)
    other = next((sample for sample in training if sample.user_id != target), None)
    if enrolled is not None:
        examples["Enrolled owner — training example"] = enrolled
    if other is not None:
        examples["Different owner — training example"] = other
    return examples


def evidence_status(
    root: Path,
    architecture: str,
    selected_run: Path,
    selected_result: Path,
    seed_text: str,
    run_text: str,
    result_text: str,
) -> EvidenceStatus:
    try:
        seeds = _seeds(seed_text)
        runs = _paths(root, run_text)
        results = _paths(root, result_text)
        evidence = load_evidence(runs, results, seeds)
        if evidence.summary["model_type"] != architecture:
            raise ValueError("Evidence architecture does not match the selected architecture.")
        if (selected_run.resolve(), selected_result.resolve()) not in set(zip(runs, results)):
            raise ValueError("The selected source/result pair is not in this evidence set.")
        return EvidenceStatus(
            len(evidence.summary["model_seeds"]),
            str(evidence.summary["evaluation_split"]),
            "Source/result pairs, seeds, configuration and checkpoint hashes checked.",
            evidence.summary.get("split_seed"),
            evidence.summary.get("identity_protocol"),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return EvidenceStatus(None, None, str(exc))


def render_presentation_intro() -> None:
    st.subheader("Presentation mode")
    st.caption("A guided demonstration of the existing matched comparison, not a performance claim.")
    left, middle, right = st.columns(3)
    with left:
        st.markdown("#### Bank A\nLocal training and calibration")
    with middle:
        st.markdown("#### → Shared model ←\nServer aggregation")
    with right:
        st.markdown("#### Bank B\nLocal training and calibration")
    st.caption(
        "Bank updates flow to the shared model in an in-process simulation; "
        "raw mouse sessions remain bank-local."
    )
    with st.expander("Limitations", expanded=True):
        st.write(
            "Federation is a simulation, not production distributed infrastructure. "
            "Current non-target source-test identities also occur in training, so this does "
            "not establish unseen-impostor detection. Test data has previously been inspected. "
            "MFA and review are recommendations, not enforced actions."
        )


def render_evidence_inputs(architecture: str) -> tuple[str, str, str]:
    default_runs, default_results = _default_paths(architecture)
    with st.expander("Presentation evidence sources"):
        st.caption(
            "Supply a complete matched set containing the selected source/result pair. "
            "The defaults are validation-only smoke runs."
        )
        seeds = st.text_input("Presentation model seeds", value="42,43,44")
        runs = st.text_area(
            "Presentation source run directories", value=default_runs,
            key=f"presentation_runs_{architecture}",
        )
        results = st.text_area(
            "Presentation matched result JSON paths", value=default_results,
            key=f"presentation_results_{architecture}",
        )
    return seeds, runs, results


def render_evidence_strip(
    artifact_state: str,
    artifact_detail: str,
    status: EvidenceStatus,
    scored: dict[str, Any] | None,
) -> None:
    st.markdown("**Evidence strip**")
    columns = st.columns(4)
    with columns[0]:
        st.metric("Comparison artifacts", artifact_state)
        st.caption("File presence only; compatibility is checked when scoring.")
    with columns[1]:
        if scored is None:
            calibration = "Not checked"
        elif scored["confidence_calibration"] == "platt_logistic":
            calibration = "Validation / Platt"
        else:
            calibration = "Validation / identity"
        st.metric("Calibration", calibration)
        st.caption("Selected model; legacy provenance warnings still apply.")
    with columns[2]:
        st.metric("Completed seeds", str(status.seed_count) if status.seed_count is not None else "Unavailable")
        st.caption("Complete validated matched set; not a confidence interval.")
    with columns[3]:
        st.metric("Evaluation split", status.evaluation_split or "Unavailable")
        if status.seed_count is None:
            st.caption("Protocol unavailable until the evidence set is validated.")
        else:
            st.caption(
                f"Split seed: {status.split_seed if status.split_seed is not None else 'not recorded'}; "
                f"identity protocol: {status.identity_protocol or 'not recorded'}."
            )
    if artifact_state != "Files present":
        st.warning(f"Comparison artifacts: {artifact_detail}")
    if status.seed_count is None:
        st.warning(f"Evidence set unavailable: {status.detail}")
    else:
        st.caption(status.detail + " Dataset identity and exact sessions are not verified.")
