from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except Exception:
    px = None

FEATURES: tuple[str, ...] = ("n_events", "duration", "mean_speed", "total_distance")
AXIS_FEATURES: tuple[str, ...] = ("n_events", "duration", "mean_speed")
COLOR_FEATURE = "total_distance"


def _feature_source(bank_name: str, project_root: Path) -> Path:
    if bank_name in {"bank_a", "bank_b"}:
        bank_eda_path = (
            project_root
            / "outputs"
            / "eda"
            / bank_name
            / "tables"
            / "mouse_sessions_enriched.csv"
        )
        if bank_eda_path.exists():
            return bank_eda_path
        bank_summary_path = (
            project_root
            / "data"
            / "processed"
            / "mouse_dynamics"
            / "federated_data"
            / bank_name
            / "mouse_events_session_summary.csv"
        )
        if bank_summary_path.exists():
            return bank_summary_path
        raise FileNotFoundError(
            f"No bank-isolated biometric feature table found for {bank_name}"
        )
    return project_root / "notebooks" / "eda_outputs" / "tables" / "mouse_sessions_enriched.csv"


@st.cache_data(show_spinner=False)
def load_biometric_session_features(bank_name: str, project_root_str: str) -> pd.DataFrame:
    project_root = Path(project_root_str)
    source = _feature_source(bank_name, project_root)
    if not source.exists():
        raise FileNotFoundError(f"Biometric EDA table not found: {source}")
    frame = pd.read_csv(source)
    missing = [feature for feature in FEATURES if feature not in frame.columns]
    if missing:
        raise ValueError(f"EDA table is missing required biometric features: {missing}")
    frame = frame.copy()
    if bank_name in {"bank_a", "bank_b"} and "bank_name" in frame.columns:
        frame = frame[frame["bank_name"].astype(str).str.lower() == bank_name]
    for feature in FEATURES:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
    frame = frame.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=list(FEATURES))
    return frame.reset_index(drop=True)


def _label_columns(frame: pd.DataFrame) -> tuple[str, str]:
    label = "is_illegal" if "is_illegal" in frame.columns else "is_outlier"
    label_title = "Illegal session" if label == "is_illegal" else "EDA outlier"
    return label, label_title


def render_biometric_3d_page(bank_name: str, project_root: Path) -> None:
    st.markdown("### Biometric behavioral map")
    st.caption(
        "Interactive session-level view using the four features selected in the mouse-dynamics EDA. "
        "The fourth feature is encoded by marker color and size. Pick a user to isolate their sessions."
    )
    if px is None:
        st.warning("Plotly is not available, so the biometric 3D view cannot be rendered.")
        return
    try:
        frame = load_biometric_session_features(bank_name, str(project_root))
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return
    if frame.empty:
        st.warning("No biometric session features are available for this bank.")
        return

    if "user_id" in frame.columns:
        user_ids = sorted(frame["user_id"].astype(str).unique())
        selected_user = st.selectbox("User", options=["All users"] + user_ids)
        st.caption("User list is scoped to the active bank context (sidebar); switch to Global to see all users.")
        if selected_user != "All users":
            matched = frame[frame["user_id"].astype(str) == selected_user]
            if matched.empty:
                st.warning(f"No sessions found for user '{selected_user}'.")
                return
            frame = matched.reset_index(drop=True)
    else:
        st.info("Per-user filtering is unavailable for this data source.")

    if len(frame) <= 100:
        max_points = len(frame)
    else:
        max_points = st.slider(
            "Visible sessions",
            min_value=100,
            max_value=min(1600, len(frame)),
            value=min(600, len(frame)),
            step=100,
        )
    view = frame.head(max_points).copy()
    label_column, label_title = _label_columns(view)
    view["session_label"] = view.get("session_id", pd.Series(range(len(view)))).astype(str)
    view[label_title] = view[label_column].map(lambda value: "Yes" if bool(value) else "No")

    figure = px.scatter_3d(
        view,
        x="n_events",
        y="duration",
        z="mean_speed",
        color="total_distance",
        size="total_distance",
        hover_name="session_label",
        hover_data=[
            column
            for column in ("user_id", "split", "is_illegal", "is_outlier")
            if column in view.columns
        ],
        color_continuous_scale=["#9fb3c8", "#2b6ca3", "#b51f2b"],
        size_max=18,
        opacity=0.78,
        labels={
            "n_events": "Events per session",
            "duration": "Duration (seconds)",
            "mean_speed": "Mean speed (px/s)",
            "total_distance": "Total distance (pixels)",
        },
        title="Mouse-dynamics session feature space",
    )
    figure.update_layout(
        height=680,
        margin=dict(l=0, r=0, t=48, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=True, gridcolor="#d8e0e8"),
            yaxis=dict(showgrid=True, gridcolor="#d8e0e8"),
            zaxis=dict(showgrid=True, gridcolor="#d8e0e8"),
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.15)),
        ),
        font=dict(family="IBM Plex Sans, sans-serif", color="#071b36"),
    )
    st.plotly_chart(figure, use_container_width=True)

    metric_cols = st.columns(4)
    for column, feature in zip(metric_cols, FEATURES):
        with column:
            st.metric(feature.replace("_", " ").title(), f"{view[feature].median():,.1f}", "median")
    with st.expander("Feature mapping and sample rows"):
        st.write({"axes": list(AXIS_FEATURES), "color_and_size": COLOR_FEATURE, "label": label_title})
        st.dataframe(view.head(20), use_container_width=True, hide_index=True)
