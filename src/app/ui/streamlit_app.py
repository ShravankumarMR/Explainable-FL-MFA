from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
except Exception:
    go = None

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from app.ui import dashboard_data
from app.ui.biometric_fl_page import render_biometric_testing_page
from app.ui.graph_explorer import render_graph_explorer_page


st.set_page_config(
    page_title="Explainable-FL-MFA Dashboard",
    page_icon="EA",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _apply_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
                    --bg: #f4f7f8;
          --ink: #0f172a;
          --muted: #475569;
          --card: #ffffff;
          --line: #dbe4ee;
          --accent: #0f766e;
          --accent-soft: #d7f3ef;
                    --accent-strong: #115e59;
                    --panel: rgba(255, 255, 255, 0.82);
                    --panel-strong: rgba(255, 255, 255, 0.92);
          --warn: #9a3412;
          --warn-soft: #ffedd5;
                    --shadow: 0 14px 38px rgba(15, 23, 42, 0.08);
        }

        html, body, [class*="css"], .stApp {
          font-family: 'IBM Plex Sans', sans-serif;
          background: radial-gradient(1200px 600px at 85% -10%, #d8eefe 10%, rgba(255,255,255,0) 50%),
                      radial-gradient(1000px 500px at -5% -5%, #d4f2ec 5%, rgba(255,255,255,0) 45%),
                      var(--bg);
          color: var(--ink);
        }

        h1, h2, h3, h4 {
          font-family: 'Space Grotesk', sans-serif;
          letter-spacing: -0.01em;
        }

                [data-testid="stAppViewContainer"] > .main {
                    background: transparent;
                }

                .block-container {
                    padding-top: 2.2rem;
                    padding-bottom: 2rem;
                }

                [data-testid="stSidebar"] {
                    background: linear-gradient(180deg, rgba(15, 118, 110, 0.08), rgba(255, 255, 255, 0.98) 22%);
                    border-right: 1px solid rgba(15, 23, 42, 0.08);
                }

                [data-testid="stSidebar"] > div:first-child {
                    backdrop-filter: blur(8px);
                }

                .sidebar-panel {
                    background: var(--panel-strong);
                    border: 1px solid rgba(15, 23, 42, 0.08);
                    border-radius: 18px;
                    padding: 16px 16px 14px 16px;
                    margin-bottom: 14px;
                    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.06);
                }

                .sidebar-kicker {
                    color: var(--accent-strong);
                    text-transform: uppercase;
                    letter-spacing: 0.08em;
                    font-size: 0.73rem;
                    font-weight: 700;
                    margin-bottom: 8px;
                }

                .sidebar-title {
                    font-family: 'Space Grotesk', sans-serif;
                    color: var(--ink);
                    font-size: 1.1rem;
                    font-weight: 700;
                    margin: 0 0 6px 0;
                }

                .sidebar-copy {
                    color: var(--muted);
                    font-size: 0.9rem;
                    line-height: 1.45;
                    margin: 0;
                }

                .sidebar-bank-chip {
                    display: inline-flex;
                    align-items: center;
                    gap: 0.4rem;
                    margin-top: 10px;
                    padding: 6px 12px;
                    border-radius: 999px;
                    background: linear-gradient(135deg, var(--accent-soft), rgba(255,255,255,0.92));
                    color: var(--accent-strong);
                    font-weight: 700;
                    font-size: 0.82rem;
                }

                [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
                    color: var(--muted);
                }

                [data-testid="stRadio"] label,
                [data-testid="stSelectbox"] label {
                    font-weight: 600;
                    color: var(--ink);
                }

                [data-baseweb="tab-list"] {
                    gap: 0.5rem;
                    background: rgba(255, 255, 255, 0.72);
                    border: 1px solid rgba(15, 23, 42, 0.07);
                    border-radius: 16px;
                    padding: 0.45rem;
                    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05);
                }

                button[data-baseweb="tab"] {
                    height: 2.65rem;
                    border-radius: 12px;
                    color: var(--muted);
                    font-weight: 600;
                    background: transparent;
                    transition: all 0.18s ease;
                }

                button[data-baseweb="tab"][aria-selected="true"] {
                    background: linear-gradient(135deg, var(--accent), var(--accent-strong));
                    color: white;
                    box-shadow: 0 8px 20px rgba(15, 118, 110, 0.22);
                }

                button[data-baseweb="tab"]:hover {
                    background: rgba(15, 118, 110, 0.08);
                    color: var(--ink);
                }

                .page-header {
                    position: relative;
                    overflow: hidden;
                    background: linear-gradient(145deg, rgba(255,255,255,0.9), rgba(255,255,255,0.72));
                    border: 1px solid rgba(15, 23, 42, 0.08);
                    border-radius: 24px;
                    padding: 24px 26px 20px 26px;
                    margin-bottom: 1.2rem;
                    box-shadow: var(--shadow);
                }

                .page-header::after {
                    content: "";
                    position: absolute;
                    inset: auto -10% -45% auto;
                    width: 220px;
                    height: 220px;
                    border-radius: 999px;
                    background: radial-gradient(circle, rgba(15, 118, 110, 0.18), rgba(15, 118, 110, 0));
                }

                .page-kicker {
                    color: var(--accent-strong);
                    font-size: 0.78rem;
                    font-weight: 700;
                    letter-spacing: 0.08em;
                    text-transform: uppercase;
                    margin-bottom: 10px;
                }

                .page-title {
                    font-family: 'Space Grotesk', sans-serif;
                    color: var(--ink);
                    font-size: 2rem;
                    line-height: 1.05;
                    margin: 0 0 8px 0;
                }

                .page-caption {
                    max-width: 860px;
                    color: var(--muted);
                    font-size: 1rem;
                    line-height: 1.6;
                    margin: 0;
                }

                .section-heading {
                    display: flex;
                    align-items: center;
                    justify-content: space-between;
                    gap: 1rem;
                    margin: 1.2rem 0 0.8rem 0;
                    padding-bottom: 0.6rem;
                    border-bottom: 1px solid rgba(15, 23, 42, 0.08);
                }

                .section-title {
                    font-family: 'Space Grotesk', sans-serif;
                    font-size: 1.12rem;
                    color: var(--ink);
                    margin: 0;
                }

                .section-caption {
                    color: var(--muted);
                    font-size: 0.92rem;
                    margin: 0.25rem 0 0 0;
                }

        .dashboard-card {
                    background: linear-gradient(180deg, rgba(255,255,255,0.98), rgba(255,255,255,0.9));
                    border: 1px solid var(--line);
                    border-radius: 18px;
                    padding: 16px 18px;
                    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
                    min-height: 132px;
                    transition: transform 0.16s ease, box-shadow 0.16s ease;
                }

                .dashboard-card:hover {
                    transform: translateY(-1px);
                    box-shadow: 0 14px 30px rgba(15, 23, 42, 0.08);
                }

                .metric-title {
                    color: var(--muted);
                    font-size: 0.75rem;
                    font-weight: 700;
                    letter-spacing: 0.08em;
                    text-transform: uppercase;
                    margin: 0 0 10px 0;
                }

                .metric-value {
                    color: var(--ink);
                    font-family: 'Space Grotesk', sans-serif;
                    font-size: 1.75rem;
                    line-height: 1.05;
                    margin: 0;
                }

                .metric-subtitle {
                    color: var(--muted);
                    font-size: 0.9rem;
                    line-height: 1.45;
                    margin: 10px 0 0 0;
        }

        .muted {
          color: var(--muted);
          font-size: 0.92rem;
        }

        .status-ok {
          background: var(--accent-soft);
          color: var(--accent);
          border-radius: 999px;
          padding: 3px 10px;
          font-weight: 600;
          font-size: 0.8rem;
          display: inline-block;
        }

        .status-warn {
          background: var(--warn-soft);
          color: var(--warn);
          border-radius: 999px;
          padding: 3px 10px;
          font-weight: 600;
          font-size: 0.8rem;
          display: inline-block;
        }

                .status-ok::before,
                .status-warn::before {
                    content: "";
                    display: inline-block;
                    width: 7px;
                    height: 7px;
                    border-radius: 999px;
                    margin-right: 7px;
                    vertical-align: middle;
                }

                .status-ok::before {
                    background: var(--accent);
                }

                .status-warn::before {
                    background: var(--warn);
                }

                .inline-meta {
                    display: inline-flex;
                    align-items: center;
                    gap: 0.45rem;
                    padding: 6px 12px;
                    border-radius: 999px;
                    border: 1px solid rgba(15, 118, 110, 0.12);
                    background: rgba(255, 255, 255, 0.78);
                    color: var(--accent-strong);
                    font-size: 0.82rem;
                    font-weight: 600;
                    margin-top: 0.25rem;
                }

                .table-block {
                    background: var(--panel);
                    border: 1px solid rgba(15, 23, 42, 0.08);
                    border-radius: 18px;
                    padding: 14px;
                    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.04);
                    margin-bottom: 1rem;
                }

                [data-testid="stDataFrame"] {
                    border: 1px solid rgba(15, 23, 42, 0.08);
                    border-radius: 14px;
                    overflow: hidden;
                }

                [data-testid="stAlert"] {
                    border-radius: 16px;
                    border: 1px solid rgba(15, 23, 42, 0.08);
                    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.04);
                }

                [data-baseweb="select"] > div,
                [data-baseweb="input"] > div {
                    border-radius: 12px;
                }

                .stTextArea textarea {
                    border-radius: 14px;
                    border: 1px solid rgba(15, 23, 42, 0.08);
                    background: rgba(255, 255, 255, 0.92);
                }

        @media (max-width: 900px) {
          .dashboard-card {
            padding: 10px 12px;
            border-radius: 12px;
          }

                    .page-header {
                        padding: 18px;
                        border-radius: 18px;
                    }

                    .page-title {
                        font-size: 1.55rem;
                    }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _sample_csv(path: str, rows: int = 500) -> pd.DataFrame | None:
    return dashboard_data.sample_csv(Path(path), rows=rows)


@st.cache_data(show_spinner=False)
def _json_payload(kind: str, bank_name: str, dataset: str = "") -> dict[str, Any] | None:
    if kind == "federated":
        return dashboard_data.load_federated_metrics(bank_name=bank_name, dataset=dataset or "ieee_cis")
    if kind == "temporal":
        return dashboard_data.load_temporal_metrics(bank_name=bank_name, dataset=dataset)
    if kind == "shap":
        return dashboard_data.load_shap_summary(bank_name=bank_name)
    return None


@st.cache_data(show_spinner=False)
def _checkpoint_manifest(bank_name: str, model_family: str = "") -> list[dict[str, Any]]:
    files = dashboard_data.mouse_checkpoint_files(bank_name=bank_name, model_family=model_family or None)
    rows: list[dict[str, Any]] = []
    for file_path in files:
        rows.append(
            {
                "file": file_path.name,
                "size_mb": round(file_path.stat().st_size / (1024 * 1024), 2),
                "updated": file_path.stat().st_mtime,
            }
        )
    return rows


@st.cache_data(show_spinner=False)
def _mouse_metrics_manifest(bank_name: str, model_family: str = "") -> list[dict[str, Any]]:
    files = dashboard_data.mouse_metric_files(bank_name=bank_name, model_family=model_family or None)
    rows: list[dict[str, Any]] = []
    for file_path in files:
        payload = dashboard_data.safe_json(file_path)
        final_metrics = payload.get("final", {}) if isinstance(payload, dict) else {}
        rows.append(
            {
                "file": file_path.name,
                "size_mb": round(file_path.stat().st_size / (1024 * 1024), 2),
                "updated": file_path.stat().st_mtime,
                "model_type": payload.get("model_type", "N/A") if isinstance(payload, dict) else "N/A",
                "user_id": payload.get("target_user_id", "N/A") if isinstance(payload, dict) else "N/A",
                "val_loss": float(final_metrics.get("loss", 0.0)),
                "val_accuracy": float(final_metrics.get("accuracy", 0.0)),
                "val_precision": float(final_metrics.get("precision", 0.0)),
                "val_recall": float(final_metrics.get("recall", 0.0)),
                "val_f1": float(final_metrics.get("f1", 0.0)),
                "val_eer": float(final_metrics.get("eer", 0.0)),
            }
        )
    return rows


def _metric_card(title: str, value: str, subtitle: str = "") -> None:
    subtitle_block = f'<p class="metric-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        (
            '<div class="dashboard-card">'
            f'<p class="metric-title">{title}</p>'
            f'<p class="metric-value">{value}</p>'
            f'{subtitle_block}'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_page_header(title: str, caption: str, kicker: str) -> None:
    st.markdown(
        (
            '<div class="page-header">'
            f'<div class="page-kicker">{kicker}</div>'
            f'<h1 class="page-title">{title}</h1>'
            f'<p class="page-caption">{caption}</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, caption: str = "") -> None:
    caption_block = f'<p class="section-caption">{caption}</p>' if caption else ""
    st.markdown(
        (
            '<div class="section-heading">'
            '<div>'
            f'<h2 class="section-title">{title}</h2>'
            f'{caption_block}'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_active_bank_badge(bank_name: str) -> None:
    st.markdown(
        f'<div class="inline-meta">Active bank: {dashboard_data.bank_label(bank_name)}</div>',
        unsafe_allow_html=True,
    )


def _render_validation_metrics_row(final_metrics: dict[str, Any]) -> None:
    metric_specs = [
        ("Val Loss", "loss"),
        ("Val Acc", "accuracy"),
        ("Val Precision", "precision"),
        ("Val Recall", "recall"),
        ("Val F1", "f1"),
        ("Val EER", "eer"),
    ]
    cols = st.columns(len(metric_specs))
    for col, (label, key) in zip(cols, metric_specs):
        with col:
            _metric_card(label, f"{float(final_metrics.get(key, 0.0)):.4f}")


def _render_dataframe_block(dataframe: pd.DataFrame, title: str | None = None) -> None:
    st.markdown('<div class="table-block">', unsafe_allow_html=True)
    if title:
        st.markdown(f"#### {title}")
    st.dataframe(dataframe, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)


def _human_status(exists: bool) -> str:
    if exists:
        return '<span class="status-ok">AVAILABLE</span>'
    return '<span class="status-warn">NOT AVAILABLE</span>'


def _is_bank_split_view(dataset_name: str, bank_name: str) -> bool:
    return dashboard_data.normalize_bank_name(bank_name) != "global" and dataset_name != "Mouse Dynamics"


def render_overview_page(bank_name: str) -> None:
    _render_page_header(
        title="Explainable-FL-MFA Executive Dashboard",
        caption=(
            f"Professional overview of data engineering outputs and model-training metrics for "
            f"{dashboard_data.bank_label(bank_name)}."
        ),
        kicker="Platform Overview",
    )
    _render_active_bank_badge(bank_name)

    top_cols = st.columns(3)
    for idx, dataset_name in enumerate(dashboard_data.DATASETS.keys()):
        assets = dashboard_data.dataset_assets_for_bank(dataset_name, bank_name)
        primary_exists = bool(assets.primary_processed_file and assets.primary_processed_file.exists())
        count_label = "Bank files" if _is_bank_split_view(dataset_name, bank_name) else "EDA tables"
        with top_cols[idx]:
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            st.markdown(f"### {dataset_name}")
            st.markdown(_human_status(primary_exists), unsafe_allow_html=True)
            table_hits = sum(1 for path in assets.eda_tables if path.exists())
            st.markdown(f'<p class="muted">{count_label}: {table_hits}/{len(assets.eda_tables)}</p>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            _render_section_header("Training Artifact Health", "Artifact readiness across the active bank context.")
    artifact_cols = st.columns(3)

    with artifact_cols[0]:
        fed_exists = _json_payload("federated", bank_name, dataset="ieee_cis") is not None
        _metric_card("Federated Metrics", "Ready" if fed_exists else "Missing", "IEEE-CIS federated rounds and final metrics")

    with artifact_cols[1]:
        gnn_exists = _json_payload("temporal", bank_name, dataset="ieee_cis") is not None
        _metric_card("Temporal GNN Metrics", "Ready" if gnn_exists else "Missing", "IEEE-CIS epoch metrics")

    with artifact_cols[2]:
        mouse_models = dashboard_data.mouse_checkpoint_files(bank_name=bank_name)
        _metric_card("Mouse Checkpoints", str(len(mouse_models)), "Per-user model artifacts in artifacts/mouse_authentication")

    st.info("Navigate to Data Engineering and Training Metrics pages from the sidebar for full drill-down.")


def _render_dataset_tab(dataset_name: str, bank_name: str) -> None:
    assets = dashboard_data.dataset_assets_for_bank(dataset_name, bank_name)
    is_bank_split_view = _is_bank_split_view(dataset_name, bank_name)
    files_label = "Bank Files" if is_bank_split_view else "EDA Tables"
    files_subtitle = "Bank-specific processed files" if is_bank_split_view else "Curated analysis tables"
    section_title = "Bank Files" if is_bank_split_view else "Data Engineering Outputs"
    summary_title = "Bank Split Summary" if is_bank_split_view else "EDA Summary"
    summary_label = f"{assets.name} bank split summary" if is_bank_split_view else f"{assets.name} EDA summary"
    summary_missing = (
        "Bank split summary is not available for this dataset and bank."
        if is_bank_split_view
        else "EDA summary report is not available for this dataset."
    )
    _render_section_header(assets.name, f"Selected bank: {dashboard_data.bank_label(bank_name)}")

    stats_col_1, stats_col_2, stats_col_3 = st.columns(3)
    primary = assets.primary_processed_file
    row_count = dashboard_data.approximate_row_count(primary) if primary else None

    with stats_col_1:
        _metric_card("Processed File", primary.name if primary and primary.exists() else "Not found")
    with stats_col_2:
        _metric_card("Approx Rows", f"{row_count:,}" if row_count is not None else "N/A")
    with stats_col_3:
        _metric_card(
            files_label,
            f"{sum(1 for p in assets.eda_tables if p.exists())}/{len(assets.eda_tables)}",
            files_subtitle,
        )

    if primary and primary.exists():
        df = _sample_csv(str(primary), rows=300)
        if df is not None:
            _render_section_header("Sample Preview", "First 300 rows maximum from the primary processed file.")
            _render_dataframe_block(df)

    _render_section_header(section_title)
    for table_path in assets.eda_tables:
        if not table_path.exists():
            st.markdown(f"#### {table_path.name}")
            st.warning("Table file is not available.")
            continue
        table_df = _sample_csv(str(table_path), rows=300)
        if table_df is None:
            st.markdown(f"#### {table_path.name}")
            st.warning("Unable to read this table.")
            continue
        _render_dataframe_block(table_df, title=table_path.name)

    _render_section_header(summary_title)
    if not assets.eda_summary_report.exists():
        st.warning(summary_missing)
    else:
        try:
            report_text = assets.eda_summary_report.read_text(encoding="utf-8")
            st.text_area(
                label=summary_label,
                value=report_text,
                height=280,
                disabled=True,
            )
        except Exception as exc:
            st.error(f"Unable to read EDA summary report: {exc}")


def render_data_engineering_page(bank_name: str) -> None:
    _render_page_header(
        title="Section 1: Data Engineering Output",
        caption=(
            f"All 3 data and learning tracks with curated engineered-data outputs for "
            f"{dashboard_data.bank_label(bank_name)}."
        ),
        kicker="Data Engineering",
    )
    _render_active_bank_badge(bank_name)

    tabs = st.tabs(list(dashboard_data.DATASETS.keys()))
    for tab, dataset_name in zip(tabs, dashboard_data.DATASETS.keys()):
        with tab:
            _render_dataset_tab(dataset_name, bank_name)


def _frame_from_pairs(pairs: list[list[float]] | list[tuple[float, float]], x_name: str, y_name: str) -> pd.DataFrame:
    frame = pd.DataFrame(pairs, columns=[x_name, y_name])
    return frame


@st.cache_data(show_spinner=False)
def _load_federated_run_summary(path: str) -> dict[str, Any] | None:
    return dashboard_data.safe_json(Path(path))


def _discover_federated_run_summaries() -> dict[str, Path]:
    outputs_root = PROJECT_ROOT / "outputs"
    summaries: dict[str, Path] = {}
    if not outputs_root.exists():
        return summaries
    for summary_path in sorted(outputs_root.glob("**/federated_run_summary.json")):
        run_label = str(summary_path.parent.relative_to(outputs_root)).replace("\\", "/")
        summaries[run_label] = summary_path
    return summaries


def _load_round_bank_artifacts(run_root: Path, round_id: int, bank_name: str) -> dict[str, Any]:
    bank_dir = run_root / f"round_{round_id}" / bank_name
    artifacts: dict[str, Any] = {}
    for artifact_name in ("threshold", "diagnostics"):
        artifact_path = bank_dir / f"{artifact_name}.json"
        if artifact_path.exists():
            try:
                artifacts[artifact_name] = json.loads(artifact_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                artifacts[artifact_name] = None
        else:
            artifacts[artifact_name] = None
    return artifacts


def _trend_color(delta: float, eps: float = 1e-9) -> str:
    if delta > eps:
        return "#16a34a"
    if delta < -eps:
        return "#dc2626"
    return "#6b7280"


def _trend_label(delta: float, eps: float = 1e-9) -> str:
    if delta > eps:
        return "Improvement"
    if delta < -eps:
        return "Degradation"
    return "Stable"


def _extract_global_round_df(payload: dict[str, Any], run_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for round_payload in payload.get("rounds", []):
        global_metrics = round_payload.get("global", {})
        rows.append(
            {
                "run": run_label,
                "round": int(round_payload.get("round", 0)),
                "weighted_accuracy": float(global_metrics.get("weighted_accuracy", 0.0)),
                "weighted_f1": float(global_metrics.get("weighted_f1", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def _extract_client_round_df(payload: dict[str, Any], run_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for round_payload in payload.get("rounds", []):
        round_id = int(round_payload.get("round", 0))
        banks_payload = round_payload.get("banks", {})
        for bank_name, bank_metrics in banks_payload.items():
            test_metrics = bank_metrics.get("test_global_model", {})
            rows.append(
                {
                    "run": run_label,
                    "round": round_id,
                    "client": bank_name,
                    "roc_auc": float(test_metrics.get("roc_auc", 0.0)),
                    "eer": float(test_metrics.get("eer", 0.0)),
                }
            )
    return pd.DataFrame(rows)


def _extract_local_global_comparison_df(payload: dict[str, Any], run_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for round_payload in payload.get("rounds", []):
        round_id = int(round_payload.get("round", 0))
        global_metrics = round_payload.get("global", {})
        for bank_name, bank_metrics in round_payload.get("banks", {}).items():
            train_metrics = bank_metrics.get("train_global_model", {})
            validation_metrics = bank_metrics.get("validation", {})
            test_metrics = bank_metrics.get("test_global_model", {})
            rows.append(
                {
                    "run": run_label,
                    "round": round_id,
                    "bank": bank_name,
                    "local_train_f1": float(train_metrics.get("f1", 0.0)),
                    "local_validation_f1": float(validation_metrics.get("f1", 0.0)),
                    "local_test_f1": float(test_metrics.get("f1", 0.0)),
                    "local_train_accuracy": float(train_metrics.get("accuracy", 0.0)),
                    "local_validation_accuracy": float(validation_metrics.get("accuracy", 0.0)),
                    "local_test_accuracy": float(test_metrics.get("accuracy", 0.0)),
                    "local_test_roc_auc": float(test_metrics.get("roc_auc", 0.0)),
                    "global_weighted_f1": float(global_metrics.get("weighted_f1", 0.0)),
                    "global_weighted_accuracy": float(global_metrics.get("weighted_accuracy", 0.0)),
                }
            )
    return pd.DataFrame(rows)


def _extract_security_round_df(payload: dict[str, Any], run_label: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for round_payload in payload.get("rounds", []):
        round_id = int(round_payload.get("round", 0))
        global_metrics = round_payload.get("global", {})
        security_events = global_metrics.get("security_events", [])
        rejected_count = sum(1 for event in security_events if event.get("rejected"))
        rows.append(
            {
                "run": run_label,
                "round": round_id,
                "security_events": int(len(security_events)),
                "rejected_updates": int(rejected_count),
            }
        )
    return pd.DataFrame(rows)


def _best_roc_auc_by_client(client_df: pd.DataFrame) -> dict[str, float]:
    if client_df.empty:
        return {}
    result: dict[str, float] = {}
    for client_name, group in client_df.groupby("client"):
        result[client_name] = float(group["roc_auc"].max())
    return result


def _final_round_value(frame: pd.DataFrame, metric: str) -> float:
    if frame.empty:
        return 0.0
    final_idx = frame["round"].idxmax()
    return float(frame.loc[final_idx, metric])


def _render_plotly_line(frame: pd.DataFrame, x_col: str, y_col: str, title: str, color: str | None = None) -> None:
    if go is None:
        st.line_chart(frame.set_index(x_col)[[y_col]])
        return
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame[x_col],
            y=frame[y_col],
            mode="lines+markers",
            line={"width": 3, "color": color or "#0f766e"},
            marker={"size": 8},
            name=y_col,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Round",
        yaxis_title=y_col,
        hovermode="x unified",
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_federated_security_dashboard() -> None:
    _render_page_header(
        title="Federated Learning + Security Monitoring Dashboard",
        caption=(
            "Interactive view of training progression across federated rounds, client-level behavior, "
            "and security defense effects."
        ),
        kicker="Federated Monitoring",
    )

    available_runs = _discover_federated_run_summaries()
    if not available_runs:
        st.error("No federated run summary files were found under outputs/.")
        st.info("Expected at least one outputs/**/federated_run_summary.json file.")
        return

    run_labels = list(available_runs.keys())
    default_primary = "federated_learning_security_3rounds"
    if default_primary not in available_runs:
        default_primary = run_labels[0]
    compare_options = ["None", *run_labels]
    default_compare = "federated_learning_baseline" if "federated_learning_baseline" in available_runs else "None"

    _render_section_header("Run Selection", "Choose the FL run to inspect and optionally compare.")
    selector_cols = st.columns(2)
    with selector_cols[0]:
        primary_label = st.selectbox(
            "Primary run",
            options=run_labels,
            index=run_labels.index(default_primary),
        )
    with selector_cols[1]:
        compare_label = st.selectbox(
            "Comparison run",
            options=compare_options,
            index=compare_options.index(default_compare),
        )

    primary_path = available_runs[primary_label]
    primary_payload = _load_federated_run_summary(str(primary_path))
    if primary_payload is None:
        st.error(f"Unable to load the selected run summary: {primary_label}")
        return

    compare_payload = None
    if compare_label != "None":
        compare_payload = _load_federated_run_summary(str(available_runs[compare_label]))
        if compare_payload is None:
            st.warning(f"Unable to load comparison run summary: {compare_label}")

    global_df = _extract_global_round_df(primary_payload, primary_label)
    client_df = _extract_client_round_df(primary_payload, primary_label)
    local_global_df = _extract_local_global_comparison_df(primary_payload, primary_label)
    security_df = _extract_security_round_df(primary_payload, primary_label)

    _render_section_header("Top KPIs", "Snapshot from the currently active run view.")
    kpi_cols = st.columns(4)
    final_acc = _final_round_value(global_df, "weighted_accuracy")
    best_roc = _best_roc_auc_by_client(client_df)
    total_security_events = int(security_df["security_events"].sum()) if not security_df.empty else 0

    with kpi_cols[0]:
        st.metric("Final Accuracy", f"{final_acc:.4f}")
    with kpi_cols[1]:
        st.metric("Best ROC-AUC (Bank A)", f"{best_roc.get('bank_a', 0.0):.4f}")
    with kpi_cols[2]:
        st.metric("Best ROC-AUC (Bank B)", f"{best_roc.get('bank_b', 0.0):.4f}")
    with kpi_cols[3]:
        st.metric("Total Security Events", f"{total_security_events}")

    _render_section_header(
        "Local vs Global View",
        "Expose bank-local split metrics next to the round-global aggregate for each FL round.",
    )
    if local_global_df.empty:
        st.info("No bank-level local/global metrics were found in this run summary.")
    else:
        selected_bank = st.selectbox(
            "Bank",
            options=sorted(local_global_df["bank"].unique().tolist()),
            key="federated_local_global_bank",
        )
        bank_df = local_global_df.loc[local_global_df["bank"] == selected_bank].sort_values("round")

        metric_cols = st.columns(2)
        with metric_cols[0]:
            st.markdown("F1 trajectory")
            if go is None:
                st.line_chart(
                    bank_df.set_index("round")[["local_train_f1", "local_validation_f1", "local_test_f1", "global_weighted_f1"]]
                )
            else:
                f1_fig = go.Figure()
                for column_name, label, color, dash in (
                    ("local_train_f1", "Local train F1", "#0f766e", "solid"),
                    ("local_validation_f1", "Local validation F1", "#0284c7", "solid"),
                    ("local_test_f1", "Local test F1", "#1d4ed8", "solid"),
                    ("global_weighted_f1", "Global weighted F1", "#334155", "dot"),
                ):
                    f1_fig.add_trace(
                        go.Scatter(
                            x=bank_df["round"],
                            y=bank_df[column_name],
                            mode="lines+markers",
                            name=label,
                            line={"width": 3, "color": color, "dash": dash},
                            marker={"size": 8},
                        )
                    )
                f1_fig.update_layout(
                    xaxis_title="Round",
                    yaxis_title="F1",
                    hovermode="x unified",
                    margin={"l": 10, "r": 10, "t": 10, "b": 10},
                )
                st.plotly_chart(f1_fig, use_container_width=True)
        with metric_cols[1]:
            st.markdown("Accuracy trajectory")
            if go is None:
                st.line_chart(
                    bank_df.set_index("round")[[
                        "local_train_accuracy",
                        "local_validation_accuracy",
                        "local_test_accuracy",
                        "global_weighted_accuracy",
                    ]]
                )
            else:
                acc_fig = go.Figure()
                for column_name, label, color, dash in (
                    ("local_train_accuracy", "Local train accuracy", "#0f766e", "solid"),
                    ("local_validation_accuracy", "Local validation accuracy", "#0284c7", "solid"),
                    ("local_test_accuracy", "Local test accuracy", "#1d4ed8", "solid"),
                    ("global_weighted_accuracy", "Global weighted accuracy", "#7c3aed", "dot"),
                ):
                    acc_fig.add_trace(
                        go.Scatter(
                            x=bank_df["round"],
                            y=bank_df[column_name],
                            mode="lines+markers",
                            name=label,
                            line={"width": 3, "color": color, "dash": dash},
                            marker={"size": 8},
                        )
                    )
                acc_fig.update_layout(
                    xaxis_title="Round",
                    yaxis_title="Accuracy",
                    hovermode="x unified",
                    margin={"l": 10, "r": 10, "t": 10, "b": 10},
                )
                st.plotly_chart(acc_fig, use_container_width=True)

        st.markdown("Per-round bank snapshot")
        st.dataframe(
            bank_df[[
                "round",
                "local_train_f1",
                "local_validation_f1",
                "local_test_f1",
                "local_test_roc_auc",
                "global_weighted_f1",
                "global_weighted_accuracy",
            ]],
            use_container_width=True,
            hide_index=True,
        )

        selected_round = int(
            st.selectbox(
                "Diagnostics round",
                options=bank_df["round"].tolist(),
                key="federated_local_global_round",
            )
        )
        artifacts = _load_round_bank_artifacts(primary_path.parent, selected_round, selected_bank)
        artifact_cols = st.columns(2)
        with artifact_cols[0]:
            st.markdown("Threshold")
            if artifacts["threshold"] is None:
                st.info("No threshold artifact found for this round and bank.")
            else:
                st.json(artifacts["threshold"])
        with artifact_cols[1]:
            st.markdown("Diagnostics")
            if artifacts["diagnostics"] is None:
                st.info("No diagnostics artifact found for this round and bank.")
            else:
                st.json(artifacts["diagnostics"])

    _render_section_header(
        "Federated Training Timeline",
        "Track global weighted_accuracy and weighted_f1 dynamics over rounds.",
    )
    col_a, col_b = st.columns(2)
    with col_a:
        show_acc = st.checkbox("Show weighted_accuracy", value=True)
    with col_b:
        show_f1 = st.checkbox("Show weighted_f1", value=True)

    if not show_acc and not show_f1:
        st.info("Enable at least one metric to render the timeline chart.")
    else:
        if go is None:
            selected_columns = []
            if show_acc:
                selected_columns.append("weighted_accuracy")
            if show_f1:
                selected_columns.append("weighted_f1")
            st.line_chart(global_df.set_index("round")[selected_columns])
        else:
            fig = go.Figure()
            if show_acc:
                acc_delta = float(global_df["weighted_accuracy"].iloc[-1] - global_df["weighted_accuracy"].iloc[0])
                fig.add_trace(
                    go.Scatter(
                        x=global_df["round"],
                        y=global_df["weighted_accuracy"],
                        mode="lines+markers",
                        name="weighted_accuracy",
                        line={"width": 3, "color": _trend_color(acc_delta)},
                        marker={"size": 8},
                    )
                )
            if show_f1:
                f1_delta = float(global_df["weighted_f1"].iloc[-1] - global_df["weighted_f1"].iloc[0])
                fig.add_trace(
                    go.Scatter(
                        x=global_df["round"],
                        y=global_df["weighted_f1"],
                        mode="lines+markers",
                        name="weighted_f1",
                        line={"width": 3, "color": _trend_color(f1_delta)},
                        marker={"size": 8},
                    )
                )
            fig.update_layout(
                xaxis_title="Round",
                yaxis_title="Metric Value",
                hovermode="x unified",
                margin={"l": 10, "r": 10, "t": 10, "b": 10},
            )
            st.plotly_chart(fig, use_container_width=True)

    _render_section_header(
        "Client-wise Performance Comparison",
        "ROC-AUC and EER trajectories to expose client divergence over rounds.",
    )
    if client_df.empty:
        st.warning("Client-level metrics are unavailable in this run summary.")
    else:
        client_cols = st.columns(2)
        with client_cols[0]:
            if go is None:
                roc_df = client_df.pivot(index="round", columns="client", values="roc_auc")
                st.line_chart(roc_df)
            else:
                roc_fig = go.Figure()
                for client_name, group in client_df.groupby("client"):
                    roc_fig.add_trace(
                        go.Scatter(
                            x=group["round"],
                            y=group["roc_auc"],
                            mode="lines+markers",
                            name=f"{client_name} ROC-AUC",
                            line={"width": 3},
                            marker={"size": 8},
                        )
                    )
                divergence = (
                    client_df.pivot(index="round", columns="client", values="roc_auc")
                    .assign(divergence=lambda d: (d.max(axis=1) - d.min(axis=1)).abs())
                )
                roc_fig.add_trace(
                    go.Scatter(
                        x=divergence.index,
                        y=divergence["divergence"],
                        mode="lines",
                        name="ROC-AUC divergence |max-min|",
                        line={"dash": "dot", "color": "#111827", "width": 2},
                        yaxis="y2",
                    )
                )
                roc_fig.update_layout(
                    title="ROC-AUC per Client",
                    xaxis_title="Round",
                    yaxis_title="ROC-AUC",
                    yaxis2={"title": "Divergence", "overlaying": "y", "side": "right", "showgrid": False},
                    hovermode="x unified",
                    margin={"l": 10, "r": 10, "t": 60, "b": 10},
                )
                st.plotly_chart(roc_fig, use_container_width=True)

        with client_cols[1]:
            if go is None:
                eer_df = client_df.pivot(index="round", columns="client", values="eer")
                st.line_chart(eer_df)
                st.caption("EER lower is better.")
            else:
                eer_fig = go.Figure()
                for client_name, group in client_df.groupby("client"):
                    eer_fig.add_trace(
                        go.Scatter(
                            x=group["round"],
                            y=group["eer"],
                            mode="lines+markers",
                            name=f"{client_name} EER",
                            line={"width": 3},
                            marker={"size": 8},
                        )
                    )
                eer_fig.update_layout(
                    title="EER per Client (Lower is Better)",
                    xaxis_title="Round",
                    yaxis_title="EER (Lower Better)",
                    yaxis={"autorange": "reversed"},
                    hovermode="x unified",
                    margin={"l": 10, "r": 10, "t": 60, "b": 10},
                )
                st.plotly_chart(eer_fig, use_container_width=True)

    _render_section_header(
        "Security Events",
        "Per-round security activity including rejected updates even when zero.",
    )
    if security_df.empty:
        st.warning("No security-event fields were found for this run.")
    else:
        if go is None:
            st.bar_chart(security_df.set_index("round")[["security_events", "rejected_updates"]])
        else:
            sec_fig = go.Figure()
            sec_fig.add_trace(
                go.Bar(x=security_df["round"], y=security_df["security_events"], name="Security events")
            )
            sec_fig.add_trace(
                go.Bar(x=security_df["round"], y=security_df["rejected_updates"], name="Rejected updates")
            )
            sec_fig.update_layout(
                barmode="group",
                xaxis_title="Round",
                yaxis_title="Count",
                hovermode="x unified",
                margin={"l": 10, "r": 10, "t": 10, "b": 10},
            )
            st.plotly_chart(sec_fig, use_container_width=True)

    st.markdown("Trend color legend: :green[improvement]  :red[degradation]  :gray[stable]")

    compare_enabled = st.toggle("Compare two runs", value=False)
    if compare_enabled:
        _render_section_header(
            "Run Comparison",
            "Side-by-side trajectories with final-round deltas between the selected runs.",
        )
        if compare_payload is None:
            st.info("Choose a comparison run to enable the side-by-side view.")
        else:
            baseline_global = _extract_global_round_df(compare_payload, compare_label)
            defended_global = _extract_global_round_df(primary_payload, primary_label)
            baseline_client = _extract_client_round_df(compare_payload, compare_label)
            defended_client = _extract_client_round_df(primary_payload, primary_label)

            compare_cols = st.columns(2)
            with compare_cols[0]:
                _render_plotly_line(
                    baseline_global,
                    x_col="round",
                    y_col="weighted_accuracy",
                    title="Baseline weighted_accuracy",
                    color="#334155",
                )
            with compare_cols[1]:
                _render_plotly_line(
                    defended_global,
                    x_col="round",
                    y_col="weighted_accuracy",
                    title="Defended weighted_accuracy",
                    color="#0f766e",
                )

            _render_section_header(
                "Explicit Client Curves: Baseline vs Defended",
                "Unified figure for presentation-ready per-client trajectory comparison.",
            )
            if baseline_client.empty or defended_client.empty:
                st.info("Insufficient client-level data to render explicit baseline-vs-defended curves.")
            elif go is None:
                roc_compare = pd.concat(
                    [
                        baseline_client.assign(series=baseline_client["client"] + " | baseline")[
                            ["round", "series", "roc_auc"]
                        ],
                        defended_client.assign(series=defended_client["client"] + " | defended")[
                            ["round", "series", "roc_auc"]
                        ],
                    ],
                    ignore_index=True,
                )
                eer_compare = pd.concat(
                    [
                        baseline_client.assign(series=baseline_client["client"] + " | baseline")[
                            ["round", "series", "eer"]
                        ],
                        defended_client.assign(series=defended_client["client"] + " | defended")[
                            ["round", "series", "eer"]
                        ],
                    ],
                    ignore_index=True,
                )
                st.markdown("ROC-AUC comparison")
                st.line_chart(roc_compare.pivot(index="round", columns="series", values="roc_auc"))
                st.markdown("EER comparison (lower is better)")
                st.line_chart(eer_compare.pivot(index="round", columns="series", values="eer"))
            else:
                common_clients = sorted(set(baseline_client["client"]) & set(defended_client["client"]))
                final_annotations: dict[str, dict[str, float]] = {}
                for client_name in common_clients:
                    base_group = baseline_client.loc[baseline_client["client"] == client_name].sort_values("round")
                    def_group = defended_client.loc[defended_client["client"] == client_name].sort_values("round")
                    if base_group.empty or def_group.empty:
                        continue
                    final_annotations[client_name] = {
                        "round": float(def_group["round"].iloc[-1]),
                        "roc_auc": float(def_group["roc_auc"].iloc[-1]),
                        "roc_auc_delta": float(def_group["roc_auc"].iloc[-1] - base_group["roc_auc"].iloc[-1]),
                        "eer": float(def_group["eer"].iloc[-1]),
                        "eer_delta": float(def_group["eer"].iloc[-1] - base_group["eer"].iloc[-1]),
                    }

                client_compare_cols = st.columns(2)

                with client_compare_cols[0]:
                    roc_compare_fig = go.Figure()
                    roc_styles = {
                        "baseline": {"dash": "dot", "width": 2},
                        "defended": {"dash": "solid", "width": 3},
                    }
                    for run_name, frame in (("baseline", baseline_client), ("defended", defended_client)):
                        for client_name, group in frame.groupby("client"):
                            roc_compare_fig.add_trace(
                                go.Scatter(
                                    x=group["round"],
                                    y=group["roc_auc"],
                                    mode="lines+markers",
                                    name=f"{client_name} | {run_name}",
                                    line={
                                        "dash": roc_styles[run_name]["dash"],
                                        "width": roc_styles[run_name]["width"],
                                    },
                                    marker={"size": 8},
                                )
                            )
                    roc_compare_fig.update_layout(
                        title="ROC-AUC: Baseline vs Defended (Per Client)",
                        xaxis_title="Round",
                        yaxis_title="ROC-AUC",
                        hovermode="x unified",
                        margin={"l": 10, "r": 10, "t": 60, "b": 10},
                        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                    )
                    for idx, client_name in enumerate(common_clients):
                        signal = final_annotations.get(client_name)
                        if not signal:
                            continue
                        roc_compare_fig.add_annotation(
                            x=signal["round"],
                            y=signal["roc_auc"],
                            text=f"{client_name} Δ{signal['roc_auc_delta']:+.3f}",
                            showarrow=True,
                            ax=40,
                            ay=-24 - (idx * 14),
                            font={"size": 11, "color": _trend_color(signal["roc_auc_delta"])},
                            arrowcolor=_trend_color(signal["roc_auc_delta"]),
                            bgcolor="rgba(255,255,255,0.82)",
                        )
                    st.plotly_chart(roc_compare_fig, use_container_width=True)

                with client_compare_cols[1]:
                    eer_compare_fig = go.Figure()
                    eer_styles = {
                        "baseline": {"dash": "dot", "width": 2},
                        "defended": {"dash": "solid", "width": 3},
                    }
                    for run_name, frame in (("baseline", baseline_client), ("defended", defended_client)):
                        for client_name, group in frame.groupby("client"):
                            eer_compare_fig.add_trace(
                                go.Scatter(
                                    x=group["round"],
                                    y=group["eer"],
                                    mode="lines+markers",
                                    name=f"{client_name} | {run_name}",
                                    line={
                                        "dash": eer_styles[run_name]["dash"],
                                        "width": eer_styles[run_name]["width"],
                                    },
                                    marker={"size": 8},
                                )
                            )
                    eer_compare_fig.update_layout(
                        title="EER: Baseline vs Defended (Per Client, Lower Better)",
                        xaxis_title="Round",
                        yaxis_title="EER (Lower Better)",
                        yaxis={"autorange": "reversed"},
                        hovermode="x unified",
                        margin={"l": 10, "r": 10, "t": 60, "b": 10},
                        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                    )
                    for idx, client_name in enumerate(common_clients):
                        signal = final_annotations.get(client_name)
                        if not signal:
                            continue
                        eer_compare_fig.add_annotation(
                            x=signal["round"],
                            y=signal["eer"],
                            text=f"{client_name} Δ{signal['eer_delta']:+.3f}",
                            showarrow=True,
                            ax=40,
                            ay=-24 - (idx * 14),
                            font={"size": 11, "color": _trend_color(-signal["eer_delta"])},
                            arrowcolor=_trend_color(-signal["eer_delta"]),
                            bgcolor="rgba(255,255,255,0.82)",
                        )
                    st.plotly_chart(eer_compare_fig, use_container_width=True)

            delta_cols = st.columns(4)
            baseline_acc = _final_round_value(baseline_global, "weighted_accuracy")
            defended_acc = _final_round_value(defended_global, "weighted_accuracy")
            delta_acc = defended_acc - baseline_acc

            baseline_f1 = _final_round_value(baseline_global, "weighted_f1")
            defended_f1 = _final_round_value(defended_global, "weighted_f1")
            delta_f1 = defended_f1 - baseline_f1

            bank_a_base = float(
                baseline_client.loc[baseline_client["client"] == "bank_a", "roc_auc"].iloc[-1]
            ) if not baseline_client.loc[baseline_client["client"] == "bank_a"].empty else 0.0
            bank_a_def = float(
                defended_client.loc[defended_client["client"] == "bank_a", "roc_auc"].iloc[-1]
            ) if not defended_client.loc[defended_client["client"] == "bank_a"].empty else 0.0
            bank_b_base = float(
                baseline_client.loc[baseline_client["client"] == "bank_b", "roc_auc"].iloc[-1]
            ) if not baseline_client.loc[baseline_client["client"] == "bank_b"].empty else 0.0
            bank_b_def = float(
                defended_client.loc[defended_client["client"] == "bank_b", "roc_auc"].iloc[-1]
            ) if not defended_client.loc[defended_client["client"] == "bank_b"].empty else 0.0

            with delta_cols[0]:
                st.metric("Final weighted_accuracy Δ", f"{defended_acc:.4f}", delta=f"{delta_acc:+.4f}")
            with delta_cols[1]:
                st.metric("Final weighted_f1 Δ", f"{defended_f1:.4f}", delta=f"{delta_f1:+.4f}")
            with delta_cols[2]:
                st.metric("Bank A ROC-AUC Δ", f"{bank_a_def:.4f}", delta=f"{(bank_a_def - bank_a_base):+.4f}")
            with delta_cols[3]:
                st.metric("Bank B ROC-AUC Δ", f"{bank_b_def:.4f}", delta=f"{(bank_b_def - bank_b_base):+.4f}")

    _render_section_header("Round-by-Round Detail", "Expandable raw metrics and security signals for each round.")
    for round_payload in primary_payload.get("rounds", []):
        round_id = int(round_payload.get("round", 0))
        with st.expander(f"Round {round_id}"):
            banks = round_payload.get("banks", {})
            global_metrics = round_payload.get("global", {})
            security_events = global_metrics.get("security_events", [])

            client_rows: list[dict[str, Any]] = []
            for client_name, metrics in banks.items():
                test_metrics = metrics.get("test_global_model", {})
                client_rows.append(
                    {
                        "client": client_name,
                        "accuracy": float(test_metrics.get("accuracy", 0.0)),
                        "roc_auc": float(test_metrics.get("roc_auc", 0.0)),
                        "eer": float(test_metrics.get("eer", 0.0)),
                        "f1": float(test_metrics.get("f1", 0.0)),
                    }
                )

            summary_cols = st.columns(3)
            with summary_cols[0]:
                st.metric("Global weighted_accuracy", f"{float(global_metrics.get('weighted_accuracy', 0.0)):.4f}")
            with summary_cols[1]:
                st.metric("Global weighted_f1", f"{float(global_metrics.get('weighted_f1', 0.0)):.4f}")
            with summary_cols[2]:
                st.metric("Security events", f"{len(security_events)}")

            if client_rows:
                st.markdown("Client breakdown")
                st.dataframe(pd.DataFrame(client_rows), use_container_width=True, hide_index=True)

            st.markdown("Security signals")
            if security_events:
                st.dataframe(pd.DataFrame(security_events), use_container_width=True, hide_index=True)
            else:
                st.info("No security events recorded for this round.")

            st.markdown("Raw round metrics JSON")
            st.json(round_payload)


def _render_ieee_training(bank_name: str) -> None:
    _render_section_header("IEEE-CIS Fraud", f"Selected bank: {dashboard_data.bank_label(bank_name)}")

    fed, gnn = st.tabs(["Federated (Tabular)", "Temporal GNN"])

    with fed:
        fed_payload = _json_payload("federated", bank_name, dataset="ieee_cis")
        if not fed_payload:
            st.warning(f"Federated metrics are not available for {dashboard_data.bank_label(bank_name)}.")
        else:
            config = fed_payload.get("config", {})
            final = fed_payload.get("final", {})
            cols = st.columns(4)
            with cols[0]:
                _metric_card("Model", str(config.get("model_type", "N/A")))
            with cols[1]:
                _metric_card("Clients", str(config.get("num_clients", "N/A")))
            with cols[2]:
                _metric_card("Rounds", str(config.get("rounds", "N/A")))
            with cols[3]:
                _metric_card("Final AUC-PR", f"{float(final.get('auc_pr', 0.0)):.4f}")

            history = fed_payload.get("history", {})
            losses = history.get("losses_distributed", [])
            aucs = history.get("metrics_distributed", {}).get("auc_pr", [])
            accs = history.get("metrics_distributed", {}).get("accuracy", [])

            if losses:
                _render_section_header("Distributed Loss by Round")
                st.line_chart(_frame_from_pairs(losses, "round", "loss").set_index("round"))
            if aucs:
                _render_section_header("Distributed AUC-PR by Round")
                st.line_chart(_frame_from_pairs(aucs, "round", "auc_pr").set_index("round"))
            if accs:
                _render_section_header("Distributed Accuracy by Round")
                st.line_chart(_frame_from_pairs(accs, "round", "accuracy").set_index("round"))

            shap_payload = _json_payload("shap", bank_name)
            if shap_payload and isinstance(shap_payload.get("global_mean_abs_shap"), list):
                shap_rows = shap_payload["global_mean_abs_shap"][:15]
                if shap_rows:
                    shap_df = pd.DataFrame(shap_rows)
                    _render_section_header("Top SHAP Features")
                    st.bar_chart(
                        shap_df[["feature", "mean_abs_shap"]].set_index("feature"),
                        horizontal=True,
                    )
                    _render_dataframe_block(shap_df)

    with gnn:
        gnn_payload = _json_payload("temporal", bank_name, dataset="ieee_cis")
        if not gnn_payload:
            st.warning(f"Temporal GNN metrics for IEEE-CIS are not available for {dashboard_data.bank_label(bank_name)}.")
        else:
            history_rows = gnn_payload.get("history", [])
            if not history_rows:
                st.warning("Temporal GNN metrics file exists but has empty history.")
            else:
                hist_df = pd.DataFrame(history_rows)
                _render_section_header("Epoch Curves")
                if {"epoch", "train_loss", "val_loss"}.issubset(hist_df.columns):
                    st.line_chart(hist_df[["epoch", "train_loss", "val_loss"]].set_index("epoch"))
                if {"epoch", "train_auc_pr", "val_auc_pr"}.issubset(hist_df.columns):
                    st.line_chart(hist_df[["epoch", "train_auc_pr", "val_auc_pr"]].set_index("epoch"))
                _render_dataframe_block(hist_df)


def _render_paysim_training(bank_name: str) -> None:
    _render_section_header(
        "PaySim",
        f"Grouped by model under the PaySim data source for {dashboard_data.bank_label(bank_name)}.",
    )

    tab_fed, tab_gnn = st.tabs(["Federated (Tabular)", "Temporal GNN"])

    with tab_fed:
        payload = _json_payload("federated", bank_name, dataset="paysim")
        st.markdown(_human_status(payload is not None), unsafe_allow_html=True)
        if payload is None:
            st.warning(f"Training metrics are not available for PaySim federated artifacts in {dashboard_data.bank_label(bank_name)}.")
        else:
            _render_dataframe_block(pd.DataFrame([payload.get("final", {})]))

    with tab_gnn:
        payload = _json_payload("temporal", bank_name, dataset="paysim")
        if not payload:
            st.markdown(_human_status(False), unsafe_allow_html=True)
            st.warning(f"PaySim temporal GNN metrics are not available for {dashboard_data.bank_label(bank_name)}.")
        else:
            st.markdown(_human_status(True), unsafe_allow_html=True)
            hist_df = pd.DataFrame(payload.get("history", []))
            if not hist_df.empty and {"epoch", "train_loss", "val_loss"}.issubset(hist_df.columns):
                _render_section_header("Epoch Curves")
                st.line_chart(hist_df[["epoch", "train_loss", "val_loss"]].set_index("epoch"))
            _render_dataframe_block(hist_df)


def _render_mouse_training(bank_name: str) -> None:
    _render_section_header(
        "Mouse Dynamics",
        f"Grouped by training models with available checkpoint artifacts for {dashboard_data.bank_label(bank_name)}.",
    )

    tab_bilstm, tab_siamese = st.tabs(["BiLSTM-CNN", "Siamese-TCN"])

    with tab_bilstm:
        checkpoint_df = pd.DataFrame(_checkpoint_manifest(bank_name, "bilstm_cnn"))
        metrics_df = pd.DataFrame(_mouse_metrics_manifest(bank_name, "bilstm_cnn"))
        st.markdown(_human_status(not checkpoint_df.empty), unsafe_allow_html=True)
        if checkpoint_df.empty:
            st.warning("No mouse checkpoint files are available.")
        else:
            _render_dataframe_block(checkpoint_df, title="Checkpoint Files")
        if metrics_df.empty:
            st.warning("No BiLSTM-CNN metrics JSON files are available yet.")
        else:
            _render_dataframe_block(metrics_df, title="BiLSTM-CNN Metrics Files")
            metrics_paths = dashboard_data.mouse_metric_files(bank_name=bank_name, model_family="bilstm_cnn")
            selected_metrics = st.selectbox(
                "Inspect a BiLSTM-CNN metrics file",
                options=metrics_paths,
                format_func=lambda path: path.name,
                key=f"bilstm_metrics_select_{bank_name}",
            )
            payload = dashboard_data.safe_json(selected_metrics)
            if isinstance(payload, dict):
                final = payload.get("final", {})
                _render_section_header("Validation Metrics")
                _render_validation_metrics_row(final)

                history = payload.get("history", {})
                train_history = pd.DataFrame(history.get("train", []))
                validation_history = pd.DataFrame(history.get("validation", []))
                if not train_history.empty and "loss" in train_history.columns:
                    _render_section_header("Training History")
                    history_df = pd.DataFrame(
                        {
                            "epoch": range(1, len(train_history) + 1),
                            "train_loss": train_history["loss"],
                            "val_loss": validation_history["loss"] if "loss" in validation_history.columns else None,
                        }
                    ).set_index("epoch")
                    st.line_chart(history_df)
                _render_dataframe_block(pd.DataFrame(history.get("validation", [])), title="Validation History")

    with tab_siamese:
        checkpoint_df = pd.DataFrame(_checkpoint_manifest(bank_name, "siamese_tcn"))
        metrics_df = pd.DataFrame(_mouse_metrics_manifest(bank_name, "siamese_tcn"))
        st.markdown(_human_status(not checkpoint_df.empty), unsafe_allow_html=True)
        if checkpoint_df.empty:
            st.warning("No mouse checkpoint files are available.")
        else:
            _render_dataframe_block(checkpoint_df, title="Checkpoint Files")
        if metrics_df.empty:
            st.warning("No Siamese-TCN metrics JSON files are available yet.")
        else:
            _render_dataframe_block(metrics_df, title="Siamese-TCN Metrics Files")
            metrics_paths = dashboard_data.mouse_metric_files(bank_name=bank_name, model_family="siamese_tcn")
            selected_metrics = st.selectbox(
                "Inspect a Siamese-TCN metrics file",
                options=metrics_paths,
                format_func=lambda path: path.name,
                key=f"siamese_metrics_select_{bank_name}",
            )
            payload = dashboard_data.safe_json(selected_metrics)
            if isinstance(payload, dict):
                final = payload.get("final", {})
                _render_section_header("Validation Metrics")
                _render_validation_metrics_row(final)

                history = payload.get("history", {})
                train_history = pd.DataFrame(history.get("train", []))
                validation_history = pd.DataFrame(history.get("validation", []))
                if not train_history.empty and "loss" in train_history.columns:
                    _render_section_header("Training History")
                    history_df = pd.DataFrame(
                        {
                            "epoch": range(1, len(train_history) + 1),
                            "train_loss": train_history["loss"],
                            "val_loss": validation_history["loss"] if "loss" in validation_history.columns else None,
                        }
                    ).set_index("epoch")
                    st.line_chart(history_df)
                _render_dataframe_block(pd.DataFrame(history.get("validation", [])), title="Validation History")


def render_training_metrics_page(bank_name: str) -> None:
    _render_page_header(
        title="Section 2: Training Metrics",
        caption=f"Grouped by data source and then by model or agent for {dashboard_data.bank_label(bank_name)}.",
        kicker="Model Performance",
    )
    _render_active_bank_badge(bank_name)

    data_tabs = st.tabs(["IEEE-CIS Fraud", "PaySim", "Mouse Dynamics"])
    with data_tabs[0]:
        _render_ieee_training(bank_name)
    with data_tabs[1]:
        _render_paysim_training(bank_name)
    with data_tabs[2]:
        _render_mouse_training(bank_name)


def main() -> None:
    _apply_theme()

    st.sidebar.markdown(
        (
            '<div class="sidebar-panel">'
            '<div class="sidebar-kicker">Explainable-FL-MFA</div>'
            '<p class="sidebar-title">Control Center</p>'
            '<p class="sidebar-copy">Navigate the dashboard, switch banks, and review the active data context without changing any analytics behavior.</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )
    selected_bank_label = st.sidebar.radio(
        "Select bank",
        options=dashboard_data.available_bank_labels(),
        index=0,
        horizontal=True,
    )
    selected_bank = dashboard_data.bank_name_from_label(selected_bank_label)
    st.sidebar.markdown(
        f'<div class="sidebar-bank-chip">Active context: {dashboard_data.bank_label(selected_bank)}</div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Select page",
        options=["Overview", "Data Engineering", "Training Metrics", "Biometric Test Center", "3D Graph Explorer", "FL Security Monitoring"],
        index=0,
    )

    if page == "Overview":
        render_overview_page(selected_bank)
    elif page == "Data Engineering":
        render_data_engineering_page(selected_bank)
    elif page == "Training Metrics":
        render_training_metrics_page(selected_bank)
    elif page == "Biometric Test Center":
        render_biometric_testing_page(selected_bank)
    elif page == "3D Graph Explorer":
        render_graph_explorer_page(selected_bank)
    else:
        _render_federated_security_dashboard()


if __name__ == "__main__":
    main()
