from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from app.agents.biometric.mouse_authentication.paths import resolve_bank_paths
from app.ui import dashboard_data
from app.ui.biometric_3d_visualization import render_biometric_3d_page
from app.ui.biometric_fl_page import render_biometric_testing_page


st.set_page_config(
    page_title="Biometric Federation Desk",
    page_icon="B",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_banking_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
        :root { --navy:#071b36; --blue:#123d68; --red:#b51f2b; --ink:#1f2933; --muted:#627386; --line:#d8e0e8; --surface:#fff; }
        html, body, [class*="css"], .stApp { font-family:'IBM Plex Sans', sans-serif; color:var(--ink); background:linear-gradient(135deg,#eef3f7 0%,#fff 58%,#f9eeee 100%); }
        h1,h2,h3,h4 { font-family:'Space Grotesk', sans-serif; letter-spacing:0; color:var(--navy); }
        [data-testid="stSidebar"] { background:#f4f7f9; border-right:1px solid #cad5df; }
        [data-testid="stSidebar"] * { color:#071b36; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label,
        [data-testid="stSidebar"] [data-testid="stRadio"] label p,
        [data-testid="stSidebar"] [data-testid="stRadio"] label span { color:#071b36 !important; }
        .bio-brand { background:linear-gradient(135deg,#071b36,#123d68); padding:1rem; border-radius:6px; margin-bottom:1.1rem; box-shadow:0 8px 18px rgba(7,27,54,.14); }
        .bio-brand-kicker { color:#f1a9ae; text-transform:uppercase; letter-spacing:.12em; font-size:.68rem; font-weight:700; }
        .bio-brand-title { color:white; font-family:'Space Grotesk',sans-serif; font-size:1.25rem; font-weight:700; margin-top:.35rem; }
        .bio-brand-copy { color:#c8d8e7; font-size:.82rem; line-height:1.45; margin-top:.45rem; }
        .bio-hero { background:linear-gradient(135deg,#071b36,#123d68); color:#fff; border-left:5px solid var(--red); padding:2rem 2.2rem; border-radius:8px; margin-bottom:1.2rem; }
        .bio-hero-kicker { color:#f1a9ae; text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; }
        .bio-hero h1 { color:#fff; margin:.45rem 0 .35rem; font-size:2.25rem; }
        .bio-hero p { color:#dce8f3; max-width:850px; margin:0; }
        .bio-card { background:rgba(255,255,255,.92); border:1px solid var(--line); border-top:3px solid var(--blue); padding:1.15rem; min-height:120px; box-shadow:0 8px 24px rgba(7,27,54,.06); }
        .bio-card-label { color:var(--muted); text-transform:uppercase; letter-spacing:.08em; font-size:.7rem; font-weight:700; }
        .bio-card-value { color:var(--navy); font-family:'Space Grotesk',sans-serif; font-size:1.5rem; font-weight:700; margin-top:.35rem; }
        .bio-card-detail { color:var(--muted); font-size:.84rem; margin-top:.25rem; }
        .bio-section { border-bottom:1px solid var(--line); margin:1.4rem 0 .9rem; padding-bottom:.55rem; color:var(--navy); font-family:'Space Grotesk',sans-serif; font-size:1.15rem; }
        .bio-notice { background:#f4f7f9; border-left:4px solid var(--red); padding:1rem 1.1rem; color:#46586a; }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div { border-radius:5px; }
        @media(max-width:760px) { .bio-hero { padding:1.4rem; } .bio-hero h1 { font-size:1.7rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "") -> None:
    st.markdown(f'<div class="bio-section">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def card(label: str, value: str, detail: str = "") -> None:
    st.markdown(
        f'<div class="bio-card"><div class="bio-card-label">{label}</div>'
        f'<div class="bio-card-value">{value}</div><div class="bio-card-detail">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def render_overview(bank_name: str) -> None:
    st.markdown(
        '<div class="bio-hero"><div class="bio-hero-kicker">Biometric federation / operations</div>'
        '<h1>Biometric Federation Desk</h1>'
        '<p>A focused control surface for mouse-dynamics EDA, bank-isolated federated learning, model health, and session verification.</p></div>',
        unsafe_allow_html=True,
    )
    paths = resolve_bank_paths(bank_name=bank_name, project_root=PROJECT_ROOT)
    session_path = paths.session_summary_path
    session_count = 0
    if session_path.exists():
        session_count = max(sum(1 for _ in session_path.open(encoding="utf-8")) - 1, 0)
    run_dirs = sorted(PROJECT_ROOT.glob("outputs/biometric_fl_*/"))
    cols = st.columns(4)
    with cols[0]: card("Active partition", bank_name.replace("_", " ").title(), "Bank-isolated context")
    with cols[1]: card("Biometric sessions", f"{session_count:,}", "Session summary records")
    with cols[2]: card("FL runs", str(len(run_dirs)), "Federated biometric artifacts")
    with cols[3]: card("Data boundary", "Mouse only", "No fraud datasets in this app")
    section("Operating model", "The server initializes a shared model randomly by default, or from an explicit pretrained checkpoint, then refines it with two local clients.")
    st.markdown('<div class="bio-notice">Bank A and Bank B retain their raw mouse-event records locally. Secure aggregation in this project is a reproducible simulation, not production cryptography.</div>', unsafe_allow_html=True)
    st.write("Use the sidebar to inspect biometric EDA, federated output health, the four-feature behavioral map, or the Biometric Test Center.")


def render_data_engineering(bank_name: str) -> None:
    st.markdown('<div class="bio-hero"><div class="bio-hero-kicker">Mouse dynamics / evidence</div><h1>Biometric Data Engineering</h1><p>Review only the processed mouse events, session summaries, and EDA tables used by the biometric models.</p></div>', unsafe_allow_html=True)
    assets = dashboard_data.dataset_assets_for_bank("Mouse Dynamics", bank_name)
    section("Processed biometric assets", f"Active partition: {dashboard_data.bank_label(bank_name)}")
    primary = assets.primary_processed_file
    cols = st.columns(3)
    with cols[0]: card("Primary file", primary.name if primary and primary.exists() else "Missing", "Session-level summary")
    with cols[1]: card("EDA tables", str(sum(path.exists() for path in assets.eda_tables)), "Available in the selected context")
    with cols[2]: card("Events", "Bank isolated", "Raw records stay in partition")
    if primary and primary.exists():
        st.dataframe(pd.read_csv(primary, nrows=300), use_container_width=True, hide_index=True)
    section("EDA report")
    report = assets.eda_summary_report
    if report.exists():
        st.text(report.read_text(encoding="utf-8"))
    else:
        st.info("The biometric EDA report is not available for this partition.")
    section("EDA tables")
    for table in assets.eda_tables:
        if table.exists():
            with st.expander(table.name):
                st.dataframe(pd.read_csv(table, nrows=500), use_container_width=True, hide_index=True)


def _run_summaries() -> list[tuple[Path, dict[str, Any]]]:
    summaries: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(PROJECT_ROOT.glob("outputs/biometric_fl_*/federated_run_summary.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            summaries.append((path, payload))
    return summaries


def render_federated_outputs() -> None:
    st.markdown('<div class="bio-hero"><div class="bio-hero-kicker">Federated learning / model health</div><h1>Biometric federation outputs</h1><p>Compare central progression and the two local bank clients using persisted biometric run artifacts.</p></div>', unsafe_allow_html=True)
    view = st.radio(
        "Federated outputs view", ["Run history", "Experimental evidence"], horizontal=True
    )
    if view == "Experimental evidence":
        from app.ui.matched_evidence_page import render_experimental_evidence

        render_experimental_evidence(PROJECT_ROOT)
        return
    summaries = _run_summaries()
    if not summaries:
        st.warning("No biometric federated run summaries were found under outputs/biometric_fl_*.")
        return
    labels = [
        f"{path.parent.name} ({summary.get('initialization_type') or summary.get('transfer_learning', {}).get('initialization_type', 'unknown')})"
        for path, summary in summaries
    ]
    selected_label = st.selectbox("Federated run", labels, index=len(labels) - 1)
    selected_index = labels.index(selected_label)
    path, summary = summaries[selected_index]
    rounds = summary.get("rounds", [])
    config = summary.get("config", {})
    transfer = summary.get("transfer_learning", {})
    latest = rounds[-1] if rounds else {}
    global_metrics = latest.get("global", {}) if isinstance(latest, dict) else {}
    cols = st.columns(4)
    with cols[0]: card("Architecture", str(config.get("model_type", "unknown")).replace("_", " ").title(), "Federated model")
    with cols[1]: card("Latest round", str(latest.get("round", "N/A")), "Persisted rounds")
    with cols[2]: card("Accepted clients", str(len(global_metrics.get("accepted_clients", []))), "Expected: Bank A + Bank B")
    initialization_type = summary.get("initialization_type") or transfer.get("initialization_type", "unknown")
    with cols[3]: card("Initialization", str(initialization_type).title(), "Central model initialization")
    section("Transfer metadata")
    st.json(transfer or {"status": "No transfer metadata in this legacy run"})
    section("Bank performance")
    rows: list[dict[str, Any]] = []
    for bank_name, bank_payload in (latest.get("banks", {}) if isinstance(latest, dict) else {}).items():
        metrics = bank_payload.get("test_global_model", {})
        rows.append({"bank": bank_name, "accuracy": metrics.get("accuracy"), "precision": metrics.get("precision"), "recall": metrics.get("recall"), "f1": metrics.get("f1"), "roc_auc": metrics.get("roc_auc"), "eer": metrics.get("eer"), "sample_count": bank_payload.get("sample_count")})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("This run does not contain per-bank round metrics.")
    section("Round progression")
    progression = []
    for item in rounds:
        global_item = item.get("global", {})
        progression.append({"round": item.get("round"), "weighted_accuracy": global_item.get("weighted_accuracy"), "weighted_f1": global_item.get("weighted_f1"), "accepted_clients": ", ".join(global_item.get("accepted_clients", [])), "security_events": len(global_item.get("security_events", []))})
    if progression:
        st.dataframe(pd.DataFrame(progression), use_container_width=True, hide_index=True)
    st.caption(f"Summary: {path}")


def main() -> None:
    apply_banking_theme()
    st.sidebar.markdown('<div class="bio-brand"><div class="bio-brand-kicker">Explainable-FL-MFA</div><div class="bio-brand-title">Biometric Federation Desk</div><div class="bio-brand-copy">Mouse-dynamics intelligence for bank-isolated federated learning.</div></div>', unsafe_allow_html=True)
    bank_label = st.sidebar.radio("Active bank context", dashboard_data.available_bank_labels(), index=0)
    bank_name = dashboard_data.bank_name_from_label(bank_label)
    page = st.sidebar.radio("Workspace", ["Overview", "Biometric Data Engineering", "Federated Learning Outputs", "Biometric 3D Feature View", "Biometric Test Center"])
    if page == "Overview":
        render_overview(bank_name)
    elif page == "Biometric Data Engineering":
        render_data_engineering(bank_name)
    elif page == "Federated Learning Outputs":
        render_federated_outputs()
    elif page == "Biometric 3D Feature View":
        render_biometric_3d_page(bank_name, PROJECT_ROOT)
    else:
        render_biometric_testing_page(bank_name)


if __name__ == "__main__":
    main()
