from __future__ import annotations

import math
import random
from typing import Any

import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
except Exception:
    go = None

from app.ui import dashboard_data


def _build_demo_graph_payload(dataset_name: str, node_count: int, selected_node: str | None = None) -> dict[str, Any]:
    dataset_label = dataset_name or "PaySim"
    rng = random.Random(17 + node_count + len(dataset_label))

    nodes: list[dict[str, Any]] = []
    for index in range(node_count):
        angle = (2 * math.pi * index) / max(node_count, 1)
        radius = 2.4 + (index % 4) * 0.45
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        z = (index % 5 - 2) * 0.7

        feature_vector = [
            round(x + rng.uniform(-0.15, 0.15), 3),
            round(y + rng.uniform(-0.15, 0.15), 3),
            round(z + rng.uniform(-0.1, 0.1), 3),
        ]
        nodes.append(
            {
                "id": f"node_{index}",
                "label": f"{dataset_label.split()[0]}-{index + 1}",
                "x": round(x, 3),
                "y": round(y, 3),
                "z": round(z, 3),
                "features": feature_vector,
                "class": "fraud" if index % 7 == 0 else "normal",
            }
        )

    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[int, int]] = set()
    for index, node in enumerate(nodes):
        neighbors = [(index + 1) % node_count, (index + 2) % node_count]
        if index % 3 == 0:
            neighbors.append((index + 5) % node_count)
        for neighbor_index in neighbors:
            edge_key = tuple(sorted((index, neighbor_index)))
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            source = nodes[index]
            target = nodes[neighbor_index]
            edges.append(
                {
                    "source": source["id"],
                    "target": target["id"],
                    "weight": round(0.6 + rng.uniform(0.0, 0.8), 3),
                }
            )

    anchor_node = selected_node or nodes[min(node_count - 1, max(0, node_count // 2))]["id"]
    anchor = next(node for node in nodes if node["id"] == anchor_node)
    test_point = {
        "id": "test_point",
        "label": "Test point",
        "x": round(anchor["x"] + 0.55, 3),
        "y": round(anchor["y"] - 0.25, 3),
        "z": round(anchor["z"] + 0.35, 3),
        "features": [round(value + 0.3, 3) for value in anchor["features"]],
        "class": "sample",
    }

    return {
        "dataset_name": dataset_label,
        "nodes": nodes,
        "edges": edges,
        "selected_node_id": anchor_node,
        "test_point": test_point,
        "topology_summary": {
            "approx_nodes": node_count,
            "approx_edges": len(edges),
            "source_note": "Deterministic sample subgraph for UI exploration",
        },
    }


def _render_graph_3d(payload: dict[str, Any], selected_node_id: str, highlight_edges: bool) -> None:
    if go is None:
        st.warning("Plotly is not available in the current environment, so the 3D graph view cannot be rendered.")
        return

    nodes = payload["nodes"]
    edges = payload["edges"]
    test_point = payload["test_point"]
    node_lookup = {node["id"]: node for node in nodes}
    selected_node = node_lookup[selected_node_id]

    figure = go.Figure()

    edge_x: list[float] = []
    edge_y: list[float] = []
    edge_z: list[float] = []
    edge_segments: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    active_edge_pairs: set[tuple[str, str]] = set()

    selected_neighbors = {selected_node_id}
    for edge in edges:
        source = node_lookup[edge["source"]]
        target = node_lookup[edge["target"]]
        if highlight_edges and (edge["source"] == selected_node_id or edge["target"] == selected_node_id):
            selected_neighbors.add(edge["source"])
            selected_neighbors.add(edge["target"])

    for edge in edges:
        source = node_lookup[edge["source"]]
        target = node_lookup[edge["target"]]
        if highlight_edges and not (edge["source"] in selected_neighbors or edge["target"] in selected_neighbors):
            continue
        is_active = bool(highlight_edges and (edge["source"] == selected_node_id or edge["target"] == selected_node_id))
        edge_segments.append(((source["x"], source["y"], source["z"]), (target["x"], target["y"], target["z"])))
        if is_active:
            active_edge_pairs.add((edge["source"], edge["target"]))

    if edge_segments:
        for segment in edge_segments:
            start = segment[0]
            end = segment[1]
            edge_x.extend([start[0], end[0], None])
            edge_y.extend([start[1], end[1], None])
            edge_z.extend([start[2], end[2], None])

        figure.add_trace(
            go.Scatter3d(
                x=edge_x,
                y=edge_y,
                z=edge_z,
                mode="lines",
                line=dict(color="#2563eb", width=2.0),
                hoverinfo="skip",
            )
        )

    node_x = [node["x"] for node in nodes]
    node_y = [node["y"] for node in nodes]
    node_z = [node["z"] for node in nodes]
    node_text = [node["label"] for node in nodes]
    node_colors = ["#0f766e" if node["id"] == selected_node_id else "#2563eb" if node["id"] in selected_neighbors else "#7c3aed" for node in nodes]
    node_sizes = [8 if node["id"] == selected_node_id else 6 for node in nodes]

    figure.add_trace(
        go.Scatter3d(
            x=node_x,
            y=node_y,
            z=node_z,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            marker=dict(size=node_sizes, color=node_colors, opacity=0.95),
            hovertemplate="<b>%{text}</b><br>class=%{customdata}<extra></extra>",
            customdata=[node["class"] for node in nodes],
        )
    )

    figure.add_trace(
        go.Scatter3d(
            x=[test_point["x"]],
            y=[test_point["y"]],
            z=[test_point["z"]],
            mode="markers",
            marker=dict(size=10, color="#f97316", symbol="diamond"),
            name="Test point",
            hovertemplate="<b>Test point</b><br>position=%{x}, %{y}, %{z}<extra></extra>",
        )
    )

    figure.update_layout(
        title=f"3D GNN graph view for {payload['dataset_name']}",
        scene=dict(
            xaxis_title="Node feature 1",
            yaxis_title="Node feature 2",
            zaxis_title="Node feature 3",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        showlegend=True,
    )
    return figure


def render_graph_explorer_page(bank_name: str) -> None:
    st.markdown("### 3D GNN Graph Explorer")
    st.caption(
        f"Inspect a representative GNN-style graph layout for {dashboard_data.bank_label(bank_name)}. Each point is a node, the connecting lines show relationships, and the orange marker highlights the selected test input position."
    )

    dataset_choice = st.selectbox("Dataset", options=["IEEE-CIS Fraud", "PaySim", "Mouse Dynamics"], index=1)
    node_count = st.slider("Number of visible nodes", min_value=8, max_value=24, value=16, step=2)
    highlight_edges = st.checkbox("Highlight edges for the selected anchor node", value=True)

    payload = _build_demo_graph_payload(dataset_choice, node_count=node_count)
    selected_node_id = st.selectbox(
        "Select anchor node",
        options=[node["id"] for node in payload["nodes"]],
        index=min(node_count // 2, len(payload["nodes"]) - 1),
    )

    graph_figure = _render_graph_3d(payload, selected_node_id, highlight_edges)
    st.plotly_chart(graph_figure, use_container_width=True)

    summary = payload["topology_summary"]
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Approx. nodes", summary["approx_nodes"])
    with col_b:
        st.metric("Approx. edges", summary["approx_edges"])
    with col_c:
        st.metric("Mode", "Interactive 3D view")

    selected_node = next(node for node in payload["nodes"] if node["id"] == selected_node_id)
    test_point = payload["test_point"]

    details = pd.DataFrame(
        [
            {
                "item": "Anchor node",
                "label": selected_node["label"],
                "coords": f"({selected_node['x']}, {selected_node['y']}, {selected_node['z']})",
                "class": selected_node["class"],
            },
            {
                "item": "Test point",
                "label": test_point["label"],
                "coords": f"({test_point['x']}, {test_point['y']}, {test_point['z']})",
                "class": test_point["class"],
            },
        ]
    )
    st.dataframe(details, use_container_width=True, hide_index=True)

    with st.expander("Graph payload preview"):
        st.json({"nodes": payload["nodes"][:6], "edges": payload["edges"][:8], "selected_node_id": selected_node_id})
