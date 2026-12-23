"""Reusable Plotly charts for metrics, benchmarks, and ML evaluation."""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go


def build_comparison_bar(base_metrics: Dict[str, Any], int_metrics: Dict[str, Any]) -> go.Figure:
    """Side-by-side bar chart comparing Baseline vs NetRescue Intelligent."""
    labels = ["Critical Avail (%)", "Flow Success (%)", "BW Fulfillment (%)"]
    base_vals = [
        base_metrics.get("critical_availability_pct") or 0.0,
        base_metrics.get("flow_success_pct") or 0.0,
        base_metrics.get("bandwidth_fulfillment_pct") or 0.0,
    ]
    int_vals = [
        int_metrics.get("critical_availability_pct") or 0.0,
        int_metrics.get("flow_success_pct") or 0.0,
        int_metrics.get("bandwidth_fulfillment_pct") or 0.0,
    ]
    fig = go.Figure(
        data=[
            go.Bar(name="Standard routing", x=labels, y=base_vals, marker_color="#475569"),
            go.Bar(name="Priority-aware routing", x=labels, y=int_vals, marker_color="#5B9DFF"),
        ]
    )
    fig.update_layout(
        barmode="group",
        height=290,
        margin=dict(l=20, r=20, t=38, b=20),
        paper_bgcolor="#14181F",
        plot_bgcolor="#0C0E12",
        font=dict(color="#F1F3F5", family="Inter, sans-serif", size=12),
        yaxis=dict(range=[0, 105], title="Percent (%)", gridcolor="#222934"),
        title=dict(text="Standard vs Priority-aware routing", font=dict(size=14)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def build_benchmark_chart(summary: Dict[str, Any]) -> go.Figure:
    """Bar chart of aggregated benchmark means."""
    cats = ["Critical Avail (%)", "Flow Success (%)", "BW Fulfillment (%)"]
    b = summary["baseline"]
    i = summary["intelligent"]
    b_vals = [
        b["critical_availability"]["mean"],
        b["flow_success"]["mean"],
        b["bandwidth_fulfillment"]["mean"],
    ]
    i_vals = [
        i["critical_availability"]["mean"],
        i["flow_success"]["mean"],
        i["bandwidth_fulfillment"]["mean"],
    ]
    fig = go.Figure(
        data=[
            go.Bar(name="Baseline", x=cats, y=b_vals, marker_color="#64748b"),
            go.Bar(name="NetRescue AI", x=cats, y=i_vals, marker_color="#10b981"),
        ]
    )
    fig.update_layout(
        barmode="group",
        height=320,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        yaxis=dict(range=[0, 105], title="Mean (%)"),
        title=f"Benchmark Means ({summary['num_experiments']} experiments, seed={summary['seed']})",
    )
    return fig


def build_feature_importance_chart(importances: List[Dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart for ML feature importances."""
    names = [x["feature"] for x in reversed(importances)]
    vals = [x["importance"] for x in reversed(importances)]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color="#a855f7"))
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=35, b=20),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1120",
        font=dict(color="#e2e8f0"),
        title="Random Forest Feature Importances",
    )
    return fig
