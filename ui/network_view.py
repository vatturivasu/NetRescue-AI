"""Interactive Plotly network topology visualization with stable coordinates."""

from __future__ import annotations

from html import escape
from typing import Dict, List, Optional, Set

import plotly.graph_objects as go

from core.models import STATUS_FAILED, LinkInfo, NodeInfo, ServiceRequest
from core.topology import make_link_id

COLOR_OPERATIONAL = "#49627A"
COLOR_CONGESTED = "#F5B85D"
COLOR_FAILED = "#FF7381"
COLOR_RECOVERED = "#3FE5CA"
COLOR_RISK = "#B89BFF"
COLOR_P1 = "#EF476F"
COLOR_P2 = "#F6C445"
COLOR_P3 = "#52B9E9"
MONO = "Consolas, Menlo, monospace"


def _node_color(node: NodeInfo) -> str:
    if node.status == STATUS_FAILED:
        return COLOR_FAILED
    if node.node_type in ("Hospital gateway", "Emergency service gateway"):
        return "#51DFC9"
    if node.node_type in ("Regional communication hub", "Data center", "Backup server"):
        return "#B0A4FF"
    return "#7AB9FC"


def _node_symbol(node: NodeInfo) -> str:
    mapping = {
        "Regional communication hub": "diamond",
        "Data center": "square",
        "Backup server": "square",
        "Hospital gateway": "cross",
        "Emergency service gateway": "cross",
        "Bank gateway": "hexagon",
        "University gateway": "triangle-up",
        "Residential gateway": "circle",
        "Router": "circle",
    }
    return mapping.get(node.node_type, "circle")


def _priority_color(priority: int) -> str:
    return {1: COLOR_P1, 2: COLOR_P2, 3: COLOR_P3}.get(priority, COLOR_RECOVERED)


def build_network_figure(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
    title: str = "Network Topology",
    highlight_service_id: Optional[str] = None,
    height: int = 470,
    risk_links: Optional[Set[str]] = None,
    animate_traffic: bool = False,
) -> go.Figure:
    """Create a Plotly figure of the network using stable node coordinates."""
    fig = go.Figure()

    # The topology is undirected. The service path, including any backup endpoint,
    # is the source of truth for traffic direction.
    path = []
    route_color = COLOR_RECOVERED
    if highlight_service_id and highlight_service_id != "None":
        selected_service = next((s for s in services
                                 if s.service_id == highlight_service_id and s.status == "connected"), None)
        if selected_service is not None:
            path = selected_service.current_path
            route_color = _priority_color(selected_service.priority)
    hops = set(zip(path, path[1:]))
    live_hops = set()
    endpoints = {path[0]: "Source", path[-1]: "Destination"} if hops else {}

    # Precompute connected services count per node
    node_svc_map: Dict[str, List[str]] = {nid: [] for nid in nodes}
    for s in services:
        if s.status == "connected":
            for nid in s.current_path:
                if nid in node_svc_map:
                    node_svc_map[nid].append(s.service_id)

    legend_shown: Set[str] = set()

    flow_services = [
        s for s in services
        if s.status == "connected" and len(s.current_path) > 1
        and (highlight_service_id in (None, "None") or s.service_id == highlight_service_id)
    ]
    flow_scale = max(
        max((n.x for n in nodes.values()), default=1) - min((n.x for n in nodes.values()), default=0),
        max((n.y for n in nodes.values()), default=1) - min((n.y for n in nodes.values()), default=0),
        1.0,
    )

    for lid, link in links.items():
        if link.source not in nodes or link.destination not in nodes:
            continue
        src = nodes[link.source]
        dst = nodes[link.destination]
        reverse = (link.destination, link.source) in hops
        is_highlighted = reverse or (link.source, link.destination) in hops
        hop_index = next(
            (i for i, (a, b) in enumerate(zip(path, path[1:]))
             if {a, b} == {link.source, link.destination}),
            -1,
        )
        failed = STATUS_FAILED in (link.status, src.status, dst.status)
        if failed:
            color = COLOR_FAILED
            dash = "dash"
            width = 2
            cat = "Failed Link"
        elif is_highlighted:
            color = route_color
            dash = "solid"
            width = 3.6
            cat = "Highlighted Route"
        elif risk_links and lid in risk_links:
            color = COLOR_RISK
            dash = "dot"
            width = 2
            cat = "Predicted Risk"
        elif link.utilization_pct >= 80.0 or link.offered_ratio_pct >= 100.0:
            color = COLOR_CONGESTED
            dash = "solid"
            width = 2
            cat = "Congested Link"
        else:
            color = COLOR_OPERATIONAL
            dash = "solid"
            width = 1.35
            cat = "Operational Link"

        hover_text = (
            f"<b>Link {lid}</b><br>"
            f"Status: {link.status}<br>"
            f"Capacity: {link.current_capacity_mbps:.1f} / {link.original_capacity_mbps:.1f} Mbps<br>"
            f"Allocated: {link.allocated_bandwidth_mbps:.1f} Mbps<br>"
            f"Offered load: {link.offered_load_mbps:.1f} Mbps<br>"
            f"Latency: {link.current_latency_ms:.1f} ms (base {link.base_latency_ms:.1f} ms)<br>"
            f"Utilization: {link.utilization_pct:.1f}%<br>"
            f"Reason: {link.failure_reason or 'Normal'}"
        )

        show_leg = cat not in legend_shown
        if show_leg:
            legend_shown.add(cat)

        fig.add_trace(
            go.Scatter(
                x=[src.x, dst.x, None],
                y=[src.y, dst.y, None],
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="text",
                hovertext=hover_text,
                name=cat,
                legendgroup=cat,
                showlegend=show_leg,
            )
        )

        # Plotly computes the heading in screen coordinates, even after a resize
        # or zoom. The invisible first point gives the midpoint arrow its bearing.
        mx, my = (src.x + dst.x) / 2, (src.y + dst.y) / 2
        if (is_highlighted and not failed) or link.utilization_pct >= 80.0 or link.offered_ratio_pct >= 100.0:
            label_shift = 15 if hop_index < 0 or hop_index % 2 == 0 else -15
            fig.add_annotation(
                x=mx, y=my,
                text=f"{link.offered_ratio_pct:.0f}% · {link.current_capacity_mbps:g} Mbps · {link.current_latency_ms:.1f} ms",
                showarrow=False, yshift=label_shift,
                font=dict(family=MONO, size=9, color="#C9D8E7"),
                bgcolor="#101C2A", bordercolor="#2A4056", borderwidth=1,
                borderpad=2, captureevents=False,
            )
        if is_highlighted and not failed:
            live_hops.add((link.destination, link.source) if reverse else (link.source, link.destination))
            start = dst if reverse else src
            x, y = [start.x, mx], [start.y, my]
            marker = dict(symbol="arrow", angleref="previous", size=[0, 22], opacity=1,
                          color=color, line=dict(color="#0D1621", width=1.2))
        elif failed:
            x, y = [mx], [my]
            marker = dict(symbol="x", size=11, color=COLOR_FAILED, opacity=.95,
                          line=dict(color="#2A0E18", width=1.5))
        else:
            # Retain the existing hover target on ordinary and failed links.
            x, y = [mx], [my]
            marker = dict(size=7, color=color, opacity=0.01)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="markers", marker=marker,
            hoverinfo="text", hovertext=hover_text, showlegend=False,
        ))

    if highlight_service_id in (None, "None") and flow_services:
        # One physical line per edge; priority dots share its exact geometry.
        count = len(flow_services)
        for flow_index, service in enumerate(flow_services):
            color = _priority_color(service.priority)
            points = []
            for a, b in zip(service.current_path, service.current_path[1:]):
                if a not in nodes or b not in nodes:
                    continue
                src, dst = nodes[a], nodes[b]
                edge = links.get(make_link_id(a, b))
                if edge is None or STATUS_FAILED in (edge.status, src.status, dst.status):
                    continue
                dx, dy = dst.x - src.x, dst.y - src.y
                points.append((src.x, src.y))
                points.append((dst.x, dst.y))
                fraction = .25 + .5 * (flow_index + 1) / (count + 1)
                fig.add_trace(go.Scatter(
                    x=[src.x + dx * fraction], y=[src.y + dy * fraction],
                    mode="markers", marker=dict(color=color, size=7, opacity=.25 if animate_traffic else 1),
                    hoverinfo="text", hovertext=f"{service.service_id} · {service.service_name}",
                    showlegend=False,
                ))
                fig.add_trace(go.Scatter(
                    x=[src.x + dx * (fraction - .07), src.x + dx * fraction],
                    y=[src.y + dy * (fraction - .07), src.y + dy * fraction],
                    mode="markers", marker=dict(symbol="arrow", angleref="previous",
                                                 size=[0, 11], color=color),
                    hoverinfo="skip", showlegend=False,
                ))
            if animate_traffic and points:
                fig.add_shape(
                    type="path", name=f"Traffic pulses {service.service_id}",
                    path="M " + " L ".join(f"{point[0]},{point[1]}" for point in points),
                    line=dict(color=color, width=7), opacity=0,
                )

    if highlight_service_id not in (None, "None") and animate_traffic and hops and live_hops == hops:
        # One ordered path keeps the pulse phase continuous through each turn.
        # Axis coordinates follow Plotly pan/zoom. CSS opts into motion, leaving
        # the static route untouched when styles or animation are unavailable.
        fig.add_shape(
            type="path", name="Traffic pulses",
            path="M " + " L ".join(f"{nodes[n].x},{nodes[n].y}" for n in path),
            line=dict(color=route_color, width=8), opacity=0,
        )

    # Keep the coordinate system independent of service selection and failures.
    # Explicit margins leave room for labels on the outermost nodes.
    xs, ys, colors, symbols, hovers, labels = [], [], [], [], [], []
    highlighted = set(path)
    top = max((n.y for n in nodes.values()), default=0)
    bottom = min((n.y for n in nodes.values()), default=0)
    for nid, node in nodes.items():
        xs.append(node.x)
        ys.append(node.y)
        colors.append(route_color if nid in highlighted else _node_color(node))
        symbols.append("circle")
        labels.append(escape(nid))
        routes = ", ".join(node_svc_map[nid]) or "None"
        hovers.append(
            f"<b>{escape(node.display_name)} ({escape(nid)})</b><br>"
            f"{node.node_type} · {node.status} ({escape(node.health_state)})<br>"
            f"Services: {escape(routes)}"
        )
        if nid in endpoints:
            # A separate role label keeps the node ID close to its marker.
            near_top = node.y >= top - (top - bottom) * .06
            fig.add_annotation(
                x=node.x, y=node.y, text=f"<b>{endpoints[nid]}</b>", showarrow=False,
                yshift=-47 if near_top else 44,
                font=dict(family=MONO, size=11, color=route_color),
                bgcolor="#101C2A", borderpad=2, captureevents=False,
            )
        fig.add_annotation(
            x=node.x, y=node.y, text=escape(node.display_name), showarrow=False,
            yshift=-30, font=dict(family="Segoe UI, sans-serif", size=10, color="#C8D7E6"),
            bgcolor="rgba(13,22,33,.88)", borderpad=1, captureevents=False,
        )

    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers", cliponaxis=False, hoverinfo="skip", showlegend=False,
        marker=dict(size=42, color=colors, opacity=.13, symbol=symbols),
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text", text=labels, textposition="middle center",
        textfont=dict(family=MONO, size=10, color="#EAF6FF"), cliponaxis=False,
        name="Nodes", showlegend=False,
        marker=dict(size=32, color="#101C2B", symbol=symbols, line=dict(color=colors, width=2)),
        hoverinfo="text", hovertext=hovers,
    ))

    def axis(values):
        lo, hi = min(values, default=0), max(values, default=1)
        padding = (hi - lo) * .055 if hi > lo else 1
        return dict(visible=False, range=[lo - padding, hi + padding])

    fig.update_layout(
        title=dict(text=title, font=dict(color="#E1EDFC", size=14)),
        height=height, margin=dict(l=23, r=23, t=48 if title else 26, b=52 if title else 42),
        paper_bgcolor="#0D1621" if title else "rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=axis(xs), yaxis=axis(ys),
        showlegend=bool(title), legend=dict(orientation="h", y=-.09, x=.5, xanchor="center",
                                            font=dict(color="#B9CDDF", size=11)),
        hovermode="closest", hoverdistance=12, dragmode="pan",
        hoverlabel=dict(bgcolor="#152437", font=dict(color="#ECF6FF", size=12)),
        uirevision=repr(list(zip(nodes, xs, ys))),
    )
    return fig
