from __future__ import annotations

import json
import time
from html import escape
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.benchmark import run_benchmark
from core.explanations import filter_decisions, format_path
from core.metrics import fmt_metric
from core.models import NODE_TYPES, PRIORITY_CLASSES, DecisionRecord, ServiceRequest, priority_label
from core.simulation import PRESET_SCENARIOS, SimulationState
from core.topology import add_link, add_node, edit_link, remove_node
from ml.predictor import predict_link_risks, train_overload_model
from ui.charts import (
    build_benchmark_chart,
    build_comparison_bar,
    build_feature_importance_chart,
)
from ui.network_view import build_network_figure
from core.routing import STRATEGY_LABELS, strategy_label

SCENARIOS_DIR = Path(__file__).resolve().parent / "scenarios"

st.set_page_config(
    page_title="NetRescue AI — Network Resilience Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_sim() -> SimulationState:
    if "sim" not in st.session_state:
        st.session_state["sim"] = SimulationState("medium")
    return st.session_state["sim"]


def _load_scenario_file(filename: str) -> Dict[str, Any]:
    path = SCENARIOS_DIR / filename
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _apply_scenario(sim: SimulationState, data: Dict[str, Any], severity: float = 1.0) -> None:
    sim.reset(data.get("topology", "medium"))
    sim.scenario_name = data.get("name", "Custom Scenario")
    sim.overload_threshold_pct = float(data.get("overload_threshold_pct", 120.0))
    for lid in data.get("failed_links", []):
        sim.trigger_link_cut(lid, reason=f"Scenario: {sim.scenario_name}")
    for nid in data.get("failed_nodes", []):
        sim.trigger_node_outage(nid, reason=f"Scenario: {sim.scenario_name}")
    for c in data.get("congestion", []):
        sim.trigger_congestion(c["link_id"], float(c["extra_load_mbps"]) * severity)
    for b in data.get("bandwidth_reductions", []):
        pct = min(100.0, float(b["reduction_pct"]) * severity)
        sim.trigger_bandwidth_reduction(b["link_id"], pct)


def _render_top_metrics(sim: SimulationState) -> None:
    m = sim.last_metrics
    recovery = m.get("critical_status", "Unrecovered" if sim.recovery_steps is None else "No outage")
    elapsed = m["algorithm_exec_time_ms"]
    with st.container(key="telemetry"):
        cols = st.columns([1.1, 1, 1, 1, 1, 1.7, 1.15], gap="small")
        cols[0].metric("Resilience", fmt_metric(sim.get_resilience_score()["score"], "/100"))
        cols[1].metric("Critical online", f"{m['critical_connected']}/{m['critical_total']}")
        cols[2].metric("Active nodes", f"{m['active_nodes']}/{m['total_nodes']}")
        cols[3].metric("Active links", f"{m['active_links']}/{m['total_links']}")
        cols[4].metric("Flow success", fmt_metric(m["flow_success_pct"], "%"))
        cols[5].metric("Recovery", recovery, help="Latest critical-service incident. Instant recovery means the route changed without a lost simulation step.")
        cols[6].metric("Routing time", f"{elapsed:.3f} ms" if elapsed >= 0.001 else "<0.001 ms",
                       help="Time spent computing the latest priority-aware routes. Idle steps keep the last measurement.")


def _render_ops_kpis(sim: SimulationState) -> None:
    """Compact operator KPIs that reuse the same metric source as telemetry."""
    m = sim.last_metrics
    survival = fmt_metric(m.get("critical_availability_pct"), "%")
    flow = fmt_metric(m.get("flow_success_pct"), "%")
    latency = fmt_metric(m.get("avg_latency_ms"), " ms")
    active = m.get("connected_services", 0)
    rerouted = m.get("rerouted_flows", 0)
    dropped = m.get("disconnected_services", 0)
    recovery_steps = m.get("recovery_duration_steps")
    recovery = f"{sim.recovery_elapsed_steps} steps · pending" if recovery_steps is None else (
        "0 steps" if recovery_steps == 0 else f"{recovery_steps} step" + ("s" if recovery_steps != 1 else "")
    )
    with st.container(key="ops-kpis"):
        cols = st.columns([1.1, 1.1, 1.1, 1.35, 1.1], gap="small")
        cols[0].metric("P1 Emergency Survival", survival, help="Critical-service availability percentage.")
        cols[1].metric("Overall Flow Success", flow, help="Connected service requests as a percentage of all requests.")
        cols[2].metric("Average Latency", latency, help="Measured end-to-end latency for connected services.")
        cols[3].metric("Active / Rerouted / Dropped", f"{active} / {rerouted} / {dropped}", help="Connected services, route changes, and unserved services.")
        cols[4].metric("Recovery Time", recovery, help="Counts elapsed simulation steps during a critical outage and stops at recovery. Run alone does not start an outage timer. Immediate recovery is zero steps; routing computation time is measured separately.")


@st.fragment(run_every=1.0)
def _playback_clock(sim: SimulationState, expected_step: int, due_at: float) -> None:
    """Only a scheduled fragment rerun can consume this step's deadline."""
    if not sim.running or sim.step != expected_step or time.monotonic() < due_at:
        return
    sim.advance_step()
    # Refresh the graph, counters, snapshots and sidebar together.
    st.rerun()


def _reset_simulation(sim: SimulationState) -> None:
    sim.reset()
    st.session_state["cascade_toggle"] = True


def _set_routing_strategy(sim: SimulationState, strategy: str) -> None:
    st.session_state["routing_strategy_choice"] = strategy
    if sim.routing_strategy != strategy:
        sim.routing_strategy = strategy
        sim.recompute_both(label=f"Routing mode changed to {strategy_label(strategy)}")


def _apply_preset_button(sim: SimulationState, preset: str) -> None:
    sim.apply_preset_scenario(preset)
    st.session_state["preset_outage"] = preset
    st.session_state["cascade_toggle"] = sim.cascading_enabled


def _set_cascade_enabled(sim: SimulationState) -> None:
    sim.cascading_enabled = bool(st.session_state.get("cascade_toggle", True))


def _command_toolbar(sim: SimulationState) -> None:
    """Full-width operations toolbar kept above the KPI strip and map."""
    with st.container(key="command-toolbar"):
        mode_a, mode_b, fiber, router, storm, reset_all = st.columns(
            [1.15, 1.05, 1.15, 1.2, 1.05, .9], gap="small"
        )
        mode_a.button(
            "Autonomous (QoS)",
            type="primary" if sim.routing_strategy != "hop" else "secondary",
            use_container_width=True, on_click=_set_routing_strategy,
            args=(sim, "intelligent"),
        )
        mode_b.button(
            "Baseline (Hop)",
            type="primary" if sim.routing_strategy == "hop" else "secondary",
            use_container_width=True, on_click=_set_routing_strategy,
            args=(sim, "hop"),
        )
        fiber.button(
            "Major Fiber Cut", use_container_width=True,
            on_click=_apply_preset_button, args=(sim, "Major Backbone Link Failure"),
        )
        router.button(
            "Core Router Outage", use_container_width=True,
            on_click=_apply_preset_button, args=(sim, "Core Router Outage"),
        )
        storm.button(
            "Cascade Storm", use_container_width=True,
            on_click=_apply_preset_button, args=(sim, "Cascading Outage"),
        )
        reset_all.button(
            "Reset All", use_container_width=True,
            on_click=_reset_simulation, args=(sim,),
        )
        failed_links = sum(link.status == "failed" for link in sim.links.values())
        failed_nodes = sum(node.status == "failed" for node in sim.nodes.values())
        summary, algorithm = st.columns([1.55, 1], gap="small", vertical_alignment="center")
        summary.html(
            f'<div class="scenario-active"><strong>Scenario</strong>'
            f'<span>{escape(sim.scenario_preset)}</span>'
            f'<small>{failed_links} failed link{ "s" if failed_links != 1 else "" } · '
            f'{failed_nodes} failed node{ "s" if failed_nodes != 1 else "" }</small></div>'
        )
        strategy_keys = ["intelligent", "hop", "constrained", "widest"]
        selected_strategy = algorithm.selectbox(
            "Routing algorithm", strategy_keys, label_visibility="collapsed",
            index=strategy_keys.index(sim.routing_strategy),
            format_func=strategy_label, key="routing_strategy_choice",
            help="The selected objective is executed on the live network. Baseline (Hop) uses hop count, while the standard twin remains the Dijkstra comparison.",
        )
        if selected_strategy != sim.routing_strategy:
            sim.routing_strategy = selected_strategy
            sim.recompute_both(label=f"Routing algorithm changed to {strategy_label(selected_strategy)}")
            st.rerun()


def _controls(sim: SimulationState) -> None:
    with st.container(key="controls"):
        playback = "Running · 1 s" if sim.running else "Paused"
        st.html(f'<div class="section-title">Simulation<small>{playback}</small></div>')
        presets = {
            "medium": "Medium city", "small": "Small demo",
            "large": "Large network", "acceptance": "4-node acceptance",
        }
        topo = st.selectbox("Network topology", list(presets), index=list(presets).index(sim.topology_name),
                            format_func=presets.get)
        if topo != sim.topology_name:
            sim.reset(topo)
            st.session_state["preset_outage"] = "Normal Operation"
            st.rerun()

        run, pause, step = st.columns([1, 1, 1.45])
        run.button("Run", type="primary", disabled=sim.running, use_container_width=True,
                   on_click=setattr, args=(sim, "running", True))
        pause.button("Pause", disabled=not sim.running, use_container_width=True,
                     on_click=setattr, args=(sim, "running", False))
        step.button("Next Step", disabled=sim.running, use_container_width=True,
                    on_click=sim.advance_step)
        sim.auto_recovery = st.toggle("Automatic Recovery", value=sim.auto_recovery)
        recover, reset = st.columns([1, 1.22])
        recover.button("Recover Now", disabled=sim.auto_recovery, use_container_width=True,
                       on_click=sim.manual_recover)
        reset.button("Reset Simulation", use_container_width=True, on_click=_reset_simulation, args=(sim,))
        _failure_controls(sim)


def _set_live_priority(sim: SimulationState, service_id: str, key: str) -> None:
    """Update the same demand on both networks before rendering the next frame."""
    priority = st.session_state[key]
    for services in (sim.services, sim.base_services):
        for service in services:
            if service.service_id == service_id:
                service.priority = priority
                break
    if sim.auto_recovery:
        sim.recompute_both(f"Updated priority for {service_id}")


def _quick_link_action(sim: SimulationState) -> None:
    link_id = st.session_state.get("map_link_target", sorted(sim.links)[0])
    if sim.links[link_id].status == "failed":
        sim.restore_link_both(link_id)
    else:
        sim.trigger_link_cut(link_id, reason="Quick action: link cut")


def _quick_node_action(sim: SimulationState) -> None:
    node_id = st.session_state.get("map_node_target", sorted(sim.nodes)[0])
    if sim.nodes[node_id].status == "failed":
        sim.restore_node_both(node_id)
    else:
        sim.trigger_node_outage(node_id, reason="Quick action: node outage")


def _quick_throttle(sim: SimulationState) -> None:
    link_id = st.session_state.get("map_link_target", sorted(sim.links)[0])
    sim.trigger_bandwidth_reduction(link_id, 50.0)


def _quick_congestion(sim: SimulationState) -> None:
    link_id = st.session_state.get("map_link_target", sorted(sim.links)[0])
    sim.trigger_congestion(link_id, float(st.session_state.get("map_congestion", 20.0)))


def _apply_fault_injection(sim: SimulationState) -> None:
    kind = st.session_state.get("fault_type", "Link cut")
    if kind == "Node outage":
        _quick_node_action(sim)
    elif kind == "Bandwidth reduction (-50%)":
        _quick_throttle(sim)
    elif kind == "Congestion increase":
        _quick_congestion(sim)
    else:
        _quick_link_action(sim)


def _restore_fault_injection(sim: SimulationState) -> None:
    kind = st.session_state.get("fault_type", "Link cut")
    if kind == "Node outage":
        node_id = st.session_state.get("map_node_target", sorted(sim.nodes)[0])
        sim.restore_node_both(node_id)
    else:
        link_id = st.session_state.get("map_link_target", sorted(sim.links)[0])
        sim.restore_link_both(link_id)


def _failure_controls(sim: SimulationState) -> None:
    with st.container(key="fault-injection"):
        st.html('<div class="fault-panel-title">Fault injection</div>')
        st.selectbox(
            "Failure type",
            ["Link cut", "Node outage", "Bandwidth reduction (-50%)", "Congestion increase"],
            key="fault_type",
        )
        kind = st.session_state.get("fault_type", "Link cut")
        if kind == "Node outage":
            st.selectbox("Target node", sorted(sim.nodes), key="map_node_target")
            node = sim.nodes[st.session_state.get("map_node_target", sorted(sim.nodes)[0])]
            used, capacity, status = (100.0, 100.0, "Failed") if node.status == "failed" else (0.0, 100.0, "Operational")
        else:
            link_ids = sorted(sim.links)
            default_link = "BANK1--DC1" if "BANK1--DC1" in link_ids else link_ids[0]
            st.selectbox("Target connection", link_ids, index=link_ids.index(default_link), key="map_link_target")
            link = sim.links[st.session_state.get("map_link_target", default_link)]
            used = min(max(link.allocated_bandwidth_mbps, 0.0), max(link.current_capacity_mbps, 1.0))
            capacity = max(link.current_capacity_mbps, link.original_capacity_mbps, 1.0)
            status = "Failed" if link.status == "failed" else link.status.title()
        ratio = min(max(used / capacity, 0.0), 1.0)
        st.html(
            f'<div class="fault-readout"><span>{used:.0f} / {capacity:.0f} Mbps</span>'
            f'<span>{escape(status)}</span></div>'
        )
        st.html(
            f'<div class="fault-capacity-track" role="meter" aria-label="Target utilization" '
            f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{ratio * 100:.1f}">'
            f'<span style="width:{ratio * 100:.1f}%"></span></div>'
        )
        apply, restore = st.columns(2, gap="small")
        apply.button("Apply Failure", type="primary", use_container_width=True,
                     on_click=_apply_fault_injection, args=(sim,))
        restore.button("Restore Connection", use_container_width=True,
                       on_click=_restore_fault_injection, args=(sim,))
        if kind == "Congestion increase":
            st.number_input("Congestion increase (Mbps)", min_value=1.0, value=20.0, step=1.0,
                            key="map_congestion", format="%g")


def _topology(sim: SimulationState) -> None:
    with st.container(key="canvas"):
        heading, motion, cascade, route = st.columns([.8, .7, .8, 1], vertical_alignment="center")
        heading.html('<div class="section-title">Network topology</div>')
        cascade.toggle("Cascading Failures", value=sim.cascading_enabled,
                       key="cascade_toggle", on_change=_set_cascade_enabled, args=(sim,))
        names = {s.service_id: s.service_name for s in sim.services}
        selected = route.selectbox(
            "Highlight Service Route", ["None", *names],
            format_func=lambda sid: "All routes" if sid == "None" else f"{sid} · {names[sid]}",
            label_visibility="collapsed",
        )
        svc = next((s for s in sim.services if s.service_id == selected), None)
        visible_services = [svc] if svc is not None else sim.services
        can_animate = any(s.status == "connected" and len(s.current_path) > 1 for s in visible_services)
        animate = motion.toggle(
            "Animate traffic", disabled=not can_animate,
            value=can_animate and st.session_state.get("traffic_motion", True),
            key="traffic_toggle" if can_animate else "traffic_unavailable",
        )
        if can_animate:
            # Remember the preference across outages and changes of page.
            st.session_state["traffic_motion"] = animate
        fig = build_network_figure(sim.nodes, sim.links, sim.services, title="",
                                   highlight_service_id=selected, height=340, animate_traffic=animate)
        st.plotly_chart(fig, theme=None, use_container_width=True, config={
            "displaylogo": False, "scrollZoom": False,
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
        })
        st.html(
            '<div class="legend"><span>Operational</span><span>High load</span>'
            '<span>Failed</span><span class="p1">P1 Emergency</span>'
            '<span class="p2">P2 Essential</span><span class="p3">P3 Best-effort</span>'
            '<span class="flow-arrow">Traffic direction</span></div>',
        )
        if svc is not None:
            path_info, priority = st.columns([1.35, 1], vertical_alignment="center")
            path_info.caption(format_path(svc.current_path) if svc.current_path else svc.last_decision_reason)
            key = f"live_priority_{svc.service_id}_{svc.priority}"
            priority.radio(
                f"Priority for {svc.service_name}", [1, 2, 3],
                index=svc.priority - 1, format_func=priority_label, horizontal=True,
                key=key, on_change=_set_live_priority, args=(sim, svc.service_id, key),
                help="Changes apply to both networks. In manual mode, click Recover Now to reroute.",
            )


# Only style reported states. Route changes and link load are separate signals.
_STATUS_STYLES = {
    "connected": ("#74E3AB", "#123329"),
    "unserved": ("#FF959F", "#401F2B"),
    "disconnected": ("#FF959F", "#401F2B"),
    "congested": ("#FFBD70", "#3D2A18"),
    "congestion": ("#FFBD70", "#3D2A18"),
    "rerouted": ("#8FC5FF", "#162F4B"),
    "pending": ("#F2D96B", "#353016"),
    "inactive": ("#B4BFCE", "#252E3B"),
}


def _status_style(value: str) -> str:
    colors = _STATUS_STYLES.get(value.casefold())
    if colors is None:
        return ""
    text, background = colors
    return f"color: {text}; background-color: {background}"


def _decision_card(d: DecisionRecord, names: Dict[str, str]) -> str:
    """Render the recorded decision without consulting current link conditions."""
    tone, badge = {
        "routed": ("green", "Routed"),
        "rerouted": ("blue", "Rerouted"),
        "unserved": ("red", "Unserved"),
        "backup_failover": ("amber", "Backup failover"),
    }.get(d.decision_type, ("neutral", d.decision_type.replace("_", " ").title()))
    name = escape(d.service_name)
    previous = escape(format_path(d.previous_path)) if d.previous_path else "None"
    route = escape(format_path(d.new_path)) if d.new_path else "No path"
    reason = escape(d.failure_reason[:1].upper() + d.failure_reason[1:])
    if d.deprioritized_services:
        competitors = ", ".join(names.get(sid, sid) for sid in d.deprioritized_services)
        reason += f' · Competes with {escape(competitors)}'

    requested = d.required_bandwidth_mbps
    if d.final_status == "connected":
        before = d.available_bandwidth_mbps
        figures = [
            ("Before", f"{before:g} Mbps"),
            ("Allocated", f"{requested:g} Mbps"),
            ("Remaining", f"{max(0, before - requested):g} Mbps"),
        ]
    else:
        # No selected path means there is no path capacity or latency to report.
        figures = [("Requested", f"{requested:g} Mbps"), ("Allocated", "0 Mbps")]
    if d.selected_latency_ms is not None:
        figures.append(("Latency / max", f"{d.selected_latency_ms:g} / {d.max_latency_ms:g} ms"))
    else:
        figures.append(("Max latency", f"{d.max_latency_ms:g} ms"))
    stats = "".join(
        f"<div><dt>{label}</dt><dd>{escape(value)}</dd></div>" for label, value in figures
    )
    return (
        f'<article class="decision-card" aria-label="{name}, step {d.step}">'
        f'<div class="decision-head"><strong>{name}</strong>'
        f'<span class="decision-badge {tone}">{escape(badge)}</span></div>'
        f'<div class="decision-meta">{escape(priority_label(d.priority))} priority · Step {d.step:03d}</div>'
        f'<div class="decision-algorithm">Algorithm · {escape(strategy_label(d.strategy))}</div>'
        f'<dl class="decision-path"><div><dt>Previous route</dt><dd>{previous}</dd></div>'
        f'<div><dt>New route</dt><dd>{route}</dd></div></dl>'
        f'<div class="decision-cause">{reason}</div>'
        f'<dl class="decision-stats">{stats}</dl>'
        f'<details><summary aria-label="Full explanation for {name}, step {d.step}">'
        f'Full explanation</summary><div>{escape(d.explanation)}</div></details></article>'
    )


def _render_decision_grid(records: list[DecisionRecord], names: Dict[str, str]) -> None:
    cards = "".join(_decision_card(d, names) for d in reversed(records))
    st.html(f'<div class="decision-grid">{cards}</div>')


def page_command_center(sim: SimulationState) -> None:
    m = sim.last_metrics
    degraded = m["failed_links"] or m["failed_nodes"] or m["disconnected_services"]
    busy = any(l.offered_ratio_pct >= 100 for l in sim.links.values())
    status = "Degraded" if degraded else "High load" if busy else "Operational"
    st.html(
        f'<div class="mast"><div class="mast-title"><h1>Command Center</h1>'
        '<small>Software-only simulated network</small></div>'
        f'<div class="state {status.lower().split()[0]}">'
        f'{status}</div><code>STEP {sim.step:03d}</code></div>',
    )
    _command_toolbar(sim)
    _render_top_metrics(sim)
    _render_ops_kpis(sim)
    canvas, actions = st.columns([3, 1.15], gap="medium", vertical_alignment="top")
    with actions:
        _controls(sim)
    with canvas:
        _topology(sim)

    canvas.html(
        f'<div class="section-title services">Service status <small>{m["connected_services"]} / '
        f'{m["total_services"]} connected</small></div>',
    )
    rows = [{
        "ID": s.service_id, "Service": s.service_name, "Priority": priority_label(s.priority),
        "Status": s.status.capitalize(), "Mbps": s.allocated_bandwidth_mbps,
        "Latency": fmt_metric(s.measured_latency_ms, " ms"), "Path": format_path(s.current_path),
    } for s in sim.services]
    table = pd.DataFrame(rows)
    if rows:
        # Keep the original compact Mbps display when Styler formats the table.
        table = table.style.format({"Mbps": "{:g}"}).map(_status_style, subset=["Status"])
    with canvas.container(key="service-table"):
        st.dataframe(table, hide_index=True, use_container_width=True)
    if len(sim.snapshots) > 1:
        with st.expander("Snapshot summary"):
            idx = st.slider("Inspect saved snapshot (the map stays live)", 0, len(sim.snapshots) - 1,
                            len(sim.snapshots) - 1, key="replay_slider")
            snap = sim.snapshots[idx]
            st.caption(
                f"Step {snap.step} · {snap.label} | Active failures: "
                f"{', '.join(snap.active_failures) or 'None'} | Critical availability: "
                f"{fmt_metric(snap.metrics.get('critical_availability_pct'), '%')}"
            )
    st.subheader("Recent decisions")
    recent = sim.decisions[-4:]
    if recent:
        names = {d.service_id: d.service_name for d in recent}
        _render_decision_grid(recent, names)

    st.divider()
    st.caption(
        "*Resilience Score is a project-defined simulation indicator "
        "(45% Critical Availability + 25% Flow Success + 20% Bandwidth Fulfillment + 10% Recovery Performance)."
    )
    b_col, t_col = st.columns([1.2, 1.8])
    with b_col:
        st.plotly_chart(build_comparison_bar(sim.baseline_metrics, sim.last_metrics), use_container_width=True)
    with t_col:
        comp_df = pd.DataFrame(
            [
                {"Metric": "Critical Availability (%)", "Baseline": fmt_metric(sim.baseline_metrics.get("critical_availability_pct"), "%"), "NetRescue AI": fmt_metric(sim.last_metrics.get("critical_availability_pct"), "%")},
                {"Metric": "Flow Success (%)", "Baseline": fmt_metric(sim.baseline_metrics.get("flow_success_pct"), "%"), "NetRescue AI": fmt_metric(sim.last_metrics.get("flow_success_pct"), "%")},
                {"Metric": "Bandwidth Fulfillment (%)", "Baseline": fmt_metric(sim.baseline_metrics.get("bandwidth_fulfillment_pct"), "%"), "NetRescue AI": fmt_metric(sim.last_metrics.get("bandwidth_fulfillment_pct"), "%")},
                {"Metric": "Avg Latency (ms)", "Baseline": fmt_metric(sim.baseline_metrics.get("avg_latency_ms"), " ms"), "NetRescue AI": fmt_metric(sim.last_metrics.get("avg_latency_ms"), " ms")},
                {"Metric": "Disconnected Flows", "Baseline": str(sim.baseline_metrics.get("disconnected_services", 0)), "NetRescue AI": str(sim.last_metrics.get("disconnected_services", 0))},
                {"Metric": "Cascading Failures", "Baseline": str(sim.baseline_metrics.get("cascading_failures", 0)), "NetRescue AI": str(sim.last_metrics.get("cascading_failures", 0))},
                {"Metric": "Algorithm Exec (ms)", "Baseline": f"{sim.baseline_metrics.get('algorithm_exec_time_ms', 0):.3f}", "NetRescue AI": f"{sim.last_metrics.get('algorithm_exec_time_ms', 0):.3f}"},
            ]
        )
        st.dataframe(comp_df, hide_index=True, use_container_width=True)


def page_network_editor(sim: SimulationState) -> None:
    st.title("Network Editor")
    st.caption(
        "Edit the simulated network. Removing a node also deletes its links. Use Command Center to simulate an outage."
    )

    t1, t2, t3 = st.tabs(["Nodes", "Links", "Service requirements"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Add Node")
            nid = st.text_input("Node ID", value="NEW1")
            dname = st.text_input("Display Name", value="New Gateway")
            ntype = st.selectbox("Node Type", NODE_TYPES)
            nx_coord = st.number_input("X coordinate", value=5.0)
            ny_coord = st.number_input("Y coordinate", value=5.0)
            if st.button("Add Node"):
                ok, msg = add_node(sim.nodes, nid, dname, ntype, nx_coord, ny_coord)
                if ok:
                    add_node(sim.base_nodes, nid, dname, ntype, nx_coord, ny_coord)
                    sim.recompute_both(f"Added node {nid}")
                    st.success(msg)
                else:
                    st.error(msg)
        with c2:
            st.subheader("Remove Node")
            r_nid = st.selectbox("Node to remove", sorted(sim.nodes.keys()))
            if st.button("Remove Node"):
                ok, msg = remove_node(sim.nodes, sim.links, r_nid)
                if ok:
                    remove_node(sim.base_nodes, sim.base_links, r_nid)
                    sim.recompute_both(f"Removed node {r_nid}")
                    st.success(msg)
                else:
                    st.error(msg)

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Add Link")
            nlist = sorted(sim.nodes.keys())
            src = st.selectbox("Source", nlist, key="add_src")
            dst = st.selectbox("Destination", nlist, index=min(1, len(nlist) - 1), key="add_dst")
            cap = st.number_input("Capacity (Mbps)", min_value=0.0, value=40.0)
            lat = st.number_input("Base Latency (ms)", min_value=0.0, value=6.0)
            if st.button("Add Link"):
                ok, msg = add_link(sim.nodes, sim.links, src, dst, cap, lat)
                if ok:
                    add_link(sim.base_nodes, sim.base_links, src, dst, cap, lat)
                    sim.recompute_both(f"Added link {src}--{dst}")
                    st.success(msg)
                else:
                    st.error(msg)
        with c2:
            st.subheader("Edit Existing Link")
            elid = st.selectbox("Link", sorted(sim.links.keys()), key="edit_lid")
            ecap = st.number_input("New Capacity (Mbps)", min_value=0.0, value=float(sim.links[elid].original_capacity_mbps))
            elat = st.number_input("New Base Latency (ms)", min_value=0.0, value=float(sim.links[elid].base_latency_ms))
            if st.button("Update Link"):
                ok, msg = edit_link(sim.links, elid, capacity_mbps=ecap, latency_ms=elat)
                if ok:
                    edit_link(sim.base_links, elid, capacity_mbps=ecap, latency_ms=elat)
                    sim.recompute_both(f"Edited link {elid}")
                    st.success(msg)
                else:
                    st.error(msg)

    with t3:
        if "editor_feedback" in st.session_state:
            st.success(st.session_state.pop("editor_feedback"))
        col_widths = [2.55, 1.25, 1.35, 1.35, 0.73]
        with st.container(key="requirements"):
            hdr = st.columns(col_widths)
            for col, label in zip(hdr, ("Service / route", "Priority", "Bandwidth (Mbps)", "Max latency (ms)", "Action")):
                col.html(f'<div class="col-label">{label}</div>')

            for s in sim.services:
                cols = st.columns(col_widths, vertical_alignment="center")
                source = sim.nodes.get(s.source)
                target = sim.nodes.get(s.destination)
                details = f"{source.display_name if source else s.source} to {target.display_name if target else s.destination}"
                if s.status != "connected":
                    details += f" | {s.last_decision_reason}"
                badge = '<em>Unserved</em>' if s.status != "connected" else ""
                cols[0].html(
                    f'<div class="svc" title="{escape(details)}"><b>{escape(s.service_name)}</b>'
                    f'<span>{escape(s.service_id)} &nbsp; {escape(s.source)} &rarr; {escape(s.destination)} {badge}</span></div>',
                )
                new_p = cols[1].selectbox(
                    f"Priority for {s.service_name}",
                    [1, 2, 3],
                    index=s.priority - 1,
                    label_visibility="collapsed",
                    key=f"p_{s.service_id}",
                    format_func=lambda p: priority_label(p),
                )
                new_bw = cols[2].number_input(
                    f"Bandwidth (Mbps) for {s.service_name}",
                    min_value=0.5,
                    value=float(s.bandwidth_mbps),
                    label_visibility="collapsed",
                    key=f"bw_{s.service_id}",
                )
                new_lat = cols[3].number_input(
                    f"Max latency (ms) for {s.service_name}",
                    min_value=1.0,
                    value=float(s.max_latency_ms),
                    label_visibility="collapsed",
                    key=f"lat_{s.service_id}",
                )
                if cols[4].button("Apply", key=f"ap_{s.service_id}", use_container_width=True):
                    s.priority, s.bandwidth_mbps, s.max_latency_ms = new_p, new_bw, new_lat
                    for bs in sim.base_services:
                        if bs.service_id == s.service_id:
                            bs.priority, bs.bandwidth_mbps, bs.max_latency_ms = new_p, new_bw, new_lat
                    if sim.auto_recovery:
                        sim.recompute_both(f"Updated service {s.service_id}")
                    st.session_state["editor_feedback"] = (
                        f"Saved {s.service_name}: {priority_label(new_p)}, "
                        f"{new_bw:.1f} Mbps, max {new_lat:.1f} ms."
                    )
                    st.rerun()

        with st.expander("Service details and units"):
            st.caption("Bandwidth is the requested rate in megabits per second. Maximum latency is the allowed delay in milliseconds. Lower limits are stricter.")
            for svc in sim.services:
                source = sim.nodes.get(svc.source)
                target = sim.nodes.get(svc.destination)
                st.write(f"{svc.service_id} · {svc.service_name} · "
                         f"{source.display_name if source else svc.source} → {target.display_name if target else svc.destination}")
                st.caption(f"{svc.status.capitalize()} · {svc.last_decision_reason}")

        with st.expander("Add New Service Request"):
            nlist = sorted(sim.nodes.keys())
            sc1, sc2, sc3, sc4 = st.columns(4)
            new_sid = sc1.text_input("Service ID", value=f"SVC-{len(sim.services)+1:02d}")
            new_sname = sc2.text_input("Service Name", value="Emergency Backup Feed")
            new_src = sc3.selectbox("Source", nlist, key="ns_src")
            new_dst = sc4.selectbox("Destination", nlist, index=min(1, len(nlist) - 1), key="ns_dst")
            sp1, sp2, sp3 = st.columns(3)
            np_val = sp1.selectbox("Priority Class", [1, 2, 3], format_func=lambda p: f"{p} - {priority_label(p)}")
            nbw = sp2.number_input("Bandwidth (Mbps)", min_value=0.5, value=float(PRIORITY_CLASSES[np_val]["default_bandwidth_mbps"]))
            nlat = sp3.number_input("Max Latency (ms)", min_value=1.0, value=float(PRIORITY_CLASSES[np_val]["default_max_latency_ms"]))
            if st.button("Add Service"):
                if not new_sid.strip() or any(s.service_id == new_sid for s in sim.services):
                    st.error("Enter a unique service ID.")
                    return
                if new_src == new_dst:
                    st.error("Choose two different endpoints.")
                    return
                req = ServiceRequest(new_sid, new_sname, new_src, new_dst, np_val, nbw, nlat, order_index=len(sim.services))
                sim.services.append(req)
                sim.base_services.append(ServiceRequest(new_sid, new_sname, new_src, new_dst, np_val, nbw, nlat, order_index=len(sim.base_services)))
                sim.recompute_both(f"Added service {new_sid}")
                st.success(f"Added {new_sid}.")
                st.rerun()


def page_disaster_simulator(sim: SimulationState) -> None:
    st.title("Disaster Scenario Lab")
    st.caption("Reusable fictional scenarios loading real topology and traffic conditions.")

    scenarios = {
        "Coastal Cyclone": "cyclone.json",
        "Festival Traffic Surge": "traffic_surge.json",
        "Central Router Outage": "router_outage.json",
        "Cascading Network Collapse": "cascade.json",
    }
    choice = st.selectbox("Select Disaster Scenario", list(scenarios.keys()))
    data = _load_scenario_file(scenarios[choice])
    st.info(data["description"])

    severity = st.slider("Scenario Severity Multiplier", 0.5, 1.5, 1.0, step=0.1)
    thresh = st.slider("Cascade Overload Threshold (%)", 80, 180, int(data.get("overload_threshold_pct", 120)), step=5)

    c1, c2, c3 = st.columns(3)
    if c1.button("Load Scenario", type="primary", use_container_width=True):
        data["overload_threshold_pct"] = thresh
        _apply_scenario(sim, data, severity=severity)
        st.rerun()
    if c2.button("Advance Cascade Step", use_container_width=True):
        sim.overload_threshold_pct = float(thresh)
        evs = sim.advance_step()
        if evs:
            st.warning(f"Triggered {len(evs)} secondary cascading failure(s)!")
        st.rerun()
    if c3.button("Reset to Healthy", use_container_width=True):
        sim.reset(sim.topology_name)
        st.rerun()

    _render_top_metrics(sim)
    st.plotly_chart(
        build_network_figure(sim.nodes, sim.links, sim.services, title=f"Scenario: {sim.scenario_name} (Step {sim.step})", height=460),
        use_container_width=True,
    )

    st.subheader("Event & Cascade Timeline")
    if sim.events:
        st.dataframe(pd.DataFrame([e.to_dict() for e in reversed(sim.events)]), hide_index=True, use_container_width=True)
    else:
        st.caption("No failure events recorded yet. Load a scenario above.")


def page_twin_comparison(sim: SimulationState) -> None:
    st.title("Twin Network Comparison")
    st.caption("Identical topology, capacities, coordinates, services, and failures — Baseline vs NetRescue AI.")

    link_ids = sorted(sim.links.keys())
    c1, c2, c3 = st.columns([2, 1, 1])
    target_link = c1.selectbox("Shared Failure Target (Link)", link_ids, key="twin_link")
    if c2.button("Fail Both Networks", type="primary", use_container_width=True):
        sim.trigger_link_cut(target_link, reason="Twin comparison failure")
        st.rerun()
    if c3.button("Reset Twins", use_container_width=True):
        sim.reset(sim.topology_name)
        st.rerun()

    left, right = st.columns(2)
    with left:
        st.subheader("Standard routing")
        bm = sim.baseline_metrics
        st.metric("Critical Availability", fmt_metric(bm.get("critical_availability_pct"), "%"))
        st.metric("Flow Success", fmt_metric(bm.get("flow_success_pct"), "%"))
        st.plotly_chart(
            build_network_figure(sim.base_nodes, sim.base_links, sim.base_services, title="Standard routing (FIFO / Dijkstra)", height=420),
            use_container_width=True,
        )
    with right:
        st.subheader("Priority-aware routing")
        im = sim.last_metrics
        st.metric("Critical Availability", fmt_metric(im.get("critical_availability_pct"), "%"))
        st.metric("Flow Success", fmt_metric(im.get("flow_success_pct"), "%"))
        st.plotly_chart(
            build_network_figure(sim.nodes, sim.links, sim.services, title="Priority-aware routing (NetRescue AI)", height=420),
            use_container_width=True,
        )

    diff_crit = (im.get("critical_availability_pct") or 0.0) - (bm.get("critical_availability_pct") or 0.0)
    st.info(
        f"**Why outcomes differ:** Baseline processes services in fixed order ignoring priority, "
        f"while NetRescue processes Critical flows first and avoids congested links. "
        f"Current critical availability difference: **{diff_crit:+.1f}%** "
        f"(Positive favors NetRescue AI; 0% means equal; negative favors Baseline)."
    )


def page_benchmark_lab(sim: SimulationState) -> None:
    st.title("Benchmark Lab")
    st.caption("Seeded, reproducible experiments comparing Baseline vs NetRescue AI on identical failure schedules.")

    c1, c2, c3, c4 = st.columns(4)
    topo = c1.selectbox("Topology", ["medium", "small", "large"], key="bm_topo")
    seed = int(c2.number_input("Random Seed", value=42, step=1))
    num_exp = c3.selectbox("Experiments", [10, 25, 50, 100], index=1)
    sim_fails = int(c4.number_input("Simultaneous Failures", min_value=1, max_value=5, value=2))

    d1, d2, d3 = st.columns(3)
    fail_prob = d1.slider("Failure Probability", 0.1, 1.0, 1.0, step=0.1)
    demand_mult = d2.slider("Demand Multiplier", 0.5, 2.0, 1.0, step=0.1)
    overload_t = d3.slider("Overload Threshold (%)", 100, 180, 120, step=5)

    if st.button("Run Reproducible Benchmark", type="primary"):
        with st.spinner("Running seeded experiments..."):
            st.session_state["benchmark_result"] = run_benchmark(
                topology_name=topo,
                seed=seed,
                num_experiments=num_exp,
                failure_probability=fail_prob,
                simultaneous_failures=sim_fails,
                demand_multiplier=demand_mult,
                overload_threshold_pct=float(overload_t),
            )

    res = st.session_state.get("benchmark_result")
    if res:
        k1, k2, k3 = st.columns(3)
        k1.metric("NetRescue Wins", res["wins"])
        k2.metric("Ties", res["ties"])
        k3.metric("Baseline Wins", res["losses"])

        st.plotly_chart(build_benchmark_chart(res), use_container_width=True)

        df = pd.DataFrame(res["records"])
        st.dataframe(df, hide_index=True, use_container_width=True)

        st.download_button(
            "Download Results (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"netrescue_benchmark_seed{res['seed']}.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Results (JSON)",
            json.dumps(res, indent=2).encode("utf-8"),
            file_name=f"netrescue_benchmark_seed{res['seed']}.json",
            mime="application/json",
        )


def page_predictive_ml(sim: SimulationState) -> None:
    st.title("Predictive Failure Intelligence (ML)")
    st.caption(
        "Trained exclusively on **synthetic simulation data** generated inside NetRescue AI. "
        "Not validated on real-world ISP traffic."
    )

    seed = int(st.number_input("ML Training Seed", value=42, step=1))
    if st.button("Train Overload Predictor (Random Forest)", type="primary"):
        with st.spinner("Generating synthetic scenario runs and training model..."):
            st.session_state["ml_result"] = train_overload_model(seed=seed, num_runs=18)

    ml_res = st.session_state.get("ml_result")
    if not ml_res:
        st.info("Click **Train Overload Predictor** to generate synthetic data, train a RandomForestClassifier, and evaluate it against a utilization-threshold baseline.")
        return

    if not ml_res.get("available"):
        st.warning(f"Model unavailable: {ml_res.get('reason')}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train Samples", ml_res["train_samples"])
    c2.metric("Test Samples", ml_res["test_samples"])
    c3.metric("Positive Events", ml_res["positive_events"])
    c4.metric("F1 Score (RF vs Baseline)", f"{ml_res['f1']:.3f} vs {ml_res['baseline_f1']:.3f}")

    m_df = pd.DataFrame(
        [
            {"Model": "Random Forest (synthetic)", "Precision": ml_res["precision"], "Recall": ml_res["recall"], "F1": ml_res["f1"]},
            {"Model": "Threshold Baseline (≥85%)", "Precision": ml_res["baseline_precision"], "Recall": ml_res["baseline_recall"], "F1": ml_res["baseline_f1"]},
        ]
    )
    st.dataframe(m_df, hide_index=True, use_container_width=True)
    st.plotly_chart(build_feature_importance_chart(ml_res["feature_importances"]), use_container_width=True)

    st.subheader("Live Link Risk Predictions")
    risk_df = predict_link_risks(ml_res["model"], sim.nodes, sim.links)
    st.dataframe(risk_df[["link_id", "risk_category", "risk_probability", "utilization_pct", "offered_ratio_pct", "active_nearby_failures"]], hide_index=True, use_container_width=True)


def _first_history_page() -> None:
    st.session_state["history_page"] = 1


def _reset_history_filters() -> None:
    for key in ("history_service", "history_type", "history_status"):
        st.session_state[key] = "All"
    _first_history_page()


def _history_table(records: list[DecisionRecord]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "ID": d.decision_id,
            "Step": d.step,
            "Service": d.service_name,
            "Priority": priority_label(d.priority),
            "Type": d.decision_type,
            "Algorithm": strategy_label(d.strategy),
            "Status": d.final_status,
            "Explanation": d.explanation,
        }
        for d in reversed(records)
    ])


def page_decision_history(sim: SimulationState) -> None:
    names = {s.service_id: s.service_name for s in sim.services}
    names.update((d.service_id, d.service_name) for d in sim.decisions)

    with st.container(key="history"):
        title, mode = st.columns([3, 1], vertical_alignment="center")
        title.title("Decision History")
        view = mode.radio(
            "History view", ["Cards", "Table"], horizontal=True, label_visibility="collapsed",
            key="history_view", on_change=_first_history_page,
        )
        with st.container(key="history_filters"):
            service, decision, status, reset = st.columns([2, 1.35, 1.2, .9], vertical_alignment="bottom")
            svc_f = service.selectbox(
                "Filter by Service", ["All", *names], key="history_service",
                format_func=lambda sid: f"{sid} · {names[sid]}" if sid in names else sid,
                on_change=_first_history_page,
            )
            type_f = decision.selectbox(
                "Filter by Decision Type", ["All", "routed", "rerouted", "unserved", "backup_failover"],
                format_func=lambda t: t.replace("_", " ").capitalize(), key="history_type",
                on_change=_first_history_page,
            )
            status_f = status.selectbox(
                "Filter by Status", ["All", "connected", "unserved"], format_func=str.capitalize,
                key="history_status", on_change=_first_history_page,
            )
            reset.button("Reset filters", on_click=_reset_history_filters, use_container_width=True)

        filtered = filter_decisions(sim.decisions, service_id=svc_f, decision_type=type_f, status=status_f)
        total = len(filtered)
        if not total:
            st.subheader("Routing decisions")
            if sim.decisions:
                st.info("No decisions match these filters. Change a filter or select Reset filters.")
            else:
                st.info("No decisions recorded yet. Run a simulation in Command Center to see routing decisions.")
            return

        per_page = 8 if view == "Cards" else 100
        pages = (total + per_page - 1) // per_page
        heading = st
        page = 1
        if pages > 1:
            heading, jump = st.columns([4, 1], vertical_alignment="center")
            page = jump.number_input("Page", min_value=1, max_value=pages, step=1, key="history_page")
        start = (page - 1) * per_page
        end = min(start + per_page, total)
        # Slice from the newest end before generating any cards or table rows.
        visible = filtered[total - end:total - start]
        count = f"{start + 1}–{end} of {total}" if pages > 1 else str(total)
        page_label = f" · Page {page} of {pages}" if pages > 1 else ""
        heading.html(
            '<div class="history-heading"><h2>Routing decisions</h2>'
            f'<span>{count}</span><small>Newest first{page_label}</small></div>'
        )
        if view == "Cards":
            _render_decision_grid(visible, names)
        else:
            st.dataframe(_history_table(visible), hide_index=True, use_container_width=True)
            if pages > 1:
                st.download_button(
                    "Download all filtered decisions (CSV)",
                    lambda: _history_table(filtered).to_csv(index=False).encode("utf-8"),
                    file_name="routing_decisions.csv", mime="text/csv",
                )


def _report_services(sim: SimulationState) -> list[dict]:
    """Compare current connectivity by service ID, independent of decision history."""
    standard = {s.service_id: s for s in sim.base_services}
    priority = {s.service_id: s for s in sim.services}
    rows = []
    for sid in dict.fromkeys([*priority, *standard]):
        base, current = standard.get(sid), priority.get(sid)
        svc = current or base
        if base is None or current is None:
            effect = "Not comparable"
        elif (base.status == "connected") == (current.status == "connected"):
            effect = "Unchanged"
        else:
            effect = "Gained" if current.status == "connected" else "Lost"
        rows.append({
            "service_id": sid, "service_name": svc.service_name, "priority": svc.priority,
            "connectivity_with_priority": effect,
            "standard": base.to_dict() if base else None,
            "priority_routing": current.to_dict() if current else None,
        })
    return sorted(rows, key=lambda r: (r["connectivity_with_priority"] == "Unchanged", r["priority"]))


def _report_summary(rows: list[dict]) -> tuple[str, str, str]:
    gained = [r["service_name"] for r in rows if r["connectivity_with_priority"] == "Gained"]
    lost = [r["service_name"] for r in rows if r["connectivity_with_priority"] == "Lost"]
    if not rows:
        return "blue", "No services", "There are no service requests to compare."
    if any(r["connectivity_with_priority"] == "Not comparable" for r in rows):
        return "amber", "Partial comparison", "Some service IDs are missing from one network."
    connected = sum(r["priority_routing"]["status"] == "connected" for r in rows)
    if gained and lost:
        if len(gained) == len(lost) == 1:
            text = (f"Both strategies connected {connected} of {len(rows)} services. "
                    f"Priority routing served {gained[0]} instead of {lost[0]}.")
        else:
            text = (f"Priority routing connected {len(gained)} services that standard routing did not. "
                    f"Standard routing alone connected {len(lost)}.")
        return "amber", "Trade-off", text
    if gained:
        text = (f"Only priority routing connected {gained[0]}." if len(gained) == 1
                else f"Priority routing connected {len(gained)} additional services.")
        return "green", "More connected", text
    if lost:
        text = (f"Only standard routing connected {lost[0]}." if len(lost) == 1
                else f"Standard routing connected {len(lost)} additional services.")
        return "red", "Fewer connected", text
    text = f"Both strategies connected the same {connected} of {len(rows)} services."
    if not connected:
        text = "Neither strategy connected any of the requested services."
    elif connected == len(rows):
        text = "Both strategies connected the requested service." if connected == 1 else f"Both strategies connected all {connected} services."
    return "blue", "Connectivity tie", text


def _report_metrics(label: str, metrics: dict) -> str:
    duration = metrics["recovery_duration_steps"]
    recovery = "Unrecovered" if duration is None else f"{duration} step" + ("" if duration == 1 else "s")
    status = metrics.get("critical_status", "")
    if not metrics["critical_total"]:
        recovery = "N/A"
    elif status == "Recovery pending":
        recovery = status
    elif status and duration == 0:
        recovery = f"{status} · 0 steps"
    values = [
        fmt_metric(metrics["critical_availability_pct"], "%"),
        fmt_metric(metrics["flow_success_pct"], "%"),
        fmt_metric(metrics["bandwidth_served_mbps"], " Mbps"),
        fmt_metric(metrics["avg_latency_ms"], " ms"),
        recovery,
    ]
    cells = "".join(f"<td>{escape(value)}</td>" for value in values)
    return f'<tr><th scope="row">{label}</th>{cells}</tr>'


def _report_service_row(row: dict) -> str:
    def path(service: dict | None) -> str:
        if service is None:
            return "Not recorded"
        if service["status"] != "connected":
            return escape(service["status"].capitalize())
        return escape(format_path(service["current_path"])) if service["current_path"] else "Connected"

    effect = row["connectivity_with_priority"]
    tone = {"Gained": "green", "Lost": "red", "Unchanged": "blue"}.get(effect, "amber")
    if effect == "Unchanged":
        if row["standard"]["status"] == "connected":
            effect = "Both connected"
        else:
            tone, effect = "amber", "Neither connected"
    return (
        f'<tr><th scope="row">{escape(row["service_name"])}</th>'
        f'<td>{escape(priority_label(row["priority"]))}</td>'
        f'<td>{path(row["standard"])}</td><td>{path(row["priority_routing"])}</td>'
        f'<td><span class="decision-badge {tone}">{escape(effect)}</span></td></tr>'
    )


def _report_panels(sim: SimulationState, rows: list[dict]) -> None:
    tone, badge, summary = _report_summary(rows)
    topology = {"medium": "Medium city", "small": "Small demo", "large": "Large network",
                "acceptance": "4-node acceptance"}.get(sim.topology_name, sim.topology_name)
    event = sim.events[-1] if sim.events else None
    context = f"{topology} · Scenario “{sim.scenario_name}” · Step {sim.step:03d}"
    if event:
        context += f" · Last event at step {event.step} — {event.event_type.replace('_', ' ')} ({event.component})"
    changes = sum(r["connectivity_with_priority"] in ("Gained", "Lost") for r in rows)
    st.html(
        f'<div class="report-context">{escape(context)}</div>'
        f'<div class="report-summary"><span class="decision-badge {tone}">{badge}</span>'
        f'<div>{escape(summary)}</div></div>'
        '<h2>Routing comparison</h2>'
        '<div class="report-scroll"><table aria-label="Routing comparison"><thead><tr>'
        '<th>Strategy</th><th>Critical availability</th><th>Flow success</th>'
        '<th>Bandwidth served</th><th>Mean latency</th><th>Critical recovery</th></tr></thead><tbody>'
        + _report_metrics("Standard", sim.baseline_metrics)
        + _report_metrics("Priority", sim.last_metrics)
        + '</tbody></table></div>'
        '<div class="report-section"><h2>Service impact</h2>'
        f'<span>{changes} of {len(rows)} changed with priority</span></div>'
        + ('<div class="report-scroll"><table class="report-services" aria-label="Service connectivity">'
           '<thead><tr><th>Service</th><th>Priority</th><th>Standard routing</th><th>Priority routing</th>'
           '<th>Connectivity</th></tr></thead><tbody>'
           + "".join(_report_service_row(r) for r in rows) + '</tbody></table></div>' if rows else "")
    )


def page_reports(sim: SimulationState) -> None:
    services = _report_services(sim)
    report = {
        "scenario": sim.scenario_name,
        "topology": sim.topology_name,
        "step": sim.step,
        "intelligent_metrics": sim.last_metrics,
        "baseline_metrics": sim.baseline_metrics,
        "resilience_score": sim.get_resilience_score(),
        "events": [e.to_dict() for e in sim.events],
        "decisions_included": min(50, len(sim.decisions)),
        "decisions_total": len(sim.decisions),
        "decisions": [d.to_dict() for d in sim.decisions[-50:]],
        "service_comparison": services,
    }
    with st.container(key="reports"):
        title, export = st.columns([1.8, 1], vertical_alignment="center")
        title.title("Reports & Export")
        export.download_button(
            "Download Full Simulation Report (JSON)",
            json.dumps(report, indent=2).encode("utf-8"),
            file_name="netrescue_simulation_report.json",
            mime="application/json",
            use_container_width=True,
        )
        _report_panels(sim, services)
        with st.expander("View raw JSON"):
            st.caption(f"Recent decisions included · {report['decisions_included']} of {report['decisions_total']}")
            st.json(report)


def page_about() -> None:
    st.title("About & Methodology")
    st.markdown(
        """
**NetRescue AI** is a software-only network resilience simulator built for **IGNITE 2026**.

### Key Modeling Assumptions
- **Undirected Shared-Capacity Graph**: Modeled with NetworkX; traffic in either direction consumes the same physical link capacity pool.
- **Single-Path Unsplittable Flows**: Each service receives its full requested bandwidth on one valid path or is marked unserved with an explicit reason.
- **Bounded Congestion Latency**: Delay increases smoothly with offered load ratio and is capped to stay numerically stable and avoid division-by-zero errors.
- **Heuristic Routing**: NetRescue sorts by `(priority, max_latency, -bandwidth, order_index)` and scores bounded candidate paths. It does **not** guarantee a globally optimal solution.
- **Cascading Failures**: A link exceeding the configured overload threshold (default 120%) for 2 consecutive logical steps triggers a simulated secondary failure.
- **Rule-Based vs ML**: All routing decisions and explanations are **deterministic and rule-based**. The optional Predictive Intelligence page uses scikit-learn on synthetic runs and is **advisory only**.

### Beginner-Friendly Glossary
- **Mbps (Megabits per second)**: How much data a link can carry or a service needs per second.
- **ms (milliseconds)**: Network delay (latency). Lower ms means faster response; max latency is the strictest limit allowed.
- **Flow**: One service's end-to-end communication request (e.g., Hospital → Data Center).
- **Capacity**: Maximum physical bandwidth a link can carry.
- **Congestion**: When offered traffic demand approaches or exceeds a link's capacity, increasing delay.
- **Cascade**: A chain reaction where one failure pushes traffic onto backup links and overloads them.
- **Baseline**: Standard shortest-path routing (Dijkstra) processed in fixed order without considering priority.
- **Seed**: A number used to initialize random failure generation so experiments are 100% repeatable.
        """
    )


def main() -> None:
    sim = _get_sim()
    css = (Path(__file__).resolve().parent / "ui" / "console.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")
    st.sidebar.html(
        '<div class="brand">'
        '<div>NetRescue <b>AI</b><small>NETWORK SIMULATOR</small></div></div>'
        '<div class="eyebrow">Workspace</div>',
    )
    page = st.sidebar.radio(
        "Navigation",
        [
            "Command Center",
            "Network Editor",
            "Disaster Simulator",
            "Twin Network Comparison",
            "Benchmark Lab",
            "Predictive Intelligence",
            "Decision History",
            "Reports",
            "About and Methodology",
        ],
        label_visibility="collapsed",
    )
    if page != "Command Center":
        sim.running = False
    if page == "Command Center":
        page_command_center(sim)
        if sim.running:
            # Reject immediate rerenders, allowing slight jitter in the one-second timer.
            _playback_clock(sim, sim.step, time.monotonic() + 0.9)
    elif page == "Network Editor":
        page_network_editor(sim)
    elif page == "Disaster Simulator":
        page_disaster_simulator(sim)
    elif page == "Twin Network Comparison":
        page_twin_comparison(sim)
    elif page == "Benchmark Lab":
        page_benchmark_lab(sim)
    elif page == "Predictive Intelligence":
        page_predictive_ml(sim)
    elif page == "Decision History":
        page_decision_history(sim)
    elif page == "Reports":
        page_reports(sim)
    else:
        page_about()

    st.sidebar.html(
        f'<div class="session"><div class="eyebrow">Simulation</div>'
        f'<strong>{escape(sim.scenario_name)}</strong>'
        f'<p>Step <b>{sim.step:03d}</b></p><p>Auto recovery <b>{"ON" if sim.auto_recovery else "OFF"}</b></p>'
        '<small>Software-only simulated network</small></div>',
    )


if __name__ == "__main__":
    main()
