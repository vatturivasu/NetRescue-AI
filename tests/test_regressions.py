"""Regression tests for bugs identified in the project-specific audit."""

from __future__ import annotations

from core.cascade import run_cascade_until_stable
from core.models import ServiceRequest
from core.routing import run_routing
from core.simulation import SimulationState
from core.topology import create_acceptance_topology, create_medium_topology


def test_cutting_both_paths_reports_unrecovered_not_one_step():
    """Cutting A--B then A--C leaves 0 connected services -> recovery_steps must be None."""
    sim = SimulationState("acceptance")
    sim.trigger_link_cut("A--B")
    sim.trigger_link_cut("A--C")

    assert sim.last_metrics["connected_services"] == 0
    assert sim.last_metrics["recovery_duration_steps"] is None
    assert sim.baseline_metrics["recovery_duration_steps"] is None


def test_manual_mode_zero_capacity_stops_traffic_immediately():
    """With auto_recovery=False, 100% BW reduction on A--B must drop traffic immediately."""
    sim = SimulationState("acceptance")
    sim.auto_recovery = False
    sim.trigger_bandwidth_reduction("A--B", 100.0)

    assert sim.links["A--B"].allocated_bandwidth_mbps == 0.0
    assert any(s.status == "unserved" for s in sim.services)
    assert all(
        "B" not in s.current_path for s in sim.services if s.status == "connected"
    )
    assert sim.last_metrics["recovery_duration_steps"] is None


def test_impossible_standalone_demand_not_blamed_on_priority():
    """A normal service requesting 5000 Mbps fails due to link capacity, not priority."""
    nodes, links, _ = create_acceptance_topology()
    svcs = [
        ServiceRequest(
            "S-HUGE",
            "Huge Normal Flow",
            "A",
            "D",
            priority=3,
            bandwidth_mbps=5000.0,
            max_latency_ms=100.0,
        )
    ]
    run_routing(nodes, links, svcs, strategy="intelligent", step=0)
    assert svcs[0].status == "unserved"
    reason = svcs[0].last_decision_reason.lower()
    assert "no competing traffic" in reason or "link capacity" in reason
    assert "priority" not in reason


def test_cascade_no_cut_control_is_stable():
    """Without a primary cut or injected congestion, no secondary failures should occur."""
    nodes, links, services = create_medium_topology()
    run_routing(nodes, links, services, strategy="intelligent", step=0)
    events, depth, secondary = run_cascade_until_stable(
        nodes, links, services, start_step=1, overload_threshold_pct=120.0, consecutive_steps_to_fail=2
    )
    assert secondary == 0
    assert depth == 0
    assert events == []
