"""Comprehensive pytest suite for NetRescue AI.

Covers all 25+ required checks plus the 4-node acceptance demonstration.
"""

from __future__ import annotations

import copy

from core.benchmark import generate_failure_schedule, run_benchmark
from core.cascade import run_cascade_until_stable
from core.failures import apply_bandwidth_reduction, apply_congestion, fail_link, fail_node, restore_link
from core.metrics import compute_metrics
from core.models import STATUS_FAILED, ServiceRequest
from core.routing import run_routing
from core.simulation import SimulationState
from core.topology import (
    add_link,
    add_node,
    clone_network_state,
    create_acceptance_topology,
    create_medium_topology,
    create_small_topology,
)


def test_acceptance_demo_four_node():
    """Exact 4-node acceptance demonstration: A-B-D (10ms) and A-C-D (20ms)."""
    orig_n, orig_l, orig_s = create_acceptance_topology()

    # Baseline state
    bn, bl, bs = clone_network_state(orig_n, orig_l, orig_s)
    run_routing(bn, bl, bs, strategy="baseline", step=0)
    assert all(s.status == "connected" for s in bs)

    # Intelligent state
    inn, inl, ins = clone_network_state(orig_n, orig_l, orig_s)
    run_routing(inn, inl, ins, strategy="intelligent", step=0)
    assert all(s.status == "connected" for s in ins)

    # Fail A-B on both
    fail_link(bl, bs, "A--B", step=1)
    fail_link(inl, ins, "A--B", step=1)

    run_routing(bn, bl, bs, strategy="baseline", step=1)
    run_routing(inn, inl, ins, strategy="intelligent", step=1)

    bm = compute_metrics(bn, bl, bs)
    im = compute_metrics(inn, inl, ins)

    assert bm["flow_success_pct"] == 50.0
    assert im["flow_success_pct"] == 50.0
    assert bm["critical_availability_pct"] == 0.0
    assert im["critical_availability_pct"] == 100.0

    # Reversing baseline order should flip baseline outcome
    rn, rl, rs = clone_network_state(orig_n, orig_l, orig_s)
    rs[0].order_index, rs[1].order_index = 1, 0
    fail_link(rl, rs, "A--B", step=1)
    run_routing(rn, rl, rs, strategy="baseline", step=1)
    rm = compute_metrics(rn, rl, rs)
    assert rm["critical_availability_pct"] == 100.0


def test_network_creation_and_validation():
    nodes, links, services = create_medium_topology()
    assert 12 <= len(nodes) <= 18
    assert len(links) > len(nodes)
    ok, _ = add_node(nodes, "HUB1", "Duplicate", "Router")
    assert not ok
    ok, _ = add_link(nodes, links, "HUB1", "R1", -10.0, 5.0)
    assert not ok


def test_failed_link_and_node_excluded_from_routing():
    nodes, links, services = create_small_topology()
    fail_link(links, services, "R1--R3", step=1)
    fail_node(nodes, services, "R2", step=1)
    run_routing(nodes, links, services, strategy="intelligent", step=1)
    for s in services:
        if s.status == "connected":
            assert "R2" not in s.current_path
            for i in range(len(s.current_path) - 1):
                assert {s.current_path[i], s.current_path[i + 1]} != {"R1", "R3"}


def test_no_allocation_exceeds_capacity():
    nodes, links, services = create_medium_topology()
    run_routing(nodes, links, services, strategy="intelligent", step=0)
    for l in links.values():
        assert l.allocated_bandwidth_mbps <= l.current_capacity_mbps + 1e-6


def test_insufficient_bandwidth_and_latency_rejection():
    nodes, links, _ = create_acceptance_topology()
    svcs = [
        ServiceRequest("S1", "Huge", "A", "D", priority=1, bandwidth_mbps=999.0, max_latency_ms=100.0),
        ServiceRequest("S2", "UltraLowLat", "A", "D", priority=1, bandwidth_mbps=1.0, max_latency_ms=1.0),
    ]
    run_routing(nodes, links, svcs, strategy="intelligent", step=0)
    assert svcs[0].status == "unserved"
    assert "bandwidth" in svcs[0].last_decision_reason.lower()
    assert svcs[1].status == "unserved"
    assert "latency" in svcs[1].last_decision_reason.lower()


def test_failed_endpoint_not_falsely_recovered():
    nodes, links, _ = create_acceptance_topology()
    svcs = [ServiceRequest("S1", "NoBackup", "A", "D", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0)]
    fail_node(nodes, svcs, "D", step=1)
    run_routing(nodes, links, svcs, strategy="intelligent", step=1)
    assert svcs[0].status == "unserved"
    assert "destination" in svcs[0].last_decision_reason.lower()


def test_restore_link_and_reset_simulation():
    sim = SimulationState("acceptance")
    orig_caps = {lid: l.original_capacity_mbps for lid, l in sim.links.items()}
    sim.trigger_link_cut("A--B")
    assert sim.links["A--B"].status == STATUS_FAILED
    sim.restore_link_both("A--B")
    assert sim.links["A--B"].status == "operational"
    sim.reset()
    assert sim.step == 0
    assert {lid: l.current_capacity_mbps for lid, l in sim.links.items()} == orig_caps


def test_cascading_failure_occurs_under_overload():
    nodes, links, services = create_medium_topology()
    fail_link(links, services, "HUB1--R1", step=1)
    apply_congestion(links, services, "HUB1--R2", extra_load_mbps=120.0, step=1)
    run_routing(nodes, links, services, strategy="intelligent", step=1)
    events, depth, secondary = run_cascade_until_stable(
        nodes, links, services, start_step=2, overload_threshold_pct=120.0, consecutive_steps_to_fail=2
    )
    assert secondary >= 1
    assert depth >= 1
    assert any(e.event_type == "cascade_failure" for e in events)


def test_metrics_zero_traffic_and_zero_capacity():
    nodes, links, _ = create_acceptance_topology()
    apply_bandwidth_reduction(links, [], "A--B", 100.0, step=1)
    m = compute_metrics(nodes, links, [])
    assert m["flow_success_pct"] is None
    assert m["critical_availability_pct"] is None
    assert m["avg_latency_ms"] is None


def test_benchmark_seed_reproducibility():
    nodes, links, _ = create_small_topology()
    s1 = generate_failure_schedule(list(links.keys()), 10, seed=123, simultaneous_failures=2)
    s2 = generate_failure_schedule(list(links.keys()), 10, seed=123, simultaneous_failures=2)
    assert s1 == s2
    res = run_benchmark("small", seed=42, num_experiments=10, simultaneous_failures=1)
    assert res["wins"] + res["ties"] + res["losses"] == 10


def test_snapshots_immutable_after_new_events():
    sim = SimulationState("small")
    snap0 = copy.deepcopy(sim.snapshots[0])
    sim.trigger_link_cut("R1--R3")
    assert sim.snapshots[0].active_failures == snap0.active_failures
    assert len(sim.snapshots) >= 2
