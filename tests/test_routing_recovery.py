"""End-to-end regression checks for load, reservations, outage clocks and explanations."""

import json
from pathlib import Path

import pytest

from core.benchmark import run_benchmark
from core.simulation import SimulationState
from core.topology import make_link_id


def twins(sim):
    return ((sim.links, sim.services), (sim.base_links, sim.base_services))


def check_reservations(sim):
    for links, services in twins(sim):
        totals = dict.fromkeys(links, 0.0)
        for svc in services:
            if svc.status != "connected":
                assert not svc.current_path
                assert svc.allocated_bandwidth_mbps == 0
                assert svc.measured_latency_ms is None
                continue
            assert svc.allocated_bandwidth_mbps == svc.bandwidth_mbps
            for a, b in zip(svc.current_path, svc.current_path[1:]):
                totals[make_link_id(a, b)] += svc.bandwidth_mbps
        for lid, link in links.items():
            assert totals[lid] == pytest.approx(link.allocated_bandwidth_mbps)
            assert totals[lid] <= link.current_capacity_mbps


def test_healthy_twins_stay_stable_and_charge_each_path_once():
    sim = SimulationState("acceptance")
    for _ in range(20):
        assert not sim.advance_step()
        for links, services in twins(sim):
            assert all(s.status == "connected" for s in services)
            assert all(l.offered_load_mbps == l.allocated_bandwidth_mbps == 10 for l in links.values())
    assert sim.cascading_failures_total == sim.baseline_cascading_failures_total == 0


@pytest.mark.parametrize("auto", [True, False])
def test_denied_flow_does_not_overload_the_surviving_route(auto):
    sim = SimulationState("acceptance")
    for _, services in twins(sim):
        next(s for s in services if s.service_id == "SVC-NORM").priority = 2
    sim.recompute_both()
    sim.auto_recovery = auto
    sim.trigger_link_cut("A--B")
    if not auto:
        assert not sim.advance_step()
        assert sim.last_metrics["critical_status"] == "Recovery pending"
        sim.manual_recover()
        assert sim.recovery_steps == 2

    for _ in range(30):
        assert not sim.advance_step()
        for (links, services), winner in zip(twins(sim), ("SVC-CRIT", "SVC-NORM")):
            assert [s.service_id for s in services if s.current_path] == [winner]
            for lid in ("A--C", "C--D"):
                assert links[lid].offered_load_mbps == links[lid].allocated_bandwidth_mbps == 10
            assert links["B--D"].offered_load_mbps == 0
        check_reservations(sim)
    assert sim.cascading_failures_total == sim.baseline_cascading_failures_total == 0
    sim.restore_link_both("A--B")
    if not auto:
        sim.manual_recover()
    assert sim.last_metrics["connected_services"] == sim.baseline_metrics["connected_services"] == 2
    check_reservations(sim)


def test_background_traffic_overloads_only_the_injected_link():
    sim = SimulationState("acceptance")
    sim.trigger_link_cut("A--B")
    sim.trigger_congestion("A--C", 3)
    sim.recompute_both()
    for links, _ in twins(sim):
        assert links["A--C"].offered_load_mbps == 13
        assert links["C--D"].offered_load_mbps == 10
        assert links["A--C"].allocated_bandwidth_mbps == 10
    assert not sim.advance_step()
    assert [e.component for e in sim.advance_step()] == ["A--C"]
    assert sim.cascading_failures_total == sim.baseline_cascading_failures_total == 1
    for links, _ in twins(sim):
        assert links["C--D"].status == "operational"
    assert sim.recovery_steps is None


def test_cascade_preset_at_default_settings():
    data = json.loads((Path(__file__).parents[1] / "scenarios" / "cascade.json").read_text())
    sim = SimulationState(data["topology"])
    sim.overload_threshold_pct = data["overload_threshold_pct"]
    for lid in data["failed_links"]:
        sim.trigger_link_cut(lid)
    for item in data["congestion"]:
        sim.trigger_congestion(**item)
    for item in data["bandwidth_reductions"]:
        sim.trigger_bandwidth_reduction(**item)
    assert not sim.advance_step()
    assert {e.component for e in sim.advance_step()} == {"HUB1--R2", "R2--R5"}
    check_reservations(sim)


@pytest.mark.parametrize("damage", ["partial", "cut", "node"])
def test_manual_damage_releases_entire_route_without_rerouting(damage):
    sim = SimulationState("acceptance")
    sim.auto_recovery = False
    if damage == "partial":
        sim.trigger_bandwidth_reduction("A--B", 50)
    elif damage == "cut":
        sim.trigger_link_cut("A--B")
    else:
        sim.trigger_node_outage("B")
    check_reservations(sim)
    for links, services in twins(sim):
        assert links["A--B"].allocated_bandwidth_mbps == links["B--D"].allocated_bandwidth_mbps == 0
        assert [s.current_path for s in services if s.current_path] == [["A", "C", "D"]]
    assert sim.recovery_steps is None
    assert sim.baseline_recovery_steps == 0
    assert sim.snapshots[-1].metrics["connected_services"] == 1
    if damage == "node":
        sim.restore_node_both("B")
    else:
        sim.restore_link_both("A--B")
    assert sim.last_metrics["connected_services"] == sim.baseline_metrics["connected_services"] == 1
    sim.manual_recover()
    assert sim.recovery_steps == 2
    assert sim.baseline_recovery_steps == 0
    assert sim.last_metrics["connected_services"] == sim.baseline_metrics["connected_services"] == 2
    check_reservations(sim)


def test_manual_shared_link_retains_feasible_reservation_in_strategy_order():
    sim = SimulationState("acceptance")
    for _, services in twins(sim):
        for svc in services:
            svc.bandwidth_mbps = 5
    sim.recompute_both()
    sim.auto_recovery = False
    sim.trigger_bandwidth_reduction("A--B", 50)
    check_reservations(sim)
    assert [s.priority for s in sim.services if s.current_path] == [1]
    assert [s.priority for s in sim.base_services if s.current_path] == [3]
    assert sim.recovery_steps == 0
    assert sim.baseline_recovery_steps is None


def test_manual_congestion_checks_actual_delay_and_cascade_never_reroutes():
    sim = SimulationState("acceptance")
    sim.auto_recovery = False
    for _, services in twins(sim):
        for svc in services:
            if "B" in svc.current_path:
                svc.max_latency_ms = 15
    sim.trigger_congestion("A--B", 20)
    check_reservations(sim)
    for links, services in twins(sim):
        assert links["A--B"].offered_load_mbps == 20
        assert links["B--D"].allocated_bandwidth_mbps == 0
        assert any("latency" in s.last_decision_reason for s in services)
    sim.advance_step()
    assert sim.advance_step()
    assert sim.recovery_steps is None
    assert sim.last_metrics["connected_services"] == sim.baseline_metrics["connected_services"] == 1
    check_reservations(sim)


def test_independent_clocks_include_waits_and_reset():
    sim = SimulationState("acceptance")
    sim.trigger_link_cut("A--B")
    assert sim.recovery_steps == 0
    assert sim.baseline_recovery_steps is None
    sim.trigger_link_cut("A--C")
    for _ in range(3):
        sim.advance_step()
        assert sim.recovery_steps is sim.baseline_recovery_steps is None
    sim.restore_link_both("A--C")
    assert sim.last_metrics["recovery_duration_steps"] == 4
    assert sim.baseline_metrics["recovery_duration_steps"] is None
    sim.restore_link_both("A--B")
    assert (sim.recovery_steps, sim.baseline_recovery_steps) == (4, 6)
    sim.reset()
    assert (sim.recovery_steps, sim.baseline_recovery_steps) == (0, 0)


def test_benchmark_observes_each_twin_through_cascades():
    def experiment(threshold):
        return run_benchmark("acceptance", num_experiments=1, simultaneous_failures=1,
                             overload_threshold_pct=threshold)["records"][0]

    row = experiment(210)
    assert row["int_recovery_steps"] == 0
    assert row["base_recovery_steps"] is None
    row = experiment(120)
    assert row["int_cascades"] == row["base_cascades"] == 0
    assert row["int_recovery_steps"] == 0
    assert row["base_recovery_steps"] is None
    # At a threshold of 100%, a fully occupied path still triggers a cascade.
    row = experiment(100)
    assert row["int_cascades"] == row["base_cascades"] == 2
    assert row["int_recovery_steps"] is row["base_recovery_steps"] is None


def test_cut_explanation_identifies_actual_competitor_and_capacity():
    sim = SimulationState("acceptance")
    sim.trigger_link_cut("A--B")
    critical, normal = sim.decisions[-2:]
    assert "A--B" in critical.failure_reason
    for detail in ("A--B", "10.0 Mbps available before", "10.0 Mbps allocated",
                   "0.0 Mbps remaining after", normal.service_name):
        assert detail in critical.explanation
    assert critical.deprioritized_services == [normal.service_id]
    assert critical.service_name in normal.explanation
    assert "A--C" in normal.explanation
    assert normal.service_name in sim.baseline_decisions[-1].explanation


def test_manual_cascade_drops_live_flow_even_with_free_alternate():
    sim = SimulationState("acceptance")
    for _, services in twins(sim):
        services[:] = [s for s in services if s.priority == 1]
    sim.recompute_both()
    sim.auto_recovery = False
    sim.trigger_congestion("A--B", 3)
    for links, _ in twins(sim):
        assert links["A--B"].offered_load_mbps == 13
    sim.advance_step()
    assert sim.advance_step()
    check_reservations(sim)
    assert sim.last_metrics["connected_services"] == sim.baseline_metrics["connected_services"] == 0
    assert sim.recovery_steps is sim.baseline_recovery_steps is None
    sim.manual_recover()
    assert sim.recovery_steps == sim.baseline_recovery_steps == 1
    assert sim.services[0].current_path == ["A", "C", "D"]
    assert "A--B" in sim.decisions[-1].explanation
