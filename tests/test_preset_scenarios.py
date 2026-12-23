"""Judge-facing outage preset checks using the real simulation APIs."""

from core.simulation import SimulationState


def test_major_backbone_failure_reroutes_affected_critical_services():
    sim = SimulationState("medium")
    healthy = {s.service_id: list(s.current_path) for s in sim.services}
    sim.apply_preset_scenario("Major Backbone Link Failure")
    assert sim.scenario_preset == "Major Backbone Link Failure"
    assert sim.links["HUB1--R2"].status == "failed"
    for service_id in ("SVC-04", "SVC-07"):
        service = next(s for s in sim.services if s.service_id == service_id)
        assert service.status == "connected"
        assert "HUB1--R2" not in {"--".join(sorted(pair)) for pair in zip(service.current_path, service.current_path[1:])}
        assert service.current_path != healthy[service_id]


def test_core_router_outage_uses_node_failure_and_recalculates():
    sim = SimulationState("medium")
    sim.apply_preset_scenario("Core Router Outage")
    assert sim.scenario_preset == "Core Router Outage"
    assert sim.nodes["R2"].status == "failed"
    assert all("R2" not in service.current_path for service in sim.services)
    assert any(event.component == "R2" for event in sim.events)


def test_cascading_outage_feeds_existing_overload_model():
    sim = SimulationState("medium")
    sim.apply_preset_scenario("Cascading Outage")
    assert sim.links["HUB1--R2"].status == "failed"
    assert sim.links["R2--R5"].offered_ratio_pct >= 100.0
    sim.advance_step()
    assert sim.cascading_failures_total == 0
    sim.advance_step()
    assert sim.cascading_failures_total >= 1
    assert sim.links["R2--R5"].status == "failed"


def test_normal_operation_preset_resets_to_healthy_default():
    sim = SimulationState("medium")
    sim.apply_preset_scenario("Major Backbone Link Failure")
    sim.apply_preset_scenario("Normal Operation")
    assert sim.scenario_preset == "Normal Operation"
    assert sim.step == 0
    assert not any(link.status == "failed" for link in sim.links.values())
    assert not any(node.status == "failed" for node in sim.nodes.values())
