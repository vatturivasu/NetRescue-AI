"""Focused checks for the selectable deterministic routing objectives."""

from core.models import LinkInfo, NodeInfo, ServiceRequest
from core.routing import run_routing, strategy_label
from core.simulation import SimulationState
from core.topology import create_medium_topology
from ui.network_view import build_network_figure


def _diamond(capacity: float = 20.0):
    nodes = {nid: NodeInfo(nid, nid) for nid in ("A", "X", "Y", "D")}
    links = {
        "A--X": LinkInfo("A--X", "A", "X", capacity, capacity, 1.0),
        "D--X": LinkInfo("D--X", "X", "D", capacity, capacity, 1.0),
        "A--Y": LinkInfo("A--Y", "A", "Y", 100.0, 100.0, 5.0),
        "D--Y": LinkInfo("D--Y", "D", "Y", 100.0, 100.0, 5.0),
    }
    services = [ServiceRequest("S1", "Telemetry", "A", "D", bandwidth_mbps=10.0, max_latency_ms=50.0)]
    return nodes, links, services


def test_widest_path_prefers_maximum_bottleneck_and_weighted_prefers_latency():
    for strategy, expected in (("constrained", ["A", "X", "D"]), ("widest", ["A", "Y", "D"])):
        nodes, links, services = _diamond()
        decisions, _, _ = run_routing(nodes, links, services, strategy=strategy)
        assert services[0].current_path == expected
        assert strategy_label(strategy) in decisions[0].failure_reason
        assert "Algorithm" in decisions[0].explanation


def test_constrained_path_skips_link_without_requested_capacity():
    nodes, links, services = _diamond(capacity=5.0)
    run_routing(nodes, links, services, strategy="constrained")
    assert services[0].current_path == ["A", "Y", "D"]
    assert services[0].status == "connected"


def test_hop_mode_prefers_fewer_hops_and_is_logged():
    nodes = {nid: NodeInfo(nid, nid) for nid in ("A", "B", "D")}
    links = {
        "A--B": LinkInfo("A--B", "A", "B", 100.0, 100.0, 1.0),
        "B--D": LinkInfo("B--D", "B", "D", 100.0, 100.0, 1.0),
        "A--D": LinkInfo("A--D", "A", "D", 100.0, 100.0, 40.0),
    }
    services = [ServiceRequest("S1", "Hop test", "A", "D", bandwidth_mbps=5.0, max_latency_ms=100.0)]
    decisions, _, _ = run_routing(nodes, links, services, strategy="hop")
    assert services[0].current_path == ["A", "D"]
    assert strategy_label("hop") in decisions[0].explanation


def test_cascading_toggle_controls_secondary_failures():
    sim = SimulationState("medium")
    sim.apply_preset_scenario("Cascading Outage")
    sim.cascading_enabled = False
    sim.advance_step()
    sim.advance_step()
    assert sim.cascading_failures_total == 0
    assert sim.links["R2--R5"].status == "operational"


def test_all_routes_render_priority_colored_lines_and_particles():
    nodes, links, services = create_medium_topology()
    run_routing(nodes, links, services, strategy="intelligent")
    figure = build_network_figure(
        nodes, links, services, highlight_service_id="None", animate_traffic=True, height=368
    )
    colors = {trace.marker.color for trace in figure.data if getattr(trace, "mode", "") == "markers" and isinstance(trace.marker.color, str)}
    assert {"#EF476F", "#F6C445", "#52B9E9"}.issubset(colors)
    assert len(figure.layout.shapes) == sum(s.status == "connected" for s in services)


def test_selected_route_particle_matches_priority_color():
    nodes, links, services = create_medium_topology()
    run_routing(nodes, links, services, strategy="intelligent")
    figure = build_network_figure(
        nodes, links, services, highlight_service_id="SVC-06", animate_traffic=True, height=368
    )
    assert figure.layout.shapes[0].line.color == "#EF476F"


def test_priority_flow_traces_return_to_node_centers():
    nodes, links, services = create_medium_topology()
    run_routing(nodes, links, services, strategy="intelligent")
    figure = build_network_figure(
        nodes, links, services, highlight_service_id="None", animate_traffic=True, height=368
    )
    segments = [trace for trace in figure.data if trace.mode == "lines"]
    assert len(segments) == len(links)
    centers = {(node.x, node.y) for node in nodes.values()}
    for segment in segments:
        assert (segment.x[0], segment.y[0]) in centers
        assert (segment.x[-2], segment.y[-2]) in centers
