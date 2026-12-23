"""Network topology construction, validation, and editing helpers.

Models the network as an undirected NetworkX graph with a shared-capacity
assumption: traffic traversing a link in either direction consumes the same
physical link capacity pool.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import networkx as nx

from core.models import (
    NODE_TYPES,
    STATUS_FAILED,
    STATUS_OPERATIONAL,
    LinkInfo,
    NodeInfo,
    ServiceRequest,
)


def make_link_id(u: str, v: str) -> str:
    """Create a deterministic undirected link ID."""
    a, b = sorted([str(u), str(v)])
    return f"{a}--{b}"


def build_graph(nodes: Dict[str, NodeInfo], links: Dict[str, LinkInfo]) -> nx.Graph:
    """Build an undirected NetworkX graph from node and link dictionaries."""
    graph = nx.Graph()
    for node_id, node in nodes.items():
        graph.add_node(node_id, info=node, **node.to_dict())
    for link_id, link in links.items():
        if link.source in nodes and link.destination in nodes:
            graph.add_edge(
                link.source,
                link.destination,
                link_id=link_id,
                info=link,
                weight=max(0.0, float(link.current_latency_ms)),
                capacity=max(0.0, float(link.current_capacity_mbps)),
                status=link.status,
            )
    return graph


def clone_network_state(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
) -> Tuple[Dict[str, NodeInfo], Dict[str, LinkInfo], List[ServiceRequest]]:
    """Return independent deep copies of nodes, links, and services."""
    return (
        copy.deepcopy(nodes),
        copy.deepcopy(links),
        copy.deepcopy(services),
    )


def validate_new_node(
    nodes: Dict[str, NodeInfo],
    node_id: str,
    display_name: str,
    node_type: str,
    processing_capacity: Optional[float] = None,
) -> Tuple[bool, str]:
    """Validate inputs before adding a node."""
    nid = node_id.strip()
    if not nid:
        return False, "Node ID cannot be empty."
    if nid in nodes:
        return False, f"Node ID '{nid}' already exists."
    if not display_name.strip():
        return False, "Display name cannot be empty."
    if node_type not in NODE_TYPES:
        return False, f"Unsupported node type: {node_type}."
    if processing_capacity is not None and processing_capacity < 0:
        return False, "Processing capacity cannot be negative."
    return True, "Valid."


def validate_new_link(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    source: str,
    destination: str,
    capacity_mbps: float,
    latency_ms: float,
) -> Tuple[bool, str]:
    """Validate inputs before adding or updating a link."""
    if source not in nodes:
        return False, f"Source node '{source}' does not exist."
    if destination not in nodes:
        return False, f"Destination node '{destination}' does not exist."
    if source == destination:
        return False, "Self-loops are not allowed."
    link_id = make_link_id(source, destination)
    if link_id in links:
        return False, f"A link between '{source}' and '{destination}' already exists."
    if capacity_mbps < 0:
        return False, "Link capacity cannot be negative."
    if latency_ms < 0:
        return False, "Link latency cannot be negative."
    return True, "Valid."


def add_node(
    nodes: Dict[str, NodeInfo],
    node_id: str,
    display_name: str,
    node_type: str = "Router",
    x: float = 0.0,
    y: float = 0.0,
    processing_capacity_mbps: Optional[float] = None,
) -> Tuple[bool, str]:
    ok, msg = validate_new_node(nodes, node_id, display_name, node_type, processing_capacity_mbps)
    if not ok:
        return False, msg
    nid = node_id.strip()
    nodes[nid] = NodeInfo(
        node_id=nid,
        display_name=display_name.strip(),
        node_type=node_type,
        status=STATUS_OPERATIONAL,
        x=float(x),
        y=float(y),
        health_state="healthy",
        processing_capacity_mbps=processing_capacity_mbps,
    )
    return True, f"Added node '{nid}'."


def remove_node(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    node_id: str,
) -> Tuple[bool, str]:
    if node_id not in nodes:
        return False, f"Node '{node_id}' does not exist."
    del nodes[node_id]
    to_remove = [
        lid for lid, link in links.items() if link.source == node_id or link.destination == node_id
    ]
    for lid in to_remove:
        del links[lid]
    return True, f"Removed node '{node_id}' and {len(to_remove)} attached link(s)."


def add_link(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    source: str,
    destination: str,
    capacity_mbps: float,
    latency_ms: float,
) -> Tuple[bool, str]:
    ok, msg = validate_new_link(nodes, links, source, destination, capacity_mbps, latency_ms)
    if not ok:
        return False, msg
    lid = make_link_id(source, destination)
    a, b = sorted([source, destination])
    links[lid] = LinkInfo(
        link_id=lid,
        source=a,
        destination=b,
        original_capacity_mbps=float(capacity_mbps),
        current_capacity_mbps=float(capacity_mbps),
        base_latency_ms=float(latency_ms),
        current_latency_ms=float(latency_ms),
        status=STATUS_OPERATIONAL,
    )
    return True, f"Added link '{lid}'."


def edit_link(
    links: Dict[str, LinkInfo],
    link_id: str,
    capacity_mbps: Optional[float] = None,
    latency_ms: Optional[float] = None,
) -> Tuple[bool, str]:
    if link_id not in links:
        return False, f"Link '{link_id}' does not exist."
    link = links[link_id]
    if capacity_mbps is not None:
        if capacity_mbps < 0:
            return False, "Link capacity cannot be negative."
        link.original_capacity_mbps = float(capacity_mbps)
        link.current_capacity_mbps = float(capacity_mbps) * (1.0 - link.reduction_pct / 100.0)
        if link.current_capacity_mbps <= 0:
            link.status = STATUS_FAILED
            link.failure_reason = "Zero capacity"
        elif link.status == STATUS_FAILED and link.failure_reason == "Zero capacity":
            link.status = STATUS_OPERATIONAL
            link.failure_reason = ""
    if latency_ms is not None:
        if latency_ms < 0:
            return False, "Link latency cannot be negative."
        link.base_latency_ms = float(latency_ms)
        link.current_latency_ms = float(latency_ms)
    return True, f"Updated link '{link_id}'."


def _make_node(
    nid: str, name: str, ntype: str, x: float, y: float, cap: Optional[float] = 200.0
) -> NodeInfo:
    return NodeInfo(
        node_id=nid,
        display_name=name,
        node_type=ntype,
        x=x,
        y=y,
        processing_capacity_mbps=cap,
    )


def _make_link(u: str, v: str, cap: float, lat: float) -> LinkInfo:
    a, b = sorted([u, v])
    lid = f"{a}--{b}"
    return LinkInfo(
        link_id=lid,
        source=a,
        destination=b,
        original_capacity_mbps=float(cap),
        current_capacity_mbps=float(cap),
        base_latency_ms=float(lat),
        current_latency_ms=float(lat),
    )


def create_acceptance_topology() -> Tuple[Dict[str, NodeInfo], Dict[str, LinkInfo], List[ServiceRequest]]:
    """Create the exact 4-node acceptance demonstration topology."""
    raw_nodes = [
        _make_node("A", "Gateway A", "Router", 0.0, 1.0, 100.0),
        _make_node("B", "Fast Router B", "Router", 2.0, 2.0, 100.0),
        _make_node("C", "Backup Router C", "Router", 2.0, 0.0, 100.0),
        _make_node("D", "Destination D", "Hospital gateway", 4.0, 1.0, 100.0),
    ]
    raw_links = [
        _make_link("A", "B", 10.0, 5.0),
        _make_link("B", "D", 10.0, 5.0),
        _make_link("A", "C", 10.0, 10.0),
        _make_link("C", "D", 10.0, 10.0),
    ]
    # Note: Normal service is listed first so baseline processes it before Critical.
    services = [
        ServiceRequest(
            service_id="SVC-NORM",
            service_name="Normal Streaming",
            source="A",
            destination="D",
            priority=3,
            bandwidth_mbps=10.0,
            max_latency_ms=100.0,
            order_index=0,
        ),
        ServiceRequest(
            service_id="SVC-CRIT",
            service_name="Critical Hospital Link",
            source="A",
            destination="D",
            priority=1,
            bandwidth_mbps=10.0,
            max_latency_ms=50.0,
            order_index=1,
        ),
    ]
    return (
        {n.node_id: n for n in raw_nodes},
        {l.link_id: l for l in raw_links},
        services,
    )


def create_small_topology() -> Tuple[Dict[str, NodeInfo], Dict[str, LinkInfo], List[ServiceRequest]]:
    """Small 8-node demonstration network with redundant paths."""
    raw_nodes = [
        _make_node("R1", "Harbor Core R1", "Regional communication hub", 0.0, 2.0, 200.0),
        _make_node("R2", "North Relay R2", "Router", 2.0, 3.5, 150.0),
        _make_node("R3", "Central Core R3", "Router", 2.5, 1.8, 220.0),
        _make_node("R4", "South Relay R4", "Router", 2.0, 0.2, 150.0),
        _make_node("H1", "Metro Hospital", "Hospital gateway", 5.0, 3.2, 100.0),
        _make_node("E1", "Emergency Dispatch", "Emergency service gateway", 5.0, 1.8, 100.0),
        _make_node("B1", "Civic Bank Hub", "Bank gateway", 5.0, 0.4, 100.0),
        _make_node("DC", "Cloud Data Center", "Data center", 7.0, 1.8, 300.0),
    ]
    raw_links = [
        _make_link("R1", "R2", 40.0, 6.0),
        _make_link("R1", "R3", 50.0, 5.0),
        _make_link("R1", "R4", 40.0, 7.0),
        _make_link("R2", "R3", 30.0, 5.0),
        _make_link("R3", "R4", 30.0, 6.0),
        _make_link("R2", "H1", 35.0, 6.0),
        _make_link("R3", "H1", 25.0, 8.0),
        _make_link("R3", "E1", 40.0, 5.0),
        _make_link("R4", "E1", 25.0, 9.0),
        _make_link("R4", "B1", 35.0, 6.0),
        _make_link("R3", "B1", 25.0, 10.0),
        _make_link("H1", "DC", 45.0, 7.0),
        _make_link("E1", "DC", 45.0, 6.0),
        _make_link("B1", "DC", 40.0, 8.0),
    ]
    services = [
        ServiceRequest("SVC-1", "Residential Video Stream", "R1", "DC", priority=3, bandwidth_mbps=20.0, max_latency_ms=300.0, order_index=0),
        ServiceRequest("SVC-2", "Civic Banking API", "R1", "B1", priority=2, bandwidth_mbps=10.0, max_latency_ms=100.0, order_index=1),
        ServiceRequest("SVC-3", "Metro Hospital Telemetry", "R1", "H1", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0, backup_destination="E1", order_index=2),
        ServiceRequest("SVC-4", "Ambulance Coordination", "R1", "E1", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0, backup_destination="H1", order_index=3),
        ServiceRequest("SVC-5", "Cloud Backup Sync", "R2", "DC", priority=3, bandwidth_mbps=15.0, max_latency_ms=300.0, order_index=4),
    ]
    return (
        {n.node_id: n for n in raw_nodes},
        {l.link_id: l for l in raw_links},
        services,
    )


def create_medium_topology() -> Tuple[Dict[str, NodeInfo], Dict[str, LinkInfo], List[ServiceRequest]]:
    """Default 14-node fictional coastal city network with redundant paths."""
    raw_nodes = [
        _make_node("HUB1", "Bayport Regional Hub", "Regional communication hub", 0.0, 3.0, 350.0),
        _make_node("R1", "Westgate Router", "Router", 2.0, 4.8, 220.0),
        _make_node("R2", "Central Core Router", "Router", 2.5, 3.0, 280.0),
        _make_node("R3", "Southbay Router", "Router", 2.0, 1.2, 220.0),
        _make_node("R4", "Eastline Router", "Router", 4.8, 4.6, 220.0),
        _make_node("R5", "Midtown Switch", "Router", 5.0, 2.9, 260.0),
        _make_node("R6", "Harbor Junction", "Router", 4.8, 1.1, 220.0),
        _make_node("HOSP1", "Coastal General Hospital", "Hospital gateway", 7.3, 4.8, 120.0),
        _make_node("EMERG1", "Fire & Rescue HQ", "Emergency service gateway", 7.4, 3.4, 120.0),
        _make_node("BANK1", "Harbor National Bank", "Bank gateway", 7.4, 2.1, 140.0),
        _make_node("UNIV1", "Bayport University", "University gateway", 7.3, 0.7, 160.0),
        _make_node("RES1", "Beacon Residential Zone", "Residential gateway", 3.4, 0.1, 180.0),
        _make_node("DC1", "Primary Data Center", "Data center", 9.4, 3.7, 400.0),
        _make_node("BKUP1", "Disaster Backup Server", "Backup server", 9.4, 1.7, 320.0),
    ]
    raw_links = [
        _make_link("HUB1", "R1", 55.0, 7.0),
        _make_link("HUB1", "R2", 70.0, 5.0),
        _make_link("HUB1", "R3", 55.0, 8.0),
        _make_link("R1", "R2", 40.0, 6.0),
        _make_link("R2", "R3", 40.0, 6.0),
        _make_link("R1", "R4", 50.0, 7.0),
        _make_link("R2", "R4", 35.0, 9.0),
        _make_link("R2", "R5", 55.0, 6.0),
        _make_link("R3", "R5", 35.0, 9.0),
        _make_link("R3", "R6", 50.0, 7.0),
        _make_link("R3", "RES1", 45.0, 6.0),
        _make_link("RES1", "R6", 35.0, 7.0),
        _make_link("R4", "R5", 35.0, 6.0),
        _make_link("R5", "R6", 35.0, 6.0),
        _make_link("R4", "HOSP1", 45.0, 6.0),
        _make_link("R5", "HOSP1", 30.0, 9.0),
        _make_link("R4", "EMERG1", 30.0, 8.0),
        _make_link("R5", "EMERG1", 45.0, 5.0),
        _make_link("R5", "BANK1", 40.0, 6.0),
        _make_link("R6", "BANK1", 35.0, 8.0),
        _make_link("R6", "UNIV1", 45.0, 6.0),
        _make_link("R5", "UNIV1", 25.0, 10.0),
        _make_link("HOSP1", "DC1", 50.0, 7.0),
        _make_link("EMERG1", "DC1", 45.0, 6.0),
        _make_link("BANK1", "DC1", 40.0, 8.0),
        _make_link("BANK1", "BKUP1", 35.0, 7.0),
        _make_link("UNIV1", "BKUP1", 45.0, 7.0),
        _make_link("DC1", "BKUP1", 60.0, 5.0),
    ]
    services = [
        # Normal flows placed earlier to make baseline vs intelligent trade-off observable
        ServiceRequest("SVC-01", "Residential 4K Streaming", "RES1", "DC1", priority=3, bandwidth_mbps=20.0, max_latency_ms=300.0, order_index=0),
        ServiceRequest("SVC-02", "Campus Cloud Downloads", "UNIV1", "DC1", priority=3, bandwidth_mbps=20.0, max_latency_ms=300.0, order_index=1),
        ServiceRequest("SVC-03", "Gaming & Media Relay", "HUB1", "RES1", priority=3, bandwidth_mbps=15.0, max_latency_ms=300.0, order_index=2),
        ServiceRequest("SVC-04", "Interbank Settlement", "HUB1", "BANK1", priority=2, bandwidth_mbps=10.0, max_latency_ms=100.0, backup_destination="BKUP1", order_index=3),
        ServiceRequest("SVC-05", "Online Exam Portal", "UNIV1", "BKUP1", priority=2, bandwidth_mbps=10.0, max_latency_ms=100.0, backup_destination="DC1", order_index=4),
        ServiceRequest("SVC-06", "Hospital Emergency Telemetry", "HUB1", "HOSP1", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0, backup_destination="EMERG1", order_index=5),
        ServiceRequest("SVC-07", "Fire & Rescue Dispatch", "HUB1", "EMERG1", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0, backup_destination="HOSP1", order_index=6),
        ServiceRequest("SVC-08", "Ambulance Live Triage", "HOSP1", "DC1", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0, backup_destination="BKUP1", order_index=7),
        ServiceRequest("SVC-09", "Disaster Coordination Link", "EMERG1", "BKUP1", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0, backup_destination="DC1", order_index=8),
    ]
    return (
        {n.node_id: n for n in raw_nodes},
        {l.link_id: l for l in raw_links},
        services,
    )


def create_large_topology() -> Tuple[Dict[str, NodeInfo], Dict[str, LinkInfo], List[ServiceRequest]]:
    """Larger 20-node experimental network topology."""
    nodes, links, services = create_medium_topology()
    extra_nodes = [
        _make_node("R7", "Northridge Router", "Router", 3.5, 5.8, 220.0),
        _make_node("R8", "Seaside Relay", "Router", 6.2, 5.8, 220.0),
        _make_node("HOSP2", "North Clinic Gateway", "Hospital gateway", 8.8, 5.4, 120.0),
        _make_node("EMERG2", "Coast Guard Station", "Emergency service gateway", 0.5, 0.7, 120.0),
        _make_node("RES2", "Uptown Apartments", "Residential gateway", 1.0, 5.2, 180.0),
        _make_node("BANK2", "Metro Clearinghouse", "Bank gateway", 8.8, 0.2, 140.0),
    ]
    for n in extra_nodes:
        nodes[n.node_id] = n

    extra_links = [
        _make_link("R1", "R7", 45.0, 6.0),
        _make_link("R7", "R4", 40.0, 6.0),
        _make_link("R7", "R8", 40.0, 7.0),
        _make_link("R8", "HOSP1", 35.0, 6.0),
        _make_link("R8", "HOSP2", 40.0, 5.0),
        _make_link("HOSP2", "DC1", 40.0, 6.0),
        _make_link("R1", "RES2", 45.0, 5.0),
        _make_link("RES2", "R7", 35.0, 6.0),
        _make_link("HUB1", "EMERG2", 40.0, 6.0),
        _make_link("EMERG2", "R3", 35.0, 6.0),
        _make_link("EMERG2", "RES1", 30.0, 8.0),
        _make_link("UNIV1", "BANK2", 35.0, 6.0),
        _make_link("BANK2", "BKUP1", 40.0, 6.0),
    ]
    for l in extra_links:
        links[l.link_id] = l

    services.extend([
        ServiceRequest("SVC-10", "Uptown Streaming Cluster", "RES2", "DC1", priority=3, bandwidth_mbps=20.0, max_latency_ms=300.0, order_index=9),
        ServiceRequest("SVC-11", "North Clinic Records", "HUB1", "HOSP2", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0, backup_destination="HOSP1", order_index=10),
        ServiceRequest("SVC-12", "Coast Guard Radar Feed", "EMERG2", "DC1", priority=1, bandwidth_mbps=5.0, max_latency_ms=50.0, backup_destination="BKUP1", order_index=11),
        ServiceRequest("SVC-13", "Clearinghouse Sync", "BANK2", "BANK1", priority=2, bandwidth_mbps=10.0, max_latency_ms=100.0, order_index=12),
    ])
    return nodes, links, services


def get_topology_by_name(name: str) -> Tuple[Dict[str, NodeInfo], Dict[str, LinkInfo], List[ServiceRequest]]:
    """Return a fresh copy of one of the predefined topologies."""
    key = name.strip().lower()
    if key in ("acceptance", "4-node acceptance", "acceptance demo"):
        return create_acceptance_topology()
    if key in ("small", "small demo", "small demonstration"):
        return create_small_topology()
    if key in ("large", "larger", "large experimental"):
        return create_large_topology()
    return create_medium_topology()
