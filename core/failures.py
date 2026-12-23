"""Interactive network failure mechanisms and bounded latency model.

Implements four genuine failure mechanisms:
- Failure A: Link Cut
- Failure B: Node Outage
- Failure C: Congestion (offered load & background demand)
- Failure D: Bandwidth Reduction (0 to 100 percent)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from core.models import (
    STATUS_FAILED,
    STATUS_OPERATIONAL,
    EventRecord,
    LinkInfo,
    NodeInfo,
    ServiceRequest,
)


def compute_link_latency(link: LinkInfo) -> float:
    """Compute a documented bounded congestion-aware latency in ms.

    Formula:
        If link is failed or capacity <= 0: return base_latency * 10 (capped).
        utilization_ratio = min(offered_load / capacity, 2.0)
        If ratio <= 0.7: base_latency * (1.0 + 0.15 * ratio)
        If ratio > 0.7:  base_latency * (1.105 + 1.8 * (ratio - 0.7)^2)
    Capped at 5.0 * base_latency (minimum cap 50 ms) to remain bounded and
    avoid division-by-zero errors.
    """
    base = max(0.1, float(link.base_latency_ms))
    if link.status != STATUS_OPERATIONAL or link.current_capacity_mbps <= 0.0:
        return round(min(base * 10.0, max(base * 5.0, 50.0)), 2)

    ratio = max(0.0, float(link.offered_load_mbps) / float(link.current_capacity_mbps))
    ratio_clamped = min(ratio, 2.0)
    if ratio_clamped <= 0.7:
        factor = 1.0 + 0.15 * ratio_clamped
    else:
        excess = ratio_clamped - 0.7
        factor = 1.105 + 1.8 * (excess ** 2)

    cap = max(base * 5.0, 50.0)
    return round(min(base * factor, cap), 2)


def find_services_using_link(services: List[ServiceRequest], link: LinkInfo) -> List[str]:
    """Return service IDs whose current path traverses the given link."""
    affected: List[str] = []
    pair = {link.source, link.destination}
    for svc in services:
        path = svc.current_path
        for i in range(len(path) - 1):
            if {path[i], path[i + 1]} == pair:
                affected.append(svc.service_id)
                break
    return affected


def find_services_using_node(services: List[ServiceRequest], node_id: str) -> List[str]:
    """Return service IDs whose current path or endpoints include the node."""
    return [
        svc.service_id
        for svc in services
        if node_id in svc.current_path or svc.source == node_id or svc.destination == node_id
    ]


def fail_link(
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
    link_id: str,
    step: int,
    reason: str = "Manual link cut",
) -> Tuple[bool, Optional[EventRecord]]:
    """Disable a link (Failure A: Link Cut)."""
    if link_id not in links:
        return False, None
    link = links[link_id]
    prev = link.status
    link.status = STATUS_FAILED
    link.failure_reason = reason
    link.allocated_bandwidth_mbps = 0.0
    link.current_latency_ms = compute_link_latency(link)
    affected = find_services_using_link(services, link)
    event = EventRecord(
        step=step,
        event_type="link_cut",
        component=link_id,
        previous_value=prev,
        new_value=f"failed ({reason})",
        affected_services=affected,
        recovery_decision="Pending recovery" if affected else "No active services impacted",
        resulting_state="link_failed",
    )
    return True, event


def restore_link(
    links: Dict[str, LinkInfo],
    link_id: str,
    step: int,
) -> Tuple[bool, Optional[EventRecord]]:
    """Restore a failed or reduced link back to operational full capacity."""
    if link_id not in links:
        return False, None
    link = links[link_id]
    prev = f"{link.status} ({link.current_capacity_mbps:.1f} Mbps)"
    link.status = STATUS_OPERATIONAL
    link.reduction_pct = 0.0
    link.current_capacity_mbps = link.original_capacity_mbps
    link.failure_reason = ""
    link.consecutive_overload_steps = 0
    link.current_latency_ms = compute_link_latency(link)
    event = EventRecord(
        step=step,
        event_type="link_restored",
        component=link_id,
        previous_value=prev,
        new_value=f"operational ({link.current_capacity_mbps:.1f} Mbps)",
        affected_services=[],
        recovery_decision="Link available for routing",
        resulting_state="operational",
    )
    return True, event


def fail_node(
    nodes: Dict[str, NodeInfo],
    services: List[ServiceRequest],
    node_id: str,
    step: int,
    reason: str = "Node outage",
) -> Tuple[bool, Optional[EventRecord]]:
    """Disable a node (Failure B: Node Outage) while preserving its definition."""
    if node_id not in nodes:
        return False, None
    node = nodes[node_id]
    prev = node.status
    node.status = STATUS_FAILED
    node.health_state = f"offline ({reason})"
    affected = find_services_using_node(services, node_id)
    event = EventRecord(
        step=step,
        event_type="node_outage",
        component=node_id,
        previous_value=prev,
        new_value=f"failed ({reason})",
        affected_services=affected,
        recovery_decision="Pending recovery" if affected else "No active services impacted",
        resulting_state="node_failed",
    )
    return True, event


def restore_node(
    nodes: Dict[str, NodeInfo],
    node_id: str,
    step: int,
) -> Tuple[bool, Optional[EventRecord]]:
    """Restore a failed node to operational status."""
    if node_id not in nodes:
        return False, None
    node = nodes[node_id]
    prev = node.status
    node.status = STATUS_OPERATIONAL
    node.health_state = "healthy"
    event = EventRecord(
        step=step,
        event_type="node_restored",
        component=node_id,
        previous_value=prev,
        new_value="operational",
        affected_services=[],
        recovery_decision="Node available for routing",
        resulting_state="operational",
    )
    return True, event


def apply_bandwidth_reduction(
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
    link_id: str,
    reduction_pct: float,
    step: int,
) -> Tuple[bool, Optional[EventRecord]]:
    """Reduce a link's capacity by 0 to 100 percent (Failure D)."""
    if link_id not in links:
        return False, None
    pct = max(0.0, min(100.0, float(reduction_pct)))
    link = links[link_id]
    prev_cap = link.current_capacity_mbps
    link.reduction_pct = pct
    link.current_capacity_mbps = round(link.original_capacity_mbps * (1.0 - pct / 100.0), 2)
    if pct >= 100.0 or link.current_capacity_mbps <= 0.0:
        link.status = STATUS_FAILED
        link.failure_reason = "100% bandwidth reduction"
        link.current_capacity_mbps = 0.0
    elif link.status == STATUS_FAILED and "bandwidth reduction" in link.failure_reason.lower():
        link.status = STATUS_OPERATIONAL
        link.failure_reason = ""
    link.current_latency_ms = compute_link_latency(link)
    affected = find_services_using_link(services, link)
    event = EventRecord(
        step=step,
        event_type="bandwidth_reduction",
        component=link_id,
        previous_value=f"{prev_cap:.1f} Mbps",
        new_value=f"{link.current_capacity_mbps:.1f} Mbps ({pct:.0f}% reduced)",
        affected_services=affected,
        recovery_decision="Recalculate routes" if affected else "Capacity updated",
        resulting_state=link.status,
    )
    return True, event


def apply_congestion(
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
    link_id: str,
    extra_load_mbps: float,
    step: int,
) -> Tuple[bool, Optional[EventRecord]]:
    """Add background offered traffic load to a link (Failure C: Congestion)."""
    if link_id not in links:
        return False, None
    link = links[link_id]
    prev = link.background_load_mbps
    link.background_load_mbps = max(0.0, link.background_load_mbps + float(extra_load_mbps))
    service_load = max(0.0, link.offered_load_mbps - prev)
    link.offered_load_mbps = service_load + link.background_load_mbps
    link.current_latency_ms = compute_link_latency(link)
    affected = find_services_using_link(services, link)
    event = EventRecord(
        step=step,
        event_type="congestion",
        component=link_id,
        previous_value=f"{prev:.1f} Mbps background",
        new_value=f"{link.background_load_mbps:.1f} Mbps background",
        affected_services=affected,
        recovery_decision="Latency recalculated under congestion",
        resulting_state="congested" if link.offered_ratio_pct > 80 else "operational",
    )
    return True, event
