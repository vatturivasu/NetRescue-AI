#Transparent metrics engine and project-defined resilience score.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from core.models import STATUS_FAILED, STATUS_OPERATIONAL, LinkInfo, NodeInfo, ServiceRequest


@dataclass
class CriticalRecovery:
    """Measure outages at logical step boundaries for one routing strategy."""

    started: Optional[int] = None
    duration: Optional[int] = 0

    def observe(self, step: int, services: List[ServiceRequest]) -> None:
        if any(s.priority == 1 and s.status != "connected" for s in services):
            if self.started is None:
                self.started = step
            self.duration = None
        elif self.started is not None:
            self.duration = step - self.started
            self.started = None


def compute_metrics(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
    execution_time_ms: float = 0.0,
    recovery_steps: Optional[int] = None,
    rerouted_flows: int = 0,
    cascading_failures: int = 0,
) -> Dict[str, Any]:
    """Calculate all 20 required network performance metrics honestly.

    When no applicable flows exist, percentage/latency metrics return None
    so the UI can display 'N/A' rather than fabricating values.
    """
    total_nodes = len(nodes)
    active_nodes = sum(1 for n in nodes.values() if n.status == STATUS_OPERATIONAL)
    failed_nodes = total_nodes - active_nodes

    total_links = len(links)
    active_links = sum(1 for l in links.values() if l.status == STATUS_OPERATIONAL)
    failed_links = total_links - active_links

    total_services = len(services)
    connected = [s for s in services if s.status == "connected"]
    disconnected = [s for s in services if s.status != "connected"]

    flow_success_pct: Optional[float] = (
        (len(connected) / total_services) * 100.0 if total_services > 0 else None
    )

    critical_svcs = [s for s in services if s.priority == 1]
    critical_connected = [s for s in critical_svcs if s.status == "connected"]
    critical_availability_pct: Optional[float] = (
        (len(critical_connected) / len(critical_svcs)) * 100.0 if critical_svcs else None
    )

    latencies = [s.measured_latency_ms for s in connected if s.measured_latency_ms is not None]
    avg_latency_ms: Optional[float] = (sum(latencies) / len(latencies)) if latencies else None
    max_latency_ms: Optional[float] = max(latencies) if latencies else None

    op_links = [l for l in links.values() if l.status == STATUS_OPERATIONAL and l.current_capacity_mbps > 0]
    if op_links:
        utils = [l.utilization_pct for l in op_links]
        avg_link_util_pct: Optional[float] = sum(utils) / len(utils)
        max_link_util_pct: Optional[float] = max(utils)
    else:
        avg_link_util_pct = 0.0 if total_links == 0 else None
        max_link_util_pct = 0.0 if total_links == 0 else None

    total_requested_bw = sum(s.bandwidth_mbps for s in services)
    bw_served = sum(s.allocated_bandwidth_mbps for s in connected)
    unserved_bw = max(0.0, total_requested_bw - bw_served)
    bw_fulfillment_pct: Optional[float] = (
        (bw_served / total_requested_bw) * 100.0 if total_requested_bw > 0 else None
    )

    return {
        "total_nodes": total_nodes,
        "active_nodes": active_nodes,
        "failed_nodes": failed_nodes,
        "total_links": total_links,
        "active_links": active_links,
        "failed_links": failed_links,
        "total_services": total_services,
        "connected_services": len(connected),
        "disconnected_services": len(disconnected),
        "critical_total": len(critical_svcs),
        "critical_connected": len(critical_connected),
        "flow_success_pct": round(flow_success_pct, 2) if flow_success_pct is not None else None,
        "critical_availability_pct": (
            round(critical_availability_pct, 2) if critical_availability_pct is not None else None
        ),
        "bandwidth_fulfillment_pct": (
            round(bw_fulfillment_pct, 2) if bw_fulfillment_pct is not None else None
        ),
        "avg_latency_ms": round(avg_latency_ms, 2) if avg_latency_ms is not None else None,
        "max_latency_ms": round(max_latency_ms, 2) if max_latency_ms is not None else None,
        "avg_link_utilization_pct": (
            round(avg_link_util_pct, 2) if avg_link_util_pct is not None else None
        ),
        "max_link_utilization_pct": (
            round(max_link_util_pct, 2) if max_link_util_pct is not None else None
        ),
        "bandwidth_served_mbps": round(bw_served, 2),
        "bandwidth_requested_mbps": round(total_requested_bw, 2),
        "unserved_bandwidth_mbps": round(unserved_bw, 2),
        "recovery_duration_steps": recovery_steps,
        "algorithm_exec_time_ms": round(execution_time_ms, 4),
        "rerouted_flows": int(rerouted_flows),
        "cascading_failures": int(cascading_failures),
        "unrecovered_services": len(disconnected),
    }


def compute_resilience_score(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a transparent, project-defined Resilience Score (0–100).

    Weights:
        - 45% Critical service availability
        - 25% Overall flow success
        - 20% Bandwidth fulfillment
        - 10% Recovery performance (100 if recovery_steps == 0, decaying by 20/step)

    NOTE: This is a project-defined simulation indicator, NOT an
    industry-standard scientific metric. Always show raw metrics alongside it.
    """
    components: Dict[str, Optional[float]] = {
        "critical_availability": metrics.get("critical_availability_pct"),
        "flow_success": metrics.get("flow_success_pct"),
        "bandwidth_fulfillment": metrics.get("bandwidth_fulfillment_pct"),
    }
    rec_steps = metrics.get("recovery_duration_steps")
    if rec_steps is None:
        components["recovery_performance"] = 100.0 if metrics.get("unrecovered_services", 0) == 0 else 0.0
    else:
        components["recovery_performance"] = max(0.0, 100.0 - 20.0 * float(rec_steps))

    weights = {
        "critical_availability": 0.45,
        "flow_success": 0.25,
        "bandwidth_fulfillment": 0.20,
        "recovery_performance": 0.10,
    }

    total_w = 0.0
    weighted_sum = 0.0
    for key, w in weights.items():
        val = components[key]
        if val is not None:
            weighted_sum += val * w
            total_w += w

    score = round(weighted_sum / total_w, 1) if total_w > 0 else None
    return {
        "score": score,
        "weights": weights,
        "components": components,
        "formula": "0.45*CriticalAvail + 0.25*FlowSuccess + 0.20*BandwidthFulfillment + 0.10*RecoveryPerf",
    }


def fmt_metric(value: Optional[float], suffix: str = "") -> str:
    """Format a metric value or return 'N/A' when unavailable."""
    if value is None:
        return "N/A"
    return f"{value:.1f}{suffix}"
