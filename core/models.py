"""Data models and constants for NetRescue AI.

All network entities are entirely simulated using fictional data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

NODE_TYPES: List[str] = [
    "Router",
    "Data center",
    "Hospital gateway",
    "Emergency service gateway",
    "Bank gateway",
    "University gateway",
    "Residential gateway",
    "Backup server",
    "Regional communication hub",
]

PRIORITY_CLASSES: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "Critical",
        "default_bandwidth_mbps": 5.0,
        "default_max_latency_ms": 50.0,
        "color": "#ef4444",
        "examples": "Hospital, ambulance, emergency response, disaster coordination",
    },
    2: {
        "name": "Essential",
        "default_bandwidth_mbps": 10.0,
        "default_max_latency_ms": 100.0,
        "color": "#f59e0b",
        "examples": "Banking, online examinations, government, business communication",
    },
    3: {
        "name": "Normal",
        "default_bandwidth_mbps": 20.0,
        "default_max_latency_ms": 300.0,
        "color": "#06b6d4",
        "examples": "Streaming, gaming, downloads, entertainment",
    },
}

STATUS_OPERATIONAL = "operational"
STATUS_FAILED = "failed"
STATUS_DEGRADED = "degraded"
STATUS_CONGESTED = "congested"


def priority_label(priority: int) -> str:
    """Return human-readable label for a priority integer."""
    return PRIORITY_CLASSES.get(priority, {}).get("name", f"Priority {priority}")


@dataclass
class NodeInfo:
    """Represents a simulated network node."""

    node_id: str
    display_name: str
    node_type: str = "Router"
    status: str = STATUS_OPERATIONAL
    x: float = 0.0
    y: float = 0.0
    health_state: str = "healthy"
    processing_capacity_mbps: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "display_name": self.display_name,
            "node_type": self.node_type,
            "status": self.status,
            "x": float(self.x),
            "y": float(self.y),
            "health_state": self.health_state,
            "processing_capacity_mbps": self.processing_capacity_mbps,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NodeInfo":
        return cls(
            node_id=str(data["node_id"]),
            display_name=str(data.get("display_name", data["node_id"])),
            node_type=str(data.get("node_type", "Router")),
            status=str(data.get("status", STATUS_OPERATIONAL)),
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            health_state=str(data.get("health_state", "healthy")),
            processing_capacity_mbps=data.get("processing_capacity_mbps"),
        )


@dataclass
class LinkInfo:
    """Represents an undirected simulated network link with shared capacity."""

    link_id: str
    source: str
    destination: str
    original_capacity_mbps: float
    current_capacity_mbps: float
    base_latency_ms: float
    allocated_bandwidth_mbps: float = 0.0
    offered_load_mbps: float = 0.0
    background_load_mbps: float = 0.0
    current_latency_ms: float = 0.0
    status: str = STATUS_OPERATIONAL
    consecutive_overload_steps: int = 0
    failure_reason: str = ""
    reduction_pct: float = 0.0

    def __post_init__(self) -> None:
        if self.current_latency_ms == 0.0:
            self.current_latency_ms = float(self.base_latency_ms)

    @property
    def remaining_bandwidth_mbps(self) -> float:
        if self.status != STATUS_OPERATIONAL:
            return 0.0
        return max(0.0, self.current_capacity_mbps - self.allocated_bandwidth_mbps)

    @property
    def unserved_demand_mbps(self) -> float:
        return max(0.0, self.offered_load_mbps - self.allocated_bandwidth_mbps)

    @property
    def utilization_pct(self) -> float:
        if self.current_capacity_mbps <= 0.0:
            return 100.0 if self.offered_load_mbps > 0 else 0.0
        return (self.allocated_bandwidth_mbps / self.current_capacity_mbps) * 100.0

    @property
    def offered_ratio_pct(self) -> float:
        if self.current_capacity_mbps <= 0.0:
            return 100.0 if self.offered_load_mbps > 0 else 0.0
        return (self.offered_load_mbps / self.current_capacity_mbps) * 100.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "link_id": self.link_id,
            "source": self.source,
            "destination": self.destination,
            "original_capacity_mbps": float(self.original_capacity_mbps),
            "current_capacity_mbps": float(self.current_capacity_mbps),
            "allocated_bandwidth_mbps": float(self.allocated_bandwidth_mbps),
            "offered_load_mbps": float(self.offered_load_mbps),
            "background_load_mbps": float(self.background_load_mbps),
            "remaining_bandwidth_mbps": float(self.remaining_bandwidth_mbps),
            "base_latency_ms": float(self.base_latency_ms),
            "current_latency_ms": float(self.current_latency_ms),
            "utilization_pct": float(self.utilization_pct),
            "status": self.status,
            "consecutive_overload_steps": int(self.consecutive_overload_steps),
            "failure_reason": self.failure_reason,
            "reduction_pct": float(self.reduction_pct),
        }


@dataclass
class ServiceRequest:
    """Represents a single-path unsplittable communication service flow."""

    service_id: str
    service_name: str
    source: str
    destination: str
    priority: int = 2
    bandwidth_mbps: float = 10.0
    max_latency_ms: float = 100.0
    backup_destination: Optional[str] = None
    active_destination: Optional[str] = None
    current_path: List[str] = field(default_factory=list)
    previous_path: List[str] = field(default_factory=list)
    allocated_bandwidth_mbps: float = 0.0
    measured_latency_ms: Optional[float] = None
    status: str = "pending"  # connected, unserved, pending
    last_decision_reason: str = ""
    order_index: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "service_id": self.service_id,
            "service_name": self.service_name,
            "source": self.source,
            "destination": self.destination,
            "backup_destination": self.backup_destination,
            "active_destination": self.active_destination or self.destination,
            "priority": int(self.priority),
            "priority_name": priority_label(self.priority),
            "bandwidth_mbps": float(self.bandwidth_mbps),
            "max_latency_ms": float(self.max_latency_ms),
            "current_path": list(self.current_path),
            "previous_path": list(self.previous_path),
            "allocated_bandwidth_mbps": float(self.allocated_bandwidth_mbps),
            "measured_latency_ms": self.measured_latency_ms,
            "status": self.status,
            "last_decision_reason": self.last_decision_reason,
            "order_index": int(self.order_index),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], order_index: int = 0) -> "ServiceRequest":
        return cls(
            service_id=str(data["service_id"]),
            service_name=str(data.get("service_name", data["service_id"])),
            source=str(data["source"]),
            destination=str(data["destination"]),
            priority=int(data.get("priority", 2)),
            bandwidth_mbps=float(data.get("bandwidth_mbps", 10.0)),
            max_latency_ms=float(data.get("max_latency_ms", 100.0)),
            backup_destination=data.get("backup_destination") or None,
            order_index=int(data.get("order_index", order_index)),
        )


@dataclass
class DecisionRecord:
    """Deterministic explanation of a routing decision."""

    decision_id: str
    step: int
    strategy: str
    service_id: str
    service_name: str
    priority: int
    previous_path: List[str]
    new_path: List[str]
    failure_reason: str
    required_bandwidth_mbps: float
    available_bandwidth_mbps: float
    max_latency_ms: float
    selected_latency_ms: Optional[float]
    alternatives_considered: List[str] = field(default_factory=list)
    rejected_alternatives: List[str] = field(default_factory=list)
    deprioritized_services: List[str] = field(default_factory=list)
    final_status: str = "unserved"
    explanation: str = ""
    decision_type: str = "routed"  # routed, rerouted, unserved, backup_failover, displaced

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "step": int(self.step),
            "strategy": self.strategy,
            "service_id": self.service_id,
            "service_name": self.service_name,
            "priority": int(self.priority),
            "priority_name": priority_label(self.priority),
            "previous_path": list(self.previous_path),
            "new_path": list(self.new_path),
            "failure_reason": self.failure_reason,
            "required_bandwidth_mbps": float(self.required_bandwidth_mbps),
            "available_bandwidth_mbps": float(self.available_bandwidth_mbps),
            "max_latency_ms": float(self.max_latency_ms),
            "selected_latency_ms": self.selected_latency_ms,
            "alternatives_considered": list(self.alternatives_considered),
            "rejected_alternatives": list(self.rejected_alternatives),
            "deprioritized_services": list(self.deprioritized_services),
            "final_status": self.final_status,
            "explanation": self.explanation,
            "decision_type": self.decision_type,
        }


@dataclass
class EventRecord:
    """Audit record of a network event or failure."""

    step: int
    event_type: str
    component: str
    previous_value: str
    new_value: str
    affected_services: List[str] = field(default_factory=list)
    recovery_decision: str = ""
    resulting_state: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "event_type": self.event_type,
            "component": self.component,
            "previous_value": self.previous_value,
            "new_value": self.new_value,
            "affected_services": list(self.affected_services),
            "recovery_decision": self.recovery_decision,
            "resulting_state": self.resulting_state,
        }


@dataclass
class SimulationSnapshot:
    """Lightweight immutable-style snapshot for time travel and replay."""

    step: int
    label: str
    node_statuses: Dict[str, str]
    link_states: Dict[str, Dict[str, Any]]
    service_states: Dict[str, Dict[str, Any]]
    metrics: Dict[str, Any]
    decisions: List[Dict[str, Any]]
    active_failures: List[str]
