"""Deterministic explanation builder and filtering helpers."""

from __future__ import annotations

from typing import List, Optional

from core.models import DecisionRecord, priority_label


def format_path(path: List[str]) -> str:
    """Format a node list as 'A -> B -> C'."""
    if not path:
        return "None"
    return " → ".join(path)


def build_decision_explanation(
    service_name: str,
    priority: int,
    previous_path: List[str],
    new_path: List[str],
    failure_reason: str,
    required_bandwidth_mbps: float,
    available_bandwidth_mbps: float,
    max_latency_ms: float,
    selected_latency_ms: Optional[float],
    final_status: str,
    backup_used: bool = False,
) -> str:
    """Generate a clear, beginner-friendly deterministic explanation from runtime data."""
    p_name = priority_label(priority)
    if final_status == "connected":
        if backup_used:
            action = f"failed over to backup endpoint via {format_path(new_path)} because {failure_reason}"
        elif previous_path and previous_path != new_path:
            action = (
                f"was rerouted from {format_path(previous_path)} to {format_path(new_path)} "
                f"because {failure_reason}"
            )
        else:
            action = f"is connected via {format_path(new_path)}"
        remaining = max(0.0, available_bandwidth_mbps - required_bandwidth_mbps)
        return (
            f"{service_name} ({p_name}) {action}. "
            f"Path capacity at reservation was {available_bandwidth_mbps:.1f} Mbps available before, "
            f"{required_bandwidth_mbps:.1f} Mbps allocated, {remaining:.1f} Mbps remaining after. "
            f"Selected latency was {selected_latency_ms:.1f} ms (max {max_latency_ms:.1f} ms)."
        )

    return (
        f"{service_name} ({p_name}) could not be served: {failure_reason}. "
        f"Requested {required_bandwidth_mbps:.1f} Mbps with max latency {max_latency_ms:.1f} ms."
    )


def filter_decisions(
    decisions: List[DecisionRecord],
    service_id: Optional[str] = None,
    decision_type: Optional[str] = None,
    status: Optional[str] = None,
    step: Optional[int] = None,
) -> List[DecisionRecord]:
    """Filter decision records by optional criteria."""
    result = decisions
    if service_id and service_id != "All":
        result = [d for d in result if d.service_id == service_id]
    if decision_type and decision_type != "All":
        result = [d for d in result if d.decision_type == decision_type]
    if status and status != "All":
        result = [d for d in result if d.final_status == status]
    if step is not None:
        result = [d for d in result if d.step == step]
    return result
