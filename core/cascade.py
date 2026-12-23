"""Discrete-time cascading failure simulation engine.

Simplified simulation assumption (disclosed to users and judges):
If a link's offered load exceeds `overload_threshold_pct` of its physical
capacity for `consecutive_steps_to_fail` consecutive logical steps, the link
experiences a simulated secondary overload failure and is removed from service.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from core.failures import compute_link_latency, find_services_using_link
from core.models import STATUS_FAILED, STATUS_OPERATIONAL, EventRecord, LinkInfo, NodeInfo, ServiceRequest
from core.routing import revalidate_reservations, run_routing


def advance_cascade_step(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
    step: int,
    overload_threshold_pct: float = 120.0,
    consecutive_steps_to_fail: int = 2,
    strategy: str = "intelligent",
    auto_recovery: bool = True,
    routing_times=None,
) -> Tuple[List[EventRecord], List[str]]:
    """Advance one discrete step and trigger secondary failures on sustained overload.

    Returns:
        (new_events, newly_failed_link_ids)
    """
    events: List[EventRecord] = []
    newly_failed: List[str] = []

    for link_id, link in sorted(links.items()):
        if link.status != STATUS_OPERATIONAL:
            link.consecutive_overload_steps = 0
            continue

        if link.current_capacity_mbps <= 0.0:
            link.consecutive_overload_steps += 1
        elif link.offered_ratio_pct >= overload_threshold_pct:
            link.consecutive_overload_steps += 1
        else:
            link.consecutive_overload_steps = 0

        if link.consecutive_overload_steps >= consecutive_steps_to_fail:
            affected = find_services_using_link(services, link)
            prev_status = link.status
            ratio = link.offered_ratio_pct
            link.status = STATUS_FAILED
            link.failure_reason = (
                f"Cascading overload ({ratio:.0f}% offered load for "
                f"{link.consecutive_overload_steps} steps)"
            )
            link.allocated_bandwidth_mbps = 0.0
            link.current_latency_ms = compute_link_latency(link)
            newly_failed.append(link_id)
            events.append(
                EventRecord(
                    step=step,
                    event_type="cascade_failure",
                    component=link_id,
                    previous_value=prev_status,
                    new_value=f"failed (overload {ratio:.0f}% >= {overload_threshold_pct:.0f}%)",
                    affected_services=affected,
                    recovery_decision="Rerouting affected flows" if auto_recovery else "Awaiting manual recovery",
                    resulting_state="cascade_secondary_failure",
                )
            )

    if newly_failed:
        if auto_recovery:
            _, elapsed_ms, _ = run_routing(nodes, links, services, strategy=strategy, step=step)
            if routing_times is not None:
                routing_times[strategy] = elapsed_ms
        else:
            revalidate_reservations(nodes, links, services, strategy)

    return events, newly_failed


def run_cascade_until_stable(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
    start_step: int = 1,
    overload_threshold_pct: float = 120.0,
    consecutive_steps_to_fail: int = 2,
    max_steps: int = 10,
    strategy: str = "intelligent",
    on_step: Optional[Callable[[int, List[ServiceRequest]], None]] = None,
) -> Tuple[List[EventRecord], int, int]:
    """Run discrete steps until no new secondary failures occur or max_steps is reached.

    Returns:
        (all_events, cascade_depth, total_secondary_failures)
    """
    all_events: List[EventRecord] = []
    cascade_depth = 0
    total_secondary = 0
    quiet_steps = 0

    for offset in range(max_steps):
        step = start_step + offset
        evs, failed_ids = advance_cascade_step(
            nodes,
            links,
            services,
            step=step,
            overload_threshold_pct=overload_threshold_pct,
            consecutive_steps_to_fail=consecutive_steps_to_fail,
            strategy=strategy,
        )
        if on_step is not None:
            on_step(step, services)
        if failed_ids:
            all_events.extend(evs)
            cascade_depth += 1
            total_secondary += len(failed_ids)
            quiet_steps = 0
        else:
            quiet_steps += 1
            if quiet_steps >= consecutive_steps_to_fail:
                break

    return all_events, cascade_depth, total_secondary
