"""Deterministic routing engines used by the simulator.

Implements single-path unsplittable flows: each service either receives its
full requested bandwidth on one valid path or is marked unserved with an
explicit reason.

Strategy A (Baseline):
    - Processes requests in a fixed, predetermined order (order_index),
      ignoring priority class.
    - Uses Dijkstra's algorithm with nonnegative link latency as weight.
    - Respects operational status, physical capacity, and max latency.

Strategy B (NetRescue Intelligent):
    - Heuristic (does not guarantee a globally optimal solution).
    - Sorts services by (priority asc, max_latency asc, bandwidth desc,
      order_index asc) — deterministic tie-breaking.
    - Evaluates up to K bounded simple candidate paths per request using
      a congestion-aware score that avoids heavily utilized links while
      satisfying latency and bandwidth constraints.
    - Supports failover to backup_destination when the primary endpoint fails.

The selectable alternatives are transparent teaching models for this simulator.
They are not production-grade or globally optimal routing implementations.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import networkx as nx

from core.explanations import build_decision_explanation, format_path
from core.failures import compute_link_latency
from core.models import (
    STATUS_OPERATIONAL,
    DecisionRecord,
    LinkInfo,
    NodeInfo,
    ServiceRequest,
)
from core.topology import make_link_id


STRATEGY_LABELS = {
    "intelligent": "Resilience heuristic (baseline)",
    "constrained": "Constrained weighted shortest path",
    "widest": "Widest path (maximum bottleneck)",
    "hop": "Baseline (Hop)",
    "baseline": "Standard shortest path (Dijkstra)",
}


def strategy_label(strategy: str) -> str:
    return STRATEGY_LABELS.get(strategy, strategy.replace("_", " ").title())


def _path_latency(path: List[str], links: Dict[str, LinkInfo]) -> float:
    total = 0.0
    for i in range(len(path) - 1):
        lid = make_link_id(path[i], path[i + 1])
        total += float(links[lid].current_latency_ms)
    return round(total, 2)


def _path_min_remaining(path: List[str], links: Dict[str, LinkInfo]) -> float:
    if len(path) < 2:
        return 0.0
    return min(links[make_link_id(path[i], path[i + 1])].remaining_bandwidth_mbps for i in range(len(path) - 1))


def _build_filtered_graph(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    min_bandwidth_mbps: float,
    weight_mode: str = "latency",
) -> nx.Graph:
    """Build a graph containing only operational nodes/links with enough capacity."""
    g = nx.Graph()
    for nid, node in nodes.items():
        if node.status == STATUS_OPERATIONAL:
            g.add_node(nid)
    for lid, link in links.items():
        if (
            link.status == STATUS_OPERATIONAL
            and link.source in g
            and link.destination in g
            and link.remaining_bandwidth_mbps + 1e-9 >= min_bandwidth_mbps
        ):
            base_w = max(0.1, float(link.current_latency_ms))
            if weight_mode in ("intelligent", "constrained"):
                cap = max(link.current_capacity_mbps, 1e-6)
                projected_util = (link.allocated_bandwidth_mbps + min_bandwidth_mbps) / cap
                congestion_penalty = 1.0 + 1.5 * (projected_util ** 2)
                weight = base_w * congestion_penalty
            elif weight_mode == "hop":
                weight = 1.0
            else:
                weight = base_w
            g.add_edge(link.source, link.destination, weight=weight, link_id=lid)
    return g


def _candidate_paths(
    graph: nx.Graph, source: str, destination: str, strategy: str,
    links: Dict[str, LinkInfo], max_candidates: int,
) -> List[List[str]]:
    """Return deterministic candidates for the selected routing objective."""
    if strategy in ("baseline", "hop"):
        return [nx.shortest_path(graph, source, destination, weight="weight")]
    if strategy == "widest":
        # Small simulator topologies make exhaustive simple-path enumeration
        # practical and ensure the maximum bottleneck is not missed merely
        # because a lower-latency path was generated first.
        paths = list(nx.all_simple_paths(graph, source, destination, cutoff=max(1, len(graph) - 1)))
        paths.sort(key=lambda p: (-_path_min_remaining(p, links), _path_latency(p, links), tuple(p)))
        return paths[:max(32, max_candidates)]
    generated = nx.shortest_simple_paths(graph, source, destination, weight="weight")
    return [path for _, path in zip(range(max_candidates), generated)]


def _build_connectivity_graph(nodes: Dict[str, NodeInfo], links: Dict[str, LinkInfo]) -> nx.Graph:
    """Graph ignoring bandwidth, used to diagnose why a path was rejected."""
    g = nx.Graph()
    for nid, node in nodes.items():
        if node.status == STATUS_OPERATIONAL:
            g.add_node(nid)
    for lid, link in links.items():
        if link.status == STATUS_OPERATIONAL and link.source in g and link.destination in g:
            g.add_edge(link.source, link.destination, weight=max(0.1, float(link.current_latency_ms)))
    return g


def _hops(path: List[str]) -> List[str]:
    return [make_link_id(u, v) for u, v in zip(path, path[1:])]


def _path_problem(
    path: List[str], nodes: Dict[str, NodeInfo], links: Dict[str, LinkInfo], svc: ServiceRequest,
) -> str:
    """Identify the actual failed component or constraint on a previous route."""
    for node_id in path:
        if node_id not in nodes or nodes[node_id].status != STATUS_OPERATIONAL:
            return f"node {node_id} is offline"
    for lid in _hops(path):
        if lid not in links or links[lid].status != STATUS_OPERATIONAL:
            return f"link {lid} failed"
        free = links[lid].remaining_bandwidth_mbps
        if free + 1e-9 < svc.bandwidth_mbps:
            return f"link {lid} has only {free:.1f} Mbps available"
    latency = _path_latency(path, links)
    if latency > svc.max_latency_ms + 1e-9:
        return f"path latency {latency:.1f} ms exceeds {svc.max_latency_ms:.1f} ms"
    return ""


def _diagnose_failure(
    svc: ServiceRequest,
    dest: str,
    conn_g: nx.Graph,
    links: Dict[str, LinkInfo],
    admitted: List[DecisionRecord],
) -> Tuple[str, List[DecisionRecord]]:
    """Only cite reservations on a route feasible without competing traffic."""
    if svc.source not in conn_g:
        return f"Failed source {svc.source}", []
    if dest not in conn_g:
        if svc.backup_destination and svc.backup_destination not in conn_g:
            return "No eligible backup destination", []
        return f"Failed destination {dest}", []
    if not nx.has_path(conn_g, svc.source, dest):
        return "No physical route", []

    shortest = nx.shortest_path_length(conn_g, svc.source, dest, weight="weight")
    if shortest > svc.max_latency_ms + 1e-9:
        return f"Maximum latency exceeded ({shortest:.1f} ms > {svc.max_latency_ms:.1f} ms)", []

    graph = conn_g.copy()
    graph.remove_edges_from(
        (link.source, link.destination) for link in links.values()
        if link.current_capacity_mbps + 1e-9 < svc.bandwidth_mbps
    )
    try:
        path = nx.shortest_path(graph, svc.source, dest, weight="weight")
    except nx.NetworkXNoPath:
        return (
            f"Insufficient bandwidth capacity for {svc.bandwidth_mbps:.1f} Mbps "
            "even with no competing traffic", []
        )
    if _path_latency(path, links) > svc.max_latency_ms + 1e-9:
        return "No path meets both bandwidth and latency limits even with no competing traffic", []
    for lid in _hops(path):
        free = links[lid].remaining_bandwidth_mbps
        if free + 1e-9 < svc.bandwidth_mbps:
            holders = [d for d in admitted if lid in _hops(d.new_path)]
            names = ", ".join(d.service_name for d in holders)
            return (
                f"Insufficient remaining bandwidth on {lid} ({free:.1f} Mbps available "
                f"after reservations by {names})", holders
            )
    return "No feasible candidate met the bandwidth and latency limits", []


def _reserve_path(path: List[str], links: Dict[str, LinkInfo], bandwidth_mbps: float) -> None:
    """Reserve bandwidth along all links in path (respecting physical capacity)."""
    for i in range(len(path) - 1):
        lid = make_link_id(path[i], path[i + 1])
        link = links[lid]
        link.allocated_bandwidth_mbps = min(
            link.current_capacity_mbps,
            round(link.allocated_bandwidth_mbps + bandwidth_mbps, 4),
        )


def _add_offered_load(path: List[str], links: Dict[str, LinkInfo], bandwidth_mbps: float) -> None:
    """Add offered demand along a path (may exceed capacity for overload modeling)."""
    for i in range(len(path) - 1):
        lid = make_link_id(path[i], path[i + 1])
        links[lid].offered_load_mbps = round(links[lid].offered_load_mbps + bandwidth_mbps, 4)


def _reset_links(links: Dict[str, LinkInfo]) -> None:
    for link in links.values():
        link.allocated_bandwidth_mbps = 0.0
        link.offered_load_mbps = float(link.background_load_mbps)
        link.current_latency_ms = compute_link_latency(link)


def _ordered_services(services: List[ServiceRequest], strategy: str) -> List[ServiceRequest]:
    if strategy in ("baseline", "hop"):
        return sorted(services, key=lambda s: s.order_index)
    return sorted(
        services,
        key=lambda s: (s.priority, s.max_latency_ms, -s.bandwidth_mbps, s.order_index),
    )


def _drop_reservation(svc: ServiceRequest, reason: str) -> None:
    svc.previous_path = list(svc.current_path)
    svc.current_path = []
    svc.status = "unserved"
    svc.allocated_bandwidth_mbps = 0.0
    svc.measured_latency_ms = None
    svc.last_decision_reason = f"{reason} (awaiting manual recovery)"


def revalidate_reservations(
    nodes: Dict[str, NodeInfo], links: Dict[str, LinkInfo],
    services: List[ServiceRequest], strategy: str,
) -> None:
    """Rebuild only existing feasible paths, never selecting a new route."""
    _reset_links(links)
    ordered = _ordered_services(services, strategy)
    for svc in ordered:
        path = svc.current_path
        if not path:
            continue
        reason = _path_problem(path, nodes, links, svc)
        if reason:
            _drop_reservation(svc, reason)
            continue
        _reserve_path(path, links, svc.bandwidth_mbps)
        _add_offered_load(path, links, svc.bandwidth_mbps)
        svc.allocated_bandwidth_mbps = svc.bandwidth_mbps

    # Check actual delay with background traffic and surviving reservations together.
    for link in links.values():
        link.current_latency_ms = compute_link_latency(link)
    for svc in reversed(ordered):
        if not svc.current_path:
            continue
        latency = _path_latency(svc.current_path, links)
        if latency > svc.max_latency_ms + 1e-9:
            for lid in _hops(svc.current_path):
                link = links[lid]
                link.allocated_bandwidth_mbps = round(link.allocated_bandwidth_mbps - svc.bandwidth_mbps, 4)
                link.offered_load_mbps = round(link.offered_load_mbps - svc.bandwidth_mbps, 4)
                link.current_latency_ms = compute_link_latency(link)
            _drop_reservation(svc, f"path latency {latency:.1f} ms exceeds {svc.max_latency_ms:.1f} ms")
    for svc in services:
        if svc.current_path:
            svc.measured_latency_ms = _path_latency(svc.current_path, links)


def run_routing(
    nodes: Dict[str, NodeInfo],
    links: Dict[str, LinkInfo],
    services: List[ServiceRequest],
    strategy: str = "intelligent",
    step: int = 0,
    max_candidates: int = 4,
    allow_backup_failover: bool = True,
) -> Tuple[List[DecisionRecord], float, int]:
    """Execute routing in-place on the provided network state.

    Returns:
        (decisions, execution_time_ms, rerouted_count)
    """
    start_t = time.perf_counter()

    _reset_links(links)
    ordered = _ordered_services(services, strategy)
    decisions: List[DecisionRecord] = []
    rerouted_count = 0
    conn_g = _build_connectivity_graph(nodes, links)

    for idx, svc in enumerate(ordered, start=1):
        # Manual invalidation saves the last path for the eventual recovery decision.
        old_path = svc.current_path or svc.previous_path
        svc.previous_path = list(old_path)
        svc.current_path = []
        svc.allocated_bandwidth_mbps = 0.0
        svc.measured_latency_ms = None
        svc.active_destination = svc.destination

        # Determine candidate destinations
        dest_candidates = [svc.destination]
        if allow_backup_failover and strategy not in ("baseline", "hop") and svc.backup_destination:
            dest_node = nodes.get(svc.destination)
            if dest_node is None or dest_node.status != STATUS_OPERATIONAL:
                dest_candidates = [svc.backup_destination]
            else:
                dest_candidates.append(svc.backup_destination)

        chosen_path: Optional[List[str]] = None
        chosen_dest: Optional[str] = None
        chosen_lat: Optional[float] = None
        chosen_rem: float = 0.0
        backup_used = False
        alternatives_considered: List[str] = []
        rejected_alternatives: List[str] = []
        chosen_detail = ""

        previous_problem = _path_problem(
            old_path, nodes, links, svc
        ) if old_path else ""

        for dest in dest_candidates:
            if svc.source not in nodes or nodes[svc.source].status != STATUS_OPERATIONAL:
                break
            if dest not in nodes or nodes[dest].status != STATUS_OPERATIONAL:
                continue

            weight_mode = strategy if strategy in ("intelligent", "constrained", "hop") else "latency"
            fg = _build_filtered_graph(nodes, links, svc.bandwidth_mbps, weight_mode=weight_mode)
            if not (svc.source in fg and dest in fg and nx.has_path(fg, svc.source, dest)):
                continue

            try:
                cand_paths = _candidate_paths(
                    fg, svc.source, dest, strategy, links, max_candidates
                )
            except nx.NetworkXNoPath:
                continue

            best_score: Optional[float] = None
            for p in cand_paths:
                p_str = format_path(p)
                alternatives_considered.append(p_str)
                lat = _path_latency(p, links)
                rem = _path_min_remaining(p, links)
                if lat > svc.max_latency_ms + 1e-9:
                    rejected_alternatives.append(
                        f"{p_str} (latency {lat:.1f} ms > {svc.max_latency_ms:.1f} ms)"
                    )
                    continue
                if strategy in ("baseline", "hop"):
                    chosen_path = p
                    chosen_dest = dest
                    chosen_lat = lat
                    chosen_rem = rem
                    backup_used = dest != svc.destination
                    chosen_detail = (
                        f"lowest feasible hop count ({len(p) - 1})"
                        if strategy == "hop" else f"lowest feasible latency ({lat:.1f} ms)"
                    )
                    break
                elif strategy == "widest":
                    candidate_key = (-rem, lat, tuple(p))
                    current_key = (-chosen_rem, chosen_lat, tuple(chosen_path)) if chosen_path else None
                    if current_key is None or candidate_key < current_key:
                        chosen_path = p
                        chosen_dest = dest
                        chosen_lat = lat
                        chosen_rem = rem
                        backup_used = dest != svc.destination
                        chosen_detail = (
                            f"maximum bottleneck {rem:.1f} Mbps, with {lat:.1f} ms latency as tie-break"
                        )
                else:
                    # Lower is better. Constrained routing makes utilization an
                    # explicit additive term, while the existing heuristic uses
                    # its historical nonlinear congestion score.
                    max_util = max(
                        (links[make_link_id(p[i], p[i + 1])].allocated_bandwidth_mbps + svc.bandwidth_mbps)
                        / max(links[make_link_id(p[i], p[i + 1])].current_capacity_mbps, 1e-6)
                        for i in range(len(p) - 1)
                    )
                    score = (
                        lat + 10.0 * max_util
                        if strategy == "constrained"
                        else lat * (1.0 + 0.6 * (max_util ** 2))
                    )
                    if best_score is None or score < best_score:
                        best_score = score
                        chosen_path = p
                        chosen_dest = dest
                        chosen_lat = lat
                        chosen_rem = rem
                        backup_used = dest != svc.destination
                        chosen_detail = (
                            f"lowest latency/utilization score {score:.2f}"
                            if strategy == "constrained"
                            else f"lowest congestion-aware score {score:.2f}"
                        )

            if chosen_path is not None:
                break

        if chosen_path is not None and chosen_dest is not None:
            _reserve_path(chosen_path, links, svc.bandwidth_mbps)
            _add_offered_load(chosen_path, links, svc.bandwidth_mbps)
            svc.current_path = chosen_path
            svc.active_destination = chosen_dest
            svc.allocated_bandwidth_mbps = svc.bandwidth_mbps
            svc.measured_latency_ms = chosen_lat
            svc.status = "connected"
            if backup_used:
                d_type = "backup_failover"
                detail = previous_problem or f"no feasible route to primary endpoint {svc.destination}"
            elif old_path and old_path != chosen_path:
                d_type = "rerouted"
                rerouted_count += 1
                detail = previous_problem or "the routing strategy selected a different feasible path"
            else:
                d_type = "routed"
                detail = "feasible path available"
            reason = f"Algorithm {strategy_label(strategy)} selected {format_path(chosen_path)} because {detail}; {chosen_detail}."
            svc.last_decision_reason = reason
            explanation = build_decision_explanation(
                service_name=svc.service_name,
                priority=svc.priority,
                previous_path=old_path,
                new_path=chosen_path,
                failure_reason=reason,
                required_bandwidth_mbps=svc.bandwidth_mbps,
                available_bandwidth_mbps=chosen_rem,
                max_latency_ms=svc.max_latency_ms,
                selected_latency_ms=chosen_lat,
                final_status="connected",
                backup_used=backup_used,
            )
            explanation += f" Algorithm: {strategy_label(strategy)}; {chosen_detail}."
        else:
            svc.status = "unserved"
            # A denied request has no route. Only admitted flows and explicit
            # background traffic contribute to sustained link load.
            failure_reason, holders = _diagnose_failure(
                svc, dest_candidates[0], conn_g, links, decisions
            )
            if previous_problem and (not holders or not nx.is_path(conn_g, old_path)):
                failure_reason = f"{previous_problem}. {failure_reason}"
            for holder in holders:
                if strategy != "baseline" and holder.priority < svc.priority:
                    holder.deprioritized_services.append(svc.service_id)
                    holder.explanation += f" This reservation competed with {svc.service_name}."
            svc.last_decision_reason = f"Algorithm {strategy_label(strategy)}: {failure_reason}"
            d_type = "unserved"
            explanation = build_decision_explanation(
                service_name=svc.service_name,
                priority=svc.priority,
                previous_path=old_path,
                new_path=[],
                failure_reason=svc.last_decision_reason,
                required_bandwidth_mbps=svc.bandwidth_mbps,
                available_bandwidth_mbps=0.0,
                max_latency_ms=svc.max_latency_ms,
                selected_latency_ms=None,
                final_status="unserved",
            )

        decisions.append(
            DecisionRecord(
                decision_id=f"{strategy.upper()[:3]}-S{step}-{idx:02d}",
                step=step,
                strategy=strategy,
                service_id=svc.service_id,
                service_name=svc.service_name,
                priority=svc.priority,
                previous_path=old_path,
                new_path=list(svc.current_path),
                failure_reason=svc.last_decision_reason,
                required_bandwidth_mbps=svc.bandwidth_mbps,
                available_bandwidth_mbps=round(chosen_rem, 2),
                max_latency_ms=svc.max_latency_ms,
                selected_latency_ms=chosen_lat,
                alternatives_considered=alternatives_considered,
                rejected_alternatives=rejected_alternatives,
                final_status=svc.status,
                explanation=explanation,
                decision_type=d_type,
            )
        )

    # Recompute link latencies after all flows are placed
    for link in links.values():
        link.current_latency_ms = compute_link_latency(link)

    elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    return decisions, round(elapsed_ms, 4), rerouted_count
