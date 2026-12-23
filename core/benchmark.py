#benchmark engine comparing baseline vs intelligent routing.

from __future__ import annotations

import random
from typing import Any, Dict, List

import numpy as np

from core.cascade import run_cascade_until_stable
from core.failures import fail_link
from core.metrics import CriticalRecovery, compute_metrics
from core.routing import run_routing
from core.topology import clone_network_state, get_topology_by_name


def generate_failure_schedule(
    link_ids: List[str],
    num_experiments: int,
    seed: int,
    simultaneous_failures: int = 1,
    failure_probability: float = 0.8,
) -> List[List[str]]:
    """Generate deterministic failure schedules once so both strategies get identical inputs."""
    rng = random.Random(seed)
    sorted_links = sorted(link_ids)
    schedules: List[List[str]] = []
    for _ in range(num_experiments):
        if rng.random() <= failure_probability and sorted_links:
            k = min(max(1, simultaneous_failures), len(sorted_links))
            chosen = rng.sample(sorted_links, k)
            schedules.append(chosen)
        else:
            schedules.append([])
    return schedules


def run_benchmark(
    topology_name: str = "medium",
    seed: int = 42,
    num_experiments: int = 25,
    failure_probability: float = 1.0,
    simultaneous_failures: int = 2,
    demand_multiplier: float = 1.0,
    overload_threshold_pct: float = 120.0,
) -> Dict[str, Any]:
    """Execute reproducible side-by-side experiments on identical schedules."""
    base_nodes, base_links, base_services = get_topology_by_name(topology_name)
    schedules = generate_failure_schedule(
        list(base_links.keys()),
        num_experiments=num_experiments,
        seed=seed,
        simultaneous_failures=simultaneous_failures,
        failure_probability=failure_probability,
    )

    records: List[Dict[str, Any]] = []
    wins, ties, losses = 0, 0, 0

    for exp_idx, fail_list in enumerate(schedules, start=1):
        row: Dict[str, Any] = {
            "experiment": exp_idx,
            "failed_links": ", ".join(fail_list) if fail_list else "None",
        }
        for strategy in ("baseline", "intelligent"):
            nodes, links, services = clone_network_state(base_nodes, base_links, base_services)
            for s in services:
                s.bandwidth_mbps = round(s.bandwidth_mbps * demand_multiplier, 2)

            recovery = CriticalRecovery()
            run_routing(nodes, links, services, strategy=strategy, step=0)
            recovery.observe(0, services)
            for lid in fail_list:
                fail_link(links, services, lid, step=1, reason="Benchmark failure")
            _, dec_ms, rerouted = run_routing(nodes, links, services, strategy=strategy, step=1)
            recovery.observe(1, services)
            _, _, cascade_cnt = run_cascade_until_stable(
                nodes,
                links,
                services,
                start_step=2,
                overload_threshold_pct=overload_threshold_pct,
                consecutive_steps_to_fail=2,
                max_steps=4,
                strategy=strategy,
                on_step=recovery.observe,
            )
            m = compute_metrics(
                nodes,
                links,
                services,
                execution_time_ms=dec_ms,
                recovery_steps=recovery.duration,
                rerouted_flows=rerouted,
                cascading_failures=cascade_cnt,
            )
            prefix = "base" if strategy == "baseline" else "int"
            row[f"{prefix}_crit_avail"] = m["critical_availability_pct"]
            row[f"{prefix}_flow_success"] = m["flow_success_pct"]
            row[f"{prefix}_bw_fulfill"] = m["bandwidth_fulfillment_pct"]
            row[f"{prefix}_latency"] = m["avg_latency_ms"]
            row[f"{prefix}_cascades"] = cascade_cnt
            row[f"{prefix}_recovery_steps"] = m["recovery_duration_steps"]
            row[f"{prefix}_exec_ms"] = dec_ms

        b_c = row["base_crit_avail"] if row["base_crit_avail"] is not None else 0.0
        i_c = row["int_crit_avail"] if row["int_crit_avail"] is not None else 0.0
        if i_c > b_c + 1e-6:
            wins += 1
        elif b_c > i_c + 1e-6:
            losses += 1
        else:
            ties += 1
        records.append(row)

    def _agg(key: str) -> Dict[str, float]:
        vals = [float(r[key]) for r in records if r[key] is not None]
        if not vals:
            return {"mean": 0.0, "std": 0.0, "min": 0.0}
        return {
            "mean": round(float(np.mean(vals)), 2),
            "std": round(float(np.std(vals)), 2),
            "min": round(float(np.min(vals)), 2),
        }

    summary = {
        "topology": topology_name,
        "seed": seed,
        "num_experiments": num_experiments,
        "failure_probability": failure_probability,
        "simultaneous_failures": simultaneous_failures,
        "demand_multiplier": demand_multiplier,
        "overload_threshold_pct": overload_threshold_pct,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "baseline": {
            "critical_availability": _agg("base_crit_avail"),
            "flow_success": _agg("base_flow_success"),
            "bandwidth_fulfillment": _agg("base_bw_fulfill"),
            "avg_latency": _agg("base_latency"),
            "cascading_failures": _agg("base_cascades"),
        },
        "intelligent": {
            "critical_availability": _agg("int_crit_avail"),
            "flow_success": _agg("int_flow_success"),
            "bandwidth_fulfillment": _agg("int_bw_fulfill"),
            "avg_latency": _agg("int_latency"),
            "cascading_failures": _agg("int_cascades"),
        },
        "records": records,
    }
    return summary
