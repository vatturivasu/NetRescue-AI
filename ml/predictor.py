"""Predictive link overload model trained on synthetic simulation runs.

Explicitly disclosed:
- All training and test data are generated synthetically by running simulated
  network scenarios inside NetRescue AI.
- This is NOT validated on real-world ISP or router traffic.
- Evaluated honestly against a simple utilization-threshold baseline.
- Split by simulation run to prevent data leakage.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.cascade import advance_cascade_step
from core.failures import apply_congestion, fail_link
from core.models import STATUS_OPERATIONAL
from core.routing import run_routing
from core.topology import clone_network_state, create_medium_topology

FEATURE_COLUMNS = [
    "utilization_pct",
    "offered_ratio_pct",
    "remaining_capacity_mbps",
    "base_latency_ms",
    "current_latency_ms",
    "neighbor_avg_util_pct",
    "active_nearby_failures",
]


def _extract_link_features(
    nodes: Dict[str, Any],
    links: Dict[str, Any],
    run_id: int,
    step: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # Precompute incident links per node
    incident: Dict[str, List[Any]] = {nid: [] for nid in nodes}
    for l in links.values():
        if l.source in incident:
            incident[l.source].append(l)
        if l.destination in incident:
            incident[l.destination].append(l)

    for lid, l in links.items():
        if l.status != STATUS_OPERATIONAL:
            continue
        neighbors = [
            nl for nl in (incident.get(l.source, []) + incident.get(l.destination, []))
            if nl.link_id != lid
        ]
        op_neighbors = [nl for nl in neighbors if nl.status == STATUS_OPERATIONAL]
        neighbor_avg_util = (
            float(np.mean([nl.utilization_pct for nl in op_neighbors])) if op_neighbors else 0.0
        )
        nearby_failures = sum(1 for nl in neighbors if nl.status != STATUS_OPERATIONAL)
        rows.append(
            {
                "run_id": run_id,
                "step": step,
                "link_id": lid,
                "utilization_pct": round(l.utilization_pct, 2),
                "offered_ratio_pct": round(l.offered_ratio_pct, 2),
                "remaining_capacity_mbps": round(l.remaining_bandwidth_mbps, 2),
                "base_latency_ms": round(l.base_latency_ms, 2),
                "current_latency_ms": round(l.current_latency_ms, 2),
                "neighbor_avg_util_pct": round(neighbor_avg_util, 2),
                "active_nearby_failures": int(nearby_failures),
            }
        )
    return rows


def generate_synthetic_dataset(num_runs: int = 18, seed: int = 42) -> pd.DataFrame:
    """Generate labeled training data by running multiple synthetic scenarios."""
    rng = random.Random(seed)
    base_nodes, base_links, base_services = create_medium_topology()
    link_ids = sorted(base_links.keys())
    all_rows: List[Dict[str, Any]] = []

    for run_id in range(num_runs):
        nodes, links, services = clone_network_state(base_nodes, base_links, base_services)
        run_routing(nodes, links, services, strategy="intelligent", step=0)

        # Inject a random combination of failures and congestion
        for lid in rng.sample(link_ids, k=rng.randint(1, 3)):
            fail_link(links, services, lid, step=1, reason="Synthetic scenario")
        for lid in rng.sample(link_ids, k=rng.randint(2, 5)):
            if links[lid].status == STATUS_OPERATIONAL:
                apply_congestion(links, services, lid, extra_load_mbps=rng.uniform(15.0, 75.0), step=1)
        run_routing(nodes, links, services, strategy="intelligent", step=1)

        snap_rows = _extract_link_features(nodes, links, run_id=run_id, step=1)

        # Simulate next 3 discrete steps to obtain genuine future overload labels
        failed_within_3: set[str] = set()
        overloaded_within_3: set[str] = set()
        for step in (2, 3, 4):
            _, newly_failed = advance_cascade_step(
                nodes,
                links,
                services,
                step=step,
                overload_threshold_pct=120.0,
                consecutive_steps_to_fail=2,
                strategy="intelligent",
            )
            failed_within_3.update(newly_failed)
            for lid, l in links.items():
                if l.offered_ratio_pct >= 100.0 or l.utilization_pct >= 85.0:
                    overloaded_within_3.add(lid)

        for r in snap_rows:
            lid = r["link_id"]
            r["label_overload"] = int(lid in failed_within_3 or lid in overloaded_within_3)
            all_rows.append(r)

    return pd.DataFrame(all_rows)


def train_overload_model(seed: int = 42, num_runs: int = 18) -> Dict[str, Any]:
    """Train a RandomForestClassifier and compare against a simple threshold baseline."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
    except (ImportError, OSError) as exc:
        return {
            "available": False,
            "reason": (
                f"scikit-learn could not be loaded in this environment ({exc}). "
                "On Windows, an Application Control policy may block compiled DLLs. "
                "The core network simulator works normally, and ML works on Linux / "
                "Streamlit Community Cloud."
            ),
        }

    df = generate_synthetic_dataset(num_runs=num_runs, seed=seed)
    if df.empty or df["label_overload"].nunique() < 2:
        return {
            "available": False,
            "reason": "Insufficient positive and negative overload events in synthetic dataset.",
        }

    run_ids = sorted(df["run_id"].unique().tolist())
    split_idx = max(1, int(len(run_ids) * 0.7))
    train_runs = set(run_ids[:split_idx])
    test_runs = set(run_ids[split_idx:])

    train_df = df[df["run_id"].isin(train_runs)]
    test_df = df[df["run_id"].isin(test_runs)]

    if train_df["label_overload"].nunique() < 2 or test_df.empty:
        return {
            "available": False,
            "reason": "Class imbalance in train/test split prevented reliable evaluation.",
        }

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["label_overload"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["label_overload"]

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=5,
        random_state=seed,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Simple utilization-threshold baseline (predict overload if offered_ratio >= 85%)
    y_base = (test_df["offered_ratio_pct"] >= 85.0).astype(int)

    importances = [
        {"feature": col, "importance": round(float(imp), 4)}
        for col, imp in sorted(
            zip(FEATURE_COLUMNS, model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    return {
        "available": True,
        "model": model,
        "seed": seed,
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "positive_events": int(df["label_overload"].sum()),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 3),
        "baseline_precision": round(float(precision_score(y_test, y_base, zero_division=0)), 3),
        "baseline_recall": round(float(recall_score(y_test, y_base, zero_division=0)), 3),
        "baseline_f1": round(float(f1_score(y_test, y_base, zero_division=0)), 3),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "feature_importances": importances,
    }


def predict_link_risks(
    model: Any,
    nodes: Dict[str, Any],
    links: Dict[str, Any],
) -> pd.DataFrame:
    """Predict overload risk category for each operational link in the live network."""
    rows = _extract_link_features(nodes, links, run_id=-1, step=0)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    probs = model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    df["risk_probability"] = np.round(probs, 3)
    df["risk_category"] = [
        "High" if p >= 0.7 else ("Medium" if p >= 0.4 else "Low") for p in probs
    ]
    return df.sort_values("risk_probability", ascending=False).reset_index(drop=True)
