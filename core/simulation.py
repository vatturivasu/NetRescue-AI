#Simulation state controller with Twin Network and Time Travel snapshots.

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

from core.cascade import advance_cascade_step
from core.failures import (
    apply_bandwidth_reduction,
    apply_congestion,
    fail_link,
    fail_node,
    restore_link,
    restore_node,
)
from core.metrics import CriticalRecovery, compute_metrics, compute_resilience_score
from core.models import (
    STATUS_FAILED,
    DecisionRecord,
    EventRecord,
    LinkInfo,
    NodeInfo,
    ServiceRequest,
    SimulationSnapshot,
)
from core.routing import revalidate_reservations, run_routing
from core.topology import clone_network_state, get_topology_by_name

MAX_SNAPSHOTS = 60

PRESET_SCENARIOS = (
    "Normal Operation",
    "Major Backbone Link Failure",
    "Core Router Outage",
    "Cascading Outage",
    "Cascade Storm",
)


class SimulationState:
    """Holds an independent simulation session (suitable for st.session_state).

    Maintains:
        - Untouched original topology for reliable resets.
        - Active Intelligent network state (NetRescue AI).
        - Synchronized Baseline twin network state (identical external events).
        - Bounded snapshot history for time-travel replay.
    """

    def __init__(self, topology_name: str = "medium") -> None:
        self.topology_name = topology_name
        self.step = 0
        self.running = False
        self.auto_recovery = True
        self.routing_strategy = "intelligent"
        self.cascading_enabled = True
        self.overload_threshold_pct = 120.0
        self.consecutive_steps_to_fail = 2
        self.cascading_failures_total = 0
        self.baseline_cascading_failures_total = 0
        self.cascading_enabled = True
        self._recovery = CriticalRecovery()
        self._baseline_recovery = CriticalRecovery()
        self.scenario_name = "Default Operational"
        self.scenario_preset = "Normal Operation"

        # Untouched original topology
        orig_nodes, orig_links, orig_services = get_topology_by_name(topology_name)
        self.orig_nodes = orig_nodes
        self.orig_links = orig_links
        self.orig_services = orig_services

        # Live NetRescue (intelligent) state
        self.nodes, self.links, self.services = clone_network_state(
            orig_nodes, orig_links, orig_services
        )
        # Live Baseline twin state
        self.base_nodes, self.base_links, self.base_services = clone_network_state(
            orig_nodes, orig_links, orig_services
        )

        self.events: List[EventRecord] = []
        self.decisions: List[DecisionRecord] = []
        self.baseline_decisions: List[DecisionRecord] = []
        self.snapshots: List[SimulationSnapshot] = []

        self.last_metrics: Dict[str, Any] = {}
        self.baseline_metrics: Dict[str, Any] = {}
        self.last_exec_ms = 0.0
        self.baseline_exec_ms = 0.0
        self.last_rerouted = 0
        self.baseline_rerouted = 0

        self.recompute_both(label="Initial healthy state")

    def reset(self, topology_name: Optional[str] = None) -> None:
        """Reset simulation back to the untouched original topology."""
        if topology_name is not None:
            self.topology_name = topology_name
            self.orig_nodes, self.orig_links, self.orig_services = get_topology_by_name(
                topology_name
            )
        self.step = 0
        self.running = False
        self.cascading_failures_total = 0
        self.baseline_cascading_failures_total = 0
        self._recovery = CriticalRecovery()
        self._baseline_recovery = CriticalRecovery()
        self.scenario_name = "Default Operational"
        self.scenario_preset = "Normal Operation"
        self.nodes, self.links, self.services = clone_network_state(
            self.orig_nodes, self.orig_links, self.orig_services
        )
        self.base_nodes, self.base_links, self.base_services = clone_network_state(
            self.orig_nodes, self.orig_links, self.orig_services
        )
        self.events = []
        self.decisions = []
        self.baseline_decisions = []
        self.snapshots = []
        self.recompute_both(label="Reset to healthy state")

    def apply_preset_scenario(self, preset: str) -> None:
        """Apply a deterministic judge/demo outage through existing failure APIs."""
        if preset not in PRESET_SCENARIOS:
            raise ValueError(f"Unknown preset scenario: {preset}")
        if self.topology_name != "medium":
            self.reset("medium")
        else:
            self.reset()
        self.scenario_preset = preset
        self.scenario_name = preset
        if preset == "Normal Operation":
            return
        if preset == "Major Backbone Link Failure":
            # HUB1--R2 carries two healthy services and has redundant paths.
            self.trigger_link_cut("HUB1--R2", reason="Preset: major backbone link failure")
        elif preset == "Core Router Outage":
            self.trigger_node_outage("R2", reason="Preset: core router outage")
        else:
            # The initial cut and load injections are real model inputs. The
            # existing one-second cascade checks can create secondary failures.
            self.trigger_link_cut("HUB1--R2", reason="Preset: cascading outage backbone cut")
            self.trigger_congestion("R2--R5", 80.0)
            self.trigger_bandwidth_reduction("R5--EMERG1", 50.0)

    def _active_failures_list(self) -> List[str]:
        fails = [f"Node {nid}" for nid, n in self.nodes.items() if n.status == STATUS_FAILED]
        fails.extend(
            f"Link {lid}" for lid, l in self.links.items() if l.status == STATUS_FAILED
        )
        return fails

    def _critical_status(self, incident: bool, routed: bool) -> str:
        """Describe the last critical incident without changing numeric downtime."""
        previous = self.snapshots[-1] if self.snapshots else None
        last = previous.metrics.get("critical_status", "No outage") if previous else "No outage"
        if self.recovery_steps is None:
            if not self.auto_recovery and not routed and (incident or last == "Recovery pending"):
                return "Recovery pending"
            return "Unrecovered"
        if previous is None:
            return "No outage"
        if previous.metrics["recovery_duration_steps"] is None:
            n = self.recovery_steps
            return f"{n} step" + ("" if n == 1 else "s") if n else "Instant recovery"
        if incident:
            for service in self.services:
                old = previous.service_states.get(service.service_id)
                if (service.priority == 1 and old and old["status"] == "connected"
                        and old["current_path"] != list(service.current_path)):
                    return "Instant recovery"
            return "No critical impact"
        return last

    def _save_snapshot(self, label: str, *, incident=False, routed=False) -> None:
        self._recovery.observe(self.step, self.services)
        self._baseline_recovery.observe(self.step, self.base_services)
        self.last_metrics = compute_metrics(
            self.nodes, self.links, self.services,
            execution_time_ms=self.last_exec_ms,
            recovery_steps=self.recovery_steps,
            rerouted_flows=self.last_rerouted,
            cascading_failures=self.cascading_failures_total,
        )
        self.baseline_metrics = compute_metrics(
            self.base_nodes, self.base_links, self.base_services,
            execution_time_ms=self.baseline_exec_ms,
            recovery_steps=self.baseline_recovery_steps,
            rerouted_flows=self.baseline_rerouted,
            cascading_failures=self.baseline_cascading_failures_total,
        )
        self.last_metrics["critical_status"] = self._critical_status(incident, routed)
        snap = SimulationSnapshot(
            step=self.step,
            label=label,
            node_statuses={nid: n.status for nid, n in self.nodes.items()},
            link_states={lid: copy.deepcopy(l.to_dict()) for lid, l in self.links.items()},
            service_states={s.service_id: copy.deepcopy(s.to_dict()) for s in self.services},
            metrics=copy.deepcopy(self.last_metrics),
            decisions=[copy.deepcopy(d.to_dict()) for d in self.decisions[-len(self.services):]],
            active_failures=self._active_failures_list(),
        )
        self.snapshots.append(snap)
        if len(self.snapshots) > MAX_SNAPSHOTS:
            self.snapshots.pop(0)

    @property
    def recovery_steps(self) -> Optional[int]:
        return self._recovery.duration

    @property
    def recovery_elapsed_steps(self) -> int:
        """Elapsed pending outage, without reporting it as completed recovery."""
        started = self._recovery.started
        return max(0, self.step - started) if started is not None else (self.recovery_steps or 0)

    @property
    def baseline_recovery_steps(self) -> Optional[int]:
        return self._baseline_recovery.duration

    def recompute_both(self, label: str = "Routing updated", *, incident=False) -> None:
        """Run the selected live strategy beside the fixed standard baseline."""
        int_dec, int_ms, int_rerouted = run_routing(
            self.nodes, self.links, self.services, strategy=self.routing_strategy, step=self.step
        )
        base_dec, base_ms, base_rerouted = run_routing(
            self.base_nodes, self.base_links, self.base_services, strategy="baseline", step=self.step
        )
        self.decisions.extend(int_dec)
        self.baseline_decisions.extend(base_dec)
        self.last_exec_ms = int_ms
        self.baseline_exec_ms = base_ms
        self.last_rerouted = int_rerouted
        self.baseline_rerouted = base_rerouted

        self._save_snapshot(label, incident=incident, routed=True)

    def _revalidate_both(self) -> None:
        """Keep only feasible existing reservations until explicit recovery."""
        revalidate_reservations(self.nodes, self.links, self.services, self.routing_strategy)
        revalidate_reservations(self.base_nodes, self.base_links, self.base_services, "baseline")
        self.last_rerouted = self.baseline_rerouted = 0

    def trigger_link_cut(self, link_id: str, reason: str = "Manual link cut") -> bool:
        self.step += 1
        ok1, ev = fail_link(self.links, self.services, link_id, self.step, reason)
        ok2, _ = fail_link(self.base_links, self.base_services, link_id, self.step, reason)
        if not (ok1 and ok2):
            return False
        if ev:
            self.events.append(ev)
        if self.auto_recovery:
            self.recompute_both(label=f"Link cut {link_id} + recovery", incident=True)
        else:
            self._revalidate_both()
            self._save_snapshot(f"Link cut {link_id} (manual mode)", incident=True)
        return True

    def trigger_node_outage(self, node_id: str, reason: str = "Manual node outage") -> bool:
        self.step += 1
        ok1, ev = fail_node(self.nodes, self.services, node_id, self.step, reason)
        ok2, _ = fail_node(self.base_nodes, self.base_services, node_id, self.step, reason)
        if not (ok1 and ok2):
            return False
        if ev:
            self.events.append(ev)
        if self.auto_recovery:
            self.recompute_both(label=f"Node outage {node_id} + recovery", incident=True)
        else:
            self._revalidate_both()
            self._save_snapshot(f"Node outage {node_id} (manual mode)", incident=True)
        return True

    def trigger_bandwidth_reduction(self, link_id: str, reduction_pct: float) -> bool:
        self.step += 1
        ok1, ev = apply_bandwidth_reduction(self.links, self.services, link_id, reduction_pct, self.step)
        apply_bandwidth_reduction(self.base_links, self.base_services, link_id, reduction_pct, self.step)
        if not ok1:
            return False
        if ev:
            self.events.append(ev)
        if self.auto_recovery:
            self.recompute_both(label=f"BW -{reduction_pct:.0f}% on {link_id}", incident=True)
        else:
            self._revalidate_both()
            self._save_snapshot(f"BW -{reduction_pct:.0f}% on {link_id} (manual mode)", incident=True)
        return True

    def trigger_congestion(self, link_id: str, extra_load_mbps: float) -> bool:
        self.step += 1
        ok1, ev = apply_congestion(self.links, self.services, link_id, extra_load_mbps, self.step)
        apply_congestion(self.base_links, self.base_services, link_id, extra_load_mbps, self.step)
        if not ok1:
            return False
        if ev:
            self.events.append(ev)
        if self.auto_recovery:
            self.recompute_both(label=f"Congestion +{extra_load_mbps:.0f} Mbps on {link_id}", incident=True)
        else:
            self._revalidate_both()
            self._save_snapshot(f"Congestion +{extra_load_mbps:.0f} Mbps on {link_id}", incident=True)
        return True

    def restore_link_both(self, link_id: str) -> bool:
        self.step += 1
        ok1, ev = restore_link(self.links, link_id, self.step)
        restore_link(self.base_links, link_id, self.step)
        if not ok1:
            return False
        if ev:
            self.events.append(ev)
        if self.auto_recovery:
            self.recompute_both(label=f"Restored link {link_id}")
        else:
            self._revalidate_both()
            self._save_snapshot(f"Restored link {link_id}")
        return True

    def restore_node_both(self, node_id: str) -> bool:
        self.step += 1
        ok1, ev = restore_node(self.nodes, node_id, self.step)
        restore_node(self.base_nodes, node_id, self.step)
        if not ok1:
            return False
        if ev:
            self.events.append(ev)
        if self.auto_recovery:
            self.recompute_both(label=f"Restored node {node_id}")
        else:
            self._revalidate_both()
            self._save_snapshot(f"Restored node {node_id}")
        return True

    def manual_recover(self) -> None:
        self.step += 1
        self.recompute_both(label="Manual recovery triggered")

    def advance_step(self) -> List[EventRecord]:
        """Advance one discrete simulation step (checks cascading overload)."""
        self.step += 1
        if not self.cascading_enabled:
            self.recompute_both(label=f"Step {self.step} (cascade checks off)")
            return []
        routing_times = {}
        evs_int, fail_int = advance_cascade_step(
            self.nodes,
            self.links,
            self.services,
            step=self.step,
            overload_threshold_pct=self.overload_threshold_pct,
            consecutive_steps_to_fail=self.consecutive_steps_to_fail,
            auto_recovery=self.auto_recovery,
            strategy=self.routing_strategy,
            routing_times=routing_times,
        )
        evs_base, fail_base = advance_cascade_step(
            self.base_nodes,
            self.base_links,
            self.base_services,
            step=self.step,
            overload_threshold_pct=self.overload_threshold_pct,
            consecutive_steps_to_fail=self.consecutive_steps_to_fail,
            auto_recovery=self.auto_recovery,
            strategy="baseline",
            routing_times=routing_times,
        )
        self.cascading_failures_total += len(fail_int)
        self.baseline_cascading_failures_total += len(fail_base)
        self.events.extend(evs_int)
        label = (
            f"Cascade failure: {', '.join(fail_int)}"
            if fail_int
            else f"Step {self.step} (stable)"
        )
        self.last_exec_ms = routing_times.get(self.routing_strategy, self.last_exec_ms)
        self.baseline_exec_ms = routing_times.get("baseline", self.baseline_exec_ms)
        self._save_snapshot(label, incident=bool(fail_int), routed=self.routing_strategy in routing_times)
        return evs_int

    def get_resilience_score(self) -> Dict[str, Any]:
        return compute_resilience_score(self.last_metrics)

    def get_baseline_resilience_score(self) -> Dict[str, Any]:
        return compute_resilience_score(self.baseline_metrics)
