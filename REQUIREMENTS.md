# NetRescue AI — Requirements Traceability Matrix

| Req | Title | Implementation Files | Test Coverage | Status |
|-----|-------|---------------------|---------------|--------|
| 01 | Network Topology Simulator | `core/models.py`, `core/topology.py`, `app.py` | `test_network_creation_and_validation` | Implemented |
| 02 | Interactive Network Failures | `core/failures.py`, `core/simulation.py`, `app.py` | `test_failed_link_and_node_excluded_from_routing`, `test_restore_link_and_reset_simulation` | Implemented |
| 03 | Intelligent Routing Engine | `core/routing.py` | `test_acceptance_demo_four_node`, `test_no_allocation_exceeds_capacity`, `test_insufficient_bandwidth_and_latency_rejection` | Implemented |
| 04 | Live Interaction & Auto Recovery | `core/simulation.py`, `app.py` | `test_restore_link_and_reset_simulation` | Implemented |
| 05 | Metrics & Baseline Comparison | `core/metrics.py`, `app.py` | `test_metrics_zero_traffic_and_zero_capacity`, `test_acceptance_demo_four_node` | Implemented |
| 06 | Service Priority Classes | `core/models.py`, `core/routing.py`, `app.py` | `test_acceptance_demo_four_node` | Implemented |
| 07 | Cascading Failure Simulation | `core/cascade.py`, `scenarios/cascade.json`, `app.py` | `test_cascading_failure_occurs_under_overload` | Implemented |
| 08 | Reproducible Experiments & Benchmarks | `core/benchmark.py`, `app.py` | `test_benchmark_seed_reproducibility` | Implemented |
| 09 | Explainable Recovery Decisions | `core/explanations.py`, `core/routing.py`, `app.py` | `test_failed_endpoint_not_falsely_recovered` | Implemented |
| Sig 1 | Twin Network Comparison | `core/simulation.py`, `app.py` | `test_acceptance_demo_four_node` | Implemented |
| Sig 2 | Disaster Scenario Lab | `scenarios/*.json`, `app.py` | Manual scenario load | Implemented |
| Sig 3 | Time Travel & Failure Replay | `core/simulation.py`, `app.py` | `test_snapshots_immutable_after_new_events` | Implemented |
| Sig 4 | Predictive ML (scikit-learn) | `ml/predictor.py`, `app.py` | Requires `scikit-learn` install | Optional (ready) |
| Sig 5 | Transparent Resilience Score | `core/metrics.py`, `app.py` | `test_metrics_zero_traffic_and_zero_capacity` | Implemented |
