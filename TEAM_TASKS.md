# NetRescue AI — Team Ownership & Task Guide

## Member 1: Topology, Routing & Priority Allocation
- **Owned files**: `core/models.py`, `core/topology.py`, `core/routing.py`
- **Responsibilities**: NetworkX undirected shared-capacity graph, validation, Baseline Dijkstra vs NetRescue priority- & congestion-aware heuristic, single-path unsplittable flows, 4-node acceptance demo.
- **Key explainable concepts**: Graphs, nodes/edges, Dijkstra's algorithm, priority sorting, tie-breaking, capacity constraints.

## Member 2: Failures, Cascades, Metrics, Benchmarks & ML
- **Owned files**: `core/failures.py`, `core/cascade.py`, `core/metrics.py`, `core/benchmark.py`, `ml/predictor.py`
- **Responsibilities**: 4 failure types (link cut, node outage, congestion, BW reduction), bounded latency formula, discrete-time cascading overload failures, 20 required metrics, seeded benchmarking, optional scikit-learn overload predictor.
- **Key explainable concepts**: Offered vs allocated load, consecutive overload steps, random seeds, precision/recall/F1 vs threshold baseline.

## Member 3: UI, Visualization, Integration & Deployment
- **Owned files**: `app.py`, `ui/network_view.py`, `ui/charts.py`, `scenarios/*.json`, `README.md`, `DEPLOYMENT.md`, `DEMO_GUIDE.md`
- **Responsibilities**: Streamlit 9-page NOC dashboard, stable-layout Plotly network graph, Twin Network Comparison UI, time-travel replay slider, GitHub coordination, Streamlit Community Cloud deployment.
- **Key explainable concepts**: `st.session_state`, Plotly graph objects, reproducible deployment with `requirements.txt`.
