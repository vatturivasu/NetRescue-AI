# NetRescue AI

**Predict. Protect. Reroute. Recover.**

*Autonomous Internet Outage Survival and Network Intelligence Simulator*

Built for **IGNITE 2026** — a 25-hour college AI/ML hackathon.

## Overview

NetRescue AI is a 100% software-only network resilience simulator built in Python with **Streamlit**, **NetworkX**, **Plotly**, **Pandas**, **NumPy**, and **scikit-learn**. All network topologies, traffic demands, failure scenarios, and ML training data are entirely fictional and simulated.

## Features

- **Command Center**: Interactive Plotly network graph, live KPI metrics, failure controls, route highlighting, time-travel replay slider, and side-by-side comparison.
- **Network Editor**: Add/remove nodes, add/edit links, validate inputs, and manage service priority classes (**Critical**, **Essential**, **Normal**).
- **Disaster Scenario Lab**: 4 reusable fictional scenarios (*Coastal Cyclone*, *Festival Traffic Surge*, *Central Router Outage*, *Cascading Network Collapse*).
- **Twin Network Comparison**: Synchronized split-screen comparison of **Baseline (FIFO/Dijkstra)** vs **NetRescue Intelligent (priority- & congestion-aware)** under identical failures.
- **Benchmark Lab**: Seeded reproducible experiments with win/tie/loss counts and CSV/JSON export.
- **Predictive Intelligence (ML)**: Local scikit-learn `RandomForestClassifier` trained on synthetic simulation runs to predict link overload within 3 steps, compared against a threshold baseline.
- **Decision History & Reports**: Deterministic, explainable recovery decisions with filtering and downloadable JSON reports.

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

## Project Structure

- `app.py` — Streamlit entry point and 9-page dashboard
- `core/` — Data models, topology, routing, failures, cascade engine, metrics, simulation state, benchmarking, explanations
- `ui/` — Plotly network visualization and charts
- `ml/` — Synthetic dataset generator and Random Forest overload predictor
- `scenarios/` — Reusable JSON disaster scenarios
- `tests/` — Automated pytest test suite

## Disclaimer

All topologies, capacities, latencies, scenarios, and ML predictions are **synthetic simulation data** for educational and hackathon demonstration purposes. NetRescue AI does not connect to real routers or external traffic.
