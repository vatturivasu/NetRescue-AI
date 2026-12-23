# NetRescue AI — Judge Preparation Guide

Simple, beginner-friendly explanations of every major component in **NetRescue AI** (*Autonomous Internet Outage Survival and Network Intelligence Simulator*).

## 1. Core Concepts
- **Graph / Topology**: A map of nodes (routers, hospitals, banks, data centers) connected by links (cables). Built with **NetworkX** as an undirected graph where both directions share the same link capacity.
- **Bandwidth (Mbps)**: How much data a link can carry per second (like lanes on a highway).
- **Latency (ms)**: Delay for data to travel along a route (lower is faster; max latency is the strictest limit allowed).
- **Dijkstra's Algorithm**: Finds the shortest total-latency path between two nodes in a graph with non-negative weights.
- **Priority-Based Routing**: Sorts service requests so **Critical (1)** traffic gets capacity before **Essential (2)** and **Normal (3)** traffic.
- **Cascading Failure**: A chain reaction where one link failure pushes offered traffic onto backup links above the overload threshold (default `120%`) for `2` consecutive logical steps, causing a secondary failure.
- **Random Seed**: A fixed starting number for the random generator so both routing strategies face the exact same failure schedule and experiments are 100% repeatable.

## 2. How the Two Strategies Differ
| Feature | Standard routing (Baseline) | Priority-aware routing (NetRescue AI) |
|---------|----------------------------|---------------------------------------|
| Request order | Fixed (`order_index`), ignores priority | Sorted by `(priority, max_latency, -bandwidth, order_index)` |
| Path selection | Shortest feasible path (Dijkstra) | Evaluates bounded simple paths with congestion-aware penalty |
| Backup endpoint | Primary only | Fails over to `backup_destination` if primary is unavailable |
| Code location | `core/routing.py` → `run_routing(..., strategy="baseline")` | `core/routing.py` → `run_routing(..., strategy="intelligent")` |

## 3. Common Judge Questions & Honest Answers
1. **Does NetRescue guarantee a globally optimal solution?**
   No. It is a fast, explainable greedy heuristic with bounded candidate paths, designed for interactive response.
2. **Why did both strategies get 50% flow success in the 4-node demo?**
   After cutting `A--B`, only `A--C--D` (10 Mbps) remains, so only one 10 Mbps flow can fit. Baseline serves Normal first (`0%` critical availability); NetRescue serves Critical first (`100%` critical availability).
3. **What happens if both paths (`A--B` and `A--C`) are cut?**
   Zero services are connected and recovery duration is honestly reported as **`Unrecovered`** (`None`), never a fake `1 step`.
4. **Is the machine learning model used on real internet traffic?**
   No. It is a local scikit-learn `RandomForestClassifier` trained on synthetic simulation runs inside NetRescue AI, and it is **advisory only**.
5. **What happens on Windows if scikit-learn's DLL is blocked?**
   The import is guarded inside `train_overload_model()` in `ml/predictor.py`, so the simulator works normally on Windows and shows a clear unavailable message on the ML page. On Linux / Streamlit Community Cloud, ML runs normally.
