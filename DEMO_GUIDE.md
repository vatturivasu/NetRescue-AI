# NetRescue AI — Demo Guide

## 60-Second Pitch Demo
1. Open **Command Center** and click **Guided Demo** (loads *Coastal Cyclone*).
2. Point out the live Plotly graph (red dashed failed links, amber congested links, green operational links) and the top KPIs (*Critical Online*, *Flow Success*, *Resilience Score*).
3. Open **Twin Network Comparison**, select `HUB1--R1`, and click **Fail Both Networks** to show Baseline vs NetRescue AI side by side.
4. Click **Decision History** to show the deterministic plain-English explanation of why each flow was rerouted or unserved.

## 3-Minute Technical Demo
1. Select **4-Node Acceptance Test** in **Command Center**.
2. Cut link `A--B`. Point out that Baseline routes *Normal* traffic first (0% critical availability) while NetRescue prioritizes *Critical* traffic (100% critical availability) — both 50% total flow success.
3. Open **Disaster Simulator**, load **Cascading Network Collapse**, and click **Advance Cascade Step** twice to trigger a real secondary overload failure.
4. Open **Benchmark Lab**, run 25 experiments with seed `42`, and show wins/ties/losses + downloadable CSV/JSON.

## Backup Local Run
```bash
python -m streamlit run app.py
```
No API keys, database, or internet connection required after dependencies are installed.
