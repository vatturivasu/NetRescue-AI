# NetRescue AI — Manual Testing Checklist

1. **Req 01 (Topology & Editor)**: Open **Network editor → Service requirements**. Verify all 5 column headers (`Service and route`, `Priority`, `Required bandwidth (Mbps)`, `Max latency (ms)`, `Action`) and visible labels with units. Change a service value, click **Apply**, and verify the confirmation message.
2. **Req 02 (Failures)**: In **Command Center**, test Link Cut, Node Outage, Congestion (`+20 Mbps`), Bandwidth Reduction (`0–100%`), Restore, and **Reset Demo**.
3. **Req 03 (Routing & Capacity)**: Switch to **4-Node Acceptance Test**, cut `A--B`. Confirm both routes show `50%` flow success, Baseline shows `0%` critical availability, and NetRescue shows `100%`.
4. **Req 04 (Manual & Auto Recovery)**: Turn **Automatic Recovery** OFF, reduce `A--B` by `100%`. Confirm affected services immediately show **Unserved** and `Recovery Duration` shows **Unrecovered** until you click **Recover Now**.
5. **Req 05 (Honest Recovery Metrics)**: Cut both `A--B` and `A--C`. Confirm `0` connected services and `Unrecovered` status (not `1 step`).
6. **Req 06 (Priority Classes)**: Verify Critical (1), Essential (2), and Normal (3) services exist and can be edited.
7. **Req 07 (Cascading Failures)**: Open **Disaster Simulator**, load **Cascading Network Collapse**, and click **Advance Cascade Step** twice. Verify a secondary `cascade_failure` event appears in the timeline.
8. **Req 08 (Reproducible Benchmarks)**: Open **Benchmark Lab**, run 25 experiments with seed `42` twice, and verify identical wins/ties/losses and CSV/JSON exports.
9. **Req 09 (Decision Explanations)**: Open **Decision History** and filter by service/type/status. Verify plain-English explanations reflect actual routes and reasons.
