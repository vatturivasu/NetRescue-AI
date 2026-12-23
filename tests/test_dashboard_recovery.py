from core.simulation import SimulationState


def test_recovery_label_and_timing():
    s = SimulationState("acceptance")
    assert s.last_metrics["critical_status"] == "No outage"
    assert s.recovery_elapsed_steps == 0
    s.trigger_link_cut("A--B")
    assert s.last_metrics["critical_status"] == "Instant recovery"
    timing = s.last_metrics["algorithm_exec_time_ms"]
    assert timing == round(s.last_exec_ms, 4)
    s.advance_step()
    assert s.last_metrics["critical_status"] == "Instant recovery"
    assert s.last_metrics["algorithm_exec_time_ms"] == timing
    s.trigger_link_cut("A--C")
    assert s.last_metrics["critical_status"] == "Unrecovered"
    for _ in range(3):
        s.advance_step()
    assert s.recovery_elapsed_steps == 3
    assert s.recovery_steps is None
    s.restore_link_both("A--C")
    assert s.recovery_elapsed_steps == 4
    assert s.last_metrics["critical_status"] == "4 steps"
    s.reset()
    assert s.last_metrics["critical_status"] == "No outage"


def test_manual_wait_and_noncritical_cut():
    s = SimulationState("acceptance")
    s.trigger_link_cut("A--C")
    assert s.last_metrics["critical_status"] == "No critical impact"
    s.reset()
    s.auto_recovery = False
    s.trigger_link_cut("A--B")
    s.advance_step()
    assert s.last_metrics["critical_status"] == "Recovery pending"
    s.manual_recover()
    assert s.last_metrics["critical_status"] == "2 steps"
