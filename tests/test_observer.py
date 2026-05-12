from jarvis.observer import EnvironmentObserver


def test_observer_snapshot_has_expected_keys():
    snapshot = EnvironmentObserver(cache_seconds=0).get_environment_snapshot()

    assert "active_window" in snapshot
    assert "running_processes" in snapshot
    assert "cpu_usage" in snapshot
    assert "ram_usage" in snapshot
    assert "network" in snapshot
    assert "filesystem" in snapshot
