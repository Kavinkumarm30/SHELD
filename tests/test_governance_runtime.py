from jarvis.adaptation_controller import AdaptationController
from jarvis.drift_detector import DriftDetector
from jarvis.execution_graph import ExecutionGraph, GraphNode
from jarvis.governance import GovernanceRulesEngine
from jarvis.health_monitor import RuntimeHealthMonitor
from jarvis.hygiene import CognitiveHygiene
from jarvis.memory import MemoryStore
from jarvis.policy_engine import PolicyEngine
from jarvis.trust_engine import TrustEngine


def test_trust_engine_rejects_low_trust_dangerous_path():
    graph = ExecutionGraph(
        goal="restart the machine",
        nodes=[GraphNode(id="restart", tool="system_control", input={"action": "restart"})],
        edges=[],
    )

    validation = TrustEngine().validate_graph(graph, tool_scores={"system_control": 0.31})

    assert not validation.allowed
    assert validation.low_trust_nodes[0]["tool"] == "system_control"


def test_drift_detection_triggers_stabilization_for_loops():
    state = {
        "history": [
            {"node": {"tool": "respond", "input": {"message": "retry"}}},
            {"node": {"tool": "respond", "input": {"message": "retry"}}},
            {"node": {"tool": "respond", "input": {"message": "retry"}}},
        ],
        "results": [{"ok": False, "verified": False}, {"ok": False, "verified": False}],
        "replanning": {"attempts": 2, "strategies_used": ["retry_same", "retry_same"]},
        "policy": {},
    }

    report = DriftDetector().detect(state)

    assert report.drift_detected
    assert "increase_deterministic_execution" in report.stabilization_actions


def test_single_failure_does_not_create_strong_policy(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    memory.update_tool_stats("download_file", False)

    policy = PolicyEngine().build_policy("download a dataset", memory)

    assert "download_file" not in policy["deprioritized_tools"]
    assert policy["tool_policy"]["download_file"]["evidence_count"] == 1


def test_governance_blocks_failed_trust_validation():
    decision = GovernanceRulesEngine().evaluate(
        state={"replanning": {"attempts": 0}, "runtime_events": []},
        trust={"allowed": False},
        health={"runtime_health": 0.8, "controls": {}},
        drift={"drift_detected": False},
        adaptation={"max_replans": 2, "mode": "normal"},
    )

    assert not decision.allowed
    assert "min_execution_trust failed" in decision.violations


def test_health_and_adaptation_enter_stabilization_on_low_health():
    health = RuntimeHealthMonitor().evaluate(
        state={
            "results": [{"ok": False, "verified": False}, {"ok": False, "verified": False}],
            "errors": [{"message": "failed"} for _ in range(8)],
            "replanning": {"attempts": 8},
            "runtime_events": [{"event": "tool_executed"} for _ in range(50)],
        }
    )
    control = AdaptationController().control(
        policy={"task_complexity": "medium", "max_replans": 3},
        drift={"drift_detected": False, "drift_score": 0.0},
        health=health,
        state={"replanning": {"attempts": 8}},
    )

    assert control["mode"] == "stabilization"
    assert control["disable_risky_adaptation"]


def test_hygiene_removes_policy_conflicts():
    policy = {"preferred_tools": ["search_file"], "deprioritized_tools": ["search_file", "download_file"]}

    report = CognitiveHygiene().run(policy=policy)

    assert report.policy_conflicts_removed == ["search_file"]
    assert policy["preferred_tools"] == []
