from jarvis.memory import MemoryStore
from jarvis.policy_engine import PolicyEngine


def test_policy_deprioritizes_repeatedly_failing_tool(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    for _ in range(3):
        memory.update_tool_stats("download_file", False)

    policy = PolicyEngine().build_policy("download a dataset", memory)

    assert "download_file" in policy["deprioritized_tools"]


def test_policy_marks_simple_goals_as_low_complexity(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")

    policy = PolicyEngine().build_policy("open notepad", memory)

    assert policy["task_complexity"] == "low"
    assert policy["avoid_llm_planning"] is True
