from jarvis.memory import MemoryStore
from jarvis.schema import AssistantCommand, Intent


def test_memory_records_last_app(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    command = AssistantCommand(intent=Intent.OPEN_APP, app="notepad")
    memory.record_command(
        user_text="open notepad",
        mode="assistant",
        source="rule",
        command=command,
        result_ok=True,
        result_message="Opened notepad.",
    )
    assert memory.last_app() == "notepad"
    assert "Last used app: notepad" in memory.context_for_prompt()


def test_memory_records_agent_task_and_failure(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    task_id = memory.create_task(goal="do a task", plan={"steps": []})
    memory.record_task_step(
        task_id=task_id,
        step={"step": 1, "tool": "web_search", "input": {"query": "x"}, "status": "failed"},
        result_ok=False,
        result_message="network unavailable",
        observation={"ok": False, "message": "network unavailable"},
    )
    memory.update_task(
        task_id=task_id,
        status="failed",
        final_response="Could not proceed.",
        plan={"steps": []},
    )
    context = memory.context_for_prompt()
    assert "Recent agent tasks" in context
    assert "Recent agent failures" in context


def test_memory_records_runtime_learning_state(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    memory.record_event(event="tool_executed", payload={"tool": "respond", "status": "success"}, task_id=None)
    memory.record_reflection(
        task_id=None,
        goal="answer",
        reflection={"successes": ["respond succeeded"], "failures": [], "lessons": ["respond was reliable"]},
    )
    memory.update_tool_stats("respond", True)
    memory.update_world_state({"open_apps": ["Visual Studio Code"], "known_files": []})

    assert memory.recent_events()[0]["event"] == "tool_executed"
    assert memory.tool_reliability()["respond"]["success_rate"] == 1.0
    assert memory.get_world_state()["open_apps"] == ["Visual Studio Code"]
    assert "Tool reliability" in memory.context_for_prompt()
    assert "Recent reflections" in memory.context_for_prompt()
