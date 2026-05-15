from jarvis.execution_graph import ExecutionGraph, GraphNode
from jarvis.memory import MemoryStore
from jarvis.skills import SkillLibrary


def test_skill_library_learns_and_retrieves_workflow(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    library = SkillLibrary()
    graph = ExecutionGraph(
        goal="open notepad",
        nodes=[GraphNode(id="open", tool="open_app", input={"app": "notepad"}, status="completed")],
        edges=[],
    )

    skill = library.learn_from_run(memory, goal="open notepad", graph=graph, ok=True)
    matches = library.retrieve(memory, "please open notepad")

    assert skill["success_rate"] == 1.0
    assert matches
    assert matches[0]["metadata"]["direct_reusable"] is True


def test_skill_library_recreates_safe_graph_template(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    library = SkillLibrary()
    graph = ExecutionGraph(
        goal="open notepad",
        nodes=[GraphNode(id="open", tool="open_app", input={"app": "notepad"}, status="completed")],
        edges=[],
    )
    skill = library.learn_from_run(memory, goal="open notepad", graph=graph, ok=True)

    reused = library.graph_from_skill(skill, "open notepad again")

    assert reused.goal == "open notepad again"
    assert reused.nodes[0].status == "pending"
    assert reused.nodes[0].tool == "open_app"
