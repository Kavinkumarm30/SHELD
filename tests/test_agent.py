from jarvis.agent import AgentEngine
from jarvis.config import AppConfig
from jarvis.execution_graph import ExecutionGraph, GraphNode, GraphPlannerDecision
from jarvis.executor import WindowsExecutor
from jarvis.memory import MemoryStore
from jarvis.planner import AgentPlan, PlanStep, PlannerDecision
from jarvis.verifier import VerificationResult


class FakePlanner:
    def create_plan(self, goal, memory_context="", state=None):
        return AgentPlan(
            goal=goal,
            steps=[PlanStep(step=1, tool="open_app", input={"app": "notepad"})],
        )

    def update_after_observation(self, *, goal, plan, observations, memory_context="", state=None):
        return PlannerDecision(
            done=True,
            failed=False,
            final_response=f"Finished after {len(observations)} step.",
        )

    def replan_after_failure(self, **kwargs):
        return PlannerDecision(done=True, failed=True, final_response="Failed.")

    def replan_with_strategy(self, **kwargs):
        return PlannerDecision(done=True, failed=True, final_response="Failed.")


class RejectThenReplanPlanner:
    def __init__(self):
        self.strategies = []

    def create_plan(self, goal, memory_context="", state=None):
        return AgentPlan(
            goal=goal,
            steps=[
                PlanStep(step=1, tool="respond", input={"message": "bad answer"}, reason="Answer the user."),
                PlanStep(step=2, tool="respond", input={"message": "stale answer"}, reason="Should be skipped."),
            ],
        )

    def update_after_observation(self, *, goal, plan, observations, memory_context="", state=None):
        return PlannerDecision(done=True, failed=False, final_response="Verified replacement succeeded.")

    def replan_with_strategy(self, **kwargs):
        self.strategies.append(kwargs["strategy"])
        return PlannerDecision(
            done=False,
            failed=False,
            strategy=kwargs["strategy"],
            add_steps=[
                PlanStep(
                    step=1,
                    tool="respond",
                    input={"message": "better answer"},
                    reason="Alternative response after verification rejection.",
                )
            ],
        )


class SequenceVerifier:
    def __init__(self, values):
        self.values = list(values)

    def verify_step(self, state, step, result):
        valid = self.values.pop(0)
        return VerificationResult(
            valid=valid,
            confidence=0.9,
            reason="accepted" if valid else "message did not satisfy the goal",
            complete=valid,
        )


class ParallelGraphPlanner:
    def create_execution_graph(self, goal, memory_context="", state=None, world_state=None, tool_metadata=None):
        return ExecutionGraph(
            goal=goal,
            nodes=[
                GraphNode(id="first", tool="respond", input={"message": "first"}),
                GraphNode(id="second", tool="respond", input={"message": "second"}),
            ],
            edges=[],
        )

    def update_graph_after_observation(self, *, goal, graph, observations, memory_context="", state=None, world_state=None, tool_metadata=None):
        return GraphPlannerDecision(
            done=True,
            failed=False,
            final_response=f"Finished {len(observations)} graph nodes.",
        )


class ExplodingPlanner:
    def create_plan(self, *args, **kwargs):
        raise AssertionError("planner should not be called when a direct skill matches")


def test_agent_runs_one_tool_step(tmp_path):
    config = AppConfig(
        dry_run=True,
        tts_enabled=False,
        allowed_roots=[tmp_path],
        memory_db_path=tmp_path / "memory.sqlite3",
        sandbox_root=tmp_path / "sandbox",
        agent_max_steps=3,
    )
    memory = MemoryStore(config.memory_db_path)
    executor = WindowsExecutor(config)
    agent = AgentEngine(
        config=config,
        planner=FakePlanner(),
        executor=executor,
        memory=memory,
        confirm_callback=lambda _prompt: None,
    )

    async def confirm(_prompt):
        return True

    agent.confirm_callback = confirm
    import asyncio

    result = asyncio.run(agent.run_goal("open notepad"))
    assert result.ok
    assert result.steps_run == 1
    assert result.observations[0]["tool"] == "open_app"


def test_agent_runs_parallel_graph_nodes(tmp_path):
    config = AppConfig(
        dry_run=True,
        tts_enabled=False,
        allowed_roots=[tmp_path],
        memory_db_path=tmp_path / "memory.sqlite3",
        sandbox_root=tmp_path / "sandbox",
        agent_max_steps=4,
        agent_max_parallel=3,
    )
    memory = MemoryStore(config.memory_db_path)
    executor = WindowsExecutor(config)
    agent = AgentEngine(
        config=config,
        planner=ParallelGraphPlanner(),
        executor=executor,
        memory=memory,
    )

    import asyncio

    result = asyncio.run(agent.run_goal("answer in parallel"))
    assert result.ok
    assert result.steps_run == 2
    assert {observation["node_id"] for observation in result.observations} == {"first", "second"}
    assert any(event["event"] == "tool_executed" for event in result.state["runtime_events"])


def test_agent_reuses_direct_skill_without_planning(tmp_path):
    config = AppConfig(
        dry_run=True,
        tts_enabled=False,
        allowed_roots=[tmp_path],
        memory_db_path=tmp_path / "memory.sqlite3",
        sandbox_root=tmp_path / "sandbox",
        agent_max_steps=3,
    )
    memory = MemoryStore(config.memory_db_path)
    memory.upsert_skill(
        skill_name="open_notepad",
        goal_pattern="notepad open",
        signature="open_app",
        graph={
            "goal": "open notepad",
            "nodes": [{"id": "open", "tool": "open_app", "input": {"app": "notepad"}}],
            "edges": [],
        },
        success=True,
        metadata={"direct_reusable": True, "tools": ["open_app"]},
    )
    executor = WindowsExecutor(config)
    agent = AgentEngine(
        config=config,
        planner=ExplodingPlanner(),
        executor=executor,
        memory=memory,
    )

    import asyncio

    result = asyncio.run(agent.run_goal("open notepad"))
    assert result.ok
    assert result.state["skill_reused"]["skill_name"] == "open_notepad"
    assert result.steps_run == 1


def test_agent_replans_after_verification_rejection(tmp_path):
    config = AppConfig(
        dry_run=True,
        tts_enabled=False,
        allowed_roots=[tmp_path],
        memory_db_path=tmp_path / "memory.sqlite3",
        sandbox_root=tmp_path / "sandbox",
        agent_max_steps=4,
        agent_max_replans=3,
    )
    memory = MemoryStore(config.memory_db_path)
    executor = WindowsExecutor(config)
    planner = RejectThenReplanPlanner()
    agent = AgentEngine(
        config=config,
        planner=planner,
        executor=executor,
        memory=memory,
        verifier=SequenceVerifier([False, True]),
    )

    import asyncio

    result = asyncio.run(agent.run_goal("answer carefully"))
    assert result.ok
    assert planner.strategies == ["retry_same"]
    assert result.steps_run == 2
    assert result.observations[0]["verification_valid"] is False
    assert result.state["errors"]
    assert any(step["status"] == "skipped" for step in result.state["plan"])
