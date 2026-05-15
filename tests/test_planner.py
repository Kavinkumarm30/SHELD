import pytest
from pydantic import ValidationError

from jarvis.planner import AgentPlan, PlanStep, PlannerDecision, TaskPlanner


def test_plan_step_rejects_unknown_tool():
    with pytest.raises(ValidationError):
        PlanStep(step=1, tool="shell", input={"cmd": "dir"})


def test_planner_validates_plan_payload_without_llm():
    planner = TaskPlanner(brain=None)
    plan = planner._validate_plan(
        {
            "goal": "open notepad",
            "steps": [{"step": 1, "tool": "open_app", "input": {"app": "notepad"}}],
        },
        "open notepad",
    )
    assert isinstance(plan, AgentPlan)
    assert plan.next_step().tool == "open_app"


def test_planner_decision_accepts_additional_steps():
    decision = PlannerDecision(
        done=False,
        add_steps=[{"step": 1, "tool": "respond", "input": {"message": "Need more info."}}],
    )
    assert not decision.done
    assert decision.add_steps[0].tool == "respond"


def test_planner_validates_hierarchical_graph_payload():
    planner = TaskPlanner(brain=None)
    graph = planner._validate_graph(
        {
            "goal": "analyze dataset",
            "subgoals": ["download dataset", "plot dataset"],
            "nodes": [
                {"id": "search", "tool": "web_search", "input": {"query": "csv dataset"}},
                {"id": "answer", "tool": "respond", "input": {"message": "done"}},
            ],
            "edges": [["search", "answer"]],
        },
        "analyze dataset",
    )

    assert graph.subgoals == ["download dataset", "plot dataset"]
    assert graph.nodes[0].tool == "web_search"
