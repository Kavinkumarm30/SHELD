import pytest

from jarvis.execution_graph import (
    ExecutionGraph,
    GraphNode,
    GraphValidationError,
    schedulable_batch,
    validate_execution_graph,
)


def test_execution_graph_accepts_valid_dag():
    graph = validate_execution_graph(
        {
            "goal": "prepare data",
            "nodes": [
                {"id": "find", "tool": "web_search", "input": {"query": "iris csv"}},
                {"id": "answer", "tool": "respond", "input": {"message": "done"}},
            ],
            "edges": [["find", "answer"]],
        }
    )

    assert graph.ready_nodes()[0].id == "find"


def test_execution_graph_rejects_cycles():
    with pytest.raises(GraphValidationError):
        validate_execution_graph(
            {
                "goal": "bad graph",
                "nodes": [
                    {"id": "a", "tool": "respond", "input": {"message": "a"}},
                    {"id": "b", "tool": "respond", "input": {"message": "b"}},
                ],
                "edges": [["a", "b"], ["b", "a"]],
            }
        )


def test_execution_graph_rejects_missing_dependency():
    with pytest.raises(GraphValidationError):
        validate_execution_graph(
            {
                "goal": "bad graph",
                "nodes": [{"id": "a", "tool": "respond", "input": {"message": "a"}}],
                "edges": [["missing", "a"]],
            }
        )


def test_scheduler_parallelizes_independent_safe_nodes():
    graph = ExecutionGraph(
        goal="answer two things",
        nodes=[
            GraphNode(id="a", tool="respond", input={"message": "a"}),
            GraphNode(id="b", tool="web_search", input={"query": "b"}),
        ],
        edges=[],
    )

    batch = schedulable_batch(graph, max_parallel=3)
    assert {node.id for node in batch} == {"a", "b"}
