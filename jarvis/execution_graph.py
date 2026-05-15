from __future__ import annotations

import logging
from collections import defaultdict, deque
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .executor import TOOLS_METADATA

logger = logging.getLogger(__name__)

PARALLEL_SAFE_TOOLS = {"search_file", "web_search", "respond"}


class GraphValidationError(ValueError):
    """Raised when an execution graph is invalid."""


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    expected: str = ""
    status: str = "pending"
    attempts: int = 0
    result: str = ""

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("node id is required")
        return normalized

    @field_validator("tool")
    @classmethod
    def validate_tool(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in TOOLS_METADATA:
            raise ValueError(f"Tool '{value}' is not allowed")
        return normalized

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"pending", "running", "completed", "failed", "skipped"}:
            raise ValueError(f"Invalid node status: {value}")
        return normalized

    def to_step(self, number: int) -> PlanStep:
        from .planner import PlanStep

        return PlanStep(
            step=number,
            tool=self.tool,
            input=self.input,
            reason=self.expected or self.reason,
            status=self.status,
            attempts=self.attempts,
            result=self.result,
        )

    def safe_dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ExecutionGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str
    subgoals: list[str] = Field(default_factory=list)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[list[str]] = Field(default_factory=list)
    done: bool = False
    final_response: str = ""

    @model_validator(mode="after")
    def normalize_edges(self) -> "ExecutionGraph":
        self.edges = [[str(edge[0]), str(edge[1])] for edge in self.edges]
        return self

    def node_map(self) -> dict[str, GraphNode]:
        return {node.id: node for node in self.nodes}

    def dependencies(self) -> dict[str, set[str]]:
        deps: dict[str, set[str]] = {node.id: set() for node in self.nodes}
        for source, target in self.edges:
            deps.setdefault(target, set()).add(source)
            deps.setdefault(source, set())
        return deps

    def dependents(self) -> dict[str, set[str]]:
        children: dict[str, set[str]] = {node.id: set() for node in self.nodes}
        for source, target in self.edges:
            children.setdefault(source, set()).add(target)
            children.setdefault(target, set())
        return children

    def ready_nodes(self) -> list[GraphNode]:
        deps = self.dependencies()
        node_map = self.node_map()
        ready: list[GraphNode] = []
        for node in self.nodes:
            if node.status != "pending":
                continue
            if all(node_map[dep].status == "completed" for dep in deps.get(node.id, set())):
                ready.append(node)
        return ready

    def has_pending(self) -> bool:
        return any(node.status == "pending" for node in self.nodes)

    def has_running(self) -> bool:
        return any(node.status == "running" for node in self.nodes)

    def append_nodes(self, nodes: list[GraphNode], edges: list[list[str]] | None = None) -> None:
        existing = set(self.node_map())
        for node in nodes:
            base = node.id
            suffix = 2
            while node.id in existing:
                node.id = f"{base}_{suffix}"
                suffix += 1
            existing.add(node.id)
            node.status = "pending"
            node.attempts = 0
            self.nodes.append(node)
        self.edges.extend(edges or [])

    def to_steps(self) -> list[PlanStep]:
        return [node.to_step(index) for index, node in enumerate(self.nodes, start=1)]

    def safe_dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class GraphPlannerDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    done: bool
    failed: bool = False
    final_response: str = ""
    add_nodes: list[GraphNode] = Field(default_factory=list)
    add_edges: list[list[str]] = Field(default_factory=list)
    strategy: str = ""

    @model_validator(mode="after")
    def normalize_edges(self) -> "GraphPlannerDecision":
        self.add_edges = [[str(edge[0]), str(edge[1])] for edge in self.add_edges]
        return self

    def safe_dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def validate_execution_graph(graph: ExecutionGraph | dict[str, Any]) -> ExecutionGraph:
    candidate = graph if isinstance(graph, ExecutionGraph) else ExecutionGraph.model_validate(graph)
    node_ids = [node.id for node in candidate.nodes]
    if not candidate.done and not candidate.nodes:
        raise GraphValidationError("Execution graph must contain at least one node")
    if len(node_ids) != len(set(node_ids)):
        raise GraphValidationError("Execution graph contains duplicate node ids")

    ids = set(node_ids)
    for edge in candidate.edges:
        if len(edge) != 2:
            raise GraphValidationError(f"Invalid edge: {edge}")
        source, target = edge
        if source not in ids or target not in ids:
            raise GraphValidationError(f"Edge references missing node: {edge}")

    _validate_acyclic(candidate)
    _validate_reachable(candidate)
    return candidate


def _validate_acyclic(graph: ExecutionGraph) -> None:
    deps = graph.dependencies()
    children = graph.dependents()
    indegree = {node_id: len(values) for node_id, values in deps.items()}
    queue = deque([node_id for node_id, count in indegree.items() if count == 0])
    visited = 0
    while queue:
        node_id = queue.popleft()
        visited += 1
        for child in children.get(node_id, set()):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if visited != len(graph.nodes):
        raise GraphValidationError("Execution graph contains a cycle")


def _validate_reachable(graph: ExecutionGraph) -> None:
    if not graph.nodes:
        return
    deps = graph.dependencies()
    roots = {node_id for node_id, values in deps.items() if not values}
    if not roots:
        raise GraphValidationError("Execution graph has no root nodes")
    children = graph.dependents()
    seen: set[str] = set()
    queue = deque(roots)
    while queue:
        node_id = queue.popleft()
        if node_id in seen:
            continue
        seen.add(node_id)
        queue.extend(children.get(node_id, set()))
    missing = set(deps) - seen
    if missing:
        raise GraphValidationError(f"Execution graph contains unreachable nodes: {sorted(missing)}")


def schedulable_batch(graph: ExecutionGraph, max_parallel: int) -> list[GraphNode]:
    ready = graph.ready_nodes()
    if not ready:
        return []
    unsafe = [node for node in ready if node.tool not in PARALLEL_SAFE_TOOLS]
    if unsafe:
        return [unsafe[0]]
    return ready[: max(1, max_parallel)]
