from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .brain import BrainError, OllamaBrain
from .trust_engine import TrustEngine

logger = logging.getLogger(__name__)


ALLOWED_AGENT_TOOLS = {
    "open_app",
    "close_app",
    "run_code",
    "search_file",
    "web_search",
    "download_file",
    "file_copy",
    "file_move",
    "file_delete",
    "volume_control",
    "system_control",
    "respond",
}

REPLAN_STRATEGIES = ("retry_same", "simplify_task", "alternative_tool", "step_back")


TOOL_GUIDE = """Allowed tools and input JSON:
- open_app: {"app": "notepad"}
- close_app: {"app": "notepad"}
- run_code: {"language": "python", "code": "print('hello')"}; always sandboxed and requires confirmation.
- search_file: {"query": "report.csv", "path": "optional root"}
- web_search: {"query": "csv dataset iris"}
- download_file: {"url": "https://...", "destination": "optional local path"}; only http/https URLs.
- file_copy: {"path": "source", "destination": "target"}
- file_move: {"path": "source", "destination": "target"}
- file_delete: {"path": "target"}; requires confirmation.
- volume_control: {"action": "up|down|mute|unmute|set", "value": 0-100}
- system_control: {"action": "lock|sleep|shutdown|restart"}; sleep/shutdown/restart require confirmation.
- respond: {"message": "final or clarifying response"}
"""


PLANNER_SYSTEM_PROMPT = f"""You are Jarvis's goal planner.
Create short, safe multi-step plans for a local Windows AI agent.
Return exactly one JSON object and no Markdown.

{TOOL_GUIDE}

Rules:
- Every step.tool MUST be one of the allowed tools.
- Never invent tools.
- Never output shell commands or raw commands.
- Prefer 2-5 steps. Do not exceed the requested max_steps.
- Use respond when the goal is already complete, impossible, or needs clarification.
- For unknown URLs, use web_search first. Do not fabricate download URLs.
- For code execution, only use run_code with Python code that can run in the sandbox.
- If a step is dangerous, still include it; the executor will require human confirmation.
"""


DECISION_SYSTEM_PROMPT = f"""You are Jarvis's agent loop controller.
Given a goal, plan, and latest observation, decide whether the task is complete
or provide safe additional steps. Return exactly one JSON object and no Markdown.

{TOOL_GUIDE}

Rules:
- Include "done": true only when the goal is complete or cannot proceed safely.
- Include "failed": true when the task cannot proceed.
- If not done and no pending step is useful, add 1-3 additional safe steps.
- Do not repeat a failed step unless the new input meaningfully changes it.
- Never invent tools.
"""

GRAPH_PLANNER_SYSTEM_PROMPT = f"""You are Jarvis's execution graph planner.
Create a compact dependency graph for a local Windows AI agent.
Return exactly one JSON object and no Markdown.

{TOOL_GUIDE}

Graph format:
{{
  "goal": "...",
  "subgoals": ["small objective", "next objective"],
  "done": false,
  "final_response": "",
  "nodes": [
    {{"id": "short_unique_id", "tool": "web_search", "input": {{"query": "..."}}, "reason": "...", "expected": "..."}}
  ],
  "edges": [["first_node", "dependent_node"]]
}}

Rules:
- Every node.tool MUST be one of the allowed tools.
- Never invent tools or output shell commands.
- Use edges only for real dependencies.
- Use 1-4 subgoals for larger tasks, then map graph nodes to those subgoals.
- Independent low-risk nodes may have no edge between them so the scheduler can run them in parallel.
- Prefer faster, safer, historically reliable tools from the supplied metadata.
- Prefer high-trust tools and high-confidence skills. Avoid low-trust execution paths.
- Prefer supplied successful skills when they match the current goal.
- Follow supplied policy hints, especially deprioritized tools and graph size limits.
- If stabilization_mode is active, choose deterministic, short, familiar paths.
- Keep the graph short. Do not exceed max_steps nodes.
- For unknown URLs, use web_search first. Do not fabricate download URLs.
- For code execution, only use run_code with Python code that can run in the sandbox.
"""


GRAPH_DECISION_SYSTEM_PROMPT = f"""You are Jarvis's graph execution controller.
Given a goal, execution graph, world state, and observations, decide whether the task is complete
or add safe graph nodes. Return exactly one JSON object and no Markdown.

{TOOL_GUIDE}

Return JSON:
{{
  "done": false,
  "failed": false,
  "final_response": "",
  "add_nodes": [
    {{"id": "new_unique_id", "tool": "respond", "input": {{"message": "..."}}, "reason": "...", "expected": "..."}}
  ],
  "add_edges": [["completed_or_new_node", "new_unique_id"]],
  "strategy": ""
}}

Rules:
- Use "done": true only when the goal is complete or cannot proceed safely.
- Include "failed": true when the task cannot proceed.
- New nodes may depend on completed nodes or other new nodes, but not failed nodes.
- Do not repeat a failed node unless the new input meaningfully changes it.
- Prefer faster, safer, historically reliable tools from the supplied metadata.
- Prefer high-trust tools and avoid weak skill chains.
- Never invent tools.
"""


class PlanError(ValueError):
    """Raised when the planner cannot produce a safe structured plan."""


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1)
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    status: str = "pending"
    attempts: int = 0
    result: str = ""

    @field_validator("tool")
    @classmethod
    def validate_tool(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in ALLOWED_AGENT_TOOLS:
            raise ValueError(f"Tool '{value}' is not allowed")
        return normalized

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"pending", "running", "completed", "failed", "skipped"}:
            raise ValueError(f"Invalid step status: {value}")
        return normalized

    @field_validator("input", mode="before")
    @classmethod
    def normalize_input(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, str):
            return {"query": value}
        if isinstance(value, dict):
            return value
        raise ValueError("step input must be an object or string")

    def safe_dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class AgentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str
    steps: list[PlanStep] = Field(default_factory=list)
    done: bool = False
    final_response: str = ""

    @model_validator(mode="after")
    def validate_steps(self) -> "AgentPlan":
        for index, step in enumerate(self.steps, start=1):
            if step.step <= 0:
                step.step = index
        return self

    def pending_steps(self) -> list[PlanStep]:
        return [step for step in self.steps if step.status == "pending"]

    def next_step(self) -> PlanStep | None:
        pending = self.pending_steps()
        return pending[0] if pending else None

    def append_steps(self, steps: list[PlanStep]) -> None:
        next_number = max((step.step for step in self.steps), default=0) + 1
        for step in steps:
            step.step = next_number
            step.status = "pending"
            step.attempts = 0
            self.steps.append(step)
            next_number += 1

    def safe_dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PlannerDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    done: bool
    failed: bool = False
    final_response: str = ""
    add_steps: list[PlanStep] = Field(default_factory=list)
    strategy: str = ""

    def safe_dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass(slots=True)
class TaskPlanner:
    brain: OllamaBrain
    max_steps: int = 6
    retries: int = 2
    trust_engine: TrustEngine = field(default_factory=TrustEngine)

    def create_plan(
        self,
        goal: str,
        memory_context: str = "",
        state: dict[str, Any] | None = None,
    ) -> AgentPlan:
        prompt = f"""Goal:
{goal}

Memory context:
{self._trim(memory_context, 1600)}

Current state:
{self._json_for_prompt(state or {}, 1400)}

max_steps: {self.max_steps}

Return JSON:
{{
  "goal": "...",
  "done": false,
  "final_response": "",
  "steps": [
    {{"step": 1, "tool": "web_search", "input": {{"query": "..."}}, "reason": "..."}}
  ]
}}
"""
        data = self._call_json(PLANNER_SYSTEM_PROMPT, prompt, label="planner.create_plan")
        plan = self._validate_plan(data, goal)
        if len(plan.steps) > self.max_steps:
            plan.steps = plan.steps[: self.max_steps]
        if not plan.steps and not plan.done:
            plan.steps = [
                PlanStep(
                    step=1,
                    tool="respond",
                    input={"message": "I need a clearer goal before I can act safely."},
                    reason="Planner returned no actionable steps.",
                )
            ]
        return plan

    def create_execution_graph(
        self,
        goal: str,
        memory_context: str = "",
        state: dict[str, Any] | None = None,
        world_state: dict[str, Any] | None = None,
        tool_metadata: dict[str, Any] | None = None,
        skill_hints: list[dict[str, Any]] | None = None,
        policy: dict[str, Any] | None = None,
        compressed_context: str = "",
    ):
        direct_graph = self._graph_from_direct_skill(skill_hints or [], goal, policy or {})
        if direct_graph is not None:
            return direct_graph

        effective_max_steps = min(
            self.max_steps,
            int((policy or {}).get("max_graph_nodes", self.max_steps) or self.max_steps),
        )
        prompt = f"""Goal:
{goal}

Compressed memory context:
{self._trim(compressed_context or memory_context, 1500)}

Current state:
{self._json_for_prompt(self._compact_state(state or {}), 1400)}

Compressed world state:
{self._json_for_prompt(world_state or {}, 1200)}

Tool metadata:
{self._json_for_prompt(tool_metadata or {}, 1200)}

Reusable skill hints:
{self._json_for_prompt({"skills": skill_hints or []}, 1200)}

Execution policy:
{self._json_for_prompt(policy or {}, 1000)}

Trust guidance:
{self._json_for_prompt(self._trust_guidance(tool_metadata or {}, skill_hints or [], policy or {}), 1000)}

max_steps: {effective_max_steps}

Return one valid hierarchical execution graph JSON object with goal, subgoals, nodes, and edges.
"""
        data = self._call_json(GRAPH_PLANNER_SYSTEM_PROMPT, prompt, label="planner.create_graph")
        graph = self._validate_graph(data, goal)
        graph = self._trim_graph(graph)
        validation = self._validate_trust(graph, tool_metadata or {}, policy or {})
        if not validation.allowed:
            return self._trust_rejection_graph(goal, validation.reasons)
        return graph

    def update_after_observation(
        self,
        *,
        goal: str,
        plan: AgentPlan,
        observations: list[dict[str, Any]],
        memory_context: str = "",
        state: dict[str, Any] | None = None,
    ) -> PlannerDecision:
        prompt = f"""Goal:
{goal}

Current plan:
{json.dumps(plan.safe_dump(), ensure_ascii=True)[:2500]}

Structured state:
{self._json_for_prompt(state or {}, 2600)}

Recent observations:
{json.dumps(observations[-5:], ensure_ascii=True)[:2500]}

Memory context:
{self._trim(memory_context, 1200)}

Return JSON:
{{
  "done": false,
  "failed": false,
  "final_response": "",
  "add_steps": [
    {{"step": 1, "tool": "respond", "input": {{"message": "..."}}, "reason": "..."}}
  ]
}}
"""
        data = self._call_json(DECISION_SYSTEM_PROMPT, prompt, label="planner.observe")
        try:
            decision = PlannerDecision.model_validate(data)
        except ValidationError as exc:
            raise PlanError(f"Invalid planner decision: {exc}") from exc
        if len(decision.add_steps) > self.max_steps:
            decision.add_steps = decision.add_steps[: self.max_steps]
        return decision

    def update_graph_after_observation(
        self,
        *,
        goal: str,
        graph,
        observations: list[dict[str, Any]],
        memory_context: str = "",
        state: dict[str, Any] | None = None,
        world_state: dict[str, Any] | None = None,
        tool_metadata: dict[str, Any] | None = None,
        skill_hints: list[dict[str, Any]] | None = None,
        policy: dict[str, Any] | None = None,
        compressed_context: str = "",
    ):
        prompt = f"""Goal:
{goal}

Execution graph:
{json.dumps(graph.safe_dump(), ensure_ascii=True)[:2600]}

Structured state:
{self._json_for_prompt(self._compact_state(state or {}), 1800)}

World state:
{self._json_for_prompt(world_state or {}, 1200)}

Recent observations:
{json.dumps(observations[-6:], ensure_ascii=True, default=str)[:2600]}

Compressed memory context:
{self._trim(compressed_context or memory_context, 1000)}

Tool metadata:
{self._json_for_prompt(tool_metadata or {}, 1200)}

Reusable skill hints:
{self._json_for_prompt({"skills": skill_hints or []}, 1000)}

Execution policy:
{self._json_for_prompt(policy or {}, 900)}

Trust guidance:
{self._json_for_prompt(self._trust_guidance(tool_metadata or {}, skill_hints or [], policy or {}), 800)}
"""
        data = self._call_json(GRAPH_DECISION_SYSTEM_PROMPT, prompt, label="planner.graph_observe")
        decision = self._validate_graph_decision(data)
        if len(decision.add_nodes) > self.max_steps:
            decision.add_nodes = decision.add_nodes[: self.max_steps]
        return decision

    def replan_after_failure(
        self,
        *,
        goal: str,
        plan: AgentPlan,
        failed_step: PlanStep,
        failure: str,
        observations: list[dict[str, Any]],
        memory_context: str = "",
        state: dict[str, Any] | None = None,
    ) -> PlannerDecision:
        return self.replan_with_strategy(
            goal=goal,
            plan=plan,
            failed_step=failed_step,
            failure=failure,
            observations=observations,
            strategy="alternative_tool",
            memory_context=memory_context,
            state=state,
        )

    def replan_with_strategy(
        self,
        *,
        goal: str,
        plan: AgentPlan,
        failed_step: PlanStep,
        failure: str,
        observations: list[dict[str, Any]],
        strategy: str,
        memory_context: str = "",
        state: dict[str, Any] | None = None,
    ) -> PlannerDecision:
        if strategy not in REPLAN_STRATEGIES:
            raise PlanError(f"Unknown replan strategy: {strategy}")
        strategy_guidance = {
            "retry_same": "Try the same tool again only if you can improve its input.",
            "simplify_task": "Break the failed step into a smaller, safer step.",
            "alternative_tool": "Choose a different allowed tool or a different source.",
            "step_back": "Return to an earlier prerequisite step before trying again.",
        }[strategy]
        prompt = f"""Goal:
{goal}

Replanning strategy:
{strategy} - {strategy_guidance}

Failed step:
{json.dumps(failed_step.safe_dump(), ensure_ascii=True)}

Failure:
{failure[:1200]}

Current plan:
{json.dumps(plan.safe_dump(), ensure_ascii=True)[:2200]}

Structured state:
{self._json_for_prompt(state or {}, 2600)}

Recent observations:
{json.dumps(observations[-5:], ensure_ascii=True)[:2200]}

Memory context:
{self._trim(memory_context, 1200)}

Return JSON with either done=true failed=true, or add_steps containing a safe strategy-specific alternative.
Include "strategy": "{strategy}" in the JSON.
"""
        data = self._call_json(DECISION_SYSTEM_PROMPT, prompt, label="planner.replan")
        try:
            decision = PlannerDecision.model_validate(data)
        except ValidationError as exc:
            raise PlanError(f"Invalid replan decision: {exc}") from exc
        decision.strategy = decision.strategy or strategy
        return decision

    def replan_graph_with_strategy(
        self,
        *,
        goal: str,
        graph,
        failed_node,
        failure: str,
        observations: list[dict[str, Any]],
        strategy: str,
        memory_context: str = "",
        state: dict[str, Any] | None = None,
        world_state: dict[str, Any] | None = None,
        tool_metadata: dict[str, Any] | None = None,
        skill_hints: list[dict[str, Any]] | None = None,
        policy: dict[str, Any] | None = None,
        compressed_context: str = "",
    ):
        if strategy not in REPLAN_STRATEGIES:
            raise PlanError(f"Unknown replan strategy: {strategy}")
        strategy_guidance = {
            "retry_same": "Try the same tool again only if you can improve its input.",
            "simplify_task": "Break the failed node into a smaller, safer node.",
            "alternative_tool": "Choose a different allowed tool or a different source.",
            "step_back": "Return to an earlier prerequisite node before trying again.",
        }[strategy]
        prompt = f"""Goal:
{goal}

Replanning strategy:
{strategy} - {strategy_guidance}

Failed node:
{json.dumps(failed_node.safe_dump(), ensure_ascii=True)}

Failure:
{failure[:1200]}

Execution graph:
{json.dumps(graph.safe_dump(), ensure_ascii=True)[:2600]}

Structured state:
{self._json_for_prompt(self._compact_state(state or {}), 1800)}

World state:
{self._json_for_prompt(world_state or {}, 1200)}

Recent observations:
{json.dumps(observations[-6:], ensure_ascii=True, default=str)[:2400]}

Compressed memory context:
{self._trim(compressed_context or memory_context, 1000)}

Tool metadata:
{self._json_for_prompt(tool_metadata or {}, 1200)}

Reusable skill hints:
{self._json_for_prompt({"skills": skill_hints or []}, 1000)}

Execution policy:
{self._json_for_prompt(policy or {}, 900)}

Trust guidance:
{self._json_for_prompt(self._trust_guidance(tool_metadata or {}, skill_hints or [], policy or {}), 800)}

Return graph decision JSON. Include "strategy": "{strategy}".
"""
        data = self._call_json(GRAPH_DECISION_SYSTEM_PROMPT, prompt, label="planner.graph_replan")
        decision = self._validate_graph_decision(data)
        decision.strategy = decision.strategy or strategy
        return decision

    def _call_json(self, system_prompt: str, user_prompt: str, label: str) -> dict[str, Any]:
        last_error: Exception | None = None
        prompt = user_prompt
        for attempt in range(1, self.retries + 1):
            raw = self._chat(system_prompt, prompt)
            logger.info(
                "Planner LLM response",
                extra={"event": label, "attempt": attempt, "raw_response": raw[:4000]},
            )
            try:
                return self._loads_json_object(raw)
            except (json.JSONDecodeError, PlanError) as exc:
                last_error = exc
                prompt = (
                    "Your previous response was invalid. Return exactly one valid JSON object "
                    f"using only allowed tools. Error: {exc}\n\nOriginal request:\n{user_prompt}"
                )
        raise PlanError(f"Planner could not produce valid JSON: {last_error}")

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.brain.config.ollama_model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "num_ctx": self.brain.config.llm_context_tokens,
                "temperature": 0.1,
                "num_gpu": self.brain.config.llm_gpu_layers,
            },
        }
        try:
            response = requests.post(
                f"{self.brain.config.ollama_host}/api/chat",
                json=payload,
                timeout=self.brain.config.ollama_timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise BrainError("Local Ollama planner request failed.") from exc

        try:
            content = response.json()["message"]["content"]
        except (KeyError, ValueError, TypeError) as exc:
            raise BrainError("Ollama returned an invalid planner response.") from exc
        if not content.strip():
            raise BrainError("Ollama returned an empty planner response.")
        return content

    def _validate_plan(self, data: dict[str, Any], fallback_goal: str) -> AgentPlan:
        if isinstance(data.get("steps"), list):
            payload = data
        elif isinstance(data, list):
            payload = {"goal": fallback_goal, "steps": data, "done": False, "final_response": ""}
        else:
            payload = data

        try:
            return AgentPlan.model_validate(payload)
        except ValidationError as exc:
            raise PlanError(f"Invalid plan schema: {exc}") from exc

    def _validate_graph(self, data: dict[str, Any], fallback_goal: str):
        from .execution_graph import ExecutionGraph, GraphNode, validate_execution_graph

        payload: dict[str, Any]
        if isinstance(data, list):
            payload = self._steps_to_graph_payload(data, fallback_goal)
        elif isinstance(data.get("nodes"), list):
            payload = data
            payload.setdefault("goal", fallback_goal)
        elif isinstance(data.get("steps"), list):
            payload = self._steps_to_graph_payload(data.get("steps") or [], data.get("goal") or fallback_goal)
            payload["done"] = bool(data.get("done", False))
            payload["final_response"] = str(data.get("final_response") or "")
            payload["subgoals"] = [str(item) for item in data.get("subgoals", [])]
        else:
            payload = data
            payload.setdefault("goal", fallback_goal)

        if not payload.get("nodes") and not payload.get("done"):
            payload["nodes"] = [
                GraphNode(
                    id="clarify_goal",
                    tool="respond",
                    input={"message": "I need a clearer goal before I can act safely."},
                    reason="Planner returned no actionable graph nodes.",
                    expected="Ask for clarification.",
                ).safe_dump()
            ]
            payload["edges"] = []

        try:
            return validate_execution_graph(ExecutionGraph.model_validate(payload))
        except (ValidationError, ValueError) as exc:
            raise PlanError(f"Invalid execution graph: {exc}") from exc

    def _validate_graph_decision(self, data: dict[str, Any]):
        from .execution_graph import GraphPlannerDecision

        if isinstance(data.get("add_steps"), list) and "add_nodes" not in data:
            nodes = []
            for index, raw_step in enumerate(data.get("add_steps") or [], start=1):
                step = PlanStep.model_validate(raw_step)
                nodes.append(
                    {
                        "id": f"replan_step_{step.step or index}",
                        "tool": step.tool,
                        "input": step.input,
                        "reason": step.reason,
                        "expected": step.reason,
                    }
                )
            data = {
                "done": bool(data.get("done", False)),
                "failed": bool(data.get("failed", False)),
                "final_response": str(data.get("final_response") or ""),
                "add_nodes": nodes,
                "add_edges": [],
                "strategy": str(data.get("strategy") or ""),
            }
        try:
            return GraphPlannerDecision.model_validate(data)
        except ValidationError as exc:
            raise PlanError(f"Invalid graph planner decision: {exc}") from exc

    def _steps_to_graph_payload(self, steps: list[Any], fallback_goal: str) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = []
        edges: list[list[str]] = []
        previous_id = ""
        for index, raw_step in enumerate(steps, start=1):
            if isinstance(raw_step, PlanStep):
                step = raw_step
                raw = raw_step.safe_dump()
            else:
                raw = dict(raw_step or {})
                raw.setdefault("step", index)
                step = PlanStep.model_validate(raw)
            node_id = str(raw.get("id") or f"step_{step.step}")
            nodes.append(
                {
                    "id": node_id,
                    "tool": step.tool,
                    "input": step.input,
                    "reason": step.reason,
                    "expected": step.reason,
                    "status": step.status,
                    "attempts": step.attempts,
                    "result": step.result,
                }
            )
            if previous_id:
                edges.append([previous_id, node_id])
            previous_id = node_id
        return {"goal": fallback_goal, "subgoals": [], "done": False, "final_response": "", "nodes": nodes, "edges": edges}

    def _trim_graph(self, graph):
        from .execution_graph import validate_execution_graph

        if len(graph.nodes) <= self.max_steps:
            return graph
        graph.nodes = graph.nodes[: self.max_steps]
        keep = {node.id for node in graph.nodes}
        graph.edges = [edge for edge in graph.edges if edge[0] in keep and edge[1] in keep]
        return validate_execution_graph(graph)

    def _validate_trust(self, graph, tool_metadata: dict[str, Any], policy: dict[str, Any]):
        tool_scores = {
            tool: float(values.get("trust_score", values.get("success_rate", 0.5)))
            for tool, values in tool_metadata.items()
            if isinstance(values, dict)
        }
        return self.trust_engine.validate_graph(graph, tool_scores=tool_scores, policy=policy)

    def _trust_rejection_graph(self, goal: str, reasons: list[str]):
        from .execution_graph import ExecutionGraph

        reason = "; ".join(reasons[:3]) or "execution path did not meet trust requirements"
        return ExecutionGraph(
            goal=goal,
            nodes=[],
            edges=[],
            done=True,
            final_response=json.dumps(
                {
                    "status": "failed",
                    "reason": f"Governance rejected the planned execution path: {reason}",
                },
                ensure_ascii=True,
            ),
        )

    def _trust_guidance(
        self,
        tool_metadata: dict[str, Any],
        skill_hints: list[dict[str, Any]],
        policy: dict[str, Any],
    ) -> dict[str, Any]:
        tools = {
            tool: {
                "trust_score": round(float(values.get("trust_score", values.get("success_rate", 0.5))), 3),
                "risk": values.get("risk", "medium"),
                "policy": values.get("policy", "neutral"),
            }
            for tool, values in sorted(tool_metadata.items())
            if isinstance(values, dict)
        }
        skills = [
            {
                "skill_name": skill.get("skill_name"),
                "trust_score": round(self.trust_engine.score_skill(skill), 3),
                "confidence": round(float(skill.get("confidence", 0.5) or 0.5), 3),
                "status": skill.get("status", "active"),
            }
            for skill in skill_hints[:4]
        ]
        return {
            "tools": tools,
            "skills": skills,
            "min_graph_trust": policy.get("min_graph_trust", self.trust_engine.min_graph_trust),
            "stabilization_mode": (policy.get("stability") or {}).get("stabilization_mode", False),
        }

    def _graph_from_direct_skill(
        self,
        skill_hints: list[dict[str, Any]],
        goal: str,
        policy: dict[str, Any],
    ):
        from .execution_graph import ExecutionGraph, GraphNode, validate_execution_graph

        if not policy.get("prefer_skill_reuse", True):
            return None
        threshold = float(policy.get("direct_skill_threshold", 0.88))
        for skill in skill_hints:
            if skill.get("match_score", 0.0) < threshold:
                continue
            if skill.get("success_rate", 0.0) < 0.75:
                continue
            if str(skill.get("status") or "active") not in {"active", "promoted"}:
                continue
            if self.trust_engine.score_skill(skill) < self.trust_engine.min_skill_trust:
                continue
            metadata = skill.get("metadata") or {}
            sensitive_tools = metadata.get("sensitive_tools") or []
            required_confidence = 0.78 if sensitive_tools else 0.55
            if float(skill.get("confidence", 0.0) or 0.0) < required_confidence:
                continue
            if not (skill.get("metadata") or {}).get("direct_reusable"):
                continue
            graph_data = skill.get("graph") or {}
            nodes = []
            for index, raw in enumerate(graph_data.get("nodes", []), start=1):
                node = GraphNode.model_validate(raw)
                node.id = f"{node.id}_{index}"
                node.status = "pending"
                node.attempts = 0
                node.result = ""
                nodes.append(node)
            old_to_new = {
                str(raw.get("id")): node.id
                for raw, node in zip(graph_data.get("nodes", []), nodes)
            }
            edges = [
                [old_to_new.get(source, source), old_to_new.get(target, target)]
                for source, target in graph_data.get("edges", [])
            ]
            return validate_execution_graph(
                ExecutionGraph(
                    goal=goal,
                    subgoals=[str(item) for item in graph_data.get("subgoals", [])],
                    nodes=nodes,
                    edges=edges,
                )
            )
        return None

    @staticmethod
    def _compact_state(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "goal": state.get("goal"),
            "current_step": state.get("current_step"),
            "recent_results": (state.get("results") or [])[-4:],
            "recent_errors": (state.get("errors") or [])[-4:],
            "artifacts": state.get("artifacts", {}),
            "skill_reused": state.get("skill_reused"),
            "policy": state.get("policy"),
        }

    def _loads_json_object(self, text: str) -> dict[str, Any]:
        stripped = text.strip()
        candidates = [stripped]
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.I | re.S)
        if fenced:
            candidates.append(fenced.group(1).strip())
        balanced = self._extract_balanced_object(stripped)
        if balanced and balanced not in candidates:
            candidates.append(balanced)

        last_error: json.JSONDecodeError | None = None
        for candidate in candidates:
            try:
                data = json.loads(self._normalize_jsonish(candidate))
            except json.JSONDecodeError as exc:
                last_error = exc
                continue
            if isinstance(data, list):
                return {"steps": data}
            if isinstance(data, dict):
                return data
            raise PlanError("Planner JSON must be an object or a list of steps")
        raise PlanError(f"No valid planner JSON found: {last_error}")

    @staticmethod
    def _extract_balanced_object(text: str) -> str:
        start = text.find("{")
        if start == -1:
            return ""
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        return ""

    @staticmethod
    def _normalize_jsonish(text: str) -> str:
        normalized = re.sub(r",\s*([}\]])", r"\1", text.strip())
        normalized = re.sub(r"\bTrue\b", "true", normalized)
        normalized = re.sub(r"\bFalse\b", "false", normalized)
        normalized = re.sub(r"\bNone\b", "null", normalized)
        return normalized

    @staticmethod
    def _trim(value: str, limit: int) -> str:
        return value.strip()[:limit] if value.strip() else "No relevant memory."

    @staticmethod
    def _json_for_prompt(value: dict[str, Any], limit: int) -> str:
        if not value:
            return "{}"
        return json.dumps(value, ensure_ascii=True, default=str)[:limit]
