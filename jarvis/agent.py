from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .adaptation_controller import AdaptationController
from .config import AppConfig
from .consolidation import CognitiveCompressor, MemoryConsolidator
from .deterministic_verifier import DeterministicVerifier
from .drift_detector import DriftDetector
from .execution_graph import (
    ExecutionGraph,
    GraphNode,
    GraphPlannerDecision,
    GraphValidationError,
    schedulable_batch,
    validate_execution_graph,
)
from .executor import ExecutionResult, TOOLS_METADATA, ToolError, WindowsExecutor
from .governance import GovernanceRulesEngine
from .health_monitor import RuntimeHealthMonitor
from .hygiene import CognitiveHygiene
from .memory import MemoryStore
from .observer import EnvironmentObserver
from .policy_engine import PolicyEngine
from .planner import AgentPlan, PlanError, PlanStep, PlannerDecision, REPLAN_STRATEGIES, TaskPlanner
from .reflection import ReflectionEngine
from .skills import SkillLibrary
from .trust_engine import TrustEngine
from .verifier import StepVerifier, VerificationResult
from .vision import VisionAwareness

logger = logging.getLogger(__name__)

ConfirmCallback = Callable[[str], Awaitable[bool]]


def _initial_state(goal: str) -> dict[str, Any]:
    return {
        "goal": goal,
        "current_step": 0,
        "plan": [],
        "execution_graph": {"nodes": [], "edges": []},
        "history": [],
        "results": [],
        "errors": [],
        "artifacts": {
            "files_created": [],
            "outputs": [],
        },
        "world_state": {
            "open_apps": [],
            "known_files": [],
            "active_tasks": [],
            "environment": {},
        },
        "runtime_events": [],
        "skills": [],
        "skill_reused": None,
        "policy": {},
        "trust": {},
        "drift": {},
        "health": {},
        "adaptation": {},
        "governance": {},
        "hygiene": {},
        "compressed_context": "",
        "compressed_world_state": {},
        "costs": {
            "tool_cost": {},
            "llm_calls": {},
            "execution_latency": {},
        },
        "replanning": {
            "attempts": 0,
            "strategies_used": [],
        },
        "supervisor": {
            "failure_counts": {},
            "stops": [],
        },
    }


@dataclass(slots=True)
class AgentRunResult:
    ok: bool
    final_response: str
    steps_run: int
    observations: list[dict[str, Any]] = field(default_factory=list)
    task_id: int | None = None
    state: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class NodeExecutionOutcome:
    node: GraphNode
    step: PlanStep
    result: ExecutionResult
    verification: VerificationResult
    observation: dict[str, Any]
    ok: bool


@dataclass(slots=True)
class AgentEngine:
    config: AppConfig
    planner: TaskPlanner
    executor: WindowsExecutor
    memory: MemoryStore
    confirm_callback: ConfirmCallback | None = None
    verifier: StepVerifier | None = None
    deterministic_verifier: DeterministicVerifier = field(default_factory=DeterministicVerifier)
    observer: EnvironmentObserver = field(default_factory=EnvironmentObserver)
    reflection_engine: ReflectionEngine = field(default_factory=ReflectionEngine)
    skill_library: SkillLibrary = field(default_factory=SkillLibrary)
    policy_engine: PolicyEngine = field(default_factory=PolicyEngine)
    trust_engine: TrustEngine = field(default_factory=TrustEngine)
    drift_detector: DriftDetector = field(default_factory=DriftDetector)
    adaptation_controller: AdaptationController = field(default_factory=AdaptationController)
    health_monitor: RuntimeHealthMonitor = field(default_factory=RuntimeHealthMonitor)
    governance: GovernanceRulesEngine = field(default_factory=GovernanceRulesEngine)
    hygiene: CognitiveHygiene = field(default_factory=CognitiveHygiene)
    compressor: CognitiveCompressor = field(default_factory=CognitiveCompressor)
    vision: VisionAwareness = field(default_factory=VisionAwareness)
    consolidator: MemoryConsolidator | None = None

    async def run_goal(self, goal: str) -> AgentRunResult:
        state = _initial_state(goal)
        observations: list[dict[str, Any]] = []
        steps_run = 0

        await self._refresh_world_state(state, force=True)
        await self._prepare_cognition(goal, state)
        memory_context = state.get("compressed_context") or await asyncio.to_thread(self.memory.context_for_prompt)
        graph = await self._create_graph(goal, memory_context, state)
        self._sync_state_graph(state, graph)

        task_id = await asyncio.to_thread(
            self.memory.create_task,
            goal=goal,
            plan=graph.safe_dump(),
            state=state,
        )
        await self._record_event(
            task_id,
            state,
            "graph_validated",
            {
                "graph": graph.safe_dump(),
                "node_count": len(graph.nodes),
                "skill_reused": state.get("skill_reused"),
                "policy": state.get("policy", {}),
            },
        )

        logger.info(
            "Agent execution graph created",
            extra={"event": "agent.graph.created", "task_id": task_id, "graph": graph.safe_dump(), "state": state},
        )

        if graph.done:
            blocked = bool((state.get("governance") or {}).get("blocked"))
            decision = GraphPlannerDecision(
                done=True,
                failed=blocked,
                final_response=graph.final_response or "The task is already complete.",
            )
            return await self._finish(task_id, graph, decision, observations, steps_run, state)

        while steps_run < self.config.agent_max_steps:
            await self._refresh_world_state(state)
            self._update_runtime_governance(state, graph)
            self._sync_state_graph(state, graph)

            supervisor_reason = self._supervisor_stop_reason(state, steps_run)
            if supervisor_reason:
                final = self._failure_json(supervisor_reason, state)
                state["supervisor"]["stops"].append(supervisor_reason)
                await self._record_event(task_id, state, "supervisor_stop", {"reason": supervisor_reason})
                await self._persist_task(task_id, "failed", final, graph, state)
                await self._reflect(task_id, graph.goal, state, final)
                return AgentRunResult(False, final, steps_run, observations, task_id, state)

            if not graph.has_pending():
                decision = await self._observe_graph(goal, graph, observations, state)
                try:
                    self._apply_graph_decision(graph, decision, state)
                except GraphValidationError as exc:
                    final = self._failure_json(f"Planner produced an invalid graph update: {exc}", state)
                    await self._persist_task(task_id, "failed", final, graph, state)
                    await self._reflect(task_id, graph.goal, state, final)
                    return AgentRunResult(False, final, steps_run, observations, task_id, state)
                self._sync_state_graph(state, graph)
                if decision.done:
                    return await self._finish(task_id, graph, decision, observations, steps_run, state)
                if not graph.has_pending():
                    final = observations[-1]["message"] if observations else "Task completed."
                    decision = GraphPlannerDecision(done=True, failed=False, final_response=final)
                    return await self._finish(task_id, graph, decision, observations, steps_run, state)

            remaining = self.config.agent_max_steps - steps_run
            batch = schedulable_batch(graph, min(self.config.agent_max_parallel, remaining))
            if not batch:
                final = self._failure_json("No graph nodes are ready to execute; dependencies may be unsatisfied.", state)
                await self._persist_task(task_id, "failed", final, graph, state)
                await self._reflect(task_id, graph.goal, state, final)
                return AgentRunResult(False, final, steps_run, observations, task_id, state)

            for node in batch:
                node.status = "running"
                node.attempts += 1
                state["current_step"] = self._node_number(graph, node)
                self._append_history(state, "node_started", {"node": node.safe_dump()})
                await self._record_event(
                    task_id,
                    state,
                    "node_started",
                    {"node_id": node.id, "tool": node.tool, "attempts": node.attempts},
                )

            outcomes = await asyncio.gather(
                *(self._execute_node(task_id, graph, node, state) for node in batch)
            )

            for outcome in outcomes:
                steps_run += 1
                observations.append(outcome.observation)
                self._update_state_after_step(
                    state,
                    outcome.step,
                    outcome.result,
                    outcome.verification,
                    outcome.observation,
                    node_id=outcome.node.id,
                )
                await asyncio.to_thread(
                    self.memory.record_task_step,
                    task_id=task_id,
                    step=outcome.step.safe_dump(),
                    result_ok=outcome.ok,
                    result_message=outcome.result.message,
                    observation=outcome.observation,
                    verification=outcome.verification.safe_dump(),
                )
                await asyncio.to_thread(self.memory.update_tool_stats, outcome.node.tool, outcome.ok)
                await self._record_event(
                    task_id,
                    state,
                    "tool_executed",
                    {
                        "node_id": outcome.node.id,
                        "tool": outcome.node.tool,
                        "status": "success" if outcome.ok else "failed",
                        "message": outcome.result.message[:800],
                        "verification": outcome.verification.safe_dump(),
                    },
                )

            self._sync_state_graph(state, graph)
            failures = [outcome for outcome in outcomes if not outcome.ok]
            if failures:
                decision = await self._smart_graph_replan(
                    goal,
                    graph,
                    failures[0].node,
                    failures[0].observation,
                    observations,
                    state,
                    task_id,
                )
            else:
                decision = await self._observe_graph(goal, graph, observations, state)

            try:
                self._apply_graph_decision(graph, decision, state)
            except GraphValidationError as exc:
                decision = GraphPlannerDecision(
                    done=True,
                    failed=True,
                    final_response=self._failure_json(f"Planner produced an invalid graph update: {exc}", state),
                    strategy="invalid_graph",
                )
                graph.done = True
                graph.final_response = decision.final_response

            self._sync_state_graph(state, graph)
            await self._persist_task(task_id, "running", decision.final_response, graph, state)

            if decision.done:
                return await self._finish(task_id, graph, decision, observations, steps_run, state)

        final = self._failure_json(
            f"Stopped after reaching the max step limit of {self.config.agent_max_steps}.",
            state,
        )
        await self._record_event(task_id, state, "execution_budget_exhausted", {"steps_run": steps_run})
        await self._persist_task(task_id, "failed", final, graph, state)
        await self._reflect(task_id, graph.goal, state, final)
        return AgentRunResult(False, final, steps_run, observations, task_id, state)

    async def _create_graph(
        self,
        goal: str,
        memory_context: str,
        state: dict[str, Any],
    ) -> ExecutionGraph:
        tool_metadata = self._tool_metadata(state.get("policy") or {})
        world_state = state.get("compressed_world_state") or state.get("world_state", {})
        skill = self.skill_library.best_direct_skill(state.get("skills") or [], state.get("policy") or {})
        if skill:
            graph = self.skill_library.graph_from_skill(skill, goal)
            state["skill_reused"] = {
                "skill_name": skill.get("skill_name"),
                "match_score": skill.get("match_score"),
                "success_rate": skill.get("success_rate"),
                "confidence": skill.get("confidence"),
                "trust_score": skill.get("trust_score"),
                "mode": "direct",
            }
            logger.info("Reusing direct skill", extra={"event": "skill.reused", "skill": state["skill_reused"]})
            return self._governed_graph(validate_execution_graph(graph), state)

        if hasattr(self.planner, "create_execution_graph"):
            try:
                graph = await asyncio.to_thread(
                    self.planner.create_execution_graph,
                    goal=goal,
                    memory_context=memory_context,
                    state=state,
                    world_state=world_state,
                    tool_metadata=tool_metadata,
                    skill_hints=state.get("skills") or [],
                    policy=state.get("policy") or {},
                    compressed_context=state.get("compressed_context", ""),
                )
            except TypeError as exc:
                if "unexpected keyword" not in str(exc):
                    raise
                graph = await asyncio.to_thread(
                    self.planner.create_execution_graph,
                    goal,
                    memory_context,
                    state,
                    world_state,
                    tool_metadata,
                )
            await asyncio.to_thread(self.memory.record_cost, "llm_calls", "planner.create_graph", 1.0)
            return self._governed_graph(validate_execution_graph(graph), state)

        plan = await asyncio.to_thread(self.planner.create_plan, goal, memory_context, state)
        return self._governed_graph(self._plan_to_graph(plan), state)

    async def _execute_node(
        self,
        task_id: int,
        graph: ExecutionGraph,
        node: GraphNode,
        state: dict[str, Any],
    ) -> NodeExecutionOutcome:
        step = node.to_step(self._node_number(graph, node))
        precheck = self._validate_node_governance(graph, node, state)
        if not precheck.allowed:
            message = "Governance blocked node execution: " + "; ".join(precheck.violations)
            result = ExecutionResult(False, message, {"tool": node.tool, "governance": precheck.safe_dump()})
            verification = VerificationResult(
                valid=False,
                confidence=1.0,
                reason=message,
                complete=False,
            )
            node.status = "failed"
            node.result = message[:1200]
            observation = self._make_observation(step, result, verification, node_id=node.id)
            return NodeExecutionOutcome(node, step, result, verification, observation, False)
        started = time.perf_counter()
        logger.info(
            "Agent executing graph node",
            extra={"event": "agent.node.start", "task_id": task_id, "node": node.safe_dump(), "step": step.safe_dump()},
        )
        try:
            result = await self._execute_step(step)
        except Exception as exc:
            logger.exception("Agent node crashed", extra={"event": "agent.node.error", "node": node.safe_dump()})
            result = ExecutionResult(False, f"Agent node failed before execution: {exc}")
        latency_ms = (time.perf_counter() - started) * 1000.0
        result.data.setdefault("latency_ms", round(latency_ms, 2))
        await asyncio.to_thread(self.memory.record_cost, "tool_latency", step.tool, latency_ms)
        self._record_state_cost(state, "execution_latency", step.tool, latency_ms)

        await self._refresh_world_state(state, force=True)
        verification = await self._verify_step(state, step, result)
        ok = bool(result.ok and verification.valid)
        node.status = "completed" if ok else "failed"
        node.result = result.message[:1200]
        observation = self._make_observation(step, result, verification, node_id=node.id)

        logger.info(
            "Agent graph node verified",
            extra={
                "event": "agent.node.verified",
                "task_id": task_id,
                "node": node.safe_dump(),
                "observation": observation,
                "verification": verification.safe_dump(),
            },
        )
        return NodeExecutionOutcome(node, step, result, verification, observation, ok)

    async def _execute_step(self, step: PlanStep) -> ExecutionResult:
        try:
            command = self.executor.command_for_tool(step.tool, step.input)
        except (ToolError, ValueError) as exc:
            return ExecutionResult(False, f"Invalid tool call: {exc}", {"tool": step.tool})
        if command and command.requires_confirmation and not command.confirmed:
            if not await self._confirm(f"Please confirm agent step {step.step}: {command.public_summary()}"):
                return ExecutionResult(False, "Cancelled by user before executing the agent step.")
            command.confirmed = True

        result = await asyncio.to_thread(
            self.executor.execute_tool,
            step.tool,
            step.input,
            command.confirmed if command else False,
        )
        if result.needs_confirmation:
            if not await self._confirm(result.message):
                return ExecutionResult(False, "Cancelled by user before executing the agent step.")
            result = await asyncio.to_thread(self.executor.execute_tool, step.tool, step.input, True)
        return result

    async def _verify_step(
        self,
        state: dict[str, Any],
        step: PlanStep,
        result: ExecutionResult,
    ) -> VerificationResult:
        environment = (state.get("world_state") or {}).get("environment") or {}
        try:
            deterministic = await asyncio.to_thread(
                self.deterministic_verifier.verify_step,
                state,
                step,
                result,
                environment,
            )
        except Exception as exc:
            logger.warning("Deterministic verifier failed", extra={"event": "agent.det_verifier.error", "error": str(exc)})
            deterministic = None

        if deterministic and deterministic.decided:
            verification = VerificationResult(
                valid=deterministic.valid,
                confidence=deterministic.confidence,
                reason=f"Deterministic verification: {deterministic.reason}",
                complete=deterministic.valid,
            )
            logger.info(
                "Deterministic verification complete",
                extra={
                    "event": "agent.deterministic_verification",
                    "step": step.step,
                    "tool": step.tool,
                    "deterministic": deterministic.safe_dump(),
                },
            )
            return verification

        if self.verifier is None:
            verification = VerificationResult(
                valid=bool(result.ok),
                confidence=0.3,
                reason="No semantic verifier configured; used execution status fallback.",
                complete=bool(result.ok),
            )
        else:
            try:
                verification = await asyncio.to_thread(self.verifier.verify_step, state, step, result)
                await asyncio.to_thread(self.memory.record_cost, "llm_calls", "verifier", 1.0)
                self._record_state_cost(state, "llm_calls", "verifier", 1.0)
            except Exception as exc:
                logger.warning("Verifier failed closed", extra={"event": "agent.verifier.error", "error": str(exc)})
                verification = VerificationResult(
                    valid=False,
                    confidence=0.0,
                    reason=f"Verifier failed closed: {exc}",
                    complete=False,
                )
        logger.info(
            "Agent semantic verification complete",
            extra={
                "event": "agent.verification",
                "step": step.step,
                "tool": step.tool,
                "verification": verification.safe_dump(),
            },
        )
        return verification

    async def _observe_graph(
        self,
        goal: str,
        graph: ExecutionGraph,
        observations: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> GraphPlannerDecision:
        memory_context = await asyncio.to_thread(self.memory.context_for_prompt)
        try:
            if hasattr(self.planner, "update_graph_after_observation"):
                try:
                    decision = await asyncio.to_thread(
                        self.planner.update_graph_after_observation,
                        goal=goal,
                        graph=graph,
                        observations=observations,
                        memory_context=memory_context,
                        state=state,
                        world_state=state.get("compressed_world_state") or state.get("world_state", {}),
                        tool_metadata=self._tool_metadata(state.get("policy") or {}),
                        skill_hints=state.get("skills") or [],
                        policy=state.get("policy") or {},
                        compressed_context=state.get("compressed_context", ""),
                    )
                except TypeError as exc:
                    if "unexpected keyword" not in str(exc):
                        raise
                    decision = await asyncio.to_thread(
                        self.planner.update_graph_after_observation,
                        goal=goal,
                        graph=graph,
                        observations=observations,
                        memory_context=memory_context,
                        state=state,
                        world_state=state.get("world_state", {}),
                        tool_metadata=self._tool_metadata(),
                    )
                await asyncio.to_thread(self.memory.record_cost, "llm_calls", "planner.observe", 1.0)
                self._record_state_cost(state, "llm_calls", "planner.observe", 1.0)
                return decision
            if not hasattr(self.planner, "update_after_observation"):
                return GraphPlannerDecision(
                    done=True,
                    failed=False,
                    final_response=observations[-1]["message"] if observations else "Task completed.",
                )
            legacy_decision = await asyncio.to_thread(
                self.planner.update_after_observation,
                goal=goal,
                plan=self._graph_to_plan(graph),
                observations=observations,
                memory_context=memory_context,
                state=state,
            )
            return self._legacy_decision_to_graph_decision(legacy_decision, graph)
        except PlanError as exc:
            logger.warning("Planner graph observation failed", extra={"event": "agent.graph.observe.error", "error": str(exc)})
            if graph.ready_nodes() or graph.has_pending():
                return GraphPlannerDecision(done=False, add_nodes=[])
            return GraphPlannerDecision(
                done=True,
                failed=False,
                final_response=observations[-1]["message"] if observations else "Task completed.",
            )

    async def _smart_graph_replan(
        self,
        goal: str,
        graph: ExecutionGraph,
        failed_node: GraphNode,
        observation: dict[str, Any],
        observations: list[dict[str, Any]],
        state: dict[str, Any],
        task_id: int,
    ) -> GraphPlannerDecision:
        self._skip_pending_nodes(graph)
        failure = self._failure_message(observation)
        error = {
            "node_id": failed_node.id,
            "step": observation.get("step"),
            "tool": failed_node.tool,
            "reason": failure,
            "verification": observation.get("verification", {}),
        }
        state["errors"].append(error)
        del state["errors"][:-12]
        self._increment_failure_count(state, failed_node.tool)

        for strategy in self._next_strategies(state):
            state["replanning"]["attempts"] += 1
            state["replanning"]["strategies_used"].append(strategy)
            await self._record_event(
                task_id,
                state,
                "replan_strategy_selected",
                {"strategy": strategy, "failed_node": failed_node.safe_dump(), "failure": failure[:1000]},
            )
            logger.info(
                "Agent graph replanning with strategy",
                extra={
                    "event": "agent.graph.replan.strategy",
                    "strategy": strategy,
                    "attempts": state["replanning"]["attempts"],
                    "failure": failure,
                    "state": state,
                },
            )
            memory_context = await asyncio.to_thread(self.memory.context_for_prompt)
            try:
                if hasattr(self.planner, "replan_graph_with_strategy"):
                    try:
                        decision = await asyncio.to_thread(
                            self.planner.replan_graph_with_strategy,
                            goal=goal,
                            graph=graph,
                            failed_node=failed_node,
                            failure=failure,
                            observations=observations,
                            strategy=strategy,
                            memory_context=memory_context,
                            state=state,
                            world_state=state.get("compressed_world_state") or state.get("world_state", {}),
                            tool_metadata=self._tool_metadata(state.get("policy") or {}),
                            skill_hints=state.get("skills") or [],
                            policy=state.get("policy") or {},
                            compressed_context=state.get("compressed_context", ""),
                        )
                    except TypeError as exc:
                        if "unexpected keyword" not in str(exc):
                            raise
                        decision = await asyncio.to_thread(
                            self.planner.replan_graph_with_strategy,
                            goal=goal,
                            graph=graph,
                            failed_node=failed_node,
                            failure=failure,
                            observations=observations,
                            strategy=strategy,
                            memory_context=memory_context,
                            state=state,
                            world_state=state.get("world_state", {}),
                            tool_metadata=self._tool_metadata(),
                        )
                    await asyncio.to_thread(self.memory.record_cost, "llm_calls", "planner.replan", 1.0)
                    self._record_state_cost(state, "llm_calls", "planner.replan", 1.0)
                else:
                    legacy_decision = await asyncio.to_thread(
                        self.planner.replan_with_strategy,
                        goal=goal,
                        plan=self._graph_to_plan(graph),
                        failed_step=failed_node.to_step(self._node_number(graph, failed_node)),
                        failure=failure,
                        observations=observations,
                        strategy=strategy,
                        memory_context=memory_context,
                        state=state,
                    )
                    decision = self._legacy_decision_to_graph_decision(legacy_decision, graph, prefix=f"{strategy}_")
            except PlanError as exc:
                logger.warning(
                    "Graph strategy replanning failed",
                    extra={"event": "agent.graph.replan.error", "strategy": strategy, "error": str(exc)},
                )
                continue

            decision.strategy = decision.strategy or strategy
            await self._record_event(task_id, state, "replan_decision", {"decision": decision.safe_dump()})
            logger.info(
                "Agent graph replanning decision",
                extra={"event": "agent.graph.replan.decision", "decision": decision.safe_dump(), "state": state},
            )
            if decision.done or decision.add_nodes:
                return decision

        return GraphPlannerDecision(
            done=True,
            failed=True,
            final_response=self._failure_json(failure, state),
            strategy="exhausted",
        )

    def _next_strategies(self, state: dict[str, Any]) -> list[str]:
        attempts = int(state.get("replanning", {}).get("attempts", 0))
        remaining = max(0, self.config.agent_max_replans - attempts)
        if remaining <= 0:
            return []
        used = set(state.get("replanning", {}).get("strategies_used", []))
        available = [strategy for strategy in REPLAN_STRATEGIES if strategy not in used]
        if not available:
            available = list(REPLAN_STRATEGIES)
        control = dict(state.get("adaptation") or {})
        control["max_replans"] = min(remaining, int(control.get("max_replans", remaining) or remaining))
        return self.adaptation_controller.filter_replan_strategies(available, control)

    def _apply_graph_decision(
        self,
        graph: ExecutionGraph,
        decision: GraphPlannerDecision,
        state: dict[str, Any] | None = None,
    ) -> None:
        if decision.add_nodes:
            graph.append_nodes(decision.add_nodes, decision.add_edges)
        if decision.done:
            graph.done = True
            graph.final_response = decision.final_response
            if decision.failed:
                self._skip_pending_nodes(graph)
        validate_execution_graph(graph)
        if state is not None:
            validation = self._graph_trust_validation(graph, state)
            governance = self.governance.evaluate(
                state=state,
                graph=graph,
                policy=state.get("policy") or {},
                trust=validation,
                health=state.get("health") or {},
                drift=state.get("drift") or {},
                adaptation=state.get("adaptation") or {},
            )
            state["trust"]["graph_validation"] = validation.safe_dump()
            state["governance"]["last_decision"] = governance.safe_dump()
            if not governance.allowed:
                raise GraphValidationError("; ".join(governance.violations))

    async def _finish(
        self,
        task_id: int,
        graph: ExecutionGraph,
        decision: GraphPlannerDecision,
        observations: list[dict[str, Any]],
        steps_run: int,
        state: dict[str, Any],
    ) -> AgentRunResult:
        ok = not decision.failed
        if decision.final_response:
            final = decision.final_response
        elif observations:
            final = observations[-1]["message"]
        else:
            final = "Task completed." if ok else "Task failed."
        await self._record_event(
            task_id,
            state,
            "task_finished",
            {"ok": ok, "steps_run": steps_run, "final_response": final[:1000]},
        )
        await self._reflect(task_id, graph.goal, state, final)
        await self._learn_and_consolidate(task_id, graph, state, ok)
        await self._persist_task(task_id, "completed" if ok else "failed", final, graph, state)
        logger.info(
            "Agent finished graph task",
            extra={
                "event": "agent.graph.finish",
                "task_id": task_id,
                "ok": ok,
                "steps_run": steps_run,
                "final_response": final,
                "state": state,
            },
        )
        return AgentRunResult(ok, final, steps_run, observations, task_id, state)

    async def _persist_task(
        self,
        task_id: int,
        status: str,
        final_response: str,
        graph: ExecutionGraph,
        state: dict[str, Any],
    ) -> None:
        await asyncio.to_thread(
            self.memory.update_task,
            task_id=task_id,
            status=status,
            final_response=final_response,
            plan=graph.safe_dump(),
            state=state,
        )

    async def _confirm(self, prompt: str) -> bool:
        if self.confirm_callback is None:
            return False
        return await self.confirm_callback(prompt)

    async def _refresh_world_state(self, state: dict[str, Any], force: bool = False) -> None:
        paths = [str(path) for path in state.get("artifacts", {}).get("files_created", [])]
        environment = await asyncio.to_thread(self.observer.get_environment_snapshot, paths, force)
        visual = await asyncio.to_thread(self.vision.get_visual_snapshot, environment, force=force)
        world_state = {
            "open_apps": environment.get("open_windows", [])[:20],
            "known_files": list(state.get("artifacts", {}).get("files_created", []))[-20:],
            "active_tasks": [
                {
                    "goal": state.get("goal", ""),
                    "current_step": state.get("current_step", 0),
                }
            ],
            "environment": environment,
            "vision": visual,
        }
        state["world_state"] = world_state
        state["compressed_world_state"] = self.compressor.compress_world_state(world_state)
        await asyncio.to_thread(self.memory.update_world_state, world_state)

    async def _record_event(
        self,
        task_id: int | None,
        state: dict[str, Any],
        event: str,
        payload: dict[str, Any],
    ) -> None:
        runtime_event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **payload,
        }
        state["runtime_events"].append(runtime_event)
        del state["runtime_events"][:-50]
        await asyncio.to_thread(self.memory.record_event, event=event, payload=runtime_event, task_id=task_id)
        logger.info("Agent runtime event", extra={"event": f"runtime.{event}", "runtime_event": runtime_event})

    async def _reflect(self, task_id: int | None, goal: str, state: dict[str, Any], final_response: str) -> None:
        try:
            reflection = await asyncio.to_thread(self.reflection_engine.reflect, state, final_response)
        except Exception as exc:
            logger.warning("Reflection failed", extra={"event": "reflection.failed", "error": str(exc)})
            reflection = {"successes": [], "failures": [str(exc)], "lessons": ["Reflection failed."]}
        state["reflection"] = reflection
        await asyncio.to_thread(self.memory.record_reflection, task_id=task_id, goal=goal, reflection=reflection)
        logger.info("Agent reflection stored", extra={"event": "reflection.stored", "reflection": reflection})

    def _sync_state_graph(self, state: dict[str, Any], graph: ExecutionGraph) -> None:
        graph_dump = graph.safe_dump()
        state["execution_graph"] = graph_dump
        state["plan"] = [node.to_step(index).safe_dump() for index, node in enumerate(graph.nodes, start=1)]

    def _append_history(self, state: dict[str, Any], event: str, payload: dict[str, Any]) -> None:
        state["history"].append({"event": event, **payload})
        del state["history"][:-16]
        logger.info("Agent state updated", extra={"event": "agent.state", "state": state})

    def _update_state_after_step(
        self,
        state: dict[str, Any],
        step: PlanStep,
        result: ExecutionResult,
        verification: VerificationResult,
        observation: dict[str, Any],
        node_id: str = "",
    ) -> None:
        state["results"].append(
            {
                "node_id": node_id,
                "step": step.step,
                "tool": step.tool,
                "ok": result.ok,
                "verified": verification.valid,
                "message": result.message[:1200],
                "data": result.data,
            }
        )
        del state["results"][:-12]
        self._append_history(
            state,
            "step_observed",
            {"node_id": node_id, "step": step.step, "tool": step.tool, "observation": observation},
        )

        if result.ok and verification.valid:
            self._capture_artifacts(state, result)
        else:
            state["errors"].append(
                {
                    "node_id": node_id,
                    "step": step.step,
                    "tool": step.tool,
                    "execution_ok": result.ok,
                    "verification_valid": verification.valid,
                    "message": result.message[:1200],
                    "verification_reason": verification.reason,
                }
            )
            del state["errors"][:-12]
            self._increment_failure_count(state, step.tool)

        logger.info("Agent state updated after step", extra={"event": "agent.state.after_step", "state": state})

    def _supervisor_stop_reason(self, state: dict[str, Any], steps_run: int) -> str:
        if steps_run >= self.config.agent_max_steps:
            return f"Execution budget reached: {self.config.agent_max_steps} steps."
        governance = state.get("governance") or {}
        if governance.get("blocked"):
            return str(governance.get("reason") or "Governance blocked execution.")
        counts = state.get("supervisor", {}).get("failure_counts", {})
        limit = max(1, self.config.agent_repeated_failure_limit)
        for key, count in counts.items():
            if int(count) >= limit:
                return f"Repeated failures detected for {key}: {count} attempts."
        return ""

    def _governed_graph(self, graph: ExecutionGraph, state: dict[str, Any]) -> ExecutionGraph:
        if graph.done and '"status": "failed"' in (graph.final_response or ""):
            state.setdefault("governance", {})["blocked"] = True
            state["governance"]["reason"] = graph.final_response[:500]
            return graph
        validation = self._graph_trust_validation(graph, state)
        self._update_runtime_governance(state, graph, validation)
        if validation.allowed and not (state.get("governance") or {}).get("blocked"):
            return graph
        reasons = validation.reasons or [str((state.get("governance") or {}).get("reason") or "governance rejected graph")]
        state.setdefault("governance", {})["blocked"] = True
        state["governance"]["reason"] = "; ".join(reasons[:3])
        return ExecutionGraph(
            goal=graph.goal,
            nodes=[],
            edges=[],
            done=True,
            final_response=self._failure_json(
                f"Governance rejected the execution graph: {'; '.join(reasons[:3])}",
                state,
            ),
        )

    def _update_runtime_governance(
        self,
        state: dict[str, Any],
        graph: ExecutionGraph | None = None,
        trust_validation=None,
    ) -> None:
        drift = self.drift_detector.detect(state, self.memory, graph)
        health = self.health_monitor.evaluate(
            memory=self.memory,
            state=state,
            graph=graph,
            policy=state.get("policy") or {},
        )
        adaptation = self.adaptation_controller.control(
            policy=state.get("policy") or {},
            drift=drift.safe_dump(),
            health=health,
            state=state,
        )
        if state.get("policy"):
            self._apply_adaptation_to_policy(state["policy"], adaptation)
        validation = trust_validation or (self._graph_trust_validation(graph, state) if graph is not None else None)
        decision = self.governance.evaluate(
            state=state,
            graph=graph,
            policy=state.get("policy") or {},
            trust=validation,
            health=health,
            drift=drift.safe_dump(),
            adaptation=adaptation,
        )
        state["drift"] = drift.safe_dump()
        state["health"] = health
        state["adaptation"] = adaptation
        state.setdefault("trust", {})["graph_validation"] = validation.safe_dump() if validation else {}
        state.setdefault("governance", {})["last_decision"] = decision.safe_dump()
        if not decision.allowed:
            state["governance"]["blocked"] = True
            state["governance"]["reason"] = "; ".join(decision.violations)

    def _graph_trust_validation(self, graph: ExecutionGraph | None, state: dict[str, Any]):
        if graph is None:
            return None
        tool_scores = (state.get("trust") or {}).get("tools") or {}
        if not tool_scores:
            metadata = self._tool_metadata(state.get("policy") or {})
            tool_scores = {
                tool: float(values.get("trust_score", values.get("success_rate", 0.5)))
                for tool, values in metadata.items()
            }
        return self.trust_engine.validate_graph(
            graph,
            tool_scores=tool_scores,
            policy=state.get("policy") or {},
        )

    def _validate_node_governance(
        self,
        graph: ExecutionGraph,
        node: GraphNode,
        state: dict[str, Any],
    ):
        validation = self._graph_trust_validation(
            ExecutionGraph(goal=graph.goal, nodes=[node], edges=[]),
            state,
        )
        return self.governance.enforce_before_execution(
            state=state,
            graph=graph,
            trust=validation,
            health=state.get("health") or {},
            drift=state.get("drift") or {},
            adaptation=state.get("adaptation") or {},
            policy=state.get("policy") or {},
        )

    @staticmethod
    def _apply_adaptation_to_policy(policy: dict[str, Any], adaptation: dict[str, Any]) -> None:
        policy["exploration_budget"] = adaptation.get("exploration_budget", policy.get("exploration_budget", 0.24))
        policy["max_replans"] = adaptation.get("max_replans", policy.get("max_replans", 3))
        policy["max_graph_nodes"] = min(
            int(policy.get("max_graph_nodes", 6) or 6),
            int(adaptation.get("max_graph_nodes", policy.get("max_graph_nodes", 6)) or 6),
        )
        policy.setdefault("stability", {})["stabilization_mode"] = adaptation.get("mode") == "stabilization"
        if adaptation.get("mode") == "stabilization":
            policy["prefer_deterministic"] = True
            policy["prefer_skill_reuse"] = True
            policy["direct_skill_threshold"] = max(float(policy.get("direct_skill_threshold", 0.82)), 0.88)

    @staticmethod
    def _increment_failure_count(state: dict[str, Any], key: str) -> None:
        supervisor = state.setdefault("supervisor", {}).setdefault("failure_counts", {})
        supervisor[key] = int(supervisor.get(key, 0)) + 1

    @staticmethod
    def _capture_artifacts(state: dict[str, Any], result: ExecutionResult) -> None:
        data = result.data or {}
        for key in ("destination", "path", "file", "created_file"):
            value = data.get(key)
            if value and value not in state["artifacts"]["files_created"]:
                state["artifacts"]["files_created"].append(str(value))
        if "matches" in data:
            state["artifacts"]["outputs"].append({"matches": data["matches"][:10]})
        if "stdout" in data:
            state["artifacts"]["outputs"].append({"stdout": data["stdout"]})
        if "url" in data:
            state["artifacts"]["outputs"].append({"url": data["url"]})
        del state["artifacts"]["files_created"][:-20]
        del state["artifacts"]["outputs"][:-20]

    @staticmethod
    def _make_observation(
        step: PlanStep,
        result: ExecutionResult,
        verification: VerificationResult,
        node_id: str = "",
    ) -> dict[str, Any]:
        return {
            "node_id": node_id,
            "step": step.step,
            "tool": step.tool,
            "input": step.input,
            "ok": result.ok and verification.valid,
            "execution_ok": result.ok,
            "verification_valid": verification.valid,
            "verification": verification.safe_dump(),
            "message": result.message,
            "data": result.data,
        }

    @staticmethod
    def _skip_pending_nodes(graph: ExecutionGraph) -> None:
        for node in graph.nodes:
            if node.status == "pending":
                node.status = "skipped"
                node.result = "Skipped after a failed or unverified prior graph node."

    @staticmethod
    def _failure_message(observation: dict[str, Any]) -> str:
        verification = observation.get("verification", {})
        reason = verification.get("reason") if isinstance(verification, dict) else ""
        message = observation.get("message", "")
        if reason:
            return f"{message} Verification rejected the step: {reason}"
        return str(message)

    def _failure_json(self, reason: str, state: dict[str, Any]) -> str:
        return json.dumps(
            {
                "status": "failed",
                "reason": reason,
                "attempts": int(state.get("replanning", {}).get("attempts", 0)),
            },
            ensure_ascii=True,
        )

    async def _prepare_cognition(self, goal: str, state: dict[str, Any]) -> None:
        await asyncio.to_thread(self.skill_library.decay_skills, self.memory)
        drift_report = await asyncio.to_thread(self.drift_detector.detect, state, self.memory, None)
        health = await asyncio.to_thread(self.health_monitor.evaluate, memory=self.memory, state=state)
        state["drift"] = drift_report.safe_dump()
        state["health"] = health
        policy = await asyncio.to_thread(self.policy_engine.build_policy, goal, self.memory, state)
        adaptation = await asyncio.to_thread(
            self.adaptation_controller.control,
            policy=policy,
            drift=state["drift"],
            health=health,
            state=state,
        )
        self._apply_adaptation_to_policy(policy, adaptation)
        skills = await asyncio.to_thread(self.skill_library.retrieve, self.memory, goal, 4)
        tool_metadata = self._tool_metadata(policy)
        trust = await asyncio.to_thread(
            self.trust_engine.build_trust_scores,
            self.memory,
            tool_metadata=tool_metadata,
            skills=skills,
            policy=policy,
            state=state,
        )
        hygiene_report = await asyncio.to_thread(
            self.hygiene.run,
            memory=self.memory,
            state=state,
            skills=skills,
            policy=policy,
        )
        if self.consolidator is not None:
            compressed_context = await asyncio.to_thread(self.consolidator.compressed_context, goal, 1800)
        else:
            compressed_context = await asyncio.to_thread(self.memory.compressed_context_for_prompt, goal, 1800)
        state["policy"] = policy
        state["skills"] = skills
        state["trust"] = trust
        state["adaptation"] = adaptation
        state["hygiene"] = hygiene_report.safe_dump()
        state["compressed_context"] = compressed_context
        logger.info(
            "Agent cognition prepared",
            extra={
                "event": "agent.cognition",
                "policy": policy,
                "skills": skills,
                "trust": trust,
                "health": health,
                "drift": state["drift"],
                "adaptation": adaptation,
                "context": compressed_context[:800],
            },
        )

    async def _learn_and_consolidate(
        self,
        task_id: int | None,
        graph: ExecutionGraph,
        state: dict[str, Any],
        ok: bool,
    ) -> None:
        skill = await asyncio.to_thread(
            self.skill_library.learn_from_run,
            self.memory,
            goal=graph.goal,
            graph=graph,
            ok=ok,
            state=state,
        )
        if skill:
            state["skill_learned"] = {
                "skill_name": skill.get("skill_name"),
                "success_rate": skill.get("success_rate"),
                "confidence": skill.get("confidence"),
                "trust_score": skill.get("trust_score"),
                "status": skill.get("status"),
            }
            await self._record_event(task_id, state, "skill_learned", state["skill_learned"])
        consolidator = self.consolidator or MemoryConsolidator(self.memory)
        summaries = await asyncio.to_thread(consolidator.consolidate)
        state["memory_consolidation"] = summaries
        current_skills = await asyncio.to_thread(self.skill_library.retrieve, self.memory, graph.goal, 4)
        hygiene_report = await asyncio.to_thread(
            self.hygiene.run,
            memory=self.memory,
            state=state,
            skills=current_skills,
            policy=state.get("policy") or {},
        )
        state["hygiene"] = hygiene_report.safe_dump()

    @staticmethod
    def _record_state_cost(state: dict[str, Any], bucket: str, name: str, value: float) -> None:
        costs = state.setdefault("costs", {}).setdefault(bucket, {})
        item = costs.setdefault(name, {"count": 0, "total": 0.0, "average": 0.0})
        item["count"] += 1
        item["total"] += float(value)
        item["average"] = item["total"] / max(1, item["count"])

    def _tool_metadata(self, policy: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
        metadata = {tool: dict(values) for tool, values in TOOLS_METADATA.items()}
        try:
            reliability = self.memory.tool_reliability()
        except Exception:
            reliability = {}
        for tool, stats in reliability.items():
            metadata.setdefault(tool, {"name": tool})
            metadata[tool]["success_rate"] = float(stats.get("success_rate", metadata[tool].get("success_rate", 0.5)))
            metadata[tool]["success_count"] = int(stats.get("success_count", 0))
            metadata[tool]["failure_count"] = int(stats.get("failure_count", 0))
        trust_scores = self.trust_engine.score_tools(reliability, metadata)
        for tool, score in trust_scores.items():
            metadata.setdefault(tool, {"name": tool})
            metadata[tool]["trust_score"] = score
        return self.policy_engine.apply_to_tool_metadata(metadata, policy or {})

    @staticmethod
    def _plan_to_graph(plan: AgentPlan) -> ExecutionGraph:
        nodes = [
            GraphNode(
                id=f"step_{step.step}",
                tool=step.tool,
                input=step.input,
                reason=step.reason,
                expected=step.reason,
                status=step.status,
                attempts=step.attempts,
                result=step.result,
            )
            for step in plan.steps
        ]
        edges = [[nodes[index - 1].id, nodes[index].id] for index in range(1, len(nodes))]
        graph = ExecutionGraph(
            goal=plan.goal,
            nodes=nodes,
            edges=edges,
            done=plan.done,
            final_response=plan.final_response,
        )
        return validate_execution_graph(graph)

    @staticmethod
    def _graph_to_plan(graph: ExecutionGraph) -> AgentPlan:
        return AgentPlan(
            goal=graph.goal,
            steps=graph.to_steps(),
            done=graph.done,
            final_response=graph.final_response,
        )

    @staticmethod
    def _legacy_decision_to_graph_decision(
        decision: PlannerDecision,
        graph: ExecutionGraph,
        prefix: str = "node_",
    ) -> GraphPlannerDecision:
        next_index = len(graph.nodes) + 1
        nodes = [
            GraphNode(
                id=f"{prefix}{next_index + index}",
                tool=step.tool,
                input=step.input,
                reason=step.reason,
                expected=step.reason,
            )
            for index, step in enumerate(decision.add_steps)
        ]
        return GraphPlannerDecision(
            done=decision.done,
            failed=decision.failed,
            final_response=decision.final_response,
            add_nodes=nodes,
            add_edges=[],
            strategy=decision.strategy,
        )

    @staticmethod
    def _node_number(graph: ExecutionGraph, node: GraphNode) -> int:
        for index, candidate in enumerate(graph.nodes, start=1):
            if candidate.id == node.id:
                return index
        return 0
