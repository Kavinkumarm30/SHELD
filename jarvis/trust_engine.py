from __future__ import annotations

import logging
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from .execution_graph import ExecutionGraph
from .executor import TOOLS_METADATA

logger = logging.getLogger(__name__)

HIGH_RISK_TOOLS = {"file_delete", "system_control"}
SENSITIVE_TOOLS = {"download_file", "run_code", "file_copy", "file_move", *HIGH_RISK_TOOLS}
RISK_BASELINE = {"low": 0.78, "medium": 0.64, "high": 0.48}


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, float(value)))


@dataclass(slots=True)
class TrustValidation:
    allowed: bool
    score: float
    threshold: float
    reasons: list[str] = field(default_factory=list)
    low_trust_nodes: list[dict[str, Any]] = field(default_factory=list)
    component_scores: dict[str, float] = field(default_factory=dict)

    def safe_dump(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "score": round(self.score, 4),
            "threshold": round(self.threshold, 4),
            "reasons": list(self.reasons),
            "low_trust_nodes": list(self.low_trust_nodes),
            "component_scores": {key: round(value, 4) for key, value in self.component_scores.items()},
        }


@dataclass(slots=True)
class TrustEngine:
    """Deterministic trust scorer for tools, skills, planner output, and paths."""

    min_graph_trust: float = 0.42
    min_dangerous_tool_trust: float = 0.62
    min_skill_trust: float = 0.5

    def build_trust_scores(
        self,
        memory,
        *,
        tool_metadata: dict[str, dict[str, Any]] | None = None,
        skills: list[dict[str, Any]] | None = None,
        policy: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        reliability = self._safe_call(memory, "tool_reliability", {})
        tools = self.score_tools(reliability, tool_metadata or TOOLS_METADATA)
        skill_scores = {
            str(skill.get("skill_name") or skill.get("signature") or index): self.score_skill(skill)
            for index, skill in enumerate(skills or [], start=1)
        }
        scores = {
            "tools": tools,
            "skills": skill_scores,
            "policy": self.score_policy(policy or {}),
            "planner": self.score_planner_state(state or {}),
            "reflections": self.score_reflection((state or {}).get("reflection") or {}),
        }
        logger.info("Trust scores built", extra={"event": "trust.scores", "scores": scores})
        return scores

    def score_tools(
        self,
        reliability: dict[str, dict[str, Any]] | None,
        metadata: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, float]:
        names = set((metadata or TOOLS_METADATA).keys()) | set((reliability or {}).keys())
        return {
            tool: self.score_tool(tool, (reliability or {}).get(tool), (metadata or TOOLS_METADATA).get(tool))
            for tool in sorted(names)
        }

    def score_tool(
        self,
        tool: str,
        stats: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        metadata = metadata or TOOLS_METADATA.get(tool, {})
        risk = str(metadata.get("risk") or "medium").lower()
        baseline = float(metadata.get("success_rate", RISK_BASELINE.get(risk, 0.62)))
        risk_baseline = RISK_BASELINE.get(risk, 0.62)
        base = (baseline + risk_baseline) / 2.0

        stats = stats or {}
        success_count = int(stats.get("success_count", 0) or 0)
        failure_count = int(stats.get("failure_count", 0) or 0)
        total = success_count + failure_count
        if total:
            observed = float(stats.get("success_rate", success_count / max(1, total)))
            evidence = min(1.0, total / 8.0)
            base = (base * (1.0 - evidence)) + (observed * evidence)
            failure_rate = failure_count / max(1, total)
            if failure_rate > 0.5 and total >= 3:
                base -= min(0.18, (failure_rate - 0.5) * 0.45)

        if risk == "high":
            base -= 0.08
        elif risk == "medium":
            base -= 0.03
        return round(clamp(base, 0.05, 0.98), 4)

    def score_skill(self, skill: dict[str, Any]) -> float:
        status = str(skill.get("status") or "active")
        success_rate = float(skill.get("success_rate", 0.0) or 0.0)
        confidence = float(skill.get("confidence", 0.5) or 0.5)
        decay = float(skill.get("decay_score", 0.0) or 0.0)
        stored = float(skill.get("trust_score", 0.5) or 0.5)
        usage_count = int(skill.get("usage_count", 0) or 0)
        failure_patterns = skill.get("failure_patterns") or []
        metadata = skill.get("metadata") or {}
        sensitive_tools = metadata.get("sensitive_tools") or []

        score = (0.42 * success_rate) + (0.26 * confidence) + (0.17 * stored) + (0.15 * (1.0 - decay))
        score += min(0.07, usage_count * 0.01)
        if failure_patterns:
            score -= min(0.18, len(failure_patterns) * 0.04)
        if sensitive_tools:
            score -= 0.05
        if status in {"retired", "quarantined", "merged"}:
            score = min(score, 0.24)
        elif status == "promoted":
            score += 0.04
        return round(clamp(score, 0.02, 0.99), 4)

    def score_policy(self, policy: dict[str, Any]) -> float:
        if not policy:
            return 0.5
        confidence = float(policy.get("confidence", 0.55) or 0.55)
        evidence = min(1.0, int(policy.get("evidence_count", 0) or 0) / 10.0)
        trend_strength = clamp((float(policy.get("trend_strength", 0.0) or 0.0) + 1.0) / 2.0)
        contradictions = self._policy_contradictions(policy)
        score = (0.55 * confidence) + (0.25 * evidence) + (0.2 * trend_strength)
        score -= contradictions * 0.25
        return round(clamp(score, 0.05, 0.98), 4)

    def score_planner_state(self, state: dict[str, Any]) -> float:
        replanning = state.get("replanning") or {}
        attempts = int(replanning.get("attempts", 0) or 0)
        errors = len(state.get("errors") or [])
        results = len(state.get("results") or [])
        instability = (attempts + errors) / max(1, results + attempts + 1)
        return round(clamp(0.82 - instability * 0.5, 0.1, 0.95), 4)

    def score_reflection(self, reflection: dict[str, Any]) -> float:
        if not reflection:
            return 0.5
        failures = len(reflection.get("failures") or [])
        lessons = len(reflection.get("lessons") or [])
        return round(clamp(0.58 + min(0.2, lessons * 0.04) - min(0.28, failures * 0.07), 0.1, 0.92), 4)

    def score_execution_path(
        self,
        graph: ExecutionGraph,
        tool_scores: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        scores = tool_scores or self.score_tools({}, TOOLS_METADATA)
        nodes = [node for node in graph.nodes if node.status in {"pending", "running"}]
        if not nodes and not graph.done:
            nodes = list(graph.nodes)
        if not nodes:
            return {"trust_score": 1.0, "node_scores": {}, "low_trust_nodes": []}

        node_scores = {node.id: float(scores.get(node.tool, 0.5)) for node in nodes}
        repeated_tool_penalty = max(0, len(nodes) - len({node.tool for node in nodes})) * 0.025
        active_ids = {node.id for node in nodes}
        active_edges = [edge for edge in graph.edges if len(edge) == 2 and edge[0] in active_ids and edge[1] in active_ids]
        edge_penalty = min(0.12, len(active_edges) * 0.01)
        path_score = mean(node_scores.values()) - repeated_tool_penalty - edge_penalty
        low_nodes = [
            {"node_id": node.id, "tool": node.tool, "trust_score": round(node_scores[node.id], 4)}
            for node in nodes
            if node_scores[node.id] < self._tool_threshold(node.tool)
        ]
        return {
            "trust_score": round(clamp(path_score, 0.0, 1.0), 4),
            "node_scores": node_scores,
            "low_trust_nodes": low_nodes,
        }

    def score_planner_output(
        self,
        graph: ExecutionGraph,
        *,
        tool_scores: dict[str, float] | None = None,
        policy: dict[str, Any] | None = None,
    ) -> float:
        path = self.score_execution_path(graph, tool_scores)
        max_nodes = int((policy or {}).get("max_graph_nodes", 6) or 6)
        complexity_penalty = max(0.0, (len(graph.nodes) - max_nodes) / max(1, max_nodes)) * 0.18
        score = (0.72 * float(path["trust_score"])) + (0.2 * self.score_policy(policy or {})) + 0.08
        return round(clamp(score - complexity_penalty, 0.0, 1.0), 4)

    def validate_graph(
        self,
        graph: ExecutionGraph,
        *,
        tool_scores: dict[str, float] | None = None,
        policy: dict[str, Any] | None = None,
    ) -> TrustValidation:
        path = self.score_execution_path(graph, tool_scores)
        score = self.score_planner_output(graph, tool_scores=tool_scores, policy=policy)
        threshold = float((policy or {}).get("min_graph_trust", self.min_graph_trust) or self.min_graph_trust)
        reasons: list[str] = []
        low_nodes = list(path["low_trust_nodes"])

        if score < threshold:
            reasons.append(f"graph trust {score:.2f} is below threshold {threshold:.2f}")
        active_nodes = [node for node in graph.nodes if node.status in {"pending", "running"}]
        if not active_nodes and not graph.done:
            active_nodes = list(graph.nodes)
        for node in active_nodes:
            node_score = float((tool_scores or {}).get(node.tool, 0.5))
            required = self._tool_threshold(node.tool)
            if node_score < required:
                reasons.append(f"{node.tool} trust {node_score:.2f} is below required {required:.2f}")

        allowed = not reasons
        validation = TrustValidation(
            allowed=allowed,
            score=score,
            threshold=threshold,
            reasons=reasons,
            low_trust_nodes=low_nodes,
            component_scores={
                "execution_path": float(path["trust_score"]),
                "policy": self.score_policy(policy or {}),
                "planner": score,
            },
        )
        logger.info("Graph trust validation", extra={"event": "trust.graph", "validation": validation.safe_dump()})
        return validation

    def _tool_threshold(self, tool: str) -> float:
        if tool in HIGH_RISK_TOOLS:
            return self.min_dangerous_tool_trust
        if tool in SENSITIVE_TOOLS:
            return 0.5
        return 0.34

    @staticmethod
    def _policy_contradictions(policy: dict[str, Any]) -> float:
        preferred = set(policy.get("preferred_tools") or [])
        deprioritized = set(policy.get("deprioritized_tools") or [])
        union = preferred | deprioritized
        return len(preferred & deprioritized) / max(1, len(union))

    @staticmethod
    def _safe_call(memory, method: str, fallback: Any) -> Any:
        try:
            return getattr(memory, method)()
        except Exception:
            return fallback
