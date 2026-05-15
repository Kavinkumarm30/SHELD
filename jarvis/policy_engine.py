from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

DETERMINISTIC_TOOLS = {
    "download_file",
    "file_copy",
    "file_move",
    "search_file",
    "open_app",
    "close_app",
    "volume_control",
    "system_control",
}


@dataclass(slots=True)
class PolicyEngine:
    """Derives lightweight execution policy from stored experience."""

    failure_threshold: float = 0.4
    slow_latency_ms: float = 3000.0

    def build_policy(self, goal: str, memory, state: dict[str, Any] | None = None) -> dict[str, Any]:
        reliability = memory.tool_reliability()
        costs = memory.cost_metrics()
        task_complexity = self.estimate_complexity(goal)
        deprioritized_tools: list[str] = []
        preferred_tools: list[str] = []
        tool_policy: dict[str, dict[str, Any]] = {}

        for tool, stats in reliability.items():
            success_count = int(stats.get("success_count", 0))
            failure_count = int(stats.get("failure_count", 0))
            total = max(1, success_count + failure_count)
            failure_rate = failure_count / total
            confidence = self._policy_confidence(success_count, failure_count)
            trend_strength = self._trend_strength(tool, memory)
            tool_policy[tool] = {
                "confidence": confidence,
                "evidence_count": total,
                "trend_strength": trend_strength,
                "failure_rate": round(failure_rate, 4),
            }
            if failure_rate > self.failure_threshold and total >= 3 and confidence >= 0.48:
                deprioritized_tools.append(tool)
            elif float(stats.get("success_rate", 0.0)) >= 0.8 and total >= 2 and confidence >= 0.58:
                preferred_tools.append(tool)

        for key, metric in costs.items():
            if not key.startswith("tool_latency:"):
                continue
            tool = key.split(":", 1)[1]
            if (
                float(metric.get("average_value", 0.0)) > self.slow_latency_ms
                and int(metric.get("count", 0) or 0) >= 2
                and tool not in deprioritized_tools
            ):
                deprioritized_tools.append(tool)

        confidence = self._overall_confidence(tool_policy)
        evidence_count = sum(item["evidence_count"] for item in tool_policy.values())
        trend_strength = self._overall_trend(tool_policy)
        runtime_controls = self._runtime_controls(state or {})
        max_graph_nodes = 3 if task_complexity == "low" else 6
        if runtime_controls.get("reduce_planning_depth"):
            max_graph_nodes = min(max_graph_nodes, 4)
        if runtime_controls.get("stabilization_mode"):
            max_graph_nodes = min(max_graph_nodes, 3)

        policy = {
            "task_complexity": task_complexity,
            "confidence": confidence,
            "evidence_count": evidence_count,
            "trend_strength": trend_strength,
            "tool_policy": tool_policy,
            "prefer_deterministic": True,
            "prefer_skill_reuse": True,
            "avoid_llm_planning": task_complexity == "low",
            "direct_skill_threshold": 0.82 if task_complexity == "low" else 0.9,
            "deprioritized_tools": sorted(deprioritized_tools),
            "preferred_tools": sorted(preferred_tools),
            "skip_semantic_verification_tools": sorted(DETERMINISTIC_TOOLS),
            "max_graph_nodes": max_graph_nodes,
            "max_replans": runtime_controls.get("max_replans", 3),
            "min_graph_trust": 0.48 if runtime_controls.get("stabilization_mode") else 0.42,
            "exploration_budget": runtime_controls.get("exploration_budget", 0.24),
            "stability": {
                "avoid_graph_expansion": task_complexity == "low",
                "prefer_completed_skills": True,
                "avoid_repeated_failed_tools": True,
                "bounded_adaptation": True,
                "stabilization_mode": runtime_controls.get("stabilization_mode", False),
            },
        }
        logger.info("Policy built", extra={"event": "policy.built", "policy": policy})
        return policy

    def apply_to_tool_metadata(
        self,
        metadata: dict[str, dict[str, Any]],
        policy: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        adjusted = {tool: dict(values) for tool, values in metadata.items()}
        for tool in policy.get("deprioritized_tools", []):
            if tool in adjusted:
                adjusted[tool]["policy"] = "deprioritized"
                adjusted[tool]["success_rate"] = min(float(adjusted[tool].get("success_rate", 0.5)), 0.35)
                adjusted[tool]["policy_confidence"] = (
                    policy.get("tool_policy", {}).get(tool, {}).get("confidence", policy.get("confidence", 0.5))
                )
        for tool in policy.get("preferred_tools", []):
            if tool in adjusted:
                adjusted[tool]["policy"] = "preferred"
                adjusted[tool]["success_rate"] = max(float(adjusted[tool].get("success_rate", 0.5)), 0.85)
                adjusted[tool]["policy_confidence"] = (
                    policy.get("tool_policy", {}).get(tool, {}).get("confidence", policy.get("confidence", 0.5))
                )
        return adjusted

    @staticmethod
    def estimate_complexity(goal: str) -> str:
        tokens = re.findall(r"[a-z0-9_]+", goal.lower())
        complex_markers = {"analyze", "dataset", "download", "plot", "graph", "compare", "build", "debug", "plan"}
        if len(tokens) <= 4 and not complex_markers.intersection(tokens):
            return "low"
        if len(tokens) <= 12 and len(complex_markers.intersection(tokens)) <= 2:
            return "medium"
        return "high"

    @staticmethod
    def _policy_confidence(success_count: int, failure_count: int) -> float:
        total = max(1, success_count + failure_count)
        evidence = min(1.0, total / 8.0)
        success_rate = success_count / total
        contradiction = min(success_count, failure_count) / total
        confidence = (0.38 + evidence * 0.28 + success_rate * 0.34) * (1.0 - contradiction * 0.4)
        return round(max(0.05, min(0.98, confidence)), 4)

    @staticmethod
    def _trend_strength(tool: str, memory) -> float:
        if not hasattr(memory, "recent_failures"):
            return 0.0
        try:
            failures = memory.recent_failures(limit=8)
        except Exception:
            return 0.0
        recent_failures = sum(1 for row in failures if str(row.get("tool")) == tool)
        return round(max(-1.0, min(1.0, -recent_failures / 4.0)), 4)

    @staticmethod
    def _overall_confidence(tool_policy: dict[str, dict[str, Any]]) -> float:
        if not tool_policy:
            return 0.55
        values = [float(item.get("confidence", 0.5)) for item in tool_policy.values()]
        return round(sum(values) / max(1, len(values)), 4)

    @staticmethod
    def _overall_trend(tool_policy: dict[str, dict[str, Any]]) -> float:
        if not tool_policy:
            return 0.0
        values = [float(item.get("trend_strength", 0.0)) for item in tool_policy.values()]
        return round(sum(values) / max(1, len(values)), 4)

    @staticmethod
    def _runtime_controls(state: dict[str, Any]) -> dict[str, Any]:
        health_controls = ((state.get("health") or {}).get("controls") or {})
        adaptation = state.get("adaptation") or {}
        drift = state.get("drift") or {}
        return {
            "reduce_planning_depth": bool(health_controls.get("reduce_planning_depth")),
            "stabilization_mode": bool(drift.get("drift_detected")) or adaptation.get("mode") == "stabilization",
            "max_replans": adaptation.get("max_replans", 3),
            "exploration_budget": adaptation.get("exploration_budget", 0.24),
        }
