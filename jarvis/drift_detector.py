from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .execution_graph import ExecutionGraph

logger = logging.getLogger(__name__)


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, float(value)))


@dataclass(slots=True)
class DriftReport:
    drift_detected: bool
    drift_score: float
    metrics: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    stabilization_actions: list[str] = field(default_factory=list)

    def safe_dump(self) -> dict[str, Any]:
        return {
            "drift_detected": self.drift_detected,
            "drift_score": round(self.drift_score, 4),
            "metrics": {key: round(value, 4) for key, value in self.metrics.items()},
            "reasons": list(self.reasons),
            "stabilization_actions": list(self.stabilization_actions),
        }


@dataclass(slots=True)
class DriftDetector:
    """Detects local cognitive instability without adding another reasoning layer."""

    threshold: float = 0.58

    def detect(
        self,
        state: dict[str, Any] | None = None,
        memory: Any | None = None,
        graph: ExecutionGraph | None = None,
    ) -> DriftReport:
        state = state or {}
        metrics = {
            "task_success_trend": self._task_failure_trend(memory),
            "retry_frequency": self._retry_frequency(state),
            "planner_inconsistency": self._planner_inconsistency(state, graph),
            "policy_contradiction_rate": self._policy_contradiction_rate(state.get("policy") or {}),
            "verification_failure_rate": self._verification_failure_rate(state),
            "execution_loop_score": self._execution_loop_score(state),
            "failed_strategy_repetition": self._failed_strategy_repetition(state),
        }
        score = (
            0.2 * metrics["task_success_trend"]
            + 0.17 * metrics["retry_frequency"]
            + 0.15 * metrics["planner_inconsistency"]
            + 0.12 * metrics["policy_contradiction_rate"]
            + 0.18 * metrics["verification_failure_rate"]
            + 0.13 * metrics["execution_loop_score"]
            + 0.05 * metrics["failed_strategy_repetition"]
        )
        reasons = self._reasons(metrics)
        drift_detected = score >= self.threshold or len(reasons) >= 3
        actions = self._actions(metrics, drift_detected)
        report = DriftReport(
            drift_detected=drift_detected,
            drift_score=round(clamp(score), 4),
            metrics=metrics,
            reasons=reasons,
            stabilization_actions=actions,
        )
        logger.info("Drift detection complete", extra={"event": "drift.detected", "drift": report.safe_dump()})
        return report

    @staticmethod
    def _retry_frequency(state: dict[str, Any]) -> float:
        attempts = int((state.get("replanning") or {}).get("attempts", 0) or 0)
        results = len(state.get("results") or [])
        return clamp(attempts / max(1, attempts + results))

    @staticmethod
    def _verification_failure_rate(state: dict[str, Any]) -> float:
        results = state.get("results") or []
        if not results:
            return 0.0
        failures = sum(1 for item in results if not item.get("ok") or not item.get("verified"))
        return clamp(failures / max(1, len(results)))

    @staticmethod
    def _policy_contradiction_rate(policy: dict[str, Any]) -> float:
        preferred = set(policy.get("preferred_tools") or [])
        deprioritized = set(policy.get("deprioritized_tools") or [])
        union = preferred | deprioritized
        return clamp(len(preferred & deprioritized) / max(1, len(union)))

    @staticmethod
    def _planner_inconsistency(state: dict[str, Any], graph: ExecutionGraph | None) -> float:
        events = state.get("runtime_events") or []
        invalid = sum(1 for item in events if str(item.get("event")) in {"invalid_graph", "planner_error"})
        replans = int((state.get("replanning") or {}).get("attempts", 0) or 0)
        graph_penalty = 0.0
        if graph is not None and graph.nodes:
            duplicate_ids = len(graph.nodes) - len({node.id for node in graph.nodes})
            dangling_pending = sum(1 for node in graph.nodes if node.status == "pending" and node.attempts > 1)
            graph_penalty = clamp((duplicate_ids + dangling_pending) / max(1, len(graph.nodes)))
        return clamp((invalid * 0.25) + (replans * 0.08) + graph_penalty)

    @staticmethod
    def _execution_loop_score(state: dict[str, Any]) -> float:
        history = state.get("history") or []
        keys: list[str] = []
        for item in history[-10:]:
            node = item.get("node") or {}
            tool = node.get("tool") or item.get("tool")
            payload = node.get("input") or item.get("input") or {}
            if tool:
                keys.append(f"{tool}:{json.dumps(payload, sort_keys=True, default=str)[:120]}")
        if not keys:
            return 0.0
        repeated = sum(count - 1 for count in Counter(keys).values() if count > 1)
        return clamp(repeated / max(1, len(keys) - 1))

    @staticmethod
    def _failed_strategy_repetition(state: dict[str, Any]) -> float:
        strategies = list((state.get("replanning") or {}).get("strategies_used") or [])
        if len(strategies) <= 1:
            return 0.0
        repeated = sum(count - 1 for count in Counter(strategies).values() if count > 1)
        return clamp(repeated / max(1, len(strategies) - 1))

    @staticmethod
    def _task_failure_trend(memory: Any | None) -> float:
        if memory is None or not hasattr(memory, "recent_tasks"):
            return 0.0
        try:
            rows = memory.recent_tasks(limit=8)
        except Exception:
            return 0.0
        if not rows:
            return 0.0
        statuses = [str(row.get("status") or "").lower() for row in rows]
        failures = sum(1 for status in statuses if status == "failed")
        recent_half = statuses[: max(1, len(statuses) // 2)]
        recent_failures = sum(1 for status in recent_half if status == "failed") / max(1, len(recent_half))
        overall_failures = failures / max(1, len(statuses))
        return clamp((overall_failures * 0.55) + (recent_failures * 0.45))

    @staticmethod
    def _reasons(metrics: dict[str, float]) -> list[str]:
        labels = {
            "task_success_trend": "recent task success trend is degrading",
            "retry_frequency": "replanning frequency is high",
            "planner_inconsistency": "planner output is unstable",
            "policy_contradiction_rate": "policy preferences contradict each other",
            "verification_failure_rate": "verification failures are increasing",
            "execution_loop_score": "execution is repeating similar steps",
            "failed_strategy_repetition": "failed replanning strategies are repeating",
        }
        return [labels[key] for key, value in metrics.items() if value >= 0.45]

    @staticmethod
    def _actions(metrics: dict[str, float], drift_detected: bool) -> list[str]:
        if not drift_detected:
            return []
        actions = ["reduce_adaptation_rate", "increase_deterministic_execution"]
        if metrics.get("retry_frequency", 0.0) >= 0.35:
            actions.append("reduce_replanning")
        if metrics.get("verification_failure_rate", 0.0) >= 0.35:
            actions.append("raise_verification_weight")
        if metrics.get("execution_loop_score", 0.0) >= 0.35:
            actions.append("block_repetitive_strategy")
        return actions
