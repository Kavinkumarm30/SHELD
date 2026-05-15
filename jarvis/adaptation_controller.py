from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, float(value)))


@dataclass(slots=True)
class AdaptationController:
    """Keeps exploration bounded while preserving room for novel tasks."""

    base_exploration_budget: float = 0.24
    exploration_threshold: float = 0.12

    def control(
        self,
        *,
        policy: dict[str, Any] | None = None,
        drift: dict[str, Any] | None = None,
        health: dict[str, Any] | None = None,
        state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        policy = policy or {}
        drift = drift or {}
        health = health or {}
        state = state or {}

        task_complexity = str(policy.get("task_complexity") or "medium")
        health_score = float(health.get("runtime_health", 0.82) or 0.82)
        drift_score = float(drift.get("drift_score", 0.0) or 0.0)
        replans = int((state.get("replanning") or {}).get("attempts", 0) or 0)

        budget = self.base_exploration_budget
        if task_complexity == "high":
            budget += 0.06
        elif task_complexity == "low":
            budget -= 0.07
        budget -= drift_score * 0.24
        budget -= max(0.0, 0.7 - health_score) * 0.3
        budget -= min(0.08, replans * 0.025)
        budget = clamp(budget, 0.0, 0.45)

        stabilization = bool(drift.get("drift_detected")) or health_score < 0.58
        allow_new_strategy = budget > self.exploration_threshold and not stabilization
        max_replans = int(policy.get("max_replans", 3) or 3)
        if stabilization:
            max_replans = min(max_replans, 1)
        elif health_score < 0.72:
            max_replans = min(max_replans, 2)

        control = {
            "mode": "stabilization" if stabilization else "normal",
            "exploration_budget": round(budget, 4),
            "allow_new_strategy": allow_new_strategy,
            "prefer_proven_skills": budget <= self.exploration_threshold or stabilization,
            "adaptation_rate": round(clamp(budget / max(self.base_exploration_budget, 0.01)), 4),
            "deterministic_bias": round(clamp(0.55 + drift_score * 0.35 + max(0.0, 0.75 - health_score) * 0.25), 4),
            "max_replans": max(0, max_replans),
            "max_graph_nodes": self._max_graph_nodes(policy, stabilization, health_score),
            "disable_risky_adaptation": stabilization or health_score < 0.68,
        }
        logger.info("Adaptation control built", extra={"event": "adaptation.control", "control": control})
        return control

    def allow_new_strategy(self, control: dict[str, Any]) -> bool:
        return bool(control.get("allow_new_strategy")) and float(control.get("exploration_budget", 0.0)) > self.exploration_threshold

    def filter_replan_strategies(
        self,
        strategies: list[str],
        control: dict[str, Any] | None = None,
    ) -> list[str]:
        control = control or {}
        if not strategies:
            return []
        if control.get("mode") == "stabilization":
            stable = [strategy for strategy in strategies if strategy in {"retry_same", "simplify_task"}]
            return stable[:1] or strategies[:1]
        if not self.allow_new_strategy(control):
            stable = [strategy for strategy in strategies if strategy in {"retry_same", "simplify_task", "step_back"}]
            return stable[: max(1, int(control.get("max_replans", 1) or 1))]
        return strategies[: max(1, int(control.get("max_replans", len(strategies)) or len(strategies)))]

    @staticmethod
    def _max_graph_nodes(policy: dict[str, Any], stabilization: bool, health_score: float) -> int:
        base = int(policy.get("max_graph_nodes", 6) or 6)
        if stabilization:
            return max(1, min(base, 3))
        if health_score < 0.72:
            return max(2, min(base, 4))
        return max(1, base)
