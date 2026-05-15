from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .execution_graph import ExecutionGraph
from .trust_engine import TrustValidation

logger = logging.getLogger(__name__)

RULES = [
    "max_replans_per_task",
    "max_policy_updates_per_hour",
    "max_skill_creation_rate",
    "max_graph_complexity",
    "min_execution_trust",
    "stabilization_mode_limits",
]


@dataclass(slots=True)
class GovernanceDecision:
    allowed: bool
    violations: list[str] = field(default_factory=list)
    controls: dict[str, Any] = field(default_factory=dict)
    rules_checked: list[str] = field(default_factory=lambda: list(RULES))

    def safe_dump(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "violations": list(self.violations),
            "controls": dict(self.controls),
            "rules_checked": list(self.rules_checked),
        }


@dataclass(slots=True)
class GovernanceRulesEngine:
    """Enforces bounded autonomy and runtime stability limits."""

    max_replans_per_task: int = 3
    max_policy_updates_per_hour: int = 12
    max_skill_creation_rate: int = 6
    max_graph_complexity: int = 8

    def evaluate(
        self,
        *,
        state: dict[str, Any] | None = None,
        graph: ExecutionGraph | None = None,
        policy: dict[str, Any] | None = None,
        trust: TrustValidation | dict[str, Any] | None = None,
        health: dict[str, Any] | None = None,
        drift: dict[str, Any] | None = None,
        adaptation: dict[str, Any] | None = None,
    ) -> GovernanceDecision:
        state = state or {}
        policy = policy or {}
        health = health or {}
        drift = drift or {}
        adaptation = adaptation or {}
        violations: list[str] = []

        replans = int((state.get("replanning") or {}).get("attempts", 0) or 0)
        max_replans = int(adaptation.get("max_replans", policy.get("max_replans", self.max_replans_per_task)) or 0)
        if replans > max_replans:
            violations.append(f"max_replans_per_task exceeded: {replans}>{max_replans}")

        if graph is not None:
            graph_complexity = len(graph.nodes) + len(graph.edges)
            limit = int(adaptation.get("max_graph_nodes", policy.get("max_graph_nodes", self.max_graph_complexity)) or 1)
            if graph_complexity > max(self.max_graph_complexity, limit + 2):
                violations.append(f"max_graph_complexity exceeded: {graph_complexity}")

        policy_updates = self._count_recent_events(state, "policy_updated")
        if policy_updates > self.max_policy_updates_per_hour:
            violations.append(f"max_policy_updates_per_hour exceeded: {policy_updates}")

        skill_creations = self._count_recent_events(state, "skill_learned")
        if skill_creations > self.max_skill_creation_rate:
            violations.append(f"max_skill_creation_rate exceeded: {skill_creations}")

        trust_allowed = self._trust_allowed(trust)
        if not trust_allowed:
            violations.append("min_execution_trust failed")

        if drift.get("drift_detected") and adaptation.get("allow_new_strategy"):
            violations.append("stabilization_mode_limits require exploration to be disabled")

        controls = {
            "deterministic_fallback": bool((health.get("controls") or {}).get("increase_deterministic_fallback"))
            or bool(drift.get("drift_detected")),
            "disable_risky_adaptation": bool(adaptation.get("disable_risky_adaptation"))
            or bool((health.get("controls") or {}).get("disable_risky_adaptation")),
            "max_replans": max_replans,
            "mode": adaptation.get("mode", "normal"),
        }
        decision = GovernanceDecision(allowed=not violations, violations=violations, controls=controls)
        logger.info("Governance evaluated", extra={"event": "governance.evaluated", "decision": decision.safe_dump()})
        return decision

    def enforce_before_execution(
        self,
        *,
        state: dict[str, Any],
        graph: ExecutionGraph,
        trust: TrustValidation | dict[str, Any],
        health: dict[str, Any],
        drift: dict[str, Any],
        adaptation: dict[str, Any],
        policy: dict[str, Any] | None = None,
    ) -> GovernanceDecision:
        return self.evaluate(
            state=state,
            graph=graph,
            policy=policy or state.get("policy") or {},
            trust=trust,
            health=health,
            drift=drift,
            adaptation=adaptation,
        )

    @staticmethod
    def _trust_allowed(trust: TrustValidation | dict[str, Any] | None) -> bool:
        if trust is None:
            return True
        if isinstance(trust, TrustValidation):
            return trust.allowed
        return bool(trust.get("allowed", True))

    @staticmethod
    def _count_recent_events(state: dict[str, Any], name: str) -> int:
        return sum(1 for event in state.get("runtime_events") or [] if event.get("event") == name)
