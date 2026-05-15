from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class HygieneReport:
    stale_events_pruned: int = 0
    policy_conflicts_removed: list[str] = field(default_factory=list)
    reflections_deduplicated: int = 0
    skills_quarantined: list[str] = field(default_factory=list)

    def safe_dump(self) -> dict[str, Any]:
        return {
            "stale_events_pruned": self.stale_events_pruned,
            "policy_conflicts_removed": list(self.policy_conflicts_removed),
            "reflections_deduplicated": self.reflections_deduplicated,
            "skills_quarantined": list(self.skills_quarantined),
        }


@dataclass(slots=True)
class CognitiveHygiene:
    """Keeps memory, policies, reflections, and unstable skills clean."""

    keep_runtime_events: int = 120
    quarantine_trust_threshold: float = 0.32
    quarantine_evidence_threshold: int = 3

    def run(
        self,
        *,
        memory: Any | None = None,
        state: dict[str, Any] | None = None,
        skills: list[dict[str, Any]] | None = None,
        policy: dict[str, Any] | None = None,
    ) -> HygieneReport:
        state = state or {}
        policy = policy or state.get("policy") or {}
        pruned = self.prune_stale_memory(memory)
        conflicts = self.clean_policy_contradictions(policy)
        deduped = self.deduplicate_reflection(state)
        quarantined = self.quarantine_unstable_skills(memory, skills or [])
        report = HygieneReport(
            stale_events_pruned=pruned,
            policy_conflicts_removed=conflicts,
            reflections_deduplicated=deduped,
            skills_quarantined=quarantined,
        )
        logger.info("Cognitive hygiene complete", extra={"event": "hygiene.complete", "hygiene": report.safe_dump()})
        return report

    def prune_stale_memory(self, memory: Any | None) -> int:
        if memory is None or not hasattr(memory, "prune_runtime_events"):
            return 0
        try:
            return int(memory.prune_runtime_events(keep=self.keep_runtime_events))
        except Exception:
            logger.debug("Runtime event pruning failed", exc_info=True)
            return 0

    @staticmethod
    def clean_policy_contradictions(policy: dict[str, Any]) -> list[str]:
        preferred = list(policy.get("preferred_tools") or [])
        deprioritized = list(policy.get("deprioritized_tools") or [])
        conflicts = sorted(set(preferred) & set(deprioritized))
        if not conflicts:
            return []
        policy["preferred_tools"] = [tool for tool in preferred if tool not in conflicts]
        policy["deprioritized_tools"] = [tool for tool in deprioritized if tool not in conflicts]
        policy.setdefault("hygiene", {})["removed_conflicts"] = conflicts
        return conflicts

    @staticmethod
    def deduplicate_reflection(state: dict[str, Any]) -> int:
        reflection = state.get("reflection")
        if not isinstance(reflection, dict):
            return 0
        removed = 0
        for key in ("successes", "failures", "lessons"):
            values = reflection.get(key)
            if not isinstance(values, list):
                continue
            seen: set[str] = set()
            unique = []
            for value in values:
                text = str(value)
                if text in seen:
                    removed += 1
                    continue
                seen.add(text)
                unique.append(value)
            reflection[key] = unique
        return removed

    def quarantine_unstable_skills(
        self,
        memory: Any | None,
        skills: list[dict[str, Any]],
    ) -> list[str]:
        if memory is None or not hasattr(memory, "update_skill_lifecycle"):
            return []
        quarantined: list[str] = []
        for skill in skills:
            evidence = int(skill.get("success_count", 0) or 0) + int(skill.get("failure_count", 0) or 0)
            trust = float(skill.get("trust_score", 0.5) or 0.5)
            if evidence < self.quarantine_evidence_threshold or trust >= self.quarantine_trust_threshold:
                continue
            name = str(skill.get("skill_name") or skill.get("signature") or "")
            if not name:
                continue
            try:
                memory.update_skill_lifecycle(
                    skill_name=name,
                    status="quarantined",
                    metadata_patch={"quarantine_reason": "low trust after repeated evidence"},
                )
                quarantined.append(name)
            except Exception:
                logger.debug("Skill quarantine failed", exc_info=True)
        return quarantined
