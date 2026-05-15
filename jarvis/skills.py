from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .execution_graph import ExecutionGraph, GraphNode, validate_execution_graph
from .trust_engine import TrustEngine

logger = logging.getLogger(__name__)

SENSITIVE_REUSE_TOOLS = {"download_file", "run_code", "file_copy", "file_move", "file_delete", "system_control"}
DIRECT_REUSE_TOOLS = {"open_app", "close_app", "search_file", "volume_control", "respond"}
STOPWORDS = {
    "a",
    "an",
    "and",
    "another",
    "for",
    "it",
    "me",
    "my",
    "of",
    "please",
    "the",
    "to",
}


def goal_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9_]+", text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }


@dataclass(slots=True)
class SkillLibrary:
    """Learns and retrieves compact graph templates from successful runs."""

    min_success_rate: float = 0.75
    min_confidence: float = 0.55
    dangerous_confidence: float = 0.78
    trust_engine: TrustEngine = field(default_factory=TrustEngine)

    def learn_from_run(
        self,
        memory,
        *,
        goal: str,
        graph: ExecutionGraph,
        ok: bool,
        state: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not ok:
            reused = (state or {}).get("skill_reused") or {}
            if reused.get("skill_name"):
                memory.record_skill_use(
                    reused["skill_name"],
                    False,
                    failure_pattern=self._failure_pattern(state or {}),
                )
            return None

        nodes = [node for node in graph.nodes if node.status in {"completed", "pending"}]
        if not nodes:
            return None

        signature = self.graph_signature(nodes)
        skill_name = self.skill_name(goal, signature)
        direct_reusable = all(node.tool in DIRECT_REUSE_TOOLS for node in nodes)
        graph_template = {
            "goal": goal,
            "subgoals": getattr(graph, "subgoals", []),
            "nodes": [self._template_node(node) for node in nodes],
            "edges": [edge for edge in graph.edges if self._edge_has_nodes(edge, nodes)],
        }
        skill = memory.upsert_skill(
            skill_name=skill_name,
            goal_pattern=self.goal_pattern(goal),
            signature=signature,
            graph=graph_template,
            success=True,
            metadata={
                "direct_reusable": direct_reusable,
                "tools": [node.tool for node in nodes],
                "sensitive_tools": [node.tool for node in nodes if node.tool in SENSITIVE_REUSE_TOOLS],
                "lifecycle": "candidate",
            },
        )
        reused = (state or {}).get("skill_reused") or {}
        if reused.get("skill_name"):
            memory.record_skill_use(reused["skill_name"], True)
        self.promote_skills(memory, [skill])
        logger.info("Skill learned or updated", extra={"event": "skill.learned", "skill": skill})
        return skill

    def retrieve(self, memory, goal: str, limit: int = 3) -> list[dict[str, Any]]:
        self.decay_skills(memory)
        candidates = memory.all_skills(limit=50)
        query_tokens = goal_tokens(goal)
        scored: list[dict[str, Any]] = []
        for skill in candidates:
            if not self._is_retrievable(skill):
                continue
            skill_tokens = goal_tokens(f"{skill.get('skill_name', '')} {skill.get('goal_pattern', '')}")
            overlap = len(query_tokens & skill_tokens)
            union = max(1, len(query_tokens | skill_tokens))
            lexical = overlap / union
            success_rate = float(skill.get("success_rate", 0.0))
            confidence = float(skill.get("confidence", 0.5))
            trust_score = self.trust_engine.score_skill(skill)
            decay_penalty = float(skill.get("decay_score", 0.0)) * 0.22
            usage_bonus = min(0.12, 0.03 * int(skill.get("usage_count", 0)))
            score = (0.5 * lexical) + (0.2 * success_rate) + (0.18 * confidence) + (0.18 * trust_score) + usage_bonus
            score -= decay_penalty
            if query_tokens and query_tokens.issubset(skill_tokens):
                score += 0.2
            if query_tokens and not overlap:
                score *= 0.55
            enriched = dict(skill)
            enriched["match_score"] = round(score, 4)
            enriched["trust_score"] = round(trust_score, 4)
            scored.append(enriched)
        scored.sort(key=lambda item: (item["match_score"], item.get("trust_score", 0.0)), reverse=True)
        return [item for item in scored[:limit] if item["match_score"] > 0.18]

    def best_direct_skill(
        self,
        matches: list[dict[str, Any]],
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not matches:
            return None
        policy = policy or {}
        if not policy.get("prefer_skill_reuse", True):
            return None
        threshold = float(policy.get("direct_skill_threshold", 0.82))
        for skill in matches:
            metadata = skill.get("metadata") or {}
            sensitive_tools = metadata.get("sensitive_tools") or []
            min_confidence = self.dangerous_confidence if sensitive_tools else self.min_confidence
            if (
                skill.get("match_score", 0.0) >= threshold
                and skill.get("success_rate", 0.0) >= self.min_success_rate
                and skill.get("confidence", 0.0) >= min_confidence
                and self.trust_engine.score_skill(skill) >= self.trust_engine.min_skill_trust
                and metadata.get("direct_reusable")
                and self._is_retrievable(skill)
            ):
                return skill
        return None

    def graph_from_skill(self, skill: dict[str, Any], goal: str) -> ExecutionGraph:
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
        graph = ExecutionGraph(
            goal=goal,
            subgoals=[str(item) for item in graph_data.get("subgoals", [])],
            nodes=nodes,
            edges=edges,
        )
        return validate_execution_graph(graph)

    def promote_skills(self, memory, skills: list[dict[str, Any]] | None = None) -> list[str]:
        promoted: list[str] = []
        for skill in skills or memory.all_skills(limit=50):
            evidence = int(skill.get("success_count", 0) or 0) + int(skill.get("failure_count", 0) or 0)
            trust = self.trust_engine.score_skill(skill)
            if (
                evidence >= 5
                and float(skill.get("success_rate", 0.0) or 0.0) >= 0.85
                and float(skill.get("confidence", 0.0) or 0.0) >= 0.72
                and trust >= 0.78
                and skill.get("status") != "promoted"
            ):
                memory.update_skill_lifecycle(
                    signature=skill.get("signature"),
                    status="promoted",
                    trust_score=trust,
                    metadata_patch={"lifecycle": "promoted"},
                )
                promoted.append(str(skill.get("skill_name") or skill.get("signature")))
        return promoted

    def decay_skills(self, memory, *, now: datetime | None = None) -> list[str]:
        now = now or datetime.now(timezone.utc)
        decayed: list[str] = []
        for skill in memory.all_skills(limit=80):
            if str(skill.get("status") or "active") in {"retired", "merged"}:
                continue
            decay_score = self._decay_score(skill, now)
            trust = self.trust_engine.score_skill({**skill, "decay_score": decay_score})
            status = str(skill.get("status") or "active")
            if decay_score >= 0.82 and int(skill.get("usage_count", 0) or 0) == 0:
                status = "retired"
            elif trust < 0.36 and self._evidence_count(skill) >= 3:
                status = "quarantined"
            if round(decay_score, 4) != round(float(skill.get("decay_score", 0.0) or 0.0), 4) or status != skill.get("status"):
                memory.update_skill_lifecycle(
                    signature=skill.get("signature"),
                    decay_score=decay_score,
                    trust_score=trust,
                    status=status,
                    metadata_patch={"lifecycle": status},
                )
                decayed.append(str(skill.get("skill_name") or skill.get("signature")))
        return decayed

    def retire_skills(self, memory, *, min_trust: float = 0.28) -> list[str]:
        retired: list[str] = []
        for skill in memory.all_skills(limit=80):
            if self._evidence_count(skill) < 4:
                continue
            trust = self.trust_engine.score_skill(skill)
            if trust < min_trust:
                memory.update_skill_lifecycle(
                    signature=skill.get("signature"),
                    status="retired",
                    trust_score=trust,
                    metadata_patch={"retirement_reason": "low trust after repeated outcomes"},
                )
                retired.append(str(skill.get("skill_name") or skill.get("signature")))
        return retired

    def merge_skills(
        self,
        memory,
        *,
        source_signature: str,
        target_signature: str,
    ) -> dict[str, Any] | None:
        merged = memory.merge_skills(source_signature=source_signature, target_signature=target_signature)
        if merged:
            logger.info(
                "Skills merged",
                extra={"event": "skill.merged", "source": source_signature, "target": target_signature},
            )
        return merged

    @staticmethod
    def graph_signature(nodes: list[GraphNode]) -> str:
        return "->".join(node.tool for node in nodes)

    @staticmethod
    def goal_pattern(goal: str) -> str:
        tokens = sorted(goal_tokens(goal))
        return " ".join(tokens[:12]) or goal[:80].lower()

    @staticmethod
    def skill_name(goal: str, signature: str) -> str:
        tokens = list(goal_tokens(goal))[:4]
        prefix = "_".join(tokens) if tokens else "workflow"
        tools = signature.replace("->", "_")
        return re.sub(r"[^a-z0-9_]+", "_", f"{prefix}_{tools}")[:80].strip("_")

    @staticmethod
    def _template_node(node: GraphNode) -> dict[str, Any]:
        payload = node.safe_dump()
        payload["status"] = "pending"
        payload["attempts"] = 0
        payload["result"] = ""
        return payload

    @staticmethod
    def _edge_has_nodes(edge: list[str], nodes: list[GraphNode]) -> bool:
        ids = {node.id for node in nodes}
        return len(edge) == 2 and edge[0] in ids and edge[1] in ids

    @staticmethod
    def _is_retrievable(skill: dict[str, Any]) -> bool:
        return str(skill.get("status") or "active") in {"active", "promoted"}

    @staticmethod
    def _evidence_count(skill: dict[str, Any]) -> int:
        return int(skill.get("success_count", 0) or 0) + int(skill.get("failure_count", 0) or 0)

    @staticmethod
    def _decay_score(skill: dict[str, Any], now: datetime) -> float:
        timestamp = (
            SkillLibrary._parse_timestamp(skill.get("last_used_at"))
            or SkillLibrary._parse_timestamp(skill.get("updated_at"))
            or SkillLibrary._parse_timestamp(skill.get("created_at"))
        )
        if timestamp is None:
            return float(skill.get("decay_score", 0.0) or 0.0)
        age_days = max(0.0, (now - timestamp).total_seconds() / 86400.0)
        usage_count = int(skill.get("usage_count", 0) or 0)
        half_life_days = 21.0 + min(45.0, usage_count * 7.0)
        return round(min(0.95, age_days / (age_days + half_life_days)), 4)

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if not value:
            return None
        text = str(value).replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            try:
                parsed = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _failure_pattern(state: dict[str, Any]) -> str:
        errors = state.get("errors") or []
        if errors:
            latest = errors[-1]
            return f"{latest.get('tool', 'unknown')}: {latest.get('verification_reason') or latest.get('message') or 'failed'}"
        results = state.get("results") or []
        if results:
            latest = results[-1]
            return f"{latest.get('tool', 'unknown')}: {latest.get('message') or 'failed'}"
        return "skill reuse failed"
