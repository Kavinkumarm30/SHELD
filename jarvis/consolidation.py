from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CognitiveCompressor:
    """Small deterministic context compressor for planner prompts."""

    def compress_world_state(self, world_state: dict[str, Any], limit: int = 1200) -> dict[str, Any]:
        environment = world_state.get("environment") or {}
        ram = environment.get("ram_usage") or {}
        compressed = {
            "active_window": environment.get("active_window"),
            "open_apps": (world_state.get("open_apps") or [])[:6],
            "known_files": (world_state.get("known_files") or [])[-6:],
            "network": environment.get("network"),
            "cpu_usage": environment.get("cpu_usage"),
            "ram_available_mb": ram.get("available_mb") if isinstance(ram, dict) else None,
            "vision": self._compress_vision(world_state.get("vision") or {}),
        }
        encoded = json.dumps(compressed, ensure_ascii=True, default=str)
        if len(encoded) <= limit:
            return compressed
        compressed["open_apps"] = compressed["open_apps"][:3]
        compressed["known_files"] = compressed["known_files"][-3:]
        return compressed

    @staticmethod
    def _compress_vision(vision: dict[str, Any]) -> dict[str, Any]:
        return {
            "active_window": vision.get("active_window"),
            "ui_hints": (vision.get("ui_hints") or [])[:5],
            "ocr_text": (vision.get("ocr_text") or [])[:5],
        }


@dataclass(slots=True)
class MemoryConsolidator:
    """Summarizes old runtime memory into compact durable observations."""

    memory: Any
    compressor: CognitiveCompressor = field(default_factory=CognitiveCompressor)

    def consolidate(self, *, keep_events: int = 120) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        events = self.memory.recent_events(limit=80)
        if events:
            summaries.append(self._summarize_events(events))

        reflections = self.memory.recent_reflections(limit=20)
        if reflections:
            summaries.append(self._summarize_reflections(reflections))

        reliability = self.memory.tool_reliability()
        if reliability:
            summaries.append(self._summarize_tools(reliability))

        stored: list[dict[str, Any]] = []
        for summary in summaries:
            stored.append(self.memory.record_consolidation(**summary))
        self.memory.prune_runtime_events(keep=keep_events)
        logger.info("Memory consolidated", extra={"event": "memory.consolidated", "summaries": stored})
        return stored

    def compressed_context(self, goal: str, limit: int = 1800) -> str:
        return self.memory.compressed_context_for_prompt(goal=goal, limit=limit)

    @staticmethod
    def _summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
        event_counts = Counter(str(row.get("event", "")) for row in events)
        tool_counts: Counter[str] = Counter()
        failures = 0
        for row in events:
            payload = MemoryConsolidator._loads(row.get("payload_json"))
            tool = payload.get("tool") or payload.get("node", {}).get("tool")
            if tool:
                tool_counts[str(tool)] += 1
            if payload.get("status") == "failed" or payload.get("ok") is False:
                failures += 1
        summary = (
            f"Recent runtime events: {dict(event_counts.most_common(5))}; "
            f"top tools: {dict(tool_counts.most_common(5))}; failures={failures}."
        )
        confidence = 1.0 - min(0.5, failures / max(1, len(events)))
        return {
            "kind": "events",
            "key": "recent_runtime",
            "summary": summary,
            "confidence": round(confidence, 3),
            "source_count": len(events),
        }

    @staticmethod
    def _summarize_reflections(reflections: list[dict[str, Any]]) -> dict[str, Any]:
        lessons: list[str] = []
        failures: list[str] = []
        for row in reflections:
            reflection = MemoryConsolidator._loads(row.get("reflection_json"))
            lessons.extend(str(item) for item in reflection.get("lessons", [])[:2])
            failures.extend(str(item) for item in reflection.get("failures", [])[:1])
        summary = "; ".join([*lessons[:8], *failures[:4]]) or "Recent reflections recorded no major lessons."
        return {
            "kind": "reflections",
            "key": "recent_lessons",
            "summary": summary[:900],
            "confidence": 0.82,
            "source_count": len(reflections),
        }

    @staticmethod
    def _summarize_tools(reliability: dict[str, dict[str, Any]]) -> dict[str, Any]:
        parts = []
        for tool, stats in sorted(reliability.items()):
            parts.append(f"{tool}: success_rate={float(stats.get('success_rate', 0.0)):.2f}")
        return {
            "kind": "tools",
            "key": "tool_reliability",
            "summary": "; ".join(parts)[:900],
            "confidence": 0.9,
            "source_count": len(reliability),
        }

    @staticmethod
    def _loads(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if not value:
            return {}
        try:
            data = json.loads(str(value))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}
