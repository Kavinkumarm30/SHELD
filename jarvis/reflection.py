from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import requests

from .brain import BrainError, OllamaBrain

logger = logging.getLogger(__name__)

REFLECTION_SYSTEM_PROMPT = """You are Jarvis's reflection module.
Summarize the completed agent run as compact JSON.
Return exactly:
{"successes": ["..."], "failures": ["..."], "lessons": ["..."]}
No Markdown.
"""


@dataclass(slots=True)
class ReflectionEngine:
    brain: OllamaBrain | None = None

    def reflect(self, state: dict[str, Any], final_response: str) -> dict[str, list[str]]:
        if self.brain is None:
            return self._deterministic_reflection(state, final_response)
        prompt = f"""Goal: {state.get("goal", "")[:500]}
Final response: {final_response[:800]}
Results: {json.dumps((state.get("results") or [])[-6:], ensure_ascii=True, default=str)[:1800]}
Errors: {json.dumps((state.get("errors") or [])[-6:], ensure_ascii=True, default=str)[:1800]}
Strategies: {json.dumps(state.get("replanning", {}), ensure_ascii=True, default=str)[:600]}
"""
        try:
            raw = self._chat(prompt)
            data = json.loads(raw)
            return {
                "successes": [str(item) for item in data.get("successes", [])][:6],
                "failures": [str(item) for item in data.get("failures", [])][:6],
                "lessons": [str(item) for item in data.get("lessons", [])][:6],
            }
        except Exception as exc:
            logger.warning("Reflection LLM failed; using deterministic reflection", extra={"event": "reflection.error", "error": str(exc)})
            return self._deterministic_reflection(state, final_response)

    def _chat(self, prompt: str) -> str:
        if self.brain is None:
            raise BrainError("Reflection brain is not configured")
        payload = {
            "model": self.brain.config.ollama_model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "num_ctx": self.brain.config.llm_context_tokens,
                "temperature": 0.1,
                "num_gpu": self.brain.config.llm_gpu_layers,
            },
        }
        response = requests.post(
            f"{self.brain.config.ollama_host}/api/chat",
            json=payload,
            timeout=self.brain.config.ollama_timeout_seconds,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    @staticmethod
    def _deterministic_reflection(state: dict[str, Any], final_response: str) -> dict[str, list[str]]:
        results = state.get("results") or []
        errors = state.get("errors") or []
        successes = [
            f"{item.get('tool')} succeeded"
            for item in results
            if item.get("ok") and item.get("verified")
        ][:6]
        failures = [
            f"{item.get('tool')}: {item.get('verification_reason') or item.get('message')}"
            for item in errors
        ][:6]
        lessons: list[str] = []
        strategies = state.get("replanning", {}).get("strategies_used", [])
        if strategies:
            lessons.append(f"Replanning strategies used: {', '.join(str(item) for item in strategies)}")
        if failures:
            lessons.append("Prefer tools and inputs that passed deterministic verification.")
        if not lessons:
            lessons.append(final_response[:200] or "Task completed without recorded errors.")
        return {"successes": successes, "failures": failures, "lessons": lessons}
