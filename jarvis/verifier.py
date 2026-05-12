from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .brain import BrainError, OllamaBrain
from .executor import ExecutionResult
from .planner import PlanStep

logger = logging.getLogger(__name__)


VERIFIER_SYSTEM_PROMPT = """You verify one local Jarvis agent step.
Return exactly one JSON object and no Markdown.

Judge the step on:
- correctness: does the result satisfy the step's expected outcome?
- completeness: is the step done enough to continue?
- consistency: does it align with the goal and previous observations?

Do not reward a step just because the tool returned ok=true.
If the result is a dry run, valid=true only when the expected outcome is a simulated action.
If the result shows cancellation, missing data, unsafe output, or an error, valid=false.

Return:
{"valid": true|false, "confidence": 0.0-1.0, "reason": "...", "complete": true|false}
"""


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    complete: bool = False

    def safe_dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass(slots=True)
class StepVerifier:
    brain: OllamaBrain
    retries: int = 2

    def verify_step(
        self,
        state: dict[str, Any],
        step: PlanStep,
        result: ExecutionResult,
    ) -> VerificationResult:
        prompt = self._build_prompt(state, step, result)
        last_error: Exception | None = None
        for attempt in range(1, max(1, self.retries) + 1):
            raw = self._chat(prompt)
            logger.info(
                "Verifier LLM response",
                extra={"event": "verifier.response", "attempt": attempt, "raw_response": raw[:2500]},
            )
            try:
                verification = VerificationResult.model_validate(self._loads_json_object(raw))
                logger.info(
                    "Verification result",
                    extra={
                        "event": "verifier.result",
                        "valid": verification.valid,
                        "confidence": verification.confidence,
                        "reason": verification.reason,
                    },
                )
                return verification
            except (ValidationError, ValueError) as exc:
                last_error = exc
                prompt = (
                    "Your verifier response was invalid. Return exactly this JSON shape: "
                    '{"valid": false, "confidence": 0.0, "reason": "...", "complete": false}. '
                    f"Error: {exc}\n\nOriginal verifier task:\n{prompt[:2200]}"
                )

        reason = f"Verifier could not produce valid JSON: {last_error}"
        logger.warning("Verification failed closed", extra={"event": "verifier.error", "reason": reason})
        return VerificationResult(valid=False, confidence=0.0, reason=reason, complete=False)

    def _chat(self, prompt: str) -> str:
        payload = {
            "model": self.brain.config.ollama_model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "num_ctx": self.brain.config.llm_context_tokens,
                "temperature": 0.0,
                "num_gpu": self.brain.config.llm_gpu_layers,
            },
        }
        try:
            response = requests.post(
                f"{self.brain.config.ollama_host}/api/chat",
                json=payload,
                timeout=self.brain.config.ollama_timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise BrainError("Local Ollama verifier request failed.") from exc

        try:
            content = response.json()["message"]["content"]
        except (KeyError, ValueError, TypeError) as exc:
            raise BrainError("Ollama returned an invalid verifier response.") from exc
        if not content.strip():
            raise BrainError("Ollama returned an empty verifier response.")
        return content

    def _build_prompt(
        self,
        state: dict[str, Any],
        step: PlanStep,
        result: ExecutionResult,
    ) -> str:
        compact_state = {
            "goal": state.get("goal"),
            "current_step": state.get("current_step"),
            "recent_history": (state.get("history") or [])[-4:],
            "recent_results": (state.get("results") or [])[-4:],
            "recent_errors": (state.get("errors") or [])[-4:],
            "artifacts": state.get("artifacts", {}),
        }
        actual = {
            "ok": result.ok,
            "message": result.message[:1200],
            "data": self._trim_data(result.data),
            "needs_confirmation": result.needs_confirmation,
        }
        return f"""Original goal:
{state.get("goal", "")[:600]}

Current step:
{json.dumps(step.safe_dump(), ensure_ascii=True)[:1000]}

Expected outcome:
{(step.reason or "The tool result should advance the current step and goal.")[:600]}

Actual result:
{json.dumps(actual, ensure_ascii=True)[:1600]}

Current state:
{json.dumps(compact_state, ensure_ascii=True)[:2200]}
"""

    @staticmethod
    def _trim_data(data: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(data or {}, ensure_ascii=True, default=str)
        if len(encoded) <= 1200:
            return data or {}
        return {"summary": encoded[:1200]}

    def _loads_json_object(self, text: str) -> dict[str, Any]:
        stripped = text.strip()
        candidates = [stripped]
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.I | re.S)
        if fenced:
            candidates.append(fenced.group(1).strip())
        balanced = self._extract_balanced_object(stripped)
        if balanced and balanced not in candidates:
            candidates.append(balanced)

        for candidate in candidates:
            try:
                data = json.loads(self._normalize_jsonish(candidate))
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
        raise ValueError("No verifier JSON object found")

    @staticmethod
    def _extract_balanced_object(text: str) -> str:
        start = text.find("{")
        if start == -1:
            return ""
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        return ""

    @staticmethod
    def _normalize_jsonish(text: str) -> str:
        normalized = re.sub(r",\s*([}\]])", r"\1", text.strip())
        normalized = re.sub(r"\bTrue\b", "true", normalized)
        normalized = re.sub(r"\bFalse\b", "false", normalized)
        normalized = re.sub(r"\bNone\b", "null", normalized)
        return normalized


def verify_step(
    state: dict[str, Any],
    step: PlanStep,
    result: ExecutionResult,
    verifier: StepVerifier | None = None,
) -> bool:
    """Compatibility helper matching the required function shape."""

    if verifier is None:
        logger.warning(
            "No StepVerifier supplied; falling back to execution status",
            extra={"event": "verifier.fallback"},
        )
        return bool(result.ok)
    return verifier.verify_step(state, step, result).valid
