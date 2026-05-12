from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from .schema import AssistantCommand, command_from_mapping

logger = logging.getLogger(__name__)


class ParserError(ValueError):
    """Raised when LLM output cannot be converted into a safe command."""


RepairCallback = Callable[[str, "ParserError", int], str]


class CommandParser:
    """Extract and validate one JSON command from LLM output."""

    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max(1, max_retries)

    def parse(self, raw_output: str) -> AssistantCommand:
        data = self._loads_json_object(raw_output)
        try:
            command = command_from_mapping(data)
        except ValidationError as exc:
            raise ParserError(f"Invalid command schema: {exc}") from exc

        # The LLM is never trusted to confirm dangerous actions.
        command.confirmed = False
        if command.requires_confirmation:
            logger.info("Command requires human confirmation: %s", command.public_summary())
        return command

    def parse_with_recovery(
        self,
        raw_output: str,
        repair_callback: RepairCallback | None = None,
    ) -> AssistantCommand:
        """Parse command JSON, optionally asking the LLM to repair invalid output."""

        candidate = raw_output
        last_error: ParserError | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                command = self.parse(candidate)
                logger.info(
                    "Parsed structured command",
                    extra={"event": "parser.parse_ok", "attempt": attempt, "intent": command.intent.value},
                )
                return command
            except ParserError as exc:
                last_error = exc
                logger.warning(
                    "Parser attempt failed",
                    extra={"event": "parser.parse_failed", "attempt": attempt, "error": str(exc)},
                )
                if repair_callback is None or attempt >= self.max_retries:
                    break
                candidate = repair_callback(candidate, exc, attempt)

        raise last_error or ParserError("Unable to parse LLM response")

    def _loads_json_object(self, raw_output: str) -> dict[str, Any]:
        if not raw_output or not raw_output.strip():
            raise ParserError("LLM returned an empty response")

        last_json_error: json.JSONDecodeError | None = None
        for candidate in self._json_candidates(raw_output.strip()):
            for normalized in (candidate, self._normalize_jsonish(candidate)):
                try:
                    data = json.loads(normalized)
                except json.JSONDecodeError as exc:
                    last_json_error = exc
                    continue
                if not isinstance(data, dict):
                    raise ParserError("LLM JSON response must be an object")
                return data

        detail = f": {last_json_error}" if last_json_error else ""
        raise ParserError(f"No valid JSON object found in LLM response{detail}")

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.I)
        return match.group(1).strip() if match else text

    def _json_candidates(self, text: str) -> list[str]:
        candidates: list[str] = []
        self._append_unique(candidates, text)
        self._append_unique(candidates, self._strip_code_fence(text))

        for match in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.I):
            self._append_unique(candidates, match.group(1).strip())

        try:
            self._append_unique(candidates, self._extract_balanced_object(text))
        except ParserError:
            pass

        # Regex fallback for messy responses. This is intentionally last because
        # balanced extraction is safer for nested JSON and code strings.
        for match in re.finditer(r"\{[\s\S]*?\}", text):
            self._append_unique(candidates, match.group(0).strip())

        return [candidate for candidate in candidates if candidate]

    @staticmethod
    def _append_unique(values: list[str], value: str) -> None:
        if value and value not in values:
            values.append(value)

    @staticmethod
    def _normalize_jsonish(text: str) -> str:
        normalized = text.strip()
        normalized = re.sub(r",\s*([}\]])", r"\1", normalized)
        normalized = re.sub(r"\bTrue\b", "true", normalized)
        normalized = re.sub(r"\bFalse\b", "false", normalized)
        normalized = re.sub(r"\bNone\b", "null", normalized)
        return normalized

    @staticmethod
    def _extract_balanced_object(text: str) -> str:
        start = text.find("{")
        if start == -1:
            raise ParserError("No JSON object found in LLM response")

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

        raise ParserError("JSON object was not balanced")
