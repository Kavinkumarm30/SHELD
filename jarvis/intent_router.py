from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .memory import MemoryStore
from .schema import AssistantCommand, Intent

logger = logging.getLogger(__name__)


CODER_HINTS = re.compile(
    r"\b(code|python|function|script|debug|refactor|unit test|pytest|class|algorithm|"
    r"compile|run this|execute this|write .*program)\b",
    re.I,
)


@dataclass(slots=True)
class RoutedIntent:
    command: AssistantCommand | None
    mode: str
    source: str
    reason: str

    @property
    def use_llm(self) -> bool:
        return self.command is None


class IntentRouter:
    """Fast deterministic route for common commands before invoking Ollama."""

    def route(
        self,
        user_text: str,
        *,
        current_mode: str = "assistant",
        memory: MemoryStore | None = None,
    ) -> RoutedIntent:
        text = user_text.strip()
        normalized = self._normalize(text)
        requested_mode = self.detect_mode(normalized, current_mode)

        switch = self._mode_switch(normalized)
        if switch:
            command = AssistantCommand(
                intent=Intent.CONVERSATIONAL_RESPONSE,
                response=f"Switched to {switch} mode.",
                confidence=1.0,
            )
            return RoutedIntent(command, switch, "rule", "explicit_mode_switch")

        command = self._route_system_control(normalized)
        if command:
            return RoutedIntent(command, "assistant", "rule", "system_control")

        command = self._route_volume(normalized)
        if command:
            return RoutedIntent(command, "assistant", "rule", "volume_control")

        command = self._route_open_close(normalized, memory)
        if command:
            return RoutedIntent(command, "assistant", "rule", f"{command.intent.value}_shortcut")

        command = self._route_web_search(normalized)
        if command:
            return RoutedIntent(command, "assistant", "rule", "web_search_shortcut")

        command = self._route_files(text)
        if command:
            return RoutedIntent(command, "assistant", "rule", f"{command.intent.value}_shortcut")

        command = self._route_code_run(text)
        if command:
            return RoutedIntent(command, "coder", "rule", "explicit_python_run")

        if CODER_HINTS.search(normalized):
            return RoutedIntent(None, "coder", "llm", "coder_query")

        return RoutedIntent(None, requested_mode, "llm", "unknown_or_complex")

    @staticmethod
    def detect_mode(normalized_text: str, current_mode: str = "assistant") -> str:
        if re.search(r"\b(coder|coding|developer|programmer)\s+mode\b", normalized_text):
            return "coder"
        if re.search(r"\b(assistant|system|control)\s+mode\b", normalized_text):
            return "assistant"
        if re.search(r"\b(open|close|volume|shutdown|restart|lock|sleep|search web)\b", normalized_text):
            return "assistant"
        if CODER_HINTS.search(normalized_text):
            return "coder"
        return current_mode if current_mode in {"assistant", "coder"} else "assistant"

    @staticmethod
    def _mode_switch(normalized_text: str) -> str | None:
        match = re.search(r"\b(?:switch|change|go|set)\s+(?:to\s+)?(coder|coding|assistant|system)\s+mode\b", normalized_text)
        if not match:
            return None
        value = match.group(1)
        return "coder" if value in {"coder", "coding"} else "assistant"

    @staticmethod
    def _route_open_close(normalized_text: str, memory: MemoryStore | None) -> AssistantCommand | None:
        match = re.fullmatch(r"(?:please\s+)?(?:open|launch|start)\s+(?:the\s+)?(.+)", normalized_text)
        if match:
            app = IntentRouter._resolve_app_phrase(match.group(1), memory)
            if app:
                return AssistantCommand(
                    intent=Intent.OPEN_APP,
                    app=app,
                    response=f"Opening {app}.",
                    confidence=0.98,
                )

        match = re.fullmatch(r"(?:please\s+)?(?:close|quit|exit)\s+(?:the\s+)?(.+)", normalized_text)
        if match:
            app = IntentRouter._resolve_app_phrase(match.group(1), memory)
            if app:
                return AssistantCommand(
                    intent=Intent.CLOSE_APP,
                    app=app,
                    response=f"Closing {app}.",
                    confidence=0.98,
                )
        return None

    @staticmethod
    def _route_web_search(normalized_text: str) -> AssistantCommand | None:
        patterns = [
            r"(?:search|google|look up)\s+(?:the\s+web\s+)?(?:for\s+)?(.+)",
            r"web\s+search\s+(.+)",
        ]
        for pattern in patterns:
            match = re.fullmatch(pattern, normalized_text)
            if match:
                query = match.group(1).strip()
                if query and not query.startswith(("file ", "files ")):
                    return AssistantCommand(
                        intent=Intent.WEB_SEARCH,
                        query=query,
                        response=f"Searching the web for {query}.",
                        confidence=0.92,
                    )
        return None

    @staticmethod
    def _route_volume(normalized_text: str) -> AssistantCommand | None:
        match = re.fullmatch(r"(?:set\s+)?volume\s+(?:to\s+)?(\d{1,3})(?:\s*percent|\s*%)?", normalized_text)
        if match:
            value = max(0, min(100, int(match.group(1))))
            return AssistantCommand(
                intent=Intent.VOLUME_CONTROL,
                action="set",
                value=value,
                response=f"Setting volume to {value} percent.",
                confidence=0.98,
            )

        if re.fullmatch(r"(?:volume\s+)?(?:up|increase volume|turn volume up)", normalized_text):
            return AssistantCommand(intent=Intent.VOLUME_CONTROL, action="up", response="Turning volume up.", confidence=0.98)
        if re.fullmatch(r"(?:volume\s+)?(?:down|decrease volume|turn volume down)", normalized_text):
            return AssistantCommand(intent=Intent.VOLUME_CONTROL, action="down", response="Turning volume down.", confidence=0.98)
        if re.fullmatch(r"(?:mute|mute volume|volume mute)", normalized_text):
            return AssistantCommand(intent=Intent.VOLUME_CONTROL, action="mute", response="Muting volume.", confidence=0.98)
        if re.fullmatch(r"(?:unmute|unmute volume|volume unmute)", normalized_text):
            return AssistantCommand(intent=Intent.VOLUME_CONTROL, action="unmute", response="Unmuting volume.", confidence=0.98)
        return None

    @staticmethod
    def _route_system_control(normalized_text: str) -> AssistantCommand | None:
        action_map = {
            "shutdown": "shutdown",
            "shut down": "shutdown",
            "restart": "restart",
            "reboot": "restart",
            "lock": "lock",
            "lock computer": "lock",
            "lock workstation": "lock",
            "sleep": "sleep",
            "sleep computer": "sleep",
        }
        value = action_map.get(normalized_text)
        if not value:
            return None
        return AssistantCommand(
            intent=Intent.SYSTEM_CONTROL,
            action=value,
            response=f"Preparing to {value} the system.",
            confidence=0.99,
        )

    @staticmethod
    def _route_files(text: str) -> AssistantCommand | None:
        stripped = text.strip()
        lowered = stripped.lower()

        match = re.fullmatch(r"(?:find|locate|search for)\s+(.+?)(?:\s+in\s+(.+))?", stripped, re.I)
        if match and not lowered.startswith(("search the web", "search web", "google")):
            query = match.group(1).strip().strip('"')
            path = IntentRouter._clean_path(match.group(2)) if match.group(2) else None
            return AssistantCommand(
                intent=Intent.FILE_SEARCH,
                query=query,
                path=path,
                response=f"Searching files for {query}.",
                confidence=0.86,
            )

        match = re.fullmatch(r"copy\s+(.+?)\s+to\s+(.+)", stripped, re.I)
        if match:
            return AssistantCommand(
                intent=Intent.FILE_COPY,
                path=IntentRouter._clean_path(match.group(1)),
                destination=IntentRouter._clean_path(match.group(2)),
                response="Copying the requested item.",
                confidence=0.84,
            )

        match = re.fullmatch(r"move\s+(.+?)\s+to\s+(.+)", stripped, re.I)
        if match:
            return AssistantCommand(
                intent=Intent.FILE_MOVE,
                path=IntentRouter._clean_path(match.group(1)),
                destination=IntentRouter._clean_path(match.group(2)),
                response="Moving the requested item.",
                confidence=0.84,
            )

        match = re.fullmatch(r"delete\s+(.+)", stripped, re.I)
        if match:
            path = IntentRouter._clean_path(match.group(1))
            return AssistantCommand(
                intent=Intent.FILE_DELETE,
                path=path,
                response=f"Preparing to delete {Path(path).name or path}.",
                confidence=0.82,
            )
        return None

    @staticmethod
    def _route_code_run(text: str) -> AssistantCommand | None:
        match = re.fullmatch(r"(?:run|execute)\s+(?:this\s+)?python\s+code\s*:?\s*(.+)", text.strip(), re.I | re.S)
        if not match:
            return None
        code = match.group(1).strip()
        if not code:
            return None
        return AssistantCommand(
            intent=Intent.CODE_RUN,
            language="python",
            code=code,
            response="Running Python code in the sandbox.",
            confidence=0.9,
        )

    @staticmethod
    def _resolve_app_phrase(phrase: str, memory: MemoryStore | None) -> str | None:
        cleaned = re.sub(r"\b(app|application|program|please)\b", "", phrase).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if cleaned in {"last app", "previous app", "that app"} and memory:
            return memory.last_app()
        return cleaned or None

    @staticmethod
    def _clean_path(value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip().strip('"').strip("'")

    @staticmethod
    def _normalize(text: str) -> str:
        normalized = text.strip().lower()
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized
