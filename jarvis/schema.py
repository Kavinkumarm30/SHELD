from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Intent(str, Enum):
    CONVERSATIONAL_RESPONSE = "conversational_response"
    OPEN_APP = "open_app"
    CLOSE_APP = "close_app"
    FILE_SEARCH = "file_search"
    FILE_COPY = "file_copy"
    FILE_MOVE = "file_move"
    FILE_DELETE = "file_delete"
    VOLUME_CONTROL = "volume_control"
    SYSTEM_CONTROL = "system_control"
    WEB_SEARCH = "web_search"
    CODE_GENERATE = "code_generate"
    CODE_RUN = "code_run"


class AssistantCommand(BaseModel):
    """Validated, structured action plan emitted by the LLM."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    response: str = ""
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)

    app: str | None = None
    action: str | None = None
    query: str | None = None
    path: str | None = None
    paths: list[str] = Field(default_factory=list)
    destination: str | None = None
    value: int | None = None
    recursive: bool = False

    language: str = "python"
    code: str | None = None

    requires_confirmation: bool = False
    confirmed: bool = False

    @model_validator(mode="after")
    def validate_intent_payload(self) -> "AssistantCommand":
        if self.intent in {Intent.OPEN_APP, Intent.CLOSE_APP} and not self.app:
            raise ValueError(f"{self.intent.value} requires 'app'")

        if self.intent == Intent.WEB_SEARCH and not self.query:
            raise ValueError("web_search requires 'query'")

        if self.intent == Intent.FILE_SEARCH and not self.query:
            raise ValueError("file_search requires 'query'")

        if self.intent == Intent.FILE_DELETE:
            if not self.path and not self.paths:
                raise ValueError("file_delete requires 'path' or 'paths'")
            self.requires_confirmation = True

        if self.intent in {Intent.FILE_COPY, Intent.FILE_MOVE}:
            if not self.path or not self.destination:
                raise ValueError(f"{self.intent.value} requires 'path' and 'destination'")

        if self.intent == Intent.VOLUME_CONTROL:
            action = (self.action or "").lower()
            if action not in {"up", "down", "mute", "unmute", "set"}:
                raise ValueError("volume_control action must be up, down, mute, unmute, or set")
            if action == "set":
                if self.value is None:
                    raise ValueError("volume_control set requires 'value'")
                if self.value < 0 or self.value > 100:
                    raise ValueError("volume value must be between 0 and 100")

        if self.intent == Intent.SYSTEM_CONTROL:
            action = (self.action or "").lower()
            if action not in {"shutdown", "restart", "lock", "sleep"}:
                raise ValueError("system_control action must be shutdown, restart, lock, or sleep")
            if action in {"shutdown", "restart", "sleep"}:
                self.requires_confirmation = True

        if self.intent == Intent.CODE_GENERATE and not (self.code or self.response):
            raise ValueError("code_generate requires 'code' or 'response'")

        if self.intent == Intent.CODE_RUN:
            if self.language.lower() != "python":
                raise ValueError("code_run currently supports only Python")
            if not self.code:
                raise ValueError("code_run requires 'code'")
            self.requires_confirmation = True

        if self.intent == Intent.CONVERSATIONAL_RESPONSE and not self.response:
            raise ValueError("conversational_response requires 'response'")

        return self

    def public_summary(self) -> str:
        bits: list[str] = [f"intent={self.intent.value}"]
        for name in ("app", "action", "query", "path", "destination", "value"):
            value = getattr(self, name)
            if value not in (None, "", []):
                bits.append(f"{name}={value}")
        if self.paths:
            bits.append(f"paths={len(self.paths)} item(s)")
        return ", ".join(bits)

    def safe_dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


def command_from_mapping(data: dict[str, Any]) -> AssistantCommand:
    try:
        return AssistantCommand.model_validate(data)
    except ValidationError:
        raise
