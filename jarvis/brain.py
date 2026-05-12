from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import requests

from .config import AppConfig

logger = logging.getLogger(__name__)


class BrainError(RuntimeError):
    """Raised when local LLM planning fails."""


SYSTEM_PROMPT = """You are the planning brain for a local Windows assistant.
Return exactly one JSON object and no Markdown.
Never claim you executed anything. Never output shell commands for direct execution.

Allowed intents:
- conversational_response: normal conversation. Requires response.
- open_app: open an allowlisted application. Requires app. Optional action/query.
- close_app: close an allowlisted application. Requires app.
- file_search: search files under an allowed root. Requires query. Optional path.
- file_copy: copy one file/folder. Requires path and destination.
- file_move: move one file/folder. Requires path and destination.
- file_delete: delete file/folder. Requires path or paths. Must set requires_confirmation true.
- volume_control: action up/down/mute/unmute/set. For set include value 0-100.
- system_control: action shutdown/restart/lock/sleep. shutdown/restart/sleep require confirmation.
- web_search: search the web in the local default browser. Requires query.
- code_generate: generate code without running it. Include code and response.
- code_run: run Python code in the local sandbox. Requires language='python', code, and requires_confirmation true.

Schema keys:
intent, response, confidence, app, action, query, path, paths, destination,
value, recursive, language, code, requires_confirmation.

Rules:
- Do not include unknown keys.
- Do not set confirmed.
- If the request is ambiguous or unsafe, use conversational_response and ask for clarification.
- In coder mode, prefer code_generate for writing/debugging code.
- Prefer code_generate over code_run unless the user explicitly asks to run code.
- For app names use simple lowercase names such as chrome, edge, notepad, calculator, explorer, vscode, terminal, powershell.
- Use the memory context only to resolve preferences or references such as "last app"; do not invent facts.

Example:
{"intent":"open_app","app":"chrome","action":"search","query":"youtube","response":"Opening Chrome and searching for youtube.","confidence":0.86}
"""


@dataclass(slots=True)
class OllamaBrain:
    config: AppConfig

    def health_check(self) -> bool:
        try:
            response = requests.get(
                f"{self.config.ollama_host}/api/tags",
                timeout=5,
            )
            return response.ok
        except requests.RequestException:
            return False

    def plan(
        self,
        user_text: str,
        history: list[dict[str, str]] | None = None,
        memory_context: str = "",
        active_mode: str = "assistant",
    ) -> str:
        history = history or []
        context = self._context_message(memory_context, active_mode)
        payload: dict[str, Any] = {
            "model": self.config.ollama_model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "system", "content": context},
                *history[-8:],
                {"role": "user", "content": user_text},
            ],
            "options": {
                "num_ctx": self.config.llm_context_tokens,
                "temperature": self.config.llm_temperature,
                "num_gpu": self.config.llm_gpu_layers,
            },
        }
        try:
            response = requests.post(
                f"{self.config.ollama_host}/api/chat",
                json=payload,
                timeout=self.config.ollama_timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise BrainError(
                "Local Ollama request failed. Start Ollama and pull the configured model."
            ) from exc

        try:
            content = response.json()["message"]["content"]
        except (KeyError, ValueError, TypeError) as exc:
            logger.exception("Unexpected Ollama response: %s", response.text[:500])
            raise BrainError("Ollama returned an unexpected response format") from exc

        if not content.strip():
            raise BrainError("Ollama returned an empty plan")
        return content

    def repair_json(
        self,
        *,
        user_text: str,
        bad_output: str,
        parser_error: str,
        memory_context: str = "",
        active_mode: str = "assistant",
    ) -> str:
        prompt = f"""Your previous response could not be parsed as a Jarvis command.
Return exactly one corrected JSON object. No Markdown. No commentary.

Original user request:
{user_text}

Parser error:
{parser_error}

Invalid response:
{bad_output[:2500]}
"""
        return self.plan(prompt, history=[], memory_context=memory_context, active_mode=active_mode)

    def repair_execution(
        self,
        *,
        user_text: str,
        failed_command: dict[str, Any],
        error_message: str,
        memory_context: str = "",
        active_mode: str = "assistant",
    ) -> str:
        prompt = f"""A validated Jarvis command failed during execution.
Return exactly one corrected JSON command that is safe to retry once.
If there is no safe correction, return conversational_response explaining the failure.

Original user request:
{user_text}

Failed command JSON:
{failed_command}

Execution error:
{error_message}
"""
        return self.plan(prompt, history=[], memory_context=memory_context, active_mode=active_mode)

    @staticmethod
    def _context_message(memory_context: str, active_mode: str) -> str:
        trimmed_memory = memory_context.strip()[:1800] if memory_context else "No memory context yet."
        return f"Current Jarvis mode: {active_mode}\nMemory context:\n{trimmed_memory}"
