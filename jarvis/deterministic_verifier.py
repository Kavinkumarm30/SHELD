from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .executor import ExecutionResult
from .planner import PlanStep

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DeterministicVerificationResult:
    decided: bool
    valid: bool
    confidence: float
    reason: str
    checks: dict[str, Any] = field(default_factory=dict)

    def safe_dump(self) -> dict[str, Any]:
        return {
            "decided": self.decided,
            "valid": self.valid,
            "confidence": self.confidence,
            "reason": self.reason,
            "checks": self.checks,
        }


class DeterministicVerifier:
    """Fast deterministic checks that run before LLM verification."""

    def file_exists(self, path: str | Path) -> bool:
        return Path(path).expanduser().resolve(strict=False).exists()

    def process_running(self, name: str, environment: dict[str, Any] | None = None) -> bool:
        needle = self._normalize_name(name)
        processes = (environment or {}).get("running_processes") or []
        for process in processes:
            if needle in self._normalize_name(str(process)):
                return True
        return False

    def valid_json(self, data: Any) -> bool:
        if isinstance(data, (dict, list)):
            return True
        if isinstance(data, str):
            try:
                json.loads(data)
                return True
            except json.JSONDecodeError:
                return False
        return False

    def command_succeeded(self, output: ExecutionResult | dict[str, Any] | str) -> bool:
        if isinstance(output, ExecutionResult):
            if output.needs_confirmation:
                return False
            return bool(output.ok)
        if isinstance(output, dict):
            return bool(output.get("ok") or output.get("success"))
        return "error" not in output.lower() and "failed" not in output.lower()

    def app_window_exists(self, name: str, environment: dict[str, Any] | None = None) -> bool:
        needle = name.lower().strip()
        windows = (environment or {}).get("open_windows") or []
        active = (environment or {}).get("active_window")
        for title in [*(windows or []), active or ""]:
            if needle and needle in str(title).lower():
                return True
        return False

    def verify_step(
        self,
        state: dict[str, Any],
        step: PlanStep,
        result: ExecutionResult,
        environment: dict[str, Any] | None = None,
    ) -> DeterministicVerificationResult:
        checks: dict[str, Any] = {"execution_ok": result.ok, "tool": step.tool}
        if result.needs_confirmation:
            return self._decided(False, "Tool is waiting for confirmation.", checks)
        if not self.command_succeeded(result):
            return self._decided(False, result.message or "Tool execution failed.", checks)

        tool = step.tool
        data = result.data or {}
        tool_input = step.input or {}

        if tool == "download_file":
            destination = data.get("destination") or tool_input.get("destination") or tool_input.get("path")
            if destination:
                exists = self.file_exists(str(destination))
                checks["file_exists"] = exists
                if exists:
                    return self._decided(True, f"Downloaded file exists: {destination}", checks)
                if "Dry run:" in result.message:
                    return self._decided(True, "Dry-run download was simulated successfully.", checks, 0.7)
                return self._decided(False, f"Expected downloaded file was not found: {destination}", checks)

        if tool in {"file_copy", "file_move"}:
            destination = data.get("destination") or tool_input.get("destination")
            if destination:
                exists = self.file_exists(str(destination))
                checks["destination_exists"] = exists
                if exists or "Dry run:" in result.message:
                    return self._decided(True, "File operation destination validated.", checks)
                return self._decided(False, f"Destination does not exist: {destination}", checks)

        if tool == "search_file":
            matches = data.get("matches", [])
            checks["match_count"] = len(matches) if isinstance(matches, list) else 0
            return self._decided(True, "File search completed deterministically.", checks, 0.85)

        if tool == "open_app":
            app = str(tool_input.get("app") or "")
            process_ok = self.process_running(app, environment)
            window_ok = self.app_window_exists(app, environment)
            checks.update({"process_running": process_ok, "app_window_exists": window_ok})
            if process_ok or window_ok or "Dry run:" in result.message:
                return self._decided(True, f"Application launch verified for {app}.", checks)
            return DeterministicVerificationResult(False, False, 0.2, "App launch needs LLM/window fallback.", checks)

        if tool == "close_app":
            app = str(tool_input.get("app") or "")
            process_ok = self.process_running(app, environment)
            checks["process_running_after_close"] = process_ok
            if "Dry run:" in result.message or not process_ok:
                return self._decided(True, f"Application close verified for {app}.", checks)
            return self._decided(False, f"Process still appears to be running: {app}", checks)

        if tool == "run_code":
            stdout_present = bool(data.get("stdout") or "Sandbox output:" in result.message)
            checks["stdout_present"] = stdout_present
            if result.ok:
                return self._decided(True, "Sandbox execution completed successfully.", checks, 0.8)

        if tool == "web_search":
            url = data.get("url")
            checks["url_present"] = bool(url)
            if url:
                return self._decided(True, "Web search URL was generated.", checks, 0.75)

        if tool == "respond":
            return DeterministicVerificationResult(
                False,
                False,
                0.0,
                "Conversational responses require semantic verification.",
                checks,
            )

        if tool in {"volume_control", "system_control"}:
            return self._decided(True, "Tool returned success and has no stronger deterministic check.", checks, 0.7)

        return DeterministicVerificationResult(False, False, 0.0, "No deterministic decision available.", checks)

    @staticmethod
    def _normalize_name(name: str) -> str:
        return name.lower().replace(".exe", "").replace(" ", "")

    @staticmethod
    def _decided(
        valid: bool,
        reason: str,
        checks: dict[str, Any],
        confidence: float = 0.95,
    ) -> DeterministicVerificationResult:
        return DeterministicVerificationResult(True, valid, confidence, reason, checks)
