from __future__ import annotations

import fnmatch
import logging
import os
import re
import shutil
import subprocess
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus, unquote, urlparse

import requests

from .config import AppConfig
from .sandbox import CodeSandbox
from .schema import AssistantCommand, Intent

logger = logging.getLogger(__name__)


APP_MAP: dict[str, list[str]] = {
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "chrome": ["chrome.exe"],
    "cmd": ["cmd.exe"],
    "commandprompt": ["cmd.exe"],
    "discord": ["Discord.exe"],
    "edge": ["msedge.exe"],
    "excel": ["excel.exe"],
    "explorer": ["explorer.exe"],
    "fileexplorer": ["explorer.exe"],
    "firefox": ["firefox.exe"],
    "notepad": ["notepad.exe"],
    "onenote": ["onenote.exe"],
    "outlook": ["outlook.exe"],
    "paint": ["mspaint.exe"],
    "powershell": ["powershell.exe"],
    "spotify": ["spotify.exe"],
    "terminal": ["wt.exe"],
    "word": ["winword.exe"],
    "vscode": ["code"],
    "code": ["code"],
}

APP_COMMANDS = APP_MAP

ToolBuilder = Callable[[dict[str, Any]], AssistantCommand]


DEFAULT_TOOL_METADATA: dict[str, dict[str, Any]] = {
    "open_app": {"risk": "low", "speed": "fast", "success_rate": 0.85},
    "close_app": {"risk": "medium", "speed": "fast", "success_rate": 0.8},
    "run_code": {"risk": "medium", "speed": "slow", "success_rate": 0.72},
    "search_file": {"risk": "low", "speed": "fast", "success_rate": 0.9},
    "web_search": {"risk": "low", "speed": "fast", "success_rate": 0.78},
    "download_file": {"risk": "medium", "speed": "medium", "success_rate": 0.7},
    "file_copy": {"risk": "medium", "speed": "medium", "success_rate": 0.82},
    "file_move": {"risk": "medium", "speed": "medium", "success_rate": 0.76},
    "file_delete": {"risk": "high", "speed": "fast", "success_rate": 0.65},
    "volume_control": {"risk": "low", "speed": "fast", "success_rate": 0.88},
    "system_control": {"risk": "high", "speed": "fast", "success_rate": 0.7},
    "respond": {"risk": "low", "speed": "fast", "success_rate": 0.95},
}


@dataclass(slots=True)
class ExecutionResult:
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    needs_confirmation: bool = False


@dataclass(frozen=True, slots=True)
class AppResolution:
    command: list[str]
    known: bool
    display_name: str


class ToolError(ValueError):
    """Raised when an agent tool call is invalid or unsafe."""


def _string_input(tool_input: dict[str, Any], *names: str) -> str | None:
    for name in names:
        value = tool_input.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def open_app(tool_input: dict[str, Any]) -> AssistantCommand:
    app = _string_input(tool_input, "app", "name", "query")
    if not app:
        raise ToolError("open_app requires an app")
    return AssistantCommand(intent=Intent.OPEN_APP, app=app, response=f"Opening {app}.")


def close_app(tool_input: dict[str, Any]) -> AssistantCommand:
    app = _string_input(tool_input, "app", "name", "query")
    if not app:
        raise ToolError("close_app requires an app")
    return AssistantCommand(intent=Intent.CLOSE_APP, app=app, response=f"Closing {app}.")


def run_code(tool_input: dict[str, Any]) -> AssistantCommand:
    code = _string_input(tool_input, "code", "query")
    if not code:
        raise ToolError("run_code requires code")
    return AssistantCommand(
        intent=Intent.CODE_RUN,
        language=str(tool_input.get("language") or "python"),
        code=code,
        response="Running code in the sandbox.",
    )


def search_file(tool_input: dict[str, Any]) -> AssistantCommand:
    query = _string_input(tool_input, "query", "name", "path")
    if not query:
        raise ToolError("search_file requires a query")
    return AssistantCommand(
        intent=Intent.FILE_SEARCH,
        query=query,
        path=_string_input(tool_input, "root", "directory", "search_path"),
        response=f"Searching files for {query}.",
    )


def web_search(tool_input: dict[str, Any]) -> AssistantCommand:
    query = _string_input(tool_input, "query", "url", "input")
    if not query:
        raise ToolError("web_search requires a query")
    return AssistantCommand(intent=Intent.WEB_SEARCH, query=query, response=f"Searching the web for {query}.")


def file_copy(tool_input: dict[str, Any]) -> AssistantCommand:
    path = _string_input(tool_input, "path", "source")
    destination = _string_input(tool_input, "destination", "target")
    if not path or not destination:
        raise ToolError("file_copy requires path and destination")
    return AssistantCommand(intent=Intent.FILE_COPY, path=path, destination=destination)


def file_move(tool_input: dict[str, Any]) -> AssistantCommand:
    path = _string_input(tool_input, "path", "source")
    destination = _string_input(tool_input, "destination", "target")
    if not path or not destination:
        raise ToolError("file_move requires path and destination")
    return AssistantCommand(intent=Intent.FILE_MOVE, path=path, destination=destination)


def file_delete(tool_input: dict[str, Any]) -> AssistantCommand:
    path = _string_input(tool_input, "path", "target")
    paths = tool_input.get("paths")
    if not path and not paths:
        raise ToolError("file_delete requires path or paths")
    if paths is not None and not isinstance(paths, list):
        raise ToolError("file_delete paths must be a list")
    return AssistantCommand(
        intent=Intent.FILE_DELETE,
        path=path,
        paths=[str(value) for value in paths] if paths else [],
        recursive=bool(tool_input.get("recursive", False)),
    )


def volume_control(tool_input: dict[str, Any]) -> AssistantCommand:
    action = _string_input(tool_input, "action") or "set"
    value = tool_input.get("value")
    return AssistantCommand(
        intent=Intent.VOLUME_CONTROL,
        action=action,
        value=int(value) if value is not None and str(value).strip() else None,
    )


def system_control(tool_input: dict[str, Any]) -> AssistantCommand:
    action = _string_input(tool_input, "action", "query")
    if not action:
        raise ToolError("system_control requires an action")
    return AssistantCommand(intent=Intent.SYSTEM_CONTROL, action=action)


def respond(tool_input: dict[str, Any]) -> AssistantCommand:
    message = _string_input(tool_input, "message", "response", "query")
    if not message:
        raise ToolError("respond requires a message")
    return AssistantCommand(intent=Intent.CONVERSATIONAL_RESPONSE, response=message)


TOOLS: dict[str, ToolBuilder] = {
    "open_app": open_app,
    "close_app": close_app,
    "run_code": run_code,
    "search_file": search_file,
    "web_search": web_search,
    "file_copy": file_copy,
    "file_move": file_move,
    "file_delete": file_delete,
    "volume_control": volume_control,
    "system_control": system_control,
    "respond": respond,
}

TOOLS_METADATA: dict[str, dict[str, Any]] = {
    name: {**DEFAULT_TOOL_METADATA.get(name, {}), "name": name}
    for name in TOOLS
}
TOOLS_METADATA["download_file"] = {**DEFAULT_TOOL_METADATA["download_file"], "name": "download_file"}


@dataclass(slots=True)
class WindowsExecutor:
    config: AppConfig
    app_commands: dict[str, list[str]] = field(default_factory=lambda: dict(APP_MAP))
    _sandbox: CodeSandbox = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._sandbox = CodeSandbox(
            timeout_seconds=self.config.code_timeout_seconds,
            temp_root=self.config.sandbox_root,
        )

    def execute(self, command: AssistantCommand) -> ExecutionResult:
        logger.info(
            "Executing structured command",
            extra={"event": "executor.start", "command": command.safe_dump()},
        )
        if command.requires_confirmation and not command.confirmed:
            return ExecutionResult(
                ok=False,
                needs_confirmation=True,
                message=f"Please confirm this action: {command.public_summary()}",
                data={"command": command.safe_dump()},
            )

        try:
            if command.intent == Intent.CONVERSATIONAL_RESPONSE:
                return ExecutionResult(True, command.response)
            if command.intent == Intent.OPEN_APP:
                return self._open_app(command)
            if command.intent == Intent.CLOSE_APP:
                return self._close_app(command)
            if command.intent == Intent.FILE_SEARCH:
                return self._file_search(command)
            if command.intent == Intent.FILE_COPY:
                return self._file_copy(command)
            if command.intent == Intent.FILE_MOVE:
                return self._file_move(command)
            if command.intent == Intent.FILE_DELETE:
                return self._file_delete(command)
            if command.intent == Intent.VOLUME_CONTROL:
                return self._volume_control(command)
            if command.intent == Intent.SYSTEM_CONTROL:
                return self._system_control(command)
            if command.intent == Intent.WEB_SEARCH:
                return self._web_search(command)
            if command.intent == Intent.CODE_GENERATE:
                return self._code_generate(command)
            if command.intent == Intent.CODE_RUN:
                return self._code_run(command)
        except Exception as exc:
            logger.exception("Command failed: %s", command.public_summary())
            return ExecutionResult(False, f"I hit an error while executing that: {exc}")

        return ExecutionResult(False, f"Unsupported intent: {command.intent.value}")

    def command_for_tool(self, tool_name: str, tool_input: dict[str, Any] | None) -> AssistantCommand | None:
        normalized = self._normalize_tool_name(tool_name)
        if normalized == "download_file":
            return None
        builder = TOOLS.get(normalized)
        if not builder:
            raise ToolError(f"Tool '{tool_name}' is not registered")
        return builder(tool_input or {})

    def execute_tool(
        self,
        tool_name: str,
        tool_input: dict[str, Any] | None,
        confirmed: bool = False,
    ) -> ExecutionResult:
        normalized = self._normalize_tool_name(tool_name)
        logger.info(
            "Executing agent tool",
            extra={"event": "tool.start", "tool": normalized, "input": tool_input or {}},
        )
        try:
            if normalized == "download_file":
                return self._download_file(tool_input or {}, confirmed=confirmed)
            command = self.command_for_tool(normalized, tool_input or {})
            if command is None:
                return ExecutionResult(False, f"Tool '{tool_name}' did not produce a command.")
            command.confirmed = confirmed
            result = self.execute(command)
            result.data.setdefault("tool", normalized)
            result.data.setdefault("command", command.safe_dump())
            return result
        except ToolError as exc:
            return ExecutionResult(False, str(exc), {"tool": normalized})
        except Exception as exc:
            logger.exception("Agent tool failed")
            return ExecutionResult(False, f"Tool '{normalized}' failed: {exc}", {"tool": normalized})

    def _open_app(self, command: AssistantCommand) -> ExecutionResult:
        key = self._app_key(command.app)
        resolution = self._resolve_app(command.app)
        if not resolution:
            return ExecutionResult(False, f"I could not resolve a safe Windows app name for '{command.app}'.")

        if command.action == "search" and command.query and key in {"chrome", "edge"}:
            return self._web_search(command)

        if self.config.dry_run:
            source = "known app map" if resolution.known else "Windows start fallback"
            return ExecutionResult(True, f"Dry run: would open {resolution.display_name} via {source}.")

        try:
            subprocess.Popen(resolution.command, shell=False)
        except FileNotFoundError:
            fallback = self._start_fallback(command.app)
            if not fallback:
                return ExecutionResult(False, f"'{command.app}' was not found on this system.")
            subprocess.Popen(fallback.command, shell=False)
            resolution = fallback
        except OSError as exc:
            return ExecutionResult(False, f"Could not open {command.app}: {exc}")

        self._try_focus_window(command.app or key)
        if resolution.known:
            return ExecutionResult(True, f"Opened {resolution.display_name}.")
        return ExecutionResult(True, f"Sent {resolution.display_name} to Windows start.")

    def _close_app(self, command: AssistantCommand) -> ExecutionResult:
        key = self._app_key(command.app)
        launch = self.app_commands.get(key)
        process_names = {Path(part).name.lower() for part in launch or [] if part.lower().endswith(".exe")}
        if not process_names and key == "vscode":
            process_names.add("code.exe")
        if not process_names:
            safe_name = self._safe_app_name(command.app)
            if not safe_name:
                return ExecutionResult(False, f"I could not resolve a safe process name for '{command.app}'.")
            process_names.add(f"{safe_name}.exe")

        if self.config.dry_run:
            return ExecutionResult(True, f"Dry run: would close {command.app}.")

        try:
            import psutil
        except ImportError:
            return ExecutionResult(False, "psutil is required to close applications safely.")

        closed = 0
        for proc in psutil.process_iter(["name"]):
            name = (proc.info.get("name") or "").lower()
            if name in process_names:
                proc.terminate()
                closed += 1
        if closed == 0:
            return ExecutionResult(False, f"No running process was found for {command.app}.")
        return ExecutionResult(True, f"Closed {closed} process(es) for {command.app}.")

    def _file_search(self, command: AssistantCommand) -> ExecutionResult:
        root = self._resolve_path(command.path) if command.path else Path.home().resolve(strict=False)
        if not root.exists():
            return ExecutionResult(False, f"Search root does not exist: {root}")
        if root.is_file():
            root = root.parent
        if not self._is_allowed(root):
            return ExecutionResult(False, f"Search root is outside allowed roots: {root}")

        query = command.query or ""
        pattern = query if any(char in query for char in "*?[]") else f"*{query}*"
        matches: list[str] = []
        limit = self.config.file_search_limit
        for current_root, dirs, files in os.walk(root):
            dirs[:] = [name for name in dirs if not name.startswith(("$", "."))]
            for name in [*dirs, *files]:
                if fnmatch.fnmatch(name.lower(), pattern.lower()):
                    matches.append(str(Path(current_root) / name))
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

        if not matches:
            return ExecutionResult(True, f"No files found for '{query}' under {root}.", {"matches": []})
        preview = "\n".join(matches[:5])
        return ExecutionResult(
            True,
            f"Found {len(matches)} match(es). Top results:\n{preview}",
            {"matches": matches},
        )

    def _file_copy(self, command: AssistantCommand) -> ExecutionResult:
        source = self._existing_allowed_path(command.path)
        destination = self._resolve_path(command.destination)
        if not self._is_allowed(destination):
            return ExecutionResult(False, f"Destination is outside allowed roots: {destination}")

        if destination.exists() and destination.is_dir():
            destination = destination / source.name

        if self.config.dry_run:
            return ExecutionResult(True, f"Dry run: would copy {source} to {destination}.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)
        return ExecutionResult(True, f"Copied {source} to {destination}.")

    def _file_move(self, command: AssistantCommand) -> ExecutionResult:
        source = self._existing_allowed_path(command.path)
        destination = self._resolve_path(command.destination)
        if not self._is_allowed(destination):
            return ExecutionResult(False, f"Destination is outside allowed roots: {destination}")

        if destination.exists() and destination.is_dir():
            destination = destination / source.name

        if self.config.dry_run:
            return ExecutionResult(True, f"Dry run: would move {source} to {destination}.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        return ExecutionResult(True, f"Moved {source} to {destination}.")

    def _file_delete(self, command: AssistantCommand) -> ExecutionResult:
        values = command.paths or ([command.path] if command.path else [])
        targets = [self._existing_allowed_path(value) for value in values]

        if self.config.dry_run:
            return ExecutionResult(True, f"Dry run: would delete {len(targets)} item(s).")

        for target in targets:
            if target.is_dir():
                if not command.recursive:
                    raise ValueError(f"Refusing to delete directory without recursive=true: {target}")
                shutil.rmtree(target)
            else:
                target.unlink()
        return ExecutionResult(True, f"Deleted {len(targets)} item(s).")

    def _volume_control(self, command: AssistantCommand) -> ExecutionResult:
        action = (command.action or "").lower()
        if self.config.dry_run:
            return ExecutionResult(True, f"Dry run: would adjust volume: {action}.")

        if action == "set":
            if self._set_volume_scalar((command.value or 0) / 100):
                return ExecutionResult(True, f"Set volume to {command.value}%.")
            return self._volume_with_pyautogui(
                "volumedown",
                presses=50,
                follow_up=("volumeup", (command.value or 0) // 2),
            )

        key = {"up": "volumeup", "down": "volumedown", "mute": "volumemute", "unmute": "volumemute"}[action]
        return self._volume_with_pyautogui(key)

    def _system_control(self, command: AssistantCommand) -> ExecutionResult:
        action = (command.action or "").lower()
        if self.config.dry_run:
            return ExecutionResult(True, f"Dry run: would perform system action: {action}.")

        if action == "lock":
            subprocess.run(["rundll32.exe", "user32.dll,LockWorkStation"], check=False, shell=False)
            return ExecutionResult(True, "Locked the workstation.")
        if action == "shutdown":
            subprocess.run(["shutdown", "/s", "/t", "0"], check=False, shell=False)
            return ExecutionResult(True, "Shutdown command sent.")
        if action == "restart":
            subprocess.run(["shutdown", "/r", "/t", "0"], check=False, shell=False)
            return ExecutionResult(True, "Restart command sent.")
        if action == "sleep":
            subprocess.run(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], check=False, shell=False)
            return ExecutionResult(True, "Sleep command sent.")
        return ExecutionResult(False, f"Unsupported system action: {action}")

    def _web_search(self, command: AssistantCommand) -> ExecutionResult:
        query = command.query or ""
        url = f"https://www.google.com/search?q={quote_plus(query)}"
        if self.config.dry_run:
            return ExecutionResult(True, f"Dry run: would search the web for '{query}'.", {"url": url})
        webbrowser.open(url, new=2)
        return ExecutionResult(True, f"Searching the web for '{query}'.", {"url": url})

    def _code_generate(self, command: AssistantCommand) -> ExecutionResult:
        message = command.response or "Generated code."
        if command.code:
            message = f"{message}\n\n```{command.language}\n{command.code}\n```"
        return ExecutionResult(True, message, {"code": command.code, "language": command.language})

    def _code_run(self, command: AssistantCommand) -> ExecutionResult:
        result = self._sandbox.run_python(command.code or "")
        if result.ok:
            output = result.stdout or "(no output)"
            return ExecutionResult(True, f"Sandbox output:\n{output}", {"stdout": result.stdout})
        detail = result.stderr or "Sandbox execution failed."
        return ExecutionResult(False, f"Sandbox blocked or failed the code:\n{detail}", {"stderr": result.stderr})

    def _download_file(self, tool_input: dict[str, Any], confirmed: bool = False) -> ExecutionResult:
        url = _string_input(tool_input, "url", "query")
        if not url:
            return ExecutionResult(False, "download_file requires a URL.")

        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return ExecutionResult(False, "download_file only supports http and https URLs.")

        destination_value = _string_input(tool_input, "destination", "path")
        if destination_value:
            destination = self._resolve_path(destination_value)
        else:
            filename = Path(unquote(parsed.path)).name or "downloaded_file"
            destination = Path.cwd().resolve(strict=False) / filename

        if not self._is_allowed(destination):
            return ExecutionResult(False, f"Download destination is outside allowed roots: {destination}")
        if destination.exists() and not confirmed:
            return ExecutionResult(
                False,
                f"Please confirm overwriting existing file: {destination}",
                {"tool": "download_file", "destination": str(destination)},
                needs_confirmation=True,
            )

        if self.config.dry_run:
            return ExecutionResult(
                True,
                f"Dry run: would download {url} to {destination}.",
                {"tool": "download_file", "url": url, "destination": str(destination)},
            )

        destination.parent.mkdir(parents=True, exist_ok=True)
        max_bytes = max(1, self.config.download_max_mb) * 1024 * 1024
        downloaded = 0
        try:
            with requests.get(url, stream=True, timeout=30) as response:
                response.raise_for_status()
                with destination.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 64):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > max_bytes:
                            try:
                                destination.unlink(missing_ok=True)
                            except OSError:
                                logger.debug("Could not remove oversized partial download", exc_info=True)
                            return ExecutionResult(
                                False,
                                f"Download exceeded the {self.config.download_max_mb} MB limit.",
                                {"tool": "download_file", "url": url},
                            )
                        handle.write(chunk)
        except requests.RequestException as exc:
            return ExecutionResult(False, f"Download failed: {exc}", {"tool": "download_file", "url": url})
        except OSError as exc:
            return ExecutionResult(False, f"Could not write download: {exc}", {"tool": "download_file", "url": url})

        return ExecutionResult(
            True,
            f"Downloaded {downloaded} bytes to {destination}.",
            {"tool": "download_file", "url": url, "destination": str(destination), "bytes": downloaded},
        )

    def _resolve_app(self, app: str | None) -> AppResolution | None:
        key = self._app_key(app)
        if not key:
            return None
        mapped = self.app_commands.get(key)
        if mapped:
            return AppResolution(mapped, True, app or key)

        safe_name = self._safe_app_name(app)
        if not safe_name:
            return None

        located = shutil.which(safe_name) or shutil.which(f"{safe_name}.exe")
        if located:
            return AppResolution([located], False, safe_name)

        return self._start_fallback(safe_name)

    @staticmethod
    def _start_fallback(app: str | None) -> AppResolution | None:
        safe_name = WindowsExecutor._safe_app_name(app)
        if not safe_name:
            return None
        return AppResolution(["cmd.exe", "/c", "start", "", safe_name], False, safe_name)

    def _volume_with_pyautogui(
        self,
        key: str,
        presses: int = 1,
        follow_up: tuple[str, int] | None = None,
    ) -> ExecutionResult:
        try:
            import pyautogui
        except ImportError:
            return ExecutionResult(False, "pyautogui is required for volume hotkeys.")

        pyautogui.press(key, presses=presses, interval=0.01)
        if follow_up:
            next_key, next_presses = follow_up
            pyautogui.press(next_key, presses=next_presses, interval=0.01)
            return ExecutionResult(True, "Adjusted volume using keyboard fallback.")
        return ExecutionResult(True, "Adjusted volume.")

    @staticmethod
    def _set_volume_scalar(value: float) -> bool:
        try:
            from ctypes import POINTER, cast

            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            volume.SetMasterVolumeLevelScalar(max(0.0, min(1.0, value)), None)
            return True
        except Exception:
            logger.debug("Exact volume control unavailable; falling back to hotkeys", exc_info=True)
            return False

    def _try_focus_window(self, title_fragment: str | None) -> None:
        if not title_fragment:
            return
        try:
            import win32con
            import win32gui
        except ImportError:
            return

        needle = title_fragment.lower()

        def callback(hwnd: int, _extra: object) -> None:
            if not win32gui.IsWindowVisible(hwnd):
                return
            title = win32gui.GetWindowText(hwnd).lower()
            if needle in title:
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                win32gui.SetForegroundWindow(hwnd)

        try:
            win32gui.EnumWindows(callback, None)
        except Exception:
            logger.debug("Could not focus launched window", exc_info=True)

    def _existing_allowed_path(self, value: str | None) -> Path:
        path = self._resolve_path(value)
        if not path.exists():
            raise FileNotFoundError(str(path))
        if not self._is_allowed(path):
            raise PermissionError(f"Path is outside allowed roots: {path}")
        return path

    @staticmethod
    def _resolve_path(value: str | None) -> Path:
        if not value:
            raise ValueError("A path is required")
        expanded = os.path.expandvars(os.path.expanduser(value))
        return Path(expanded).resolve(strict=False)

    def _is_allowed(self, path: Path) -> bool:
        candidate = path.resolve(strict=False)
        for root in self.config.normalized_allowed_roots:
            try:
                if os.path.commonpath([str(root), str(candidate)]) == str(root):
                    return True
            except ValueError:
                continue
        return False

    @staticmethod
    def _app_key(app: str | None) -> str:
        return re.sub(r"[^a-z0-9]+", "", (app or "").lower())

    @staticmethod
    def _safe_app_name(app: str | None) -> str | None:
        if not app:
            return None
        cleaned = app.strip().strip('"').strip("'")
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not re.fullmatch(r"[A-Za-z0-9 ._+\-]{1,80}", cleaned):
            return None
        return cleaned

    @staticmethod
    def _normalize_tool_name(tool_name: str) -> str:
        normalized = re.sub(r"[^a-z0-9_]+", "_", (tool_name or "").strip().lower()).strip("_")
        aliases = {
            "run_python": "run_code",
            "code_run": "run_code",
            "file_search": "search_file",
            "search_files": "search_file",
            "search_file": "search_file",
            "google": "web_search",
            "browser_search": "web_search",
            "copy_file": "file_copy",
            "move_file": "file_move",
            "delete_file": "file_delete",
            "final_response": "respond",
        }
        return aliases.get(normalized, normalized)
