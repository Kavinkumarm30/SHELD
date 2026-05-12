from __future__ import annotations

import logging
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class EnvironmentObserver:
    """Lightweight cached Windows environment observer."""

    cache_seconds: float = 2.0
    process_limit: int = 80
    window_limit: int = 80
    _last_snapshot: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _last_at: float = field(default=0.0, init=False, repr=False)

    def get_environment_snapshot(
        self,
        paths: list[str | Path] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        now = time.monotonic()
        if self._last_snapshot and now - self._last_at <= self.cache_seconds and not paths and not force:
            return dict(self._last_snapshot)

        snapshot = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "active_window": self._active_window(),
            "open_windows": self._open_windows(),
            "running_processes": self._running_processes(),
            "cpu_usage": self._cpu_usage(),
            "ram_usage": self._ram_usage(),
            "network": self._network_available(),
            "filesystem": self._filesystem_state(paths or []),
        }
        self._last_snapshot = dict(snapshot)
        self._last_at = now
        logger.info("Environment snapshot captured", extra={"event": "observer.snapshot", "environment": snapshot})
        return snapshot

    def _running_processes(self) -> list[str]:
        try:
            import psutil
        except ImportError:
            return []

        names: list[str] = []
        for proc in psutil.process_iter(["name"]):
            try:
                name = (proc.info.get("name") or "").strip()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if name and name not in names:
                names.append(name)
            if len(names) >= self.process_limit:
                break
        return names

    @staticmethod
    def _cpu_usage() -> float | None:
        try:
            import psutil

            return float(psutil.cpu_percent(interval=0.0))
        except Exception:
            return None

    @staticmethod
    def _ram_usage() -> dict[str, float] | None:
        try:
            import psutil

            memory = psutil.virtual_memory()
            return {
                "percent": float(memory.percent),
                "available_mb": round(memory.available / (1024 * 1024), 1),
                "total_mb": round(memory.total / (1024 * 1024), 1),
            }
        except Exception:
            return None

    @staticmethod
    def _network_available() -> bool:
        try:
            import psutil

            for name, stats in psutil.net_if_stats().items():
                if stats.isup and not name.lower().startswith(("loopback", "lo")):
                    return True
        except Exception:
            pass

        try:
            socket.gethostbyname(socket.gethostname())
            return True
        except OSError:
            return False

    def _open_windows(self) -> list[str]:
        try:
            import win32gui
        except ImportError:
            return []

        windows: list[str] = []

        def callback(hwnd: int, _extra: object) -> None:
            if len(windows) >= self.window_limit:
                return
            if not win32gui.IsWindowVisible(hwnd):
                return
            title = win32gui.GetWindowText(hwnd).strip()
            if title:
                windows.append(title)

        try:
            win32gui.EnumWindows(callback, None)
        except Exception:
            logger.debug("Could not enumerate windows", exc_info=True)
        return windows

    @staticmethod
    def _active_window() -> str | None:
        try:
            import win32gui

            hwnd = win32gui.GetForegroundWindow()
            title = win32gui.GetWindowText(hwnd).strip()
            return title or None
        except Exception:
            return None

    @staticmethod
    def _filesystem_state(paths: list[str | Path]) -> dict[str, dict[str, Any]]:
        state: dict[str, dict[str, Any]] = {}
        for value in paths:
            path = Path(value).expanduser().resolve(strict=False)
            try:
                stat = path.stat()
                state[str(path)] = {
                    "exists": True,
                    "is_file": path.is_file(),
                    "is_dir": path.is_dir(),
                    "size": stat.st_size,
                    "modified": stat.st_mtime,
                }
            except OSError:
                state[str(path)] = {"exists": False}
        return state


_DEFAULT_OBSERVER = EnvironmentObserver()


def get_environment_snapshot(paths: list[str | Path] | None = None, force: bool = False) -> dict[str, Any]:
    return _DEFAULT_OBSERVER.get_environment_snapshot(paths=paths, force=force)
