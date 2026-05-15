from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VisionAwareness:
    """Lightweight local visual awareness without multimodal models."""

    cache_seconds: float = 8.0
    _last_snapshot: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _last_at: float = field(default=0.0, init=False, repr=False)

    def get_visual_snapshot(
        self,
        environment: dict[str, Any] | None = None,
        *,
        capture: bool = False,
        ocr: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        now = time.monotonic()
        if self._last_snapshot and now - self._last_at <= self.cache_seconds and not force:
            return dict(self._last_snapshot)

        environment = environment or {}
        snapshot = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "active_window": environment.get("active_window"),
            "open_windows": (environment.get("open_windows") or [])[:10],
            "ui_hints": self._window_hints(environment),
            "screenshot": None,
            "ocr_text": [],
            "ocr_available": False,
        }
        if capture:
            screenshot = self._capture_screenshot_metadata()
            snapshot["screenshot"] = screenshot
            if ocr and screenshot.get("image") is not None:
                snapshot["ocr_text"] = self._ocr_image(screenshot["image"])
                snapshot["ocr_available"] = bool(snapshot["ocr_text"])
                screenshot.pop("image", None)

        self._last_snapshot = dict(snapshot)
        self._last_at = now
        logger.info("Vision snapshot captured", extra={"event": "vision.snapshot", "vision": snapshot})
        return snapshot

    @staticmethod
    def _window_hints(environment: dict[str, Any]) -> list[str]:
        hints: list[str] = []
        titles = [str(environment.get("active_window") or ""), *(str(item) for item in environment.get("open_windows") or [])]
        for title in titles:
            lower = title.lower()
            if any(word in lower for word in ("error", "failed", "warning")):
                hints.append(f"possible_error_window:{title[:80]}")
            if any(word in lower for word in ("download", "save as", "open file")):
                hints.append(f"file_dialog_or_download:{title[:80]}")
            if any(word in lower for word in ("visual studio code", "python", "terminal", "powershell")):
                hints.append(f"developer_tool_visible:{title[:80]}")
        return hints[:8]

    @staticmethod
    def _capture_screenshot_metadata() -> dict[str, Any]:
        try:
            from PIL import ImageGrab

            image = ImageGrab.grab()
            return {"available": True, "size": image.size, "image": image}
        except Exception:
            try:
                import pyautogui

                image = pyautogui.screenshot()
                return {"available": True, "size": image.size, "image": image}
            except Exception as exc:
                return {"available": False, "error": str(exc)}

    @staticmethod
    def _ocr_image(image: Any) -> list[str]:
        try:
            import pytesseract

            text = pytesseract.image_to_string(image)
        except Exception:
            return []
        return [line.strip() for line in text.splitlines() if line.strip()][:20]

