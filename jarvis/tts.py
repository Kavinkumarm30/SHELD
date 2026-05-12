from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from .config import AppConfig

logger = logging.getLogger(__name__)


class SpeechOutputError(RuntimeError):
    """Raised when text-to-speech cannot initialize."""


@dataclass(slots=True)
class Pyttsx3Speaker:
    config: AppConfig
    _engine: object | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def speak(self, text: str) -> None:
        if not self.config.tts_enabled or not text.strip():
            return
        try:
            engine = self._load_engine()
        except SpeechOutputError as exc:
            logger.warning("TTS disabled for this response: %s", exc)
            return

        with self._lock:
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                logger.exception("Text-to-speech failed")

    def _load_engine(self) -> object:
        if self._engine is not None:
            return self._engine
        try:
            import pyttsx3
        except ImportError as exc:
            raise SpeechOutputError("pyttsx3 is not installed") from exc

        engine = pyttsx3.init()
        engine.setProperty("rate", self.config.tts_rate)
        if self.config.tts_voice_name:
            desired = self.config.tts_voice_name.lower()
            for voice in engine.getProperty("voices"):
                if desired in voice.name.lower():
                    engine.setProperty("voice", voice.id)
                    break
        self._engine = engine
        return engine
