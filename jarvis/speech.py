from __future__ import annotations

import logging
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import AppConfig

logger = logging.getLogger(__name__)


class SpeechError(RuntimeError):
    """Raised when speech capture or transcription fails."""


@dataclass(slots=True)
class FasterWhisperSpeechRecognizer:
    """Fixed-window microphone recorder backed by faster-whisper."""

    config: AppConfig
    _model: object | None = field(default=None, init=False, repr=False)

    def listen(self) -> str:
        audio_path = self._record_to_wav()
        try:
            model = self._load_model()
            segments, _info = model.transcribe(
                str(audio_path),
                beam_size=1,
                vad_filter=True,
                language="en",
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            if not text:
                raise SpeechError("No speech detected")
            return text
        finally:
            try:
                audio_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not remove temporary audio file: %s", audio_path)

    def _load_model(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SpeechError(
                "faster-whisper is not installed. Install requirements.txt first."
            ) from exc

        logger.info(
            "Loading faster-whisper model=%s device=%s compute=%s",
            self.config.stt_model_size,
            self.config.stt_device,
            self.config.stt_compute_type,
        )
        self._model = WhisperModel(
            self.config.stt_model_size,
            device=self.config.stt_device,
            compute_type=self.config.stt_compute_type,
        )
        return self._model

    def _record_to_wav(self) -> Path:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise SpeechError("sounddevice is not installed. Install requirements.txt first.") from exc

        sample_rate = self.config.stt_sample_rate
        seconds = self.config.stt_record_seconds
        frames = int(seconds * sample_rate)
        logger.info("Recording microphone input for %s seconds", seconds)
        audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()

        audio_i16 = np.clip(audio[:, 0], -1.0, 1.0)
        audio_i16 = (audio_i16 * 32767).astype(np.int16)
        handle = tempfile.NamedTemporaryFile(prefix="jarvis_audio_", suffix=".wav", delete=False)
        path = Path(handle.name)
        handle.close()
        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio_i16.tobytes())
        return path
