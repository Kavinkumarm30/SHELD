from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _paths_env(name: str, default: list[Path]) -> list[Path]:
    value = os.getenv(name)
    if not value:
        return default
    return [Path(part).expanduser() for part in value.split(os.pathsep) if part.strip()]


@dataclass(slots=True)
class AppConfig:
    """Runtime configuration tuned for a 16GB RAM / 4GB VRAM Windows laptop."""

    assistant_name: str = "Jarvis"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "mistral:7b-instruct-q4_K_M"
    ollama_timeout_seconds: int = 90
    llm_context_tokens: int = 2048
    llm_temperature: float = 0.2
    llm_gpu_layers: int = 20

    stt_model_size: str = "base.en"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_record_seconds: int = 5
    stt_sample_rate: int = 16000

    tts_enabled: bool = True
    tts_rate: int = 180
    tts_voice_name: str | None = None

    dry_run: bool = False
    code_timeout_seconds: int = 8
    file_search_limit: int = 25
    allowed_roots: list[Path] = field(
        default_factory=lambda: [Path.cwd(), Path.home()]
    )
    log_dir: Path = field(default_factory=Path.cwd)
    memory_db_path: Path = field(default_factory=lambda: Path.cwd() / "jarvis_memory.sqlite3")
    sandbox_root: Path = field(default_factory=lambda: Path.cwd() / "jarvis_sandbox")
    parser_retries: int = 3
    self_debug_enabled: bool = True
    agent_max_steps: int = 6
    agent_planner_retries: int = 2
    agent_max_replans: int = 3
    agent_max_parallel: int = 3
    agent_repeated_failure_limit: int = 3
    verifier_retries: int = 2
    download_max_mb: int = 50

    @classmethod
    def from_env(cls) -> "AppConfig":
        cwd = Path.cwd()
        home = Path.home()
        default_roots = [cwd, home]
        return cls(
            assistant_name=os.getenv("JARVIS_NAME", "Jarvis"),
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("JARVIS_OLLAMA_MODEL", "mistral:7b-instruct-q4_K_M"),
            ollama_timeout_seconds=_int_env("JARVIS_OLLAMA_TIMEOUT", 90),
            llm_context_tokens=_int_env("JARVIS_LLM_CONTEXT", 2048),
            llm_temperature=_float_env("JARVIS_LLM_TEMPERATURE", 0.2),
            llm_gpu_layers=_int_env("JARVIS_LLM_GPU_LAYERS", 20),
            stt_model_size=os.getenv("JARVIS_STT_MODEL", "base.en"),
            stt_device=os.getenv("JARVIS_STT_DEVICE", "cpu"),
            stt_compute_type=os.getenv("JARVIS_STT_COMPUTE", "int8"),
            stt_record_seconds=_int_env("JARVIS_STT_SECONDS", 5),
            stt_sample_rate=_int_env("JARVIS_STT_SAMPLE_RATE", 16000),
            tts_enabled=_bool_env("JARVIS_TTS", True),
            tts_rate=_int_env("JARVIS_TTS_RATE", 180),
            tts_voice_name=os.getenv("JARVIS_TTS_VOICE") or None,
            dry_run=_bool_env("JARVIS_DRY_RUN", False),
            code_timeout_seconds=_int_env("JARVIS_CODE_TIMEOUT", 8),
            file_search_limit=_int_env("JARVIS_FILE_SEARCH_LIMIT", 25),
            allowed_roots=_paths_env("JARVIS_ALLOWED_ROOTS", default_roots),
            log_dir=Path(os.getenv("JARVIS_LOG_DIR", str(cwd))),
            memory_db_path=Path(
                os.getenv("JARVIS_MEMORY_DB", str(cwd / "jarvis_memory.sqlite3"))
            ),
            sandbox_root=Path(os.getenv("JARVIS_SANDBOX_ROOT", str(cwd / "jarvis_sandbox"))),
            parser_retries=_int_env("JARVIS_PARSER_RETRIES", 3),
            self_debug_enabled=_bool_env("JARVIS_SELF_DEBUG", True),
            agent_max_steps=_int_env("JARVIS_AGENT_MAX_STEPS", 6),
            agent_planner_retries=_int_env("JARVIS_AGENT_PLANNER_RETRIES", 2),
            agent_max_replans=_int_env("JARVIS_AGENT_MAX_REPLANS", 3),
            agent_max_parallel=_int_env("JARVIS_AGENT_MAX_PARALLEL", 3),
            agent_repeated_failure_limit=_int_env("JARVIS_AGENT_REPEATED_FAILURE_LIMIT", 3),
            verifier_retries=_int_env("JARVIS_VERIFIER_RETRIES", 2),
            download_max_mb=_int_env("JARVIS_DOWNLOAD_MAX_MB", 50),
        )

    @property
    def normalized_allowed_roots(self) -> list[Path]:
        roots: list[Path] = []
        for root in self.allowed_roots:
            try:
                roots.append(root.expanduser().resolve(strict=False))
            except OSError:
                continue
        return roots
