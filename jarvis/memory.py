from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schema import AssistantCommand, Intent

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class MemoryStore:
    """Small SQLite memory for preferences, recent commands, and app usage."""

    db_path: Path
    _lock: threading.RLock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.db_path = self.db_path.expanduser().resolve(strict=False)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    user_text TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    source TEXT NOT NULL,
                    command_json TEXT,
                    result_ok INTEGER NOT NULL,
                    result_message TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS app_usage (
                    app TEXT PRIMARY KEY,
                    use_count INTEGER NOT NULL DEFAULT 0,
                    last_used_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    state_json TEXT NOT NULL DEFAULT '{}',
                    final_response TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS task_steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    step_number INTEGER NOT NULL,
                    tool TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_ok INTEGER NOT NULL,
                    result_message TEXT NOT NULL,
                    observation_json TEXT NOT NULL,
                    verification_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(task_id) REFERENCES tasks(id)
                );
                CREATE TABLE IF NOT EXISTS runtime_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    task_id INTEGER,
                    event TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reflections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    task_id INTEGER,
                    goal TEXT NOT NULL,
                    reflection_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tool_stats (
                    tool TEXT PRIMARY KEY,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    success_rate REAL NOT NULL DEFAULT 0.5,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS world_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS skills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    skill_name TEXT NOT NULL,
                    goal_pattern TEXT NOT NULL,
                    signature TEXT NOT NULL UNIQUE,
                    graph_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    success_rate REAL NOT NULL DEFAULT 0.0,
                    usage_count INTEGER NOT NULL DEFAULT 0,
                    last_used_at TEXT,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    failure_patterns_json TEXT NOT NULL DEFAULT '[]',
                    decay_score REAL NOT NULL DEFAULT 0.0,
                    trust_score REAL NOT NULL DEFAULT 0.5,
                    status TEXT NOT NULL DEFAULT 'active',
                    promoted_at TEXT,
                    retired_at TEXT,
                    merged_into TEXT
                );
                CREATE TABLE IF NOT EXISTS memory_consolidations (
                    kind TEXT NOT NULL,
                    key TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    source_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(kind, key)
                );
                CREATE TABLE IF NOT EXISTS cost_metrics (
                    metric_type TEXT NOT NULL,
                    name TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    total_value REAL NOT NULL DEFAULT 0.0,
                    average_value REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(metric_type, name)
                );
                """
            )
            self._ensure_column(conn, "tasks", "state_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "task_steps", "verification_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "skills", "confidence", "REAL NOT NULL DEFAULT 0.5")
            self._ensure_column(conn, "skills", "failure_patterns_json", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "skills", "decay_score", "REAL NOT NULL DEFAULT 0.0")
            self._ensure_column(conn, "skills", "trust_score", "REAL NOT NULL DEFAULT 0.5")
            self._ensure_column(conn, "skills", "status", "TEXT NOT NULL DEFAULT 'active'")
            self._ensure_column(conn, "skills", "promoted_at", "TEXT")
            self._ensure_column(conn, "skills", "retired_at", "TEXT")
            self._ensure_column(conn, "skills", "merged_into", "TEXT")

    @staticmethod
    def _ensure_column(
        conn: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def record_command(
        self,
        *,
        user_text: str,
        mode: str,
        source: str,
        command: AssistantCommand | None,
        result_ok: bool,
        result_message: str,
    ) -> None:
        command_json = json.dumps(command.safe_dump(), ensure_ascii=True) if command else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO commands
                (user_text, mode, source, command_json, result_ok, result_message)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_text, mode, source, command_json, int(result_ok), result_message[:4000]),
            )
        if command:
            self.remember_from_command(command)
        logger.info(
            "Recorded command in memory",
            extra={"event": "memory.record_command", "mode": mode, "source": source},
        )

    def remember_from_command(self, command: AssistantCommand) -> None:
        if command.intent in {Intent.OPEN_APP, Intent.CLOSE_APP} and command.app:
            self.record_app(command.app)
        if command.intent == Intent.VOLUME_CONTROL and command.action == "set" and command.value is not None:
            self.set_preference("last_volume_percent", str(command.value))

    def record_app(self, app: str) -> None:
        normalized = app.strip().lower()
        if not normalized:
            return
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_usage(app, use_count, last_used_at)
                VALUES (?, 1, CURRENT_TIMESTAMP)
                ON CONFLICT(app) DO UPDATE SET
                    use_count = use_count + 1,
                    last_used_at = CURRENT_TIMESTAMP
                """,
                (normalized,),
            )

    def last_app(self) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT app FROM app_usage ORDER BY last_used_at DESC LIMIT 1"
            ).fetchone()
        return str(row["app"]) if row else None

    def most_used_apps(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT app, use_count, last_used_at
                FROM app_usage
                ORDER BY use_count DESC, last_used_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def set_preference(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO preferences(key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, value),
            )

    def get_preference(self, key: str) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM preferences WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def preferences(self, limit: int = 10) -> list[dict[str, str]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT key, value, updated_at
                FROM preferences
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_commands(self, limit: int = 6) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT created_at, user_text, mode, source, command_json, result_ok, result_message
                FROM commands
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_task(
        self,
        *,
        goal: str,
        plan: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> int:
        plan_json = json.dumps(plan, ensure_ascii=True)
        state_json = json.dumps(state or {}, ensure_ascii=True)
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tasks(goal, status, plan_json, state_json, final_response)
                VALUES (?, 'running', ?, ?, '')
                """,
                (goal, plan_json, state_json),
            )
            task_id = int(cursor.lastrowid)
        logger.info("Created agent task", extra={"event": "memory.task.create", "task_id": task_id})
        return task_id

    def update_task(
        self,
        *,
        task_id: int,
        status: str,
        final_response: str,
        plan: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> None:
        plan_json = json.dumps(plan, ensure_ascii=True)
        state_json = json.dumps(state or {}, ensure_ascii=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = ?, final_response = ?, plan_json = ?, state_json = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (status, final_response[:4000], plan_json, state_json, task_id),
            )

    def record_task_step(
        self,
        *,
        task_id: int,
        step: dict[str, Any],
        result_ok: bool,
        result_message: str,
        observation: dict[str, Any],
        verification: dict[str, Any] | None = None,
    ) -> None:
        input_json = json.dumps(step.get("input", {}), ensure_ascii=True)
        observation_json = json.dumps(observation, ensure_ascii=True)
        verification_json = json.dumps(verification or {}, ensure_ascii=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO task_steps
                (task_id, step_number, tool, input_json, status, result_ok, result_message, observation_json, verification_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    int(step.get("step", 0) or 0),
                    str(step.get("tool", "")),
                    input_json,
                    str(step.get("status", "")),
                    int(result_ok),
                    result_message[:4000],
                    observation_json,
                    verification_json,
                ),
            )
        logger.info(
            "Recorded agent step",
            extra={
                "event": "memory.task.step",
                "task_id": task_id,
                "step": step.get("step"),
                "tool": step.get("tool"),
                "ok": result_ok,
            },
        )

    def record_event(
        self,
        *,
        event: str,
        payload: dict[str, Any],
        task_id: int | None = None,
    ) -> None:
        payload_json = json.dumps(payload, ensure_ascii=True, default=str)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runtime_events(task_id, event, payload_json)
                VALUES (?, ?, ?)
                """,
                (task_id, event, payload_json),
            )

    def recent_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT created_at, task_id, event, payload_json
                FROM runtime_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_reflection(
        self,
        *,
        task_id: int | None,
        goal: str,
        reflection: dict[str, Any],
    ) -> None:
        reflection_json = json.dumps(reflection, ensure_ascii=True, default=str)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reflections(task_id, goal, reflection_json)
                VALUES (?, ?, ?)
                """,
                (task_id, goal, reflection_json),
            )

    def recent_reflections(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT created_at, task_id, goal, reflection_json
                FROM reflections
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_tool_stats(self, tool: str, success: bool) -> None:
        normalized = tool.strip().lower()
        if not normalized:
            return
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT success_count, failure_count FROM tool_stats WHERE tool = ?",
                (normalized,),
            ).fetchone()
            if row:
                success_count = int(row["success_count"]) + int(success)
                failure_count = int(row["failure_count"]) + int(not success)
            else:
                success_count = int(success)
                failure_count = int(not success)
            total = max(1, success_count + failure_count)
            success_rate = success_count / total
            conn.execute(
                """
                INSERT INTO tool_stats(tool, success_count, failure_count, success_rate, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(tool) DO UPDATE SET
                    success_count = excluded.success_count,
                    failure_count = excluded.failure_count,
                    success_rate = excluded.success_rate,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (normalized, success_count, failure_count, success_rate),
            )

    def tool_reliability(self) -> dict[str, dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT tool, success_count, failure_count, success_rate, updated_at
                FROM tool_stats
                ORDER BY tool
                """
            ).fetchall()
        return {str(row["tool"]): dict(row) for row in rows}

    def update_world_state(self, world_state: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            for key, value in world_state.items():
                conn.execute(
                    """
                    INSERT INTO world_state(key, value_json, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (str(key), json.dumps(value, ensure_ascii=True, default=str)),
                )

    def get_world_state(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM world_state").fetchall()
        state: dict[str, Any] = {}
        for row in rows:
            try:
                state[str(row["key"])] = json.loads(row["value_json"])
            except json.JSONDecodeError:
                state[str(row["key"])] = row["value_json"]
        return state

    def upsert_skill(
        self,
        *,
        skill_name: str,
        goal_pattern: str,
        signature: str,
        graph: dict[str, Any],
        success: bool,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        graph_json = json.dumps(graph, ensure_ascii=True, default=str)
        metadata = dict(metadata or {})
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT success_count, failure_count, usage_count, failure_patterns_json, status
                FROM skills
                WHERE signature = ?
                """,
                (signature,),
            ).fetchone()
            if row:
                success_count = int(row["success_count"]) + int(success)
                failure_count = int(row["failure_count"]) + int(not success)
                usage_count = int(row["usage_count"])
                failure_patterns = self._loads_list(row["failure_patterns_json"])
                current_status = str(row["status"] or "active")
            else:
                success_count = int(success)
                failure_count = int(not success)
                usage_count = 0
                failure_patterns = []
                current_status = "active"
            if not success:
                pattern = str(metadata.get("failure_pattern") or metadata.get("last_failure") or "").strip()
                if pattern and pattern not in failure_patterns:
                    failure_patterns.append(pattern[:240])
                    failure_patterns = failure_patterns[-8:]
            total = max(1, success_count + failure_count)
            success_rate = success_count / total
            confidence = self._skill_confidence(success_count, failure_count)
            decay_score = 0.0
            trust_score = self._skill_trust_score(
                success_rate=success_rate,
                confidence=confidence,
                decay_score=decay_score,
                metadata=metadata,
                failure_patterns=failure_patterns,
            )
            status = self._next_skill_status(
                current_status=current_status,
                success_rate=success_rate,
                confidence=confidence,
                trust_score=trust_score,
                evidence_count=total,
            )
            metadata_json = json.dumps(metadata, ensure_ascii=True, default=str)
            failure_patterns_json = json.dumps(failure_patterns, ensure_ascii=True, default=str)
            conn.execute(
                """
                INSERT INTO skills(
                    skill_name, goal_pattern, signature, graph_json, metadata_json,
                    success_count, failure_count, success_rate, usage_count,
                    confidence, failure_patterns_json, decay_score, trust_score, status,
                    promoted_at, retired_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    CASE WHEN ? = 'promoted' THEN CURRENT_TIMESTAMP ELSE NULL END,
                    CASE WHEN ? = 'retired' THEN CURRENT_TIMESTAMP ELSE NULL END,
                    CURRENT_TIMESTAMP)
                ON CONFLICT(signature) DO UPDATE SET
                    skill_name = excluded.skill_name,
                    goal_pattern = excluded.goal_pattern,
                    graph_json = excluded.graph_json,
                    metadata_json = excluded.metadata_json,
                    success_count = excluded.success_count,
                    failure_count = excluded.failure_count,
                    success_rate = excluded.success_rate,
                    usage_count = excluded.usage_count,
                    confidence = excluded.confidence,
                    failure_patterns_json = excluded.failure_patterns_json,
                    decay_score = excluded.decay_score,
                    trust_score = excluded.trust_score,
                    status = excluded.status,
                    promoted_at = COALESCE(skills.promoted_at, excluded.promoted_at),
                    retired_at = CASE WHEN excluded.status = 'retired' THEN COALESCE(skills.retired_at, CURRENT_TIMESTAMP) ELSE skills.retired_at END,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    skill_name,
                    goal_pattern,
                    signature,
                    graph_json,
                    metadata_json,
                    success_count,
                    failure_count,
                    success_rate,
                    usage_count,
                    confidence,
                    failure_patterns_json,
                    decay_score,
                    trust_score,
                    status,
                    status,
                    status,
                ),
            )
        return self.skill_by_signature(signature) or {}

    def record_skill_use(self, skill_name: str, success: bool, failure_pattern: str = "") -> None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT success_count, failure_count, metadata_json, failure_patterns_json, decay_score, status
                FROM skills
                WHERE skill_name = ?
                """,
                (skill_name,),
            ).fetchone()
            if not row:
                return
            success_count = int(row["success_count"]) + int(success)
            failure_count = int(row["failure_count"]) + int(not success)
            total = max(1, success_count + failure_count)
            success_rate = success_count / total
            metadata = self._loads_dict(row["metadata_json"])
            failure_patterns = self._loads_list(row["failure_patterns_json"])
            if not success and failure_pattern.strip() and failure_pattern[:240] not in failure_patterns:
                failure_patterns.append(failure_pattern[:240])
                failure_patterns = failure_patterns[-8:]
            confidence = self._skill_confidence(success_count, failure_count)
            decay_score = 0.0
            trust_score = self._skill_trust_score(
                success_rate=success_rate,
                confidence=confidence,
                decay_score=decay_score,
                metadata=metadata,
                failure_patterns=failure_patterns,
            )
            status = self._next_skill_status(
                current_status=str(row["status"] or "active"),
                success_rate=success_rate,
                confidence=confidence,
                trust_score=trust_score,
                evidence_count=total,
            )
            conn.execute(
                """
                UPDATE skills
                SET success_count = ?,
                    failure_count = ?,
                    success_rate = ?,
                    usage_count = usage_count + 1,
                    confidence = ?,
                    failure_patterns_json = ?,
                    decay_score = ?,
                    trust_score = ?,
                    status = ?,
                    promoted_at = CASE WHEN ? = 'promoted' THEN COALESCE(promoted_at, CURRENT_TIMESTAMP) ELSE promoted_at END,
                    retired_at = CASE WHEN ? = 'retired' THEN COALESCE(retired_at, CURRENT_TIMESTAMP) ELSE retired_at END,
                    last_used_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE skill_name = ?
                """,
                (
                    success_count,
                    failure_count,
                    success_rate,
                    confidence,
                    json.dumps(failure_patterns, ensure_ascii=True, default=str),
                    decay_score,
                    trust_score,
                    status,
                    status,
                    status,
                    skill_name,
                ),
            )

    def skill_by_signature(self, signature: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM skills
                WHERE signature = ?
                """,
                (signature,),
            ).fetchone()
        return self._skill_row(row) if row else None

    def all_skills(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM skills
                ORDER BY
                    CASE status
                        WHEN 'promoted' THEN 0
                        WHEN 'active' THEN 1
                        WHEN 'quarantined' THEN 2
                        WHEN 'retired' THEN 3
                        ELSE 4
                    END,
                    trust_score DESC,
                    success_rate DESC,
                    usage_count DESC,
                    updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._skill_row(row) for row in rows]

    def update_skill_lifecycle(
        self,
        *,
        skill_name: str | None = None,
        signature: str | None = None,
        confidence: float | None = None,
        decay_score: float | None = None,
        trust_score: float | None = None,
        status: str | None = None,
        failure_patterns: list[str] | None = None,
        metadata_patch: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not skill_name and not signature:
            return None
        lookup = "skill_name = ?" if skill_name else "signature = ?"
        value = skill_name or signature
        with self._lock, self._connect() as conn:
            row = conn.execute(f"SELECT * FROM skills WHERE {lookup}", (value,)).fetchone()
            if not row:
                return None
            payload = self._skill_row(row)
            metadata = dict(payload.get("metadata") or {})
            metadata.update(metadata_patch or {})
            next_confidence = float(confidence if confidence is not None else payload.get("confidence", 0.5))
            next_decay = float(decay_score if decay_score is not None else payload.get("decay_score", 0.0))
            next_trust = float(trust_score if trust_score is not None else payload.get("trust_score", 0.5))
            next_status = str(status or payload.get("status") or "active")
            patterns = failure_patterns if failure_patterns is not None else payload.get("failure_patterns", [])
            conn.execute(
                f"""
                UPDATE skills
                SET confidence = ?,
                    decay_score = ?,
                    trust_score = ?,
                    status = ?,
                    failure_patterns_json = ?,
                    metadata_json = ?,
                    promoted_at = CASE WHEN ? = 'promoted' THEN COALESCE(promoted_at, CURRENT_TIMESTAMP) ELSE promoted_at END,
                    retired_at = CASE WHEN ? = 'retired' THEN COALESCE(retired_at, CURRENT_TIMESTAMP) ELSE retired_at END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE {lookup}
                """,
                (
                    next_confidence,
                    next_decay,
                    next_trust,
                    next_status,
                    json.dumps(patterns or [], ensure_ascii=True, default=str),
                    json.dumps(metadata, ensure_ascii=True, default=str),
                    next_status,
                    next_status,
                    value,
                ),
            )
        return self.skill_by_signature(signature) if signature else self.skill_by_name(skill_name or "")

    def skill_by_name(self, skill_name: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM skills
                WHERE skill_name = ?
                """,
                (skill_name,),
            ).fetchone()
        return self._skill_row(row) if row else None

    def merge_skills(self, *, source_signature: str, target_signature: str) -> dict[str, Any] | None:
        if source_signature == target_signature:
            return self.skill_by_signature(target_signature)
        with self._lock, self._connect() as conn:
            source = conn.execute("SELECT * FROM skills WHERE signature = ?", (source_signature,)).fetchone()
            target = conn.execute("SELECT * FROM skills WHERE signature = ?", (target_signature,)).fetchone()
            if not source or not target:
                return None
            src = self._skill_row(source)
            dst = self._skill_row(target)
            success_count = int(src.get("success_count", 0)) + int(dst.get("success_count", 0))
            failure_count = int(src.get("failure_count", 0)) + int(dst.get("failure_count", 0))
            usage_count = int(src.get("usage_count", 0)) + int(dst.get("usage_count", 0))
            total = max(1, success_count + failure_count)
            success_rate = success_count / total
            confidence = self._skill_confidence(success_count, failure_count)
            failure_patterns = list(dict.fromkeys([*(dst.get("failure_patterns") or []), *(src.get("failure_patterns") or [])]))[-8:]
            metadata = dict(dst.get("metadata") or {})
            metadata.setdefault("merged_sources", []).append(src.get("skill_name") or source_signature)
            trust_score = self._skill_trust_score(
                success_rate=success_rate,
                confidence=confidence,
                decay_score=float(dst.get("decay_score", 0.0) or 0.0),
                metadata=metadata,
                failure_patterns=failure_patterns,
            )
            status = self._next_skill_status(
                current_status=str(dst.get("status") or "active"),
                success_rate=success_rate,
                confidence=confidence,
                trust_score=trust_score,
                evidence_count=total,
            )
            conn.execute(
                """
                UPDATE skills
                SET success_count = ?,
                    failure_count = ?,
                    success_rate = ?,
                    usage_count = ?,
                    confidence = ?,
                    failure_patterns_json = ?,
                    metadata_json = ?,
                    trust_score = ?,
                    status = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE signature = ?
                """,
                (
                    success_count,
                    failure_count,
                    success_rate,
                    usage_count,
                    confidence,
                    json.dumps(failure_patterns, ensure_ascii=True, default=str),
                    json.dumps(metadata, ensure_ascii=True, default=str),
                    trust_score,
                    status,
                    target_signature,
                ),
            )
            conn.execute(
                """
                UPDATE skills
                SET status = 'merged',
                    merged_into = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE signature = ?
                """,
                (target_signature, source_signature),
            )
        return self.skill_by_signature(target_signature)

    def record_consolidation(
        self,
        *,
        kind: str,
        key: str,
        summary: str,
        confidence: float,
        source_count: int,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_consolidations(kind, key, summary, confidence, source_count, updated_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(kind, key) DO UPDATE SET
                    summary = excluded.summary,
                    confidence = excluded.confidence,
                    source_count = excluded.source_count,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (kind, key, summary[:1200], float(confidence), int(source_count)),
            )
        return {
            "kind": kind,
            "key": key,
            "summary": summary[:1200],
            "confidence": float(confidence),
            "source_count": int(source_count),
        }

    def recent_consolidations(self, limit: int = 8) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT kind, key, summary, confidence, source_count, updated_at
                FROM memory_consolidations
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def prune_runtime_events(self, keep: int = 120) -> int:
        keep = max(1, int(keep))
        with self._lock, self._connect() as conn:
            before = conn.execute("SELECT COUNT(*) AS count FROM runtime_events").fetchone()["count"]
            conn.execute(
                """
                DELETE FROM runtime_events
                WHERE id NOT IN (
                    SELECT id FROM runtime_events ORDER BY id DESC LIMIT ?
                )
                """,
                (keep,),
            )
            after = conn.execute("SELECT COUNT(*) AS count FROM runtime_events").fetchone()["count"]
        return int(before) - int(after)

    def record_cost(self, metric_type: str, name: str, value: float = 1.0) -> None:
        metric_type = metric_type.strip().lower()
        name = name.strip().lower()
        if not metric_type or not name:
            return
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT count, total_value FROM cost_metrics WHERE metric_type = ? AND name = ?",
                (metric_type, name),
            ).fetchone()
            count = int(row["count"]) + 1 if row else 1
            total = float(row["total_value"]) + float(value) if row else float(value)
            average = total / max(1, count)
            conn.execute(
                """
                INSERT INTO cost_metrics(metric_type, name, count, total_value, average_value, updated_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(metric_type, name) DO UPDATE SET
                    count = excluded.count,
                    total_value = excluded.total_value,
                    average_value = excluded.average_value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (metric_type, name, count, total, average),
            )

    def cost_metrics(self) -> dict[str, dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT metric_type, name, count, total_value, average_value, updated_at
                FROM cost_metrics
                ORDER BY metric_type, name
                """
            ).fetchall()
        return {f"{row['metric_type']}:{row['name']}": dict(row) for row in rows}

    def recent_tasks(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, updated_at, goal, status, final_response, state_json
                FROM tasks
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def compressed_context_for_prompt(self, goal: str, limit: int = 1800) -> str:
        chunks: list[str] = []
        consolidations = self.recent_consolidations(limit=5)
        if consolidations:
            chunks.append("Consolidated memory:")
            for row in consolidations:
                chunks.append(
                    f"- [{row['kind']}/{row['confidence']:.2f}] {row['summary'][:220]}"
                )

        skills = self.all_skills(limit=8)
        if skills:
            goal_tokens = self._tokens(goal)
            relevant = []
            for skill in skills:
                skill_tokens = self._tokens(f"{skill.get('skill_name', '')} {skill.get('goal_pattern', '')}")
                if goal_tokens & skill_tokens:
                    relevant.append(skill)
            relevant = relevant[:4] or skills[:2]
            chunks.append("Relevant skills:")
            for skill in relevant:
                chunks.append(
                    f"- {skill['skill_name']} rate={skill['success_rate']:.2f} tools={','.join(skill.get('metadata', {}).get('tools', []))}"
                )

        reliability = self.tool_reliability()
        if reliability:
            chunks.append(
                "Tool reliability: "
                + "; ".join(
                    f"{tool}={stats['success_rate']:.2f}"
                    for tool, stats in sorted(reliability.items())
                )
            )

        costs = self.cost_metrics()
        if costs:
            chunks.append(
                "Runtime cost: "
                + "; ".join(
                    f"{key} avg={stats['average_value']:.1f} count={stats['count']}"
                    for key, stats in sorted(costs.items())[:8]
                )
            )

        failures = self.recent_failures(limit=3)
        if failures:
            chunks.append("Recent failures:")
            for row in failures:
                chunks.append(f"- {row['tool']}: {row['result_message'][:160]}")

        text = "\n".join(chunks) if chunks else self.context_for_prompt()
        return text[:limit]

    def recent_failures(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.goal, s.step_number, s.tool, s.result_message, s.created_at
                FROM task_steps s
                JOIN tasks t ON t.id = s.task_id
                WHERE s.result_ok = 0
                ORDER BY s.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def context_for_prompt(self) -> str:
        lines: list[str] = []
        last_app = self.last_app()
        if last_app:
            lines.append(f"Last used app: {last_app}")

        apps = self.most_used_apps()
        if apps:
            lines.append(
                "Frequently used apps: "
                + ", ".join(f"{row['app']}({row['use_count']})" for row in apps)
            )

        prefs = self.preferences()
        if prefs:
            lines.append(
                "User preferences: "
                + "; ".join(f"{row['key']}={row['value']}" for row in prefs)
            )

        recent = self.recent_commands()
        if recent:
            lines.append("Recent commands:")
            for row in recent:
                status = "ok" if row["result_ok"] else "failed"
                lines.append(
                    f"- [{status}/{row['source']}/{row['mode']}] "
                    f"{row['user_text'][:120]} -> {row['result_message'][:160]}"
                )

        tasks = self.recent_tasks()
        if tasks:
            lines.append("Recent agent tasks:")
            for row in tasks:
                lines.append(
                    f"- [{row['status']}] {row['goal'][:120]} -> {row['final_response'][:160]}"
                )

        failures = self.recent_failures()
        if failures:
            lines.append("Recent agent failures:")
            for row in failures:
                lines.append(
                    f"- {row['tool']} for {row['goal'][:80]} failed: {row['result_message'][:140]}"
                )

        reliability = self.tool_reliability()
        if reliability:
            lines.append(
                "Tool reliability: "
                + "; ".join(
                    f"{tool}={stats['success_rate']:.2f}"
                    for tool, stats in sorted(reliability.items())
                )
            )

        reflections = self.recent_reflections(limit=3)
        if reflections:
            lines.append("Recent reflections:")
            for row in reflections:
                try:
                    reflection = json.loads(row["reflection_json"])
                except json.JSONDecodeError:
                    reflection = {}
                lessons = reflection.get("lessons", []) if isinstance(reflection, dict) else []
                if lessons:
                    lines.append(f"- {row['goal'][:80]}: {'; '.join(str(item) for item in lessons[:2])}")

        consolidations = self.recent_consolidations(limit=3)
        if consolidations:
            lines.append("Consolidated memory:")
            for row in consolidations:
                lines.append(f"- [{row['kind']}/{row['confidence']:.2f}] {row['summary'][:180]}")

        skills = self.all_skills(limit=3)
        if skills:
            lines.append("Reusable skills:")
            for skill in skills:
                lines.append(f"- {skill['skill_name']} rate={skill['success_rate']:.2f}")

        return "\n".join(lines) if lines else "No previous memory."

    @staticmethod
    def _skill_row(row: sqlite3.Row) -> dict[str, Any]:
        payload = dict(row)
        try:
            payload["graph"] = json.loads(payload.pop("graph_json"))
        except (KeyError, json.JSONDecodeError):
            payload["graph"] = {}
        try:
            payload["metadata"] = json.loads(payload.pop("metadata_json"))
        except (KeyError, json.JSONDecodeError):
            payload["metadata"] = {}
        try:
            payload["failure_patterns"] = json.loads(payload.pop("failure_patterns_json"))
        except (KeyError, json.JSONDecodeError):
            payload["failure_patterns"] = []
        payload["last_used"] = payload.get("last_used_at")
        return payload

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {token for token in re.findall(r"[a-z0-9_]+", text.lower()) if len(token) > 2}

    @staticmethod
    def _loads_list(value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item) for item in value]
        if not value:
            return []
        try:
            data = json.loads(str(value))
        except json.JSONDecodeError:
            return []
        if isinstance(data, list):
            return [str(item) for item in data]
        return []

    @staticmethod
    def _loads_dict(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if not value:
            return {}
        try:
            data = json.loads(str(value))
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _skill_confidence(success_count: int, failure_count: int) -> float:
        total = max(1, success_count + failure_count)
        success_rate = success_count / total
        evidence = min(1.0, total / 8.0)
        contradiction = min(success_count, failure_count) / total
        confidence = (0.42 + (success_rate * 0.38) + (evidence * 0.2)) * (1.0 - contradiction * 0.35)
        return round(max(0.05, min(0.98, confidence)), 4)

    @staticmethod
    def _skill_trust_score(
        *,
        success_rate: float,
        confidence: float,
        decay_score: float,
        metadata: dict[str, Any],
        failure_patterns: list[str],
    ) -> float:
        sensitive_tools = metadata.get("sensitive_tools") or []
        trust = (0.48 * success_rate) + (0.34 * confidence) + (0.18 * (1.0 - decay_score))
        trust -= min(0.16, len(failure_patterns) * 0.035)
        if sensitive_tools:
            trust -= 0.05
        return round(max(0.02, min(0.99, trust)), 4)

    @staticmethod
    def _next_skill_status(
        *,
        current_status: str,
        success_rate: float,
        confidence: float,
        trust_score: float,
        evidence_count: int,
    ) -> str:
        if current_status == "merged":
            return "merged"
        if evidence_count >= 4 and trust_score < 0.28:
            return "retired"
        if evidence_count >= 3 and trust_score < 0.36:
            return "quarantined"
        if evidence_count >= 5 and success_rate >= 0.85 and confidence >= 0.72 and trust_score >= 0.78:
            return "promoted"
        if current_status == "retired" and trust_score < 0.5:
            return "retired"
        return "active"
