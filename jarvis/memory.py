from __future__ import annotations

import json
import logging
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
                """
            )
            self._ensure_column(conn, "tasks", "state_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "task_steps", "verification_json", "TEXT NOT NULL DEFAULT '{}'")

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

        return "\n".join(lines) if lines else "No previous memory."
