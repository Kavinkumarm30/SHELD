from pathlib import Path

from jarvis.config import AppConfig
from jarvis.executor import WindowsExecutor
from jarvis.schema import AssistantCommand, Intent


def make_config(tmp_path: Path, dry_run: bool = True) -> AppConfig:
    return AppConfig(
        dry_run=dry_run,
        tts_enabled=False,
        allowed_roots=[tmp_path],
        log_dir=tmp_path / "logs",
        sandbox_root=tmp_path / "sandbox",
        code_timeout_seconds=3,
    )


def test_open_app_dry_run(tmp_path):
    executor = WindowsExecutor(make_config(tmp_path))
    result = executor.execute(AssistantCommand(intent=Intent.OPEN_APP, app="notepad"))
    assert result.ok
    assert "Dry run" in result.message


def test_unknown_app_uses_safe_start_fallback_in_dry_run(tmp_path):
    executor = WindowsExecutor(make_config(tmp_path))
    result = executor.execute(AssistantCommand(intent=Intent.OPEN_APP, app="definitely-not-real"))
    assert result.ok
    assert "Windows start fallback" in result.message


def test_file_search_within_allowed_root(tmp_path):
    target = tmp_path / "notes_report.txt"
    target.write_text("hello", encoding="utf-8")
    executor = WindowsExecutor(make_config(tmp_path))
    result = executor.execute(
        AssistantCommand(intent=Intent.FILE_SEARCH, query="report", path=str(tmp_path))
    )
    assert result.ok
    assert str(target) in result.data["matches"]


def test_delete_requires_confirmation(tmp_path):
    target = tmp_path / "old.txt"
    target.write_text("delete me", encoding="utf-8")
    executor = WindowsExecutor(make_config(tmp_path))
    command = AssistantCommand(intent=Intent.FILE_DELETE, path=str(target))
    result = executor.execute(command)
    assert result.needs_confirmation
    assert target.exists()


def test_confirmed_delete_dry_run_does_not_remove_file(tmp_path):
    target = tmp_path / "old.txt"
    target.write_text("delete me", encoding="utf-8")
    executor = WindowsExecutor(make_config(tmp_path, dry_run=True))
    command = AssistantCommand(intent=Intent.FILE_DELETE, path=str(target), confirmed=True)
    result = executor.execute(command)
    assert result.ok
    assert target.exists()


def test_python_sandbox_runs_safe_code(tmp_path):
    executor = WindowsExecutor(make_config(tmp_path))
    command = AssistantCommand(
        intent=Intent.CODE_RUN,
        code="print(sum(range(5)))",
        confirmed=True,
    )
    result = executor.execute(command)
    assert result.ok
    assert "10" in result.message


def test_python_sandbox_blocks_unsafe_import(tmp_path):
    executor = WindowsExecutor(make_config(tmp_path))
    command = AssistantCommand(
        intent=Intent.CODE_RUN,
        code="import os\nprint(os.listdir('.'))",
        confirmed=True,
    )
    result = executor.execute(command)
    assert not result.ok
    assert "not allowed" in result.message


def test_execute_tool_open_app_dry_run(tmp_path):
    executor = WindowsExecutor(make_config(tmp_path))
    result = executor.execute_tool("open_app", {"app": "notepad"})
    assert result.ok
    assert result.data["tool"] == "open_app"


def test_execute_tool_run_code_requires_confirmation(tmp_path):
    executor = WindowsExecutor(make_config(tmp_path))
    result = executor.execute_tool("run_code", {"code": "print(1)"})
    assert result.needs_confirmation


def test_execute_tool_download_file_dry_run(tmp_path):
    executor = WindowsExecutor(make_config(tmp_path))
    result = executor.execute_tool(
        "download_file",
        {"url": "https://example.com/data.csv", "destination": str(tmp_path / "data.csv")},
    )
    assert result.ok
    assert "would download" in result.message
