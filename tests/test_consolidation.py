from jarvis.consolidation import CognitiveCompressor, MemoryConsolidator
from jarvis.memory import MemoryStore


def test_memory_consolidator_summarizes_runtime_events(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    memory.record_event(event="tool_executed", payload={"tool": "search_file", "status": "success"})
    memory.record_event(event="tool_executed", payload={"tool": "download_file", "status": "failed"})
    memory.record_reflection(
        task_id=None,
        goal="download csv",
        reflection={"lessons": ["download_file failed once"], "failures": ["network unavailable"]},
    )

    summaries = MemoryConsolidator(memory).consolidate()
    context = memory.compressed_context_for_prompt("download csv")

    assert summaries
    assert "Consolidated memory" in context


def test_cognitive_compressor_trims_world_state():
    world_state = {
        "open_apps": [f"App {index}" for index in range(20)],
        "known_files": [f"file_{index}.csv" for index in range(20)],
        "environment": {"active_window": "VS Code", "network": True, "ram_usage": {"available_mb": 1024}},
        "vision": {"ui_hints": ["developer_tool_visible:VS Code"], "ocr_text": ["Ready"]},
    }

    compressed = CognitiveCompressor().compress_world_state(world_state)

    assert compressed["active_window"] == "VS Code"
    assert len(compressed["open_apps"]) <= 6
    assert compressed["vision"]["ui_hints"]
