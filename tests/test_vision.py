from jarvis.vision import VisionAwareness


def test_vision_awareness_uses_window_titles_without_screenshot():
    environment = {
        "active_window": "Download failed - Browser",
        "open_windows": ["Visual Studio Code", "Save As"],
    }

    snapshot = VisionAwareness(cache_seconds=0).get_visual_snapshot(environment)

    assert snapshot["active_window"] == "Download failed - Browser"
    assert any("possible_error_window" in hint for hint in snapshot["ui_hints"])
    assert any("developer_tool_visible" in hint for hint in snapshot["ui_hints"])
