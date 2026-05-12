from jarvis.reflection import ReflectionEngine


def test_reflection_falls_back_to_deterministic_summary():
    state = {
        "results": [{"tool": "respond", "ok": True, "verified": True}],
        "errors": [{"tool": "download_file", "message": "network unavailable"}],
        "replanning": {"strategies_used": ["alternative_tool"]},
    }

    reflection = ReflectionEngine().reflect(state, "done")

    assert reflection["successes"]
    assert reflection["failures"]
    assert reflection["lessons"]
