from jarvis.deterministic_verifier import DeterministicVerifier
from jarvis.executor import ExecutionResult
from jarvis.planner import PlanStep


def test_deterministic_verifier_validates_downloaded_file(tmp_path):
    target = tmp_path / "data.csv"
    target.write_text("x,y\n1,2\n", encoding="utf-8")
    verifier = DeterministicVerifier()
    step = PlanStep(step=1, tool="download_file", input={"destination": str(target)})
    result = ExecutionResult(True, "Downloaded file.", {"destination": str(target)})

    verdict = verifier.verify_step({}, step, result, {})

    assert verdict.decided
    assert verdict.valid
    assert verdict.checks["file_exists"] is True


def test_deterministic_verifier_rejects_invalid_json():
    verifier = DeterministicVerifier()

    assert verifier.valid_json({"ok": True})
    assert not verifier.valid_json("{not json")


def test_deterministic_verifier_defers_semantic_response():
    verifier = DeterministicVerifier()
    step = PlanStep(step=1, tool="respond", input={"message": "maybe"})
    result = ExecutionResult(True, "maybe")

    verdict = verifier.verify_step({}, step, result, {})

    assert not verdict.decided
    assert "semantic" in verdict.reason.lower()
