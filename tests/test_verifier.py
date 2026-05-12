from jarvis.executor import ExecutionResult
from jarvis.planner import PlanStep
from jarvis.verifier import VerificationResult, verify_step


def test_verify_step_fallback_uses_execution_status():
    step = PlanStep(step=1, tool="respond", input={"message": "ok"})
    result = ExecutionResult(True, "ok")
    assert verify_step({"goal": "say ok"}, step, result) is True


def test_verification_result_schema():
    result = VerificationResult(
        valid=False,
        confidence=0.7,
        reason="output did not match expected outcome",
        complete=False,
    )
    assert result.safe_dump()["valid"] is False
