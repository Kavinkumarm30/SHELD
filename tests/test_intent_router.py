from jarvis.intent_router import IntentRouter
from jarvis.schema import Intent


def test_router_handles_open_app_without_llm():
    routed = IntentRouter().route("open notepad")
    assert not routed.use_llm
    assert routed.command.intent == Intent.OPEN_APP
    assert routed.command.app == "notepad"


def test_router_sends_code_generation_to_llm():
    routed = IntentRouter().route("write python code to sort a list")
    assert routed.use_llm
    assert routed.mode == "coder"


def test_router_handles_explicit_python_run():
    routed = IntentRouter().route("run python code: print(sum(range(3)))")
    assert not routed.use_llm
    assert routed.mode == "coder"
    assert routed.command.intent == Intent.CODE_RUN
    assert routed.command.requires_confirmation


def test_router_switches_modes():
    routed = IntentRouter().route("switch to coder mode")
    assert routed.mode == "coder"
    assert routed.command.intent == Intent.CONVERSATIONAL_RESPONSE
