import pytest

from jarvis.parser import CommandParser, ParserError
from jarvis.schema import Intent


def test_parse_plain_json_command():
    command = CommandParser().parse(
        '{"intent":"open_app","app":"chrome","action":"search","query":"youtube","response":"Opening Chrome.","confidence":0.9}'
    )
    assert command.intent == Intent.OPEN_APP
    assert command.app == "chrome"
    assert command.confirmed is False


def test_parse_fenced_json_command():
    command = CommandParser().parse(
        '```json\n{"intent":"conversational_response","response":"Hello there.","confidence":0.8}\n```'
    )
    assert command.intent == Intent.CONVERSATIONAL_RESPONSE
    assert command.response == "Hello there."


def test_delete_requires_confirmation_even_if_llm_claims_confirmed():
    command = CommandParser().parse(
        '{"intent":"file_delete","path":"C:/tmp/demo.txt","requires_confirmation":false,"confirmed":true}'
    )
    assert command.requires_confirmation is True
    assert command.confirmed is False


def test_missing_required_field_is_rejected():
    with pytest.raises(ParserError):
        CommandParser().parse('{"intent":"open_app","response":"Opening it."}')


def test_unknown_keys_are_rejected():
    with pytest.raises(ParserError):
        CommandParser().parse(
            '{"intent":"conversational_response","response":"ok","shell":"del *"}'
        )


def test_parse_messy_llm_output_with_embedded_json():
    command = CommandParser().parse(
        'Sure. Here is the plan: {"intent":"open_app","app":"notepad","response":"Opening notepad."} Done.'
    )
    assert command.intent == Intent.OPEN_APP
    assert command.app == "notepad"


def test_parse_with_recovery_uses_callback():
    attempts = []

    def repair(_bad_output, error, attempt):
        attempts.append((str(error), attempt))
        return '{"intent":"conversational_response","response":"Recovered safely."}'

    command = CommandParser(max_retries=3).parse_with_recovery("not json", repair)
    assert command.intent == Intent.CONVERSATIONAL_RESPONSE
    assert command.response == "Recovered safely."
    assert attempts
