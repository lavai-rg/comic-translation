import json

import pytest

from mangatl.errors import TranslationError
from mangatl.models import Language, TextLine, TranslationRequest
from mangatl.translate.prompt import SYSTEM_PROMPT, build_user_message, parse_reply

REQUEST = TranslationRequest(
    source=Language.JA,
    lines=(TextLine(0, "こんにちは"), TextLine(1, "誰?")),
    context=("Halo.",),
    glossary={"ナルト": "Naruto"},
)


def test_user_message_carries_everything_the_model_needs() -> None:
    message = json.loads(build_user_message(REQUEST))
    assert message["source_language"] == "Japanese"
    assert message["target_language"] == "Indonesian"
    assert message["glossary"] == {"ナルト": "Naruto"}
    assert message["previous_lines"] == ["Halo."]
    assert message["lines"] == [{"id": 0, "text": "こんにちは"}, {"id": 1, "text": "誰?"}]


def test_system_prompt_demands_json_only() -> None:
    assert "JSON" in SYSTEM_PROMPT
    assert "Indonesia" in SYSTEM_PROMPT


def reply(items: list[dict[str, object]]) -> str:
    return json.dumps({"translations": items})


def test_parse_orders_by_request_not_by_reply() -> None:
    text = reply([{"id": 1, "text": "Siapa?"}, {"id": 0, "text": "Halo"}])
    assert parse_reply(text, REQUEST) == ("Halo", "Siapa?")


def test_parse_accepts_markdown_fence() -> None:
    text = "```json\n" + reply([{"id": 0, "text": "a"}, {"id": 1, "text": "b"}]) + "\n```"
    assert parse_reply(text, REQUEST) == ("a", "b")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("bukan json", "bukan JSON"),
        (json.dumps({"hasil": []}), "format"),
        (reply([{"id": 0, "text": "a"}]), "id"),
        (reply([{"id": 0, "text": "a"}, {"id": 1, "text": "b"}, {"id": 2, "text": "c"}]), "id"),
        (reply([{"id": 0, "text": "a"}, {"id": 0, "text": "b"}]), "id"),
        (reply([{"id": 0, "text": ""}, {"id": 1, "text": "b"}]), "kosong"),
    ],
)
def test_parse_rejects_bad_replies(text: str, message: str) -> None:
    with pytest.raises(TranslationError, match=message):
        parse_reply(text, REQUEST)
