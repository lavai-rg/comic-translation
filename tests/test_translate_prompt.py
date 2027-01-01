import json

import pytest

from mangatl.errors import TranslationError
from mangatl.models import Language, TextKind, TextLine, TranslationRequest
from mangatl.translate.prompt import SYSTEM_PROMPT, build_user_message, parse_reply

REQUEST = TranslationRequest(
    source=Language.JA,
    lines=(TextLine(0, "こんにちは"), TextLine(1, "誰?"), TextLine(2, "ガチ", TextKind.FREE)),
    context=("Halo.",),
    glossary={"ナルト": "Naruto"},
)


def test_user_message_carries_everything_the_model_needs() -> None:
    message = json.loads(build_user_message(REQUEST))
    assert message["source_language"] == "Japanese"
    assert message["target_language"] == "Indonesian"
    assert message["glossary"] == {"ナルト": "Naruto"}
    assert message["previous_lines"] == ["Halo."]
    assert message["lines"] == [
        {"id": 0, "kind": "bubble", "text": "こんにちは"},
        {"id": 1, "kind": "bubble", "text": "誰?"},
        {"id": 2, "kind": "free", "text": "ガチ"},
    ]


def test_system_prompt_demands_json_only() -> None:
    assert "JSON" in SYSTEM_PROMPT
    assert "Indonesia" in SYSTEM_PROMPT
    assert "free" in SYSTEM_PROMPT and "onomatope" in SYSTEM_PROMPT


def reply(items: list[dict[str, object]]) -> str:
    return json.dumps({"translations": items})


def test_parse_orders_by_request_not_by_reply() -> None:
    text = reply(
        [{"id": 1, "text": "Siapa?"}, {"id": 2, "text": "KRAK"}, {"id": 0, "text": "Halo"}]
    )
    assert parse_reply(text, REQUEST) == ("Halo", "Siapa?", "KRAK")


def test_parse_accepts_markdown_fence() -> None:
    items = [{"id": 0, "text": "a"}, {"id": 1, "text": "b"}, {"id": 2, "text": "c"}]
    text = "```json\n" + reply(items) + "\n```"
    assert parse_reply(text, REQUEST) == ("a", "b", "c")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("bukan json", "bukan JSON"),
        (json.dumps({"hasil": []}), "format"),
        (reply([{"id": 0, "text": "a"}]), "id"),
        (reply([{"id": i, "text": "x"} for i in range(4)]), "id"),
        (reply([{"id": 0, "text": "a"}, {"id": 0, "text": "b"}, {"id": 2, "text": "c"}]), "id"),
        (reply([{"id": 0, "text": ""}, {"id": 1, "text": "b"}, {"id": 2, "text": "c"}]), "kosong"),
    ],
)
def test_parse_rejects_bad_replies(text: str, message: str) -> None:
    with pytest.raises(TranslationError, match=message):
        parse_reply(text, REQUEST)


def test_length_budget_and_previous_translation_are_sent_when_set() -> None:
    request = TranslationRequest(
        source=Language.EN,
        lines=(
            TextLine(0, "Hello", max_chars=12, previous="Halo, apa kabar semuanya?"),
            TextLine(1, "Bye"),
        ),
        context=(),
        glossary={},
    )
    first, second = json.loads(build_user_message(request))["lines"]
    assert first["max_chars"] == 12
    assert first["previous_too_long"] == "Halo, apa kabar semuanya?"
    assert "max_chars" not in second and "previous_too_long" not in second


def test_system_prompt_explains_the_length_budget() -> None:
    assert "max_chars" in SYSTEM_PROMPT and "previous_too_long" in SYSTEM_PROMPT
