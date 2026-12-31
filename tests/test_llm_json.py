import pytest

from mangatl.llm_json import json_payload, preview


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('Berikut hasilnya:\n{"a": 1}\nSemoga membantu.', '{"a": 1}'),
        ('Hasil: ```json\n{"a": [1, {"b": "}"}]}\n``` selesai', '{"a": [1, {"b": "}"}]}'),
    ],
)
def test_json_payload_extracts_the_json_object(text: str, expected: str) -> None:
    assert json_payload(text) == expected


def test_json_payload_returns_text_when_no_json_found() -> None:
    assert json_payload("tidak ada json") == "tidak ada json"


def test_preview_is_short_and_single_line() -> None:
    shown = preview("baris satu\nbaris dua " + "x" * 500)
    assert "\n" not in shown
    assert len(shown) <= 163
    assert shown.startswith("baris satu baris dua")
