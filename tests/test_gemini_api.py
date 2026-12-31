import json
from collections.abc import Mapping

import pytest

from mangatl.errors import ApiError
from mangatl.gemini_api import generate_json_text
from tests.fake_llm import Responder, fake_llm


def call(url: str) -> str:
    return generate_json_text(
        base_url=url, api_key="k", model="m", system="s", parts=[{"text": "x"}]
    )


def respond_with(candidate: Mapping[str, object]) -> Responder:
    return lambda _p, _b: (200, {"candidates": [candidate]})


def test_thought_parts_are_ignored() -> None:
    candidate = {
        "content": {
            "parts": [
                {"text": "Saya akan membaca gambar...", "thought": True},
                {"text": json.dumps({"texts": []})},
            ]
        },
        "finishReason": "STOP",
    }
    with fake_llm(respond_with(candidate)) as server:
        assert call(server.url) == '{"texts": []}'


def test_truncated_reply_is_reported_as_such() -> None:
    candidate = {
        "content": {"parts": [{"text": '{"texts": [{"id": 0'}]},
        "finishReason": "MAX_TOKENS",
    }
    with fake_llm(respond_with(candidate)) as server, pytest.raises(ApiError, match="terpotong"):
        call(server.url)


def test_blocked_reply_is_reported_as_such() -> None:
    candidate = {"content": {"parts": []}, "finishReason": "SAFETY"}
    with fake_llm(respond_with(candidate)) as server, pytest.raises(ApiError, match="SAFETY"):
        call(server.url)


def test_candidate_without_content_is_reported_with_reason() -> None:
    blocked = respond_with({"finishReason": "PROHIBITED_CONTENT"})
    with fake_llm(blocked) as server, pytest.raises(ApiError, match="PROHIBITED_CONTENT"):
        call(server.url)
