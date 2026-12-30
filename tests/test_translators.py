import json
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from mangatl.errors import ConfigError, TranslationError, TranslationPendingError
from mangatl.models import Language, TextLine, TranslationRequest
from mangatl.translate import translators
from tests.fake_llm import fake_llm

REQUEST = TranslationRequest(
    source=Language.EN, lines=(TextLine(0, "Hello"), TextLine(1, "Who?")), context=(), glossary={}
)
REPLY_TEXT = json.dumps({"translations": [{"id": 0, "text": "Halo"}, {"id": 1, "text": "Siapa?"}]})


def openai_reply(_path: str, _body: object) -> tuple[int, object]:
    return 200, {"choices": [{"message": {"content": REPLY_TEXT}}]}


def anthropic_reply(_path: str, _body: object) -> tuple[int, object]:
    return 200, {"content": [{"type": "text", "text": REPLY_TEXT}]}


def gemini_reply(_path: str, _body: object) -> tuple[int, object]:
    return 200, {"candidates": [{"content": {"parts": [{"text": REPLY_TEXT}]}}]}


# nama -> (variabel kunci, responder, header auth yang diharapkan, path yang diharapkan)
API_CASES: dict[str, tuple[str, Callable[[str, object], tuple[int, object]], str, str]] = {
    "openai": ("OPENAI_API_KEY", openai_reply, "authorization", "/chat/completions"),
    "groq": ("GROQ_API_KEY", openai_reply, "authorization", "/chat/completions"),
    "openrouter": ("OPENROUTER_API_KEY", openai_reply, "authorization", "/chat/completions"),
    "deepseek": ("DEEPSEEK_API_KEY", openai_reply, "authorization", "/chat/completions"),
    "anthropic": ("ANTHROPIC_API_KEY", anthropic_reply, "x-api-key", "/v1/messages"),
    "gemini": ("GEMINI_API_KEY", gemini_reply, "x-goog-api-key", ":generateContent"),
}
FILE_TRANSLATOR = "kiro"


def test_every_translator_has_a_contract_case() -> None:
    assert set(translators.names()) == set(API_CASES) | {FILE_TRANSLATOR}


@pytest.mark.parametrize("name", sorted(API_CASES))
def test_api_translator_contract(name: str) -> None:
    key_var, responder, auth_header, path_part = API_CASES[name]
    with fake_llm(responder) as server:
        env = {key_var: "kunci-uji", f"MANGATL_{name.upper()}_BASE_URL": server.url}
        result = translators.get(name)(env).translate(REQUEST)
        assert result == ("Halo", "Siapa?")
        recorded = server.requests[0]
        assert path_part in recorded.path
        assert "kunci-uji" in recorded.headers[auth_header]
        assert "Hello" in json.dumps(recorded.body)


@pytest.mark.parametrize("name", sorted(API_CASES))
def test_missing_api_key_names_the_variable(name: str) -> None:
    with pytest.raises(ConfigError, match=API_CASES[name][0]):
        translators.get(name)({})


def test_model_can_be_overridden_by_env() -> None:
    with fake_llm(openai_reply) as server:
        env = {
            "OPENAI_API_KEY": "k",
            "MANGATL_OPENAI_BASE_URL": server.url,
            "MANGATL_OPENAI_MODEL": "model-lain",
        }
        translators.get("openai")(env).translate(REQUEST)
        assert server.requests[0].body["model"] == "model-lain"  # type: ignore[index]


def test_malformed_reply_is_a_translation_error() -> None:
    with fake_llm(lambda _p, _b: (200, {"unexpected": 1})) as server:
        env = {"OPENAI_API_KEY": "k", "MANGATL_OPENAI_BASE_URL": server.url}
        with pytest.raises(TranslationError):
            translators.get("openai")(env).translate(REQUEST)


def file_env(path: Path) -> Mapping[str, str]:
    return {"MANGATL_TRANSLATIONS": str(path)}


def test_file_translator_exports_pending_then_reads_answers(tmp_path: Path) -> None:
    path = tmp_path / "translations.json"
    translator = translators.get(FILE_TRANSLATOR)(file_env(path))
    with pytest.raises(TranslationPendingError, match="2"):
        translator.translate(REQUEST)
    assert json.loads(path.read_text()) == {"Hello": "", "Who?": ""}

    path.write_text(json.dumps({"Hello": "Halo", "Who?": "Siapa?"}))
    assert translator.translate(REQUEST) == ("Halo", "Siapa?")


def test_file_translator_keeps_existing_answers_and_asks_only_for_missing(tmp_path: Path) -> None:
    path = tmp_path / "translations.json"
    path.write_text(json.dumps({"Hello": "Halo"}))
    translator = translators.get(FILE_TRANSLATOR)(file_env(path))
    with pytest.raises(TranslationPendingError, match="1"):
        translator.translate(REQUEST)
    assert json.loads(path.read_text()) == {"Hello": "Halo", "Who?": ""}


def test_file_translator_rejects_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "translations.json"
    path.write_text("[1, 2]")
    with pytest.raises(TranslationError, match="translations.json"):
        translators.get(FILE_TRANSLATOR)(file_env(path)).translate(REQUEST)


def test_gemini_default_model_is_current() -> None:
    with fake_llm(gemini_reply) as server:
        env = {"GEMINI_API_KEY": "k", "MANGATL_GEMINI_BASE_URL": server.url}
        translators.get("gemini")(env).translate(REQUEST)
        assert server.requests[0].path.endswith("/models/gemini-helium:generateContent")
