"""Klien Google Gemini ``generateContent``."""

from collections.abc import Mapping

from pydantic import BaseModel, ValidationError

from mangatl.errors import TranslationError
from mangatl.translate.base import Translator
from mangatl.translate.config import require_env, setting
from mangatl.translate.http import post_json
from mangatl.translate.llm import LlmTranslator

NAME = "gemini"
TEMPERATURE = 0.2
DEFAULT_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-2.5-flash"


class _Part(BaseModel):
    text: str = ""


class _Content(BaseModel):
    parts: list[_Part]


class _Candidate(BaseModel):
    content: _Content


class _Response(BaseModel):
    candidates: list[_Candidate]


class GeminiClient:
    """Memanggil ``{base_url}/models/{model}:generateContent``."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._url = f"{base_url.rstrip('/')}/models/{model}:generateContent"
        self._api_key = api_key

    def complete(self, system: str, user: str) -> str:
        data = post_json(
            self._url,
            {"x-goog-api-key": self._api_key},
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {
                    "temperature": TEMPERATURE,
                    "responseMimeType": "application/json",
                },
            },
        )
        try:
            parts = _Response.model_validate(data).candidates[0].content.parts
        except (ValidationError, IndexError) as error:
            raise TranslationError("Bentuk respons API tidak dikenali") from error
        text = "".join(part.text for part in parts)
        if not text:
            raise TranslationError("Respons API tidak berisi teks")
        return text


def create(env: Mapping[str, str]) -> Translator:
    """Factory penerjemah Gemini. Butuh ``GEMINI_API_KEY``."""
    return LlmTranslator(
        GeminiClient(
            base_url=setting(env, NAME, "BASE_URL", DEFAULT_URL),
            api_key=require_env(env, "GEMINI_API_KEY"),
            model=setting(env, NAME, "MODEL", DEFAULT_MODEL),
        )
    )
