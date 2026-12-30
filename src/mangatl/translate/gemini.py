"""Penerjemah berbasis Google Gemini."""

from collections.abc import Mapping

from mangatl.config import require_env, setting
from mangatl.gemini_api import DEFAULT_URL, generate_json_text
from mangatl.translate.base import Translator
from mangatl.translate.llm import LlmTranslator

NAME = "gemini"
DEFAULT_MODEL = "gemini-2.5-flash"


class GeminiClient:
    """Memanggil Gemini dengan prompt teks."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._base_url = base_url
        self._api_key = api_key
        self._model = model

    def complete(self, system: str, user: str) -> str:
        return generate_json_text(
            base_url=self._base_url,
            api_key=self._api_key,
            model=self._model,
            system=system,
            parts=[{"text": user}],
        )


def create(env: Mapping[str, str]) -> Translator:
    """Factory penerjemah Gemini. Butuh ``GEMINI_API_KEY``."""
    return LlmTranslator(
        GeminiClient(
            base_url=setting(env, NAME, "BASE_URL", DEFAULT_URL),
            api_key=require_env(env, "GEMINI_API_KEY"),
            model=setting(env, NAME, "MODEL", DEFAULT_MODEL),
        )
    )
