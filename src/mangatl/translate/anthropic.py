"""Klien Anthropic Messages API."""

from collections.abc import Mapping

from pydantic import BaseModel, ValidationError

from mangatl.errors import TranslationError
from mangatl.translate.base import Translator
from mangatl.translate.config import require_env, setting
from mangatl.translate.http import post_json
from mangatl.translate.llm import LlmTranslator

NAME = "anthropic"
API_VERSION = "2023-06-01"
MAX_TOKENS = 4096
DEFAULT_URL = "https://api.anthropic.com"
DEFAULT_MODEL = "claude-sonnet-4-5"


class _Block(BaseModel):
    type: str
    text: str = ""


class _Response(BaseModel):
    content: list[_Block]


class AnthropicClient:
    """Memanggil ``{base_url}/v1/messages``."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._url = f"{base_url.rstrip('/')}/v1/messages"
        self._api_key = api_key
        self._model = model

    def complete(self, system: str, user: str) -> str:
        data = post_json(
            self._url,
            {"x-api-key": self._api_key, "anthropic-version": API_VERSION},
            {
                "model": self._model,
                "max_tokens": MAX_TOKENS,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
        )
        try:
            blocks = _Response.model_validate(data).content
        except ValidationError as error:
            raise TranslationError("Bentuk respons API tidak dikenali") from error
        text = "".join(block.text for block in blocks if block.type == "text")
        if not text:
            raise TranslationError("Respons API tidak berisi teks")
        return text


def create(env: Mapping[str, str]) -> Translator:
    """Factory penerjemah Anthropic. Butuh ``ANTHROPIC_API_KEY``."""
    return LlmTranslator(
        AnthropicClient(
            base_url=setting(env, NAME, "BASE_URL", DEFAULT_URL),
            api_key=require_env(env, "ANTHROPIC_API_KEY"),
            model=setting(env, NAME, "MODEL", DEFAULT_MODEL),
        )
    )
