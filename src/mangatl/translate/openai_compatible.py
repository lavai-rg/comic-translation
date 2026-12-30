"""Klien API gaya OpenAI ``/chat/completions`` (OpenAI, Groq, OpenRouter, DeepSeek, Ollama)."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from mangatl.errors import TranslationError
from mangatl.translate.base import Translator, TranslatorFactory
from mangatl.translate.config import require_env, setting
from mangatl.translate.http import post_json
from mangatl.translate.llm import LlmTranslator

TEMPERATURE = 0.2


@dataclass(frozen=True, slots=True)
class Preset:
    """Nilai bawaan satu penyedia. Model bisa diganti lewat ``MANGATL_<NAMA>_MODEL``."""

    base_url: str
    key_env: str
    model: str


PRESETS: Mapping[str, Preset] = {
    "openai": Preset("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
    "groq": Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openrouter": Preset(
        "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "google/gemini-2.5-flash"
    ),
    "deepseek": Preset("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
}


class _Message(BaseModel):
    content: str


class _Choice(BaseModel):
    message: _Message


class _Response(BaseModel):
    choices: list[_Choice]


class OpenAiCompatibleClient:
    """Memanggil ``{base_url}/chat/completions``."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._model = model

    def complete(self, system: str, user: str) -> str:
        data = post_json(
            self._url,
            {"Authorization": f"Bearer {self._api_key}"},
            {
                "model": self._model,
                "temperature": TEMPERATURE,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        try:
            return _Response.model_validate(data).choices[0].message.content
        except (ValidationError, IndexError) as error:
            raise TranslationError("Bentuk respons API tidak dikenali") from error


def openai_compatible_factory(name: str, preset: Preset) -> TranslatorFactory:
    """Buat factory penerjemah untuk satu ``preset`` penyedia."""

    def create(env: Mapping[str, str]) -> Translator:
        client = OpenAiCompatibleClient(
            base_url=setting(env, name, "BASE_URL", preset.base_url),
            api_key=require_env(env, preset.key_env),
            model=setting(env, name, "MODEL", preset.model),
        )
        return LlmTranslator(client)

    return create
