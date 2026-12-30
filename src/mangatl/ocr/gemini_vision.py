"""OCR memakai Gemini vision."""

import base64
from collections.abc import Mapping, Sequence

from PIL import Image

from mangatl.config import require_env, setting
from mangatl.gemini_api import DEFAULT_URL, Part, generate_json_text
from mangatl.imaging import to_png_bytes
from mangatl.models import Language
from mangatl.ocr.base import Ocr
from mangatl.ocr.prompt import SYSTEM_PROMPT, language_hint, parse_reply

NAME = "gemini-vision"
PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-2.5-flash"
BATCH_SIZE = 20
MAX_SIDE = 1024


class GeminiVisionOcr:
    """Mengirim potongan gambar ke Gemini, maksimal ``BATCH_SIZE`` gambar per permintaan."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._base_url = base_url
        self._api_key = api_key
        self._model = model

    def read(self, images: Sequence[Image.Image], language: Language) -> tuple[str, ...]:
        texts: list[str] = []
        for start in range(0, len(images), BATCH_SIZE):
            texts.extend(self._read_batch(images[start : start + BATCH_SIZE], language))
        return tuple(texts)

    def _read_batch(self, images: Sequence[Image.Image], language: Language) -> tuple[str, ...]:
        parts: list[Part] = [{"text": language_hint(language)}]
        for index, image in enumerate(images):
            parts.append({"text": f"id {index}"})
            parts.append({"inlineData": _inline_png(image)})
        reply = generate_json_text(
            base_url=self._base_url,
            api_key=self._api_key,
            model=self._model,
            system=SYSTEM_PROMPT,
            parts=parts,
        )
        return parse_reply(reply, len(images))


def _inline_png(image: Image.Image) -> Mapping[str, str]:
    data = base64.b64encode(to_png_bytes(image, MAX_SIDE)).decode("ascii")
    return {"mimeType": "image/png", "data": data}


def create(env: Mapping[str, str]) -> Ocr:
    """Factory OCR Gemini vision. Butuh ``GEMINI_API_KEY``."""
    return GeminiVisionOcr(
        base_url=setting(env, PROVIDER, "BASE_URL", DEFAULT_URL),
        api_key=require_env(env, "GEMINI_API_KEY"),
        model=setting(env, PROVIDER, "MODEL", DEFAULT_MODEL),
    )
