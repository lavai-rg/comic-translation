"""Panggilan Gemini ``generateContent`` yang dipakai bersama (terjemahan teks dan OCR gambar)."""

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ValidationError

from mangatl.errors import ApiError
from mangatl.http import post_json

DEFAULT_URL = "https://generativelanguage.googleapis.com/v1beta"
# Disarankan Google untuk proyek baru (aistudio.google.com/docs/models): stabil, free tier, input
# gambar. gemini-2.5-flash sudah deprecated dan mengembalikan 404 untuk proyek baru.
DEFAULT_MODEL = "gemini-helium"
TEMPERATURE = 0.2

Part = Mapping[str, object]


class _Part(BaseModel):
    text: str = ""


class _Content(BaseModel):
    parts: list[_Part]


class _Candidate(BaseModel):
    content: _Content


class _Response(BaseModel):
    candidates: list[_Candidate]


def generate_json_text(
    *, base_url: str, api_key: str, model: str, system: str, parts: Sequence[Part]
) -> str:
    """Kirim ``parts`` (teks atau ``inlineData``) dan kembalikan teks balasan berformat JSON.

    Raises:
        ApiError: jaringan atau API gagal, bentuk respons tidak dikenali, atau balasan kosong.
    """
    data = post_json(
        f"{base_url.rstrip('/')}/models/{model}:generateContent",
        {"x-goog-api-key": api_key},
        {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": list(parts)}],
            "generationConfig": {
                "temperature": TEMPERATURE,
                "responseMimeType": "application/json",
            },
        },
    )
    try:
        reply_parts = _Response.model_validate(data).candidates[0].content.parts
    except (ValidationError, IndexError) as error:
        raise ApiError("Bentuk respons API tidak dikenali") from error
    text = "".join(part.text for part in reply_parts)
    if not text:
        raise ApiError("Respons API tidak berisi teks")
    return text
