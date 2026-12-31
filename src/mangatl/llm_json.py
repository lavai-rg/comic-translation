"""Helper bersama untuk balasan JSON dari LLM."""

import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_PREVIEW_CHARS = 160
_DECODER = json.JSONDecoder()


def json_payload(text: str) -> str:
    """Ambil bagian JSON dari balasan LLM.

    Urutan: teks utuh bila sudah JSON valid, isi pagar markdown ```json ... ```, lalu objek
    atau array JSON pertama yang valid di dalam teks (misalnya bila model menambah kalimat
    pengantar). Jika tidak ada JSON, kembalikan teks yang sudah dirapikan.
    """
    stripped = text.strip()
    candidates = [stripped, *(match.group(1) for match in _FENCE.finditer(stripped))]
    for candidate in candidates:
        if is_json(candidate):
            return candidate
    return _first_embedded_json(stripped) or stripped


def _first_embedded_json(text: str) -> str | None:
    for start, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            _, end = _DECODER.raw_decode(text, start)
        except ValueError:
            continue
        return text[start:end]
    return None


def is_json(text: str) -> bool:
    """True jika ``text`` JSON yang valid secara sintaks."""
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def preview(text: str) -> str:
    """Cuplikan satu baris balasan model untuk pesan error (maksimal sekitar 160 karakter)."""
    flat = " ".join(text.split())
    return flat if len(flat) <= _PREVIEW_CHARS else flat[:_PREVIEW_CHARS] + "..."
