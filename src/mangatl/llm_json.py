"""Helper bersama untuk balasan JSON dari LLM."""

import json
import re

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def unwrap_fence(text: str) -> str:
    """Buang pagar markdown ```json ... ``` bila ada, lalu rapikan spasi."""
    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    return fenced.group(1) if fenced else stripped


def is_json(text: str) -> bool:
    """True jika ``text`` JSON yang valid secara sintaks."""
    try:
        json.loads(text)
    except ValueError:
        return False
    return True
