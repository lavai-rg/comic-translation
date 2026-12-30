"""POST JSON dengan timeout, retry terbatas, dan batas ukuran respons (hanya stdlib)."""

import json
import random
import time
from collections.abc import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from mangatl.errors import TranslationError

MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 60.0
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_BACKOFF_SECONDS = 8.0


class _Retryable(Exception):
    """Kegagalan sementara yang boleh diulang."""


def post_json(
    url: str,
    headers: Mapping[str, str],
    payload: object,
    *,
    timeout: float = TIMEOUT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> object:
    """Kirim ``payload`` sebagai JSON dan kembalikan JSON respons.

    Percobaan ulang (maksimal ``MAX_ATTEMPTS``) hanya untuk 429/5xx dan gangguan jaringan,
    dengan backoff eksponensial dan jitter.

    Raises:
        TranslationError: skema bukan http/https, status 4xx lain, respons terlalu besar atau
            bukan JSON, atau semua percobaan gagal. Pesan tidak memuat header (kunci API).
    """
    if urlparse(url).scheme not in {"http", "https"}:
        raise TranslationError("URL harus memakai skema http atau https")
    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    last_error = _Retryable("tidak ada percobaan")
    for attempt in range(MAX_ATTEMPTS):
        if attempt:
            sleep(min(2.0**attempt, _MAX_BACKOFF_SECONDS) * (0.5 + random.random() / 2))
        try:
            return _send(request, timeout)
        except _Retryable as error:
            last_error = error
    raise TranslationError(f"Permintaan gagal setelah {MAX_ATTEMPTS} percobaan: {last_error}")


def _send(request: Request, timeout: float) -> object:
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        if error.code in _RETRY_STATUSES:
            raise _Retryable(f"HTTP {error.code}") from error
        raise TranslationError(f"API menolak permintaan: HTTP {error.code}") from error
    except (URLError, TimeoutError, ConnectionError) as error:
        raise _Retryable(f"jaringan: {error}") from error
    if len(body) > MAX_RESPONSE_BYTES:
        raise TranslationError("Respons API terlalu besar")
    try:
        return json.loads(body)
    except ValueError as error:
        raise TranslationError("Respons API bukan JSON") from error
