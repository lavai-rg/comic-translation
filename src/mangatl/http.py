"""POST JSON dengan timeout, retry terbatas, dan batas ukuran respons (hanya stdlib)."""

import json
import random
import time
from collections.abc import Callable, Mapping
from email.message import Message
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from mangatl.errors import ApiError

MAX_ATTEMPTS = 6
MAX_BACKOFF_SECONDS = 60.0
TIMEOUT_SECONDS = 120.0
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_BASE_BACKOFF_SECONDS = 4.0
_MAX_ERROR_BODY = 64 * 1024
_MAX_MESSAGE_CHARS = 300
_HINTS = {
    401: " (API key salah atau belum aktif)",
    403: " (API key tidak punya akses ke layanan atau model ini)",
    404: " (alamat atau nama model tidak ditemukan; ganti lewat MANGATL_<PENYEDIA>_MODEL)",
    429: " (kuota atau batas permintaan habis; tunggu lalu jalankan ulang)",
    503: " (server penyedia sedang penuh; jalankan ulang nanti, halaman selesai tidak diulang)",
}


class _Retryable(Exception):
    """Kegagalan sementara yang boleh diulang, dengan saran waktu tunggu dari server."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def post_json(
    url: str,
    headers: Mapping[str, str],
    payload: object,
    *,
    timeout: float = TIMEOUT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> object:
    """Kirim ``payload`` sebagai JSON dan kembalikan JSON respons.

    Percobaan ulang (maksimal ``MAX_ATTEMPTS``) hanya untuk 429/5xx dan gangguan jaringan.
    Waktu tunggu mengikuti header ``Retry-After`` bila ada, selain itu backoff eksponensial
    dengan jitter. Setiap tunggu dibatasi ``MAX_BACKOFF_SECONDS``.

    Raises:
        ApiError: skema bukan http/https, status 4xx lain, respons terlalu besar atau
            bukan JSON, atau semua percobaan gagal. Pesan memuat pesan error dari server,
            tetapi tidak pernah memuat header permintaan (kunci API).
    """
    if urlparse(url).scheme not in {"http", "https"}:
        raise ApiError("URL harus memakai skema http atau https")
    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    last_error = _Retryable("tidak ada percobaan")
    for attempt in range(MAX_ATTEMPTS):
        if attempt:
            sleep(_delay(attempt, last_error.retry_after))
        try:
            return _send(request, timeout)
        except _Retryable as error:
            last_error = error
    raise ApiError(f"Permintaan gagal setelah {MAX_ATTEMPTS} percobaan: {last_error}")


def _delay(attempt: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return min(max(retry_after, 0.0), MAX_BACKOFF_SECONDS)
    backoff = _BASE_BACKOFF_SECONDS * 2.0 ** (attempt - 1)
    return min(backoff, MAX_BACKOFF_SECONDS) * (0.75 + random.random() / 4)


def _send(request: Request, timeout: float) -> object:
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        message = f"HTTP {error.code}{_HINTS.get(error.code, '')}{_server_message(error)}"
        if error.code in _RETRY_STATUSES:
            raise _Retryable(message, _retry_after(error.headers)) from error
        raise ApiError(f"API menolak permintaan: {message}") from error
    except (URLError, TimeoutError, ConnectionError) as error:
        raise _Retryable(f"jaringan: {error}") from error
    if len(body) > MAX_RESPONSE_BYTES:
        raise ApiError("Respons API terlalu besar")
    try:
        return json.loads(body)
    except ValueError as error:
        raise ApiError("Respons API bukan JSON") from error


def _retry_after(headers: Message) -> float | None:
    """Detik dari header ``Retry-After`` berbentuk angka. Bentuk tanggal diabaikan."""
    value = (headers.get("Retry-After") or "").strip()
    try:
        return float(value)
    except ValueError:
        return None


def _server_message(error: HTTPError) -> str:
    """Pesan ``error.message`` dari badan respons JSON (format Google, OpenAI, Anthropic)."""
    try:
        data = json.loads(error.read(_MAX_ERROR_BODY))
    except (OSError, ValueError):
        return ""
    detail = data.get("error") if isinstance(data, dict) else None
    message = detail.get("message") if isinstance(detail, dict) else None
    if not isinstance(message, str) or not message.strip():
        return ""
    return f": {message.strip()[:_MAX_MESSAGE_CHARS]}"
