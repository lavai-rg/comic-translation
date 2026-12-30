"""Penerjemah generik di atas klien LLM mana pun."""

from typing import Protocol

from mangatl.models import TranslationRequest
from mangatl.translate.prompt import SYSTEM_PROMPT, build_user_message, parse_reply


class LlmClient(Protocol):
    """Satu panggilan teks-ke-teks ke penyedia LLM."""

    def complete(self, system: str, user: str) -> str:
        """Kirim prompt dan kembalikan teks balasan.

        Raises:
            TranslationError: jaringan, otorisasi, atau bentuk respons tidak valid.
        """
        ...


class LlmTranslator:
    """Menyusun prompt, memanggil klien, lalu memvalidasi balasan."""

    def __init__(self, client: LlmClient) -> None:
        self._client = client

    def translate(self, request: TranslationRequest) -> tuple[str, ...]:
        reply = self._client.complete(SYSTEM_PROMPT, build_user_message(request))
        return parse_reply(reply, request)
