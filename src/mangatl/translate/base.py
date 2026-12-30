"""Kontrak penerjemah."""

from collections.abc import Callable, Mapping
from typing import Protocol

from mangatl.models import TranslationRequest


class Translator(Protocol):
    """Menerjemahkan teks balon satu halaman ke bahasa Indonesia."""

    def translate(self, request: TranslationRequest) -> tuple[str, ...]:
        """Kembalikan terjemahan sejajar dengan ``request.lines``.

        Raises:
            TranslationError: jaringan atau API gagal, atau balasan tidak valid.
            TranslationPendingError: terjemahan menunggu diisi manual.
        """
        ...


TranslatorFactory = Callable[[Mapping[str, str]], Translator]
"""Membuat penerjemah dari environment. Raises ConfigError jika konfigurasi wajib kurang."""
