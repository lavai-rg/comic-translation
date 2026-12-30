"""Kontrak mesin OCR."""

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from PIL import Image

from mangatl.models import Language


class Ocr(Protocol):
    """Membaca teks dari potongan gambar balon."""

    def read(self, images: Sequence[Image.Image], language: Language) -> tuple[str, ...]:
        """Kembalikan teks sejajar dengan ``images``. Gambar tanpa teks menghasilkan string kosong.

        Raises:
            ApiError: panggilan ke layanan OCR gagal.
            OcrError: balasan layanan tidak valid.
        """
        ...


OcrFactory = Callable[[Mapping[str, str]], Ocr]
"""Membuat mesin OCR dari environment. Raises ConfigError jika konfigurasi wajib kurang."""
