"""OCR lokal untuk teks Jepang memakai manga-ocr (Apache-2.0), tanpa API dan tanpa kuota.

Dependensi opsional: ``pip install -e ".[local-ocr]"`` (memasang torch dan transformers).
"""

import importlib.util
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property

from PIL import Image

from mangatl.errors import ConfigError
from mangatl.models import Language
from mangatl.ocr.base import Ocr

NAME = "manga-ocr"
MODULE = "manga_ocr"
_INSTALL_HINT = (
    "manga-ocr belum terpasang. Pasang torch (CPU: pip install torch --index-url "
    'https://download.pytorch.org/whl/cpu) lalu pip install -e ".[local-ocr]"'
)


def is_available() -> bool:
    """True jika paket manga-ocr bisa diimpor."""
    return importlib.util.find_spec(MODULE) is not None


class MangaOcrEngine:
    """Memuat model saat pertama dipakai (unduh sekali dari Hugging Face, sekitar 450 MB)."""

    @cached_property
    def _model(self) -> Callable[[Image.Image], object]:
        if not is_available():
            raise ConfigError(_INSTALL_HINT)
        from manga_ocr import MangaOcr  # noqa: PLC0415 - dependensi opsional, impor saat dipakai

        model: Callable[[Image.Image], object] = MangaOcr()
        return model

    def read(self, images: Sequence[Image.Image], language: Language) -> tuple[str, ...]:
        if language is not Language.JA:
            raise ConfigError("manga-ocr hanya untuk bahasa Jepang. Pakai --ocr gemini-vision")
        return tuple(str(self._model(image)).strip() for image in images)


def create(env: Mapping[str, str]) -> Ocr:
    """Factory manga-ocr. Tidak butuh konfigurasi environment."""
    return MangaOcrEngine()
