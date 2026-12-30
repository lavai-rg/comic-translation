"""Cache hasil per halaman (JSON) supaya proses bisa dilanjutkan tanpa memanggil ulang API."""

import hashlib
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, ValidationError

from mangatl.models import Box, BubbleText, TextKind

CACHE_VERSION = 2

BoxTuple = tuple[int, int, int, int]


class CachedBubble(BaseModel):
    """Satu balon atau teks bebas hasil OCR, beserta terjemahannya bila sudah ada."""

    bubble: BoxTuple
    text: BoxTuple
    kind: TextKind = TextKind.BUBBLE
    source: str
    translation: str | None = None

    def to_bubble_text(self) -> BubbleText:
        return BubbleText(Box(*self.bubble), Box(*self.text), self.kind)


class PageCache(BaseModel):
    """Hasil analisis dan terjemahan satu halaman."""

    version: int = CACHE_VERSION
    sha256: str
    ocr: str
    bubbles: list[CachedBubble]
    translator: str | None = None

    def use_translator(self, translator: str) -> None:
        """Buang terjemahan dari penerjemah lain supaya diterjemahkan ulang oleh ``translator``."""
        if self.translator == translator:
            return
        self.translator = translator
        for bubble in self.bubbles:
            bubble.translation = None


def page_hash(data: bytes) -> str:
    """SHA-256 heksadesimal dari byte halaman."""
    return hashlib.sha256(data).hexdigest()


def cache_path(work_dir: Path, index: int) -> Path:
    """Lokasi file cache halaman ke-``index``."""
    return work_dir / f"page-{index + 1:04d}.json"


def load(path: Path, sha256: str, ocr: str) -> PageCache | None:
    """Baca cache yang cocok dengan isi halaman dan mesin OCR. File rusak dianggap tidak ada."""
    if not path.is_file():
        return None
    try:
        cached = PageCache.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None
    valid = cached.version == CACHE_VERSION and cached.sha256 == sha256 and cached.ocr == ocr
    return cached if valid else None


def save(path: Path, cached: PageCache) -> None:
    """Tulis cache secara atomik."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        handle.write(cached.model_dump_json(indent=2))
    os.replace(handle.name, path)
