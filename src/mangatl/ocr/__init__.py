"""Registry mesin OCR. Mesin baru: satu file di folder ini dan satu baris di bawah."""

from mangatl.models import Language
from mangatl.ocr import gemini_vision, manga_ocr
from mangatl.ocr.base import OcrFactory
from mangatl.registry import Registry

AUTO = "auto"

ocr_engines: Registry[OcrFactory] = Registry("mesin OCR")
ocr_engines.register(gemini_vision.NAME, gemini_vision.create)
ocr_engines.register(manga_ocr.NAME, manga_ocr.create)


def choose_ocr(name: str, language: Language, *, local_available: bool) -> str:
    """Terjemahkan pilihan ``auto``: manga-ocr untuk Jepang bila terpasang, selain itu Gemini.

    Nama selain ``auto`` dikembalikan apa adanya.
    """
    if name != AUTO:
        return name
    if language is Language.JA and local_available:
        return manga_ocr.NAME
    return gemini_vision.NAME
