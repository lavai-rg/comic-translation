"""Sumber: dokumen PDF, tiap halaman dirender ke PNG."""

from collections.abc import Iterator
from pathlib import Path

import pypdfium2 as pdfium

from mangatl.errors import SourceError
from mangatl.imaging import to_png_bytes
from mangatl.models import Page
from mangatl.sources import common

TARGET_LONG_SIDE = 2200
MAX_SCALE = 4.0


class PdfSource:
    """Merender halaman PDF dengan sisi terpanjang sekitar ``TARGET_LONG_SIDE`` piksel."""

    def can_open(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def pages(self, path: Path) -> Iterator[Page]:
        try:
            document = pdfium.PdfDocument(path)
        except pdfium.PdfiumError as error:
            raise SourceError(f"PDF rusak atau terkunci: {path.name}") from error
        try:
            count = len(document)
            if not 0 < count <= common.MAX_PAGES:
                raise SourceError(f"Jumlah halaman PDF tidak valid: {count}")
            for index in range(count):
                yield Page(index, f"page-{index + 1:04d}.png", _render(document, index))
        finally:
            document.close()


def _render(document: pdfium.PdfDocument, index: int) -> bytes:
    page = document[index]
    try:
        width, height = page.get_size()
        if max(width, height) <= 0:
            raise SourceError(f"Halaman PDF {index + 1} berukuran nol")
        scale = min(MAX_SCALE, TARGET_LONG_SIDE / max(width, height))
        image = page.render(scale=scale).to_pil().convert("RGB")
    finally:
        page.close()
    data = to_png_bytes(image, max_side=max(image.size))
    if len(data) > common.MAX_PAGE_BYTES:
        raise SourceError(f"Halaman terlalu besar: {index + 1}")
    return data
