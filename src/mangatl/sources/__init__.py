"""Registry sumber halaman. Format baru: satu file di folder ini dan satu baris di bawah."""

import os
from collections.abc import Iterator
from pathlib import Path

from mangatl.errors import SourceError, UnsupportedFormatError
from mangatl.models import Page
from mangatl.registry import Registry
from mangatl.sources.base import Source
from mangatl.sources.cbz import CbzSource
from mangatl.sources.djvu import DjvuSource
from mangatl.sources.epub import EpubSource
from mangatl.sources.folder import FolderSource
from mangatl.sources.pdf import PdfSource
from mangatl.sources.seven_zip import SevenZipSource

sources: Registry[Source] = Registry("sumber")
sources.register("folder", FolderSource())
sources.register("cbz", CbzSource())
sources.register("pdf", PdfSource())
sources.register("archive-7z", SevenZipSource(os.environ))
sources.register("epub", EpubSource())
sources.register("djvu", DjvuSource(os.environ))


def open_pages(path: Path) -> Iterator[Page]:
    """Pilih sumber yang cocok untuk ``path`` lalu hasilkan halamannya.

    Raises:
        SourceError: path tidak ada atau isinya tidak bisa dibaca.
        UnsupportedFormatError: tidak ada sumber yang menangani format ini.
    """
    if not path.exists():
        raise SourceError(f"Path tidak ditemukan: {path}")
    for source in sources.items():
        if source.can_open(path):
            return source.pages(path)
    raise UnsupportedFormatError(
        f"Format '{path.suffix or path.name}' belum didukung. Sumber: {', '.join(sources.names())}"
    )
