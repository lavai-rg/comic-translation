"""Sumber: arsip CBZ (zip berisi gambar)."""

import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from mangatl.errors import SourceError
from mangatl.models import Page
from mangatl.sources import common


class CbzSource:
    """Membaca halaman dari arsip ``.cbz`` atau ``.zip``."""

    def can_open(self, path: Path) -> bool:
        return path.suffix.lower() in {".cbz", ".zip"}

    def pages(self, path: Path) -> Iterator[Page]:
        try:
            with zipfile.ZipFile(path) as archive:
                names = common.select_page_names(archive.namelist())
                for index, name in enumerate(names):
                    yield Page(
                        index=index, name=PurePosixPath(name).name, data=_read(archive, name)
                    )
        except zipfile.BadZipFile as error:
            raise SourceError(f"Arsip rusak: {path.name}") from error


def _read(archive: zipfile.ZipFile, name: str) -> bytes:
    """Baca entri dengan batas ukuran nyata, tidak percaya header ukuran."""
    with archive.open(name) as entry:
        data = entry.read(common.MAX_PAGE_BYTES + 1)
    if len(data) > common.MAX_PAGE_BYTES:
        raise SourceError(f"Halaman terlalu besar: {name}")
    return data
