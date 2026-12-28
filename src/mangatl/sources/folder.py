"""Sumber: folder berisi gambar halaman."""

from collections.abc import Iterator
from pathlib import Path

from mangatl.errors import SourceError
from mangatl.models import Page
from mangatl.sources import common


class FolderSource:
    """Membaca gambar dari satu folder (tanpa subfolder)."""

    def can_open(self, path: Path) -> bool:
        return path.is_dir()

    def pages(self, path: Path) -> Iterator[Page]:
        names = common.select_page_names(entry.name for entry in path.iterdir() if entry.is_file())
        for index, name in enumerate(names):
            file = path / name
            if file.stat().st_size > common.MAX_PAGE_BYTES:
                raise SourceError(f"Halaman terlalu besar: {name}")
            yield Page(index=index, name=name, data=file.read_bytes())
