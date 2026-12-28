"""Kontrak sumber halaman."""

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from mangatl.models import Page


class Source(Protocol):
    """Membaca satu jenis masukan (folder, arsip, dokumen) menjadi halaman berurutan."""

    def can_open(self, path: Path) -> bool:
        """True jika sumber ini menangani ``path``."""
        ...

    def pages(self, path: Path) -> Iterator[Page]:
        """Hasilkan halaman berurutan secara lazy.

        Raises:
            SourceError: file rusak, kosong, atau halaman melebihi batas ukuran.
        """
        ...
