"""Kontrak exporter hasil terjemahan."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image

JPEG_QUALITY = 92


@dataclass(frozen=True, slots=True)
class RenderedPage:
    """Halaman hasil render dengan nama file keluaran (urutan nama = urutan baca)."""

    name: str
    image: Image.Image


class Exporter(Protocol):
    """Menulis halaman hasil ke satu tujuan (arsip atau folder)."""

    def write(self, pages: Iterator[RenderedPage], destination: Path) -> None:
        """Tulis semua ``pages`` ke ``destination``. Halaman dibaca lazy satu per satu.

        Jika gagal di tengah jalan, tidak boleh ada file setengah jadi di ``destination``.
        """
        ...
