"""Kontrak detektor area balon dan teks."""

from typing import Protocol

from PIL import Image

from mangatl.models import Region


class Detector(Protocol):
    """Menemukan balon dan teks pada satu halaman."""

    def detect(self, image: Image.Image) -> list[Region]:
        """Kembalikan region dengan kotak di dalam batas ``image``, urut skor menurun.

        Raises:
            DetectionError: model gagal dimuat atau keluarannya tidak valid.
        """
        ...
