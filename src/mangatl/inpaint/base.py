"""Kontrak inpainter."""

from typing import Protocol

from PIL import Image

from mangatl.models import Box


class Inpainter(Protocol):
    """Mengganti isi ``box`` pada gambar dengan rekonstruksi dari sekitarnya."""

    def inpaint(self, image: Image.Image, box: Box) -> None:
        """Ubah ``image`` di tempat. Piksel di luar ``box`` (plus margin kecil) tidak berubah.

        Raises:
            InpaintError: model gagal dimuat atau dijalankan.
        """
        ...
