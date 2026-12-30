"""Decode byte halaman menjadi gambar."""

import io

from PIL import Image

from mangatl.errors import ImageError
from mangatl.models import Page


def decode_page(page: Page) -> Image.Image:
    """Decode ``page`` menjadi gambar RGB.

    Raises:
        ImageError: byte bukan gambar valid, atau piksel melebihi batas keamanan Pillow.
    """
    try:
        with Image.open(io.BytesIO(page.data)) as source:
            return source.convert("RGB")
    except (OSError, Image.DecompressionBombError, ValueError) as error:
        raise ImageError(f"Halaman {page.name} tidak bisa didecode") from error
