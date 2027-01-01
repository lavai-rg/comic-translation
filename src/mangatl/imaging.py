"""Decode byte halaman menjadi gambar."""

import io

from PIL import Image

from mangatl.errors import ImageError
from mangatl.models import Box, Page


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


def page_size(page: Page) -> tuple[int, int]:
    """(lebar, tinggi) halaman dari header gambar, tanpa men-decode seluruh piksel.

    Raises:
        ImageError: byte bukan gambar valid.
    """
    try:
        with Image.open(io.BytesIO(page.data)) as source:
            return source.size
    except (OSError, Image.DecompressionBombError, ValueError) as error:
        raise ImageError(f"Halaman {page.name} tidak bisa dibaca") from error


def crop_with_padding(image: Image.Image, box: Box, padding: int) -> Image.Image:
    """Potong ``box`` dengan tambahan ``padding`` piksel di tiap sisi, dijepit ke batas gambar."""
    left = max(box.x0 - padding, 0)
    top = max(box.y0 - padding, 0)
    right = min(box.x1 + padding, image.width)
    bottom = min(box.y1 + padding, image.height)
    return image.crop((left, top, right, bottom))


def to_png_bytes(image: Image.Image, max_side: int) -> bytes:
    """Encode PNG. Sisi terpanjang diperkecil ke ``max_side`` (rasio tetap), tidak diperbesar."""
    scale = max_side / max(image.size)
    if scale < 1:
        size = (max(round(image.width * scale), 1), max(round(image.height * scale), 1))
        image = image.resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
