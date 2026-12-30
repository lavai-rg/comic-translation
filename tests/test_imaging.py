import io

import pytest
from PIL import Image

from mangatl.errors import ImageError
from mangatl.imaging import decode_page
from mangatl.models import Page


def encode(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_decode_returns_rgb(fmt: str) -> None:
    page = Page(0, "a", encode(Image.new("L", (10, 20), 128), fmt))
    image = decode_page(page)
    assert image.mode == "RGB"
    assert image.size == (10, 20)


def test_decode_rejects_garbage() -> None:
    with pytest.raises(ImageError, match="halaman-3"):
        decode_page(Page(3, "halaman-3.png", b"bukan gambar"))
