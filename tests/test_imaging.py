import io

import pytest
from PIL import Image

from mangatl.errors import ImageError
from mangatl.imaging import crop_with_padding, decode_page, to_png_bytes
from mangatl.models import Box, Page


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


def test_crop_adds_padding_and_clamps_to_image() -> None:
    image = Image.new("RGB", (100, 100), (255, 255, 255))
    assert crop_with_padding(image, Box(10, 10, 20, 20), padding=5).size == (20, 20)
    assert crop_with_padding(image, Box(0, 0, 10, 10), padding=5).size == (15, 15)
    assert crop_with_padding(image, Box(90, 90, 100, 100), padding=50).size == (60, 60)


def test_to_png_bytes_downscales_to_max_side_and_keeps_aspect() -> None:
    big = Image.new("RGB", (2000, 1000), (0, 0, 0))
    decoded = Image.open(io.BytesIO(to_png_bytes(big, max_side=500)))
    assert decoded.format == "PNG"
    assert decoded.size == (500, 250)


def test_to_png_bytes_never_upscales() -> None:
    small = Image.new("RGB", (30, 20), (0, 0, 0))
    assert Image.open(io.BytesIO(to_png_bytes(small, max_side=500))).size == (30, 20)
