"""Bentuk bagian dalam balon: piksel kertas yang tersambung dengan area teks."""

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFilter

from mangatl.models import Box, BubbleText
from mangatl.render.erase import Color, contrast_mask, dilate

MIN_MARGIN = 6
MARGIN_RATIO = 0.03
MIN_COVERAGE = 0.3
_GAP_CLOSE = 3
_SEED_STEP = 6
_BLOCKED, _INSIDE = 255, 64

Mask = npt.NDArray[np.bool_]


def bubble_interior(image: Image.Image, item: BubbleText, paper: Color) -> tuple[Mask, Box] | None:
    """Bagian dalam balon ``item`` (setelah teks asli dihapus), dijauhkan dari garis tepi.

    Diisi (flood fill) dari titik-titik di tengah area teks dan berhenti di garis tepi, jadi
    bentuknya mengikuti balon bulat, lonjong, atau kotak narasi. Mengembalikan mask dan kotak
    halaman tempat mask berada, atau None jika bentuk tidak bisa ditentukan (garis tepi bocor
    atau terlalu sedikit ruang) sehingga pemanggil harus memakai cara lain.
    """
    page = Box(0, 0, image.width, image.height)
    box = Box(
        max(item.bubble.x0, 0), max(item.bubble.y0, 0),
        min(item.bubble.x1, page.x1), min(item.bubble.y1, page.y1),
    )  # fmt: skip
    if box.width <= 0 or box.height <= 0:
        return None
    pixels = np.asarray(image.crop((box.x0, box.y0, box.x1, box.y1)))
    blocked = dilate(contrast_mask(pixels, paper), _GAP_CLOSE)
    # fromarray berbagi memori dengan array; floodfill butuh salinan yang bisa ditulis.
    labels = Image.fromarray(np.where(blocked, _BLOCKED, 0).astype(np.uint8)).copy()
    _fill_from_text(labels, item.text, box)
    inside = _fill_holes(np.asarray(labels) == _INSIDE)
    margin = max(MIN_MARGIN, round(MARGIN_RATIO * min(box.width, box.height)))
    inside = _erode(inside, 2 * margin + 1)
    if inside.sum() < MIN_COVERAGE * item.text.area:
        return None
    return inside, box


def _fill_from_text(labels: Image.Image, text: Box, box: Box) -> None:
    inset_x, inset_y = text.width // 4, text.height // 4
    for y in range(max(text.y0 + inset_y, box.y0), min(text.y1 - inset_y, box.y1), _SEED_STEP):
        for x in range(max(text.x0 + inset_x, box.x0), min(text.x1 - inset_x, box.x1), _SEED_STEP):
            point = (x - box.x0, y - box.y0)
            if labels.getpixel(point) == 0:
                ImageDraw.floodfill(labels, point, _INSIDE)


def _fill_holes(inside: Mask) -> Mask:
    """Tambahkan piksel yang seluruhnya dikelilingi bagian dalam (sisa bintik atau tinta)."""
    framed = np.zeros((inside.shape[0] + 2, inside.shape[1] + 2), dtype=np.uint8)
    framed[1:-1, 1:-1] = np.where(inside, _BLOCKED, 0)
    image = Image.fromarray(framed).copy()
    ImageDraw.floodfill(image, (0, 0), _INSIDE)
    holes = np.asarray(image)[1:-1, 1:-1] == 0
    filled: Mask = inside | holes
    return filled


def _erode(mask: Mask, size: int) -> Mask:
    shrunk = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(size))
    return np.asarray(shrunk) > 0
