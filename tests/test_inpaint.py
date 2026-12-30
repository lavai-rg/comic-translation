import numpy as np
import pytest
from PIL import Image

from mangatl.inpaint.lama import MAX_SIDE, LamaInpainter, context_box, pad_to_multiple
from mangatl.models import Box
from tests.test_render_free_text import BOX, art_page

DARK = 80


def test_context_box_adds_margin_and_stays_on_page() -> None:
    page = Box(0, 0, 400, 200)
    context = context_box(Box(350, 10, 390, 60), page)
    assert context.x0 < 350 and context.y0 == 0
    assert context.x1 == 400 and context.y1 > 60


def test_pad_to_multiple_of_eight() -> None:
    array = np.zeros((3, 13, 21), dtype=np.float32)
    padded = pad_to_multiple(array, 8)
    assert padded.shape == (3, 16, 24)
    assert np.array_equal(padded[:, :13, :21], array)


def dark_fraction(image: Image.Image, box: Box) -> float:
    crop = np.asarray(image.crop((box.x0, box.y0, box.x1, box.y1)).convert("L"))
    return float((crop < DARK).mean())


@pytest.mark.integration
def test_lama_removes_text_and_keeps_pixels_outside_the_mask() -> None:
    page = art_page()
    before = np.asarray(page).copy()
    LamaInpainter().inpaint(page, BOX)
    after = np.asarray(page)
    outside = np.ones(before.shape[:2], dtype=bool)
    outside[BOX.y0 - 4 : BOX.y1 + 4, BOX.x0 - 4 : BOX.x1 + 4] = False
    assert np.array_equal(after[outside], before[outside])
    art_only = dark_fraction(art_page().crop((0, 160, 400, 200)), Box(0, 0, 400, 40))
    assert dark_fraction(page, BOX) < dark_fraction(Image.fromarray(before), BOX)
    assert dark_fraction(page, BOX) < art_only * 2.5


def test_large_context_is_downscaled_before_inference() -> None:
    page = Box(0, 0, 4000, 4000)
    context = context_box(Box(1000, 1000, 2500, 2500), page)
    assert max(context.width, context.height) > MAX_SIDE
