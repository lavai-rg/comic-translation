import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mangatl.models import Box, BubbleText, SfxMode, TextKind
from mangatl.render import render_page
from mangatl.render.erase import is_plain_background
from mangatl.render.page import text_rect

BOX = Box(40, 40, 360, 160)
ITEM = BubbleText(BOX, BOX, TextKind.FREE)
DARK = 80


def with_text(page: Image.Image) -> Image.Image:
    ImageDraw.Draw(page).text(
        (60, 70), "KRAAAK", fill=(0, 0, 0), font=ImageFont.load_default(size=60)
    )
    return page


def plain_page() -> Image.Image:
    return with_text(Image.new("RGB", (400, 200), (250, 250, 245)))


def art_page() -> Image.Image:
    page = Image.new("RGB", (400, 200), (240, 240, 240))
    draw = ImageDraw.Draw(page)
    for x in range(0, 400, 6):
        draw.line((x, 0, x - 120, 200), fill=(60, 60, 60), width=2)
    return with_text(page)


def dark_pixels(image: Image.Image) -> int:
    crop = np.asarray(image.crop((BOX.x0, BOX.y0, BOX.x1, BOX.y1)).convert("L"))
    return int((crop < DARK).sum())


def test_plain_background_detection() -> None:
    assert is_plain_background(plain_page(), BOX)
    assert not is_plain_background(art_page(), BOX)


def test_auto_replaces_free_text_on_plain_background() -> None:
    replaced = render_page(plain_page(), [(ITEM, "a")], sfx=SfxMode.AUTO).image
    labelled = render_page(plain_page(), [(ITEM, "a")], sfx=SfxMode.LABEL).image
    assert dark_pixels(replaced) < dark_pixels(labelled)


def test_auto_labels_free_text_on_artwork_without_erasing_art() -> None:
    original = art_page()
    result = render_page(original, [(ITEM, "BRAK")], sfx=SfxMode.AUTO).image
    before, after = np.asarray(original), np.asarray(result)
    changed = (before != after).any(axis=2)
    assert changed.any()
    assert changed.mean() < 0.1
    assert (after[changed] > 240).all(axis=1).any()


def test_label_has_white_outline_for_readability() -> None:
    result = render_page(art_page(), [(ITEM, "BRAK")], sfx=SfxMode.LABEL).image
    crop = np.asarray(result.crop((BOX.x0, BOX.y0, BOX.x1, BOX.y1)))
    assert ((crop > 250).all(axis=2)).sum() > 100


def test_free_text_area_is_widened_for_tall_vertical_text_and_stays_on_page() -> None:
    page = Image.new("RGB", (400, 600), (240, 240, 240))
    column = BubbleText(Box(360, 50, 400, 450), Box(360, 50, 400, 450), TextKind.FREE)
    rect = text_rect(page, column)
    assert rect.width >= 3 * column.text.width
    assert rect.x0 >= 0 and rect.x1 <= page.width
    assert rect.contains(*column.text.center)


class FakeInpainter:
    def __init__(self) -> None:
        self.boxes: list[Box] = []

    def inpaint(self, image: Image.Image, box: Box) -> None:
        self.boxes.append(box)
        image.paste((240, 240, 240), (box.x0, box.y0, box.x1, box.y1))


def test_auto_inpaints_free_text_on_artwork_when_an_inpainter_is_available() -> None:
    inpainter = FakeInpainter()
    result = render_page(art_page(), [(ITEM, "BRAK")], sfx=SfxMode.AUTO, inpainter=inpainter)
    assert inpainter.boxes == [ITEM.text]
    crop = np.asarray(result.image.crop((BOX.x0, BOX.y0, BOX.x1, BOX.y1)))
    assert (crop < DARK).any(), "terjemahan tertulis di atas hasil inpainting"


def test_label_mode_never_inpaints() -> None:
    inpainter = FakeInpainter()
    render_page(art_page(), [(ITEM, "BRAK")], sfx=SfxMode.LABEL, inpainter=inpainter)
    assert inpainter.boxes == []


def test_plain_background_uses_cheap_erase_not_inpainting() -> None:
    inpainter = FakeInpainter()
    render_page(plain_page(), [(ITEM, "a")], sfx=SfxMode.AUTO, inpainter=inpainter)
    assert inpainter.boxes == []


def test_inpainted_text_gets_a_contrasting_outline() -> None:
    class DarkInpainter:
        def inpaint(self, image: Image.Image, box: Box) -> None:
            image.paste((20, 20, 20), (box.x0, box.y0, box.x1, box.y1))

    result = render_page(art_page(), [(ITEM, "BRAK")], inpainter=DarkInpainter()).image
    crop = np.asarray(result.crop((BOX.x0, BOX.y0, BOX.x1, BOX.y1)).convert("L"))
    assert (crop > 230).sum() > 100, "teks terang"
    assert (crop < 5).sum() > 100, "garis tepi gelap"
