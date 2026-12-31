import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mangatl.models import Box, BubbleText
from mangatl.render import render_page
from mangatl.render.erase import erase_text
from mangatl.render.page import layout_rects, text_rect
from tests.synthetic import BUBBLES, bubble_page

TEXT_BOXES = (Box(80, 138, 184, 203), Box(338, 562, 462, 630))
ITEMS = [
    BubbleText(Box(*bubble.box), text_box)
    for bubble, text_box in zip(BUBBLES, TEXT_BOXES, strict=True)
]
WHITE_THRESHOLD = 240


def region_of(image: Image.Image, box: Box) -> np.ndarray:
    return np.asarray(image.crop((box.x0, box.y0, box.x1, box.y1)))


def test_erase_clears_original_text_but_keeps_the_outline() -> None:
    page = bubble_page()
    before = np.asarray(page).copy()
    color = erase_text(page, ITEMS[0])
    assert color == (255, 255, 255)
    assert region_of(page, ITEMS[0].text).min() >= WHITE_THRESHOLD
    outline_pixel = (150, 101)
    assert page.getpixel(outline_pixel) == tuple(before[101, 150])


def test_erase_uses_dark_background_color() -> None:
    page = Image.new("RGB", (200, 200), (20, 20, 20))
    item = BubbleText(Box(10, 10, 190, 190), Box(60, 60, 140, 140))
    assert erase_text(page, item) == (20, 20, 20)


def test_render_writes_new_text_only_inside_the_bubbles() -> None:
    original = bubble_page()
    result = render_page(original, [(ITEMS[0], "Aku tidak tahu"), (ITEMS[1], "Apa itu tadi?!")])
    assert result.overflowed == ()
    after, before = np.asarray(result.image), np.asarray(original)
    mask = np.ones(after.shape[:2], dtype=bool)
    for item in ITEMS:
        mask[item.bubble.y0 : item.bubble.y1, item.bubble.x0 : item.bubble.x1] = False
    assert np.array_equal(after[mask], before[mask])
    for item in ITEMS:
        assert (region_of(result.image, text_rect(original, item)) < 80).sum() > 100


def test_render_does_not_modify_the_input_image() -> None:
    original = bubble_page()
    snapshot = np.asarray(original).copy()
    render_page(original, [(ITEMS[0], "Halo")])
    assert np.array_equal(np.asarray(original), snapshot)


def test_overflowing_text_is_reported_by_index() -> None:
    result = render_page(bubble_page(), [(ITEMS[0], "Halo"), (ITEMS[1], "kata " * 400)])
    assert result.overflowed == (1,)


def test_text_is_white_on_dark_background() -> None:
    page = Image.new("RGB", (300, 300), (20, 20, 20))
    item = BubbleText(Box(10, 10, 290, 290), Box(80, 120, 220, 180))
    result = render_page(page, [(item, "Gelap")])
    assert (np.asarray(result.image) > 200).sum() > 100


PAPER = (232, 214, 176)
PAPER_TOLERANCE = 12


def paper_bubble_with_hugging_text() -> tuple[Image.Image, BubbleText]:
    """Balon kertas tua bergaris tebal; kotak teks menempel ke garis tepi (kasus komik nyata)."""
    page = Image.new("RGB", (300, 200), (90, 60, 50))
    draw = ImageDraw.Draw(page)
    draw.rectangle((20, 20, 279, 179), fill=PAPER, outline=(0, 0, 0), width=6)
    font = ImageFont.load_default(size=30)
    draw.text((34, 60), "HELLO THERE", fill=(10, 10, 10), font=font)
    return page, BubbleText(Box(20, 20, 280, 180), Box(28, 28, 272, 172))


def test_erase_fill_matches_paper_even_when_text_box_touches_outline() -> None:
    page, item = paper_bubble_with_hugging_text()
    color = erase_text(page, item)
    assert all(abs(c - p) <= PAPER_TOLERANCE for c, p in zip(color, PAPER, strict=True))
    inner = np.asarray(page.crop((30, 30, 270, 170))).astype(int)
    assert np.abs(inner - np.array(PAPER)).max() <= PAPER_TOLERANCE


def test_erase_touches_only_ink_not_the_whole_box() -> None:
    page, item = paper_bubble_with_hugging_text()
    marker = (150, 160)
    page.putpixel(marker, (200, 190, 150))
    erase_text(page, item)
    assert page.getpixel(marker) == (200, 190, 150)


def test_erase_keeps_bubble_outline_and_outside() -> None:
    page, item = paper_bubble_with_hugging_text()
    before = np.asarray(page).copy()
    erase_text(page, item)
    after = np.asarray(page)
    assert np.array_equal(after[:24, :], before[:24, :])
    assert np.array_equal(after[:, :24], before[:, :24])


def elliptical_bubble_on_art() -> tuple[Image.Image, BubbleText]:
    """Balon elips di atas gambar panel bergaris; kotak teks menjangkau sudut kotak balon."""
    page = Image.new("RGB", (320, 220), PAPER)
    draw = ImageDraw.Draw(page)
    for x in range(0, 320, 8):
        draw.line((x, 0, x, 220), fill=(30, 30, 30), width=3)
    draw.ellipse((20, 20, 299, 199), fill=PAPER, outline=(0, 0, 0), width=6)
    draw.text((70, 90), "HELLO THERE", fill=(10, 10, 10), font=ImageFont.load_default(size=26))
    return page, BubbleText(Box(20, 20, 300, 200), Box(26, 26, 294, 194))


def test_erase_keeps_outline_and_art_outside_an_elliptical_bubble() -> None:
    page, item = elliptical_bubble_on_art()
    before = np.asarray(page).copy()
    outside = np.ones(before.shape[:2], dtype=bool)
    yy, xx = np.mgrid[: before.shape[0], : before.shape[1]]
    inside = ((xx - 159.5) / 134) ** 2 + ((yy - 109.5) / 84) ** 2 <= 1
    outside &= ~inside
    erase_text(page, item)
    after = np.asarray(page)
    assert np.array_equal(after[outside], before[outside])
    text_area = after[85:125, 70:250].astype(int)
    assert np.abs(text_area - np.array(PAPER)).max() <= PAPER_TOLERANCE


def test_erase_works_when_the_bubble_box_clips_the_outline() -> None:
    page, item = elliptical_bubble_on_art()
    clipped = BubbleText(Box(20, 20, 300, 150), Box(26, 26, 294, 145))
    before = np.asarray(page).copy()
    erase_text(page, clipped)
    after = np.asarray(page)
    text_area = after[85:125, 70:250].astype(int)
    assert np.abs(text_area - np.array(PAPER)).max() <= PAPER_TOLERANCE
    assert np.array_equal(after[20:40, 20:60], before[20:40, 20:60])


def test_halftone_caption_with_dark_median_is_treated_as_light_paper() -> None:
    """Narasi merah muda bertitik halftone: median kecerahan < 128 tetapi teksnya gelap."""
    page = Image.new("RGB", (400, 120), (200, 110, 110))
    pixels = np.asarray(page).copy()
    pixels[::2, ::2] = (150, 70, 70)
    pixels[1::2, 1::2] = (150, 70, 70)
    page = Image.fromarray(pixels)
    ImageDraw.Draw(page).text(
        (20, 30), "IT WAS A SIMPLE LIFE", fill=(15, 10, 10), font=ImageFont.load_default(size=40)
    )
    item = BubbleText(Box(0, 0, 400, 120), Box(10, 20, 390, 100))
    red, green, blue = erase_text(page, item)
    assert 0.299 * red + 0.587 * green + 0.114 * blue > 90
    remaining = np.asarray(page)[25:85, 20:380].astype(float) @ np.array([0.299, 0.587, 0.114])
    assert remaining.min() > 60


def test_text_rect_uses_bubble_width_for_narrow_vertical_text() -> None:
    page = Image.new("RGB", (400, 600), (255, 255, 255))
    item = BubbleText(Box(50, 50, 350, 550), Box(180, 100, 230, 500))
    rect = text_rect(page, item)
    assert rect.width >= 0.6 * item.bubble.width
    assert item.bubble.x0 < rect.x0 and rect.x1 < item.bubble.x1
    assert rect.y0 >= item.bubble.y0 and rect.y1 <= item.bubble.y1


def test_text_rect_stays_centered_on_text_not_on_bubble_tail() -> None:
    page = Image.new("RGB", (400, 600), (255, 255, 255))
    item = BubbleText(Box(50, 50, 350, 550), Box(100, 80, 300, 200))
    rect = text_rect(page, item)
    assert abs(rect.center[1] - item.text.center[1]) <= 5


def overlapping_pair() -> tuple[Image.Image, list[BubbleText]]:
    """Dua balon yang kotaknya saling menindih, seperti panel kanan atas komik uji."""
    page = Image.new("RGB", (600, 300), (255, 255, 255))
    left = BubbleText(Box(20, 20, 340, 280), Box(60, 80, 300, 220))
    right = BubbleText(Box(260, 20, 580, 280), Box(330, 80, 540, 220))
    return page, [left, right]


def test_overlapping_bubbles_keep_each_others_text() -> None:
    page, items = overlapping_pair()
    result = render_page(page, [(items[0], "Baiklah sekarang"), (items[1], "Aku tidak tahu")])
    rects = layout_rects(page, items)
    image = np.asarray(result.image)
    for rect in rects:
        assert (region_of(result.image, rect) < 80).sum() > 50
    left, right = rects
    assert left.x1 <= right.x0 or right.x1 <= left.x0
    assert image.shape == (300, 600, 3)


def test_layout_rects_do_not_overlap_and_keep_own_text_center() -> None:
    page, items = overlapping_pair()
    rects = layout_rects(page, items)
    for rect, item in zip(rects, items, strict=True):
        cx, cy = item.text.center
        assert rect.contains(cx, cy)
    first, second = rects
    overlap_w = min(first.x1, second.x1) - max(first.x0, second.x0)
    overlap_h = min(first.y1, second.y1) - max(first.y0, second.y0)
    assert overlap_w <= 0 or overlap_h <= 0


def test_translation_stays_inside_an_elliptical_bubble() -> None:
    page, item = elliptical_bubble_on_art()
    original = np.asarray(page).copy()
    long_text = "Sepertinya aku harus mengurus anggaran keluarga kita! Kau terlalu boros sekali!"
    result = render_page(page, [(item, long_text)])
    after = np.asarray(result.image)
    yy, xx = np.mgrid[: after.shape[0], : after.shape[1]]
    inner = ((xx - 159.5) / 128) ** 2 + ((yy - 109.5) / 78) ** 2 <= 1
    changed = (after != original).any(axis=2)
    assert changed[inner].any()
    assert not changed[~inner].any(), "terjemahan atau penghapusan menyentuh garis tepi balon"
    assert result.overflowed == ()


def test_halftone_paper_texture_is_kept_away_from_the_letters() -> None:
    rng = np.random.default_rng(0)
    pixels = np.full((200, 600, 3), (225, 200, 170), dtype=np.uint8)
    dots = rng.random((200, 600)) < 0.08
    pixels[dots] = (150, 115, 90)  # titik raster bernada menengah, lebih terang dari tinta huruf
    page = Image.fromarray(pixels)
    ImageDraw.Draw(page).text(
        (40, 80), "HELLO", fill=(10, 10, 10), font=ImageFont.load_default(size=40)
    )
    item = BubbleText(Box(0, 0, 600, 200), Box(30, 70, 570, 130))
    erase_text(page, item)
    after = np.asarray(page)
    far_from_text = (slice(70, 130), slice(300, 570))
    kept = (after[far_from_text] == pixels[far_from_text]).all(axis=2).mean()
    assert kept > 0.95, "bintik halftone di area tanpa huruf ikut terhapus"


def test_erased_letters_are_filled_with_paper_texture_not_a_flat_color() -> None:
    rng = np.random.default_rng(1)
    noise = rng.integers(-12, 13, size=(200, 600, 1))
    pixels = np.clip(np.array((215, 190, 160)) + noise, 0, 255).astype(np.uint8)
    page = Image.fromarray(pixels)
    ImageDraw.Draw(page).text(
        (40, 60), "HELLO THERE", fill=(10, 10, 10), font=ImageFont.load_default(size=60)
    )
    item = BubbleText(Box(0, 0, 600, 200), Box(30, 50, 570, 140))
    before = np.asarray(page).copy()
    erase_text(page, item)
    after = np.asarray(page)
    erased = (before != after).any(axis=2)
    assert erased.sum() > 500
    filled = after[erased].astype(float)
    assert filled.std(axis=0).mean() > 4, "bekas huruf harus bertekstur seperti kertas"
    luma = filled @ np.array([0.299, 0.587, 0.114])
    assert luma.min() > 150, "tidak boleh ada sisa tinta"


def test_neighbour_text_box_reaching_into_a_separate_bubble_does_not_shrink_it() -> None:
    page = Image.new("RGB", (700, 300), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    draw.ellipse((20, 60, 360, 280), outline=(0, 0, 0), width=6)
    draw.ellipse((300, 10, 690, 200), outline=(0, 0, 0), width=6)
    left = BubbleText(Box(20, 60, 361, 281), Box(60, 110, 320, 240))
    right = BubbleText(Box(300, 10, 691, 201), Box(200, 40, 650, 170))
    text = "Karena... karena aku belum siap..."
    result = render_page(page, [(left, text), (right, "Halo")])
    assert result.overflowed == ()


def test_grey_letter_edges_next_to_dark_cores_are_erased() -> None:
    """Huruf cetakan tua: inti hitam, tepi abu-abu tebal yang lebih terang dari ambang tengah."""
    page = Image.new("RGB", (400, 160), (200, 120, 130))
    draw = ImageDraw.Draw(page)
    for x in range(40, 360, 40):
        draw.rectangle((x - 6, 40, x + 6, 120), fill=(120, 110, 110))
        draw.rectangle((x - 2, 44, x + 2, 116), fill=(10, 10, 10))
    item = BubbleText(Box(0, 0, 400, 160), Box(20, 30, 380, 130))
    erase_text(page, item)
    luma = np.asarray(page).astype(float) @ np.array([0.299, 0.587, 0.114])
    assert luma[40:121, 30:370].min() > 130, "tepi abu-abu huruf masih tersisa"
