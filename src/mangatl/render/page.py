"""Menggambar terjemahan ke halaman: hapus teks asli lalu tulis teks Indonesia."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw

from mangatl.inpaint.base import Inpainter
from mangatl.models import Box, BubbleText, SfxMode, TextKind
from mangatl.render.erase import Color, erase_area, erase_text, is_plain_background
from mangatl.render.fonts import DEFAULT_FONTS, FontSet, Typeface
from mangatl.render.layout import PlacedText, block_box, fit_in_mask
from mangatl.render.shape import bubble_interior

INNER_RATIO = 0.7
OBSTACLE_GAP = 4
FREE_WIDEN = 4
BUBBLE_INSET = 8
_DARK_LUMA = 128
_MIN_STROKE = 2
_STROKE_RATIO = 0.12
_BLACK: Color = (0, 0, 0)
_WHITE: Color = (255, 255, 255)


@dataclass(frozen=True, slots=True)
class RenderResult:
    """Halaman hasil dan indeks item yang teksnya tidak muat pada ukuran font terkecil."""

    image: Image.Image
    overflowed: tuple[int, ...]


def text_rect(image: Image.Image, item: BubbleText) -> Box:
    """Area penulisan: area teks asli, dilebarkan ke bagian dalam balon bila balonnya lebih lebar.

    Teks Jepang vertikal menempati kolom sempit, sedangkan teks Indonesia ditulis mendatar,
    jadi lebar minimalnya ``INNER_RATIO`` lebar balon dan boleh digeser agar tetap di dalam
    balon. Pusat vertikal tetap di area teks asli, bukan pusat kotak balon yang ikut memuat ekor.
    """
    base = erase_area(image, item)
    if item.kind is TextKind.FREE:
        return _widen_free(image, base)
    if item.bubble == item.text:
        return base
    inner = Box(
        item.bubble.x0 + BUBBLE_INSET, item.bubble.y0 + BUBBLE_INSET,
        item.bubble.x1 - BUBBLE_INSET, item.bubble.y1 - BUBBLE_INSET,
    )  # fmt: skip
    center_x, center_y = base.center
    width = min(max(base.width, round(INNER_RATIO * item.bubble.width)), inner.width)
    x0 = _clamp_start(round(center_x - width / 2), inner.x0, inner.x1 - width)
    # Tinggi hanya diperbesar simetris di sekitar pusat teks agar tidak masuk ke ekor balon.
    room = 2 * min(center_y - inner.y0, inner.y1 - center_y)
    height = max(base.height, min(round(INNER_RATIO * item.bubble.height), int(room)))
    y0 = round(center_y - height / 2)
    return Box(x0, y0, x0 + width, y0 + height)


def _widen_free(image: Image.Image, base: Box) -> Box:
    """Lebarkan kolom teks bebas yang tinggi (teks vertikal) agar label mendatar terbaca.

    Lebar baru maksimal ``FREE_WIDEN`` kali lebar asli dan tidak melebihi tingginya,
    berpusat di kolom asli lalu digeser agar tetap di dalam halaman.
    """
    width = min(max(base.width, base.height), FREE_WIDEN * base.width, image.width)
    x0 = _clamp_start(round(base.center[0] - width / 2), 0, image.width - width)
    return Box(x0, base.y0, x0 + width, base.y1)


def _clamp_start(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def layout_rects(image: Image.Image, items: Sequence[BubbleText]) -> list[Box]:
    """Area tulis tiap balon, dipotong agar tidak menabrak teks balon lain.

    Rintangan untuk sebuah balon adalah area teks asli semua balon lain dan area tulis yang
    sudah ditetapkan sebelumnya. Dari empat cara memotong (kiri, kanan, atas, bawah), dipilih
    yang tetap memuat pusat teks aslinya dengan luas terbesar.
    """
    placed: list[Box] = []
    for index, item in enumerate(items):
        rect = text_rect(image, item)
        others = [other.text for position, other in enumerate(items) if position != index]
        for obstacle in [*others, *placed]:
            rect = _avoid(rect, obstacle, item.text.center)
        placed.append(rect)
    return placed


def _avoid(rect: Box, obstacle: Box, keep: tuple[float, float]) -> Box:
    if not _intersects(rect, obstacle):
        return rect
    candidates = [
        Box(rect.x0, rect.y0, min(rect.x1, obstacle.x0), rect.y1),
        Box(max(rect.x0, obstacle.x1), rect.y0, rect.x1, rect.y1),
        Box(rect.x0, rect.y0, rect.x1, min(rect.y1, obstacle.y0)),
        Box(rect.x0, max(rect.y0, obstacle.y1), rect.x1, rect.y1),
    ]
    valid = [c for c in candidates if c.width > 0 and c.height > 0 and c.contains(*keep)]
    return max(valid, key=lambda candidate: candidate.area, default=rect)


def _intersects(first: Box, second: Box) -> bool:
    return (
        first.x0 < second.x1 and second.x0 < first.x1
        and first.y0 < second.y1 and second.y0 < first.y1
    )  # fmt: skip


def render_page(  # noqa: PLR0913 - halaman, teks, dan tiga opsi render bernama
    image: Image.Image,
    items: Sequence[tuple[BubbleText, str]],
    *,
    sfx: SfxMode = SfxMode.AUTO,
    inpainter: Inpainter | None = None,
    fonts: FontSet = DEFAULT_FONTS,
) -> RenderResult:
    """Salin ``image``, hapus teks yang akan diganti, lalu tulis terjemahannya.

    Teks bebas (``TextKind.FREE``) dengan ``sfx`` ``AUTO``: di latar polos dihapus seperti
    teks balon; di atas gambar dihapus dengan ``inpainter`` bila tersedia. Selain itu teks
    aslinya dibiarkan dan terjemahan ditulis sebagai label bergaris tepi putih. Item dengan
    ``sfx`` ``SKIP`` diabaikan.

    Terjemahan balon ditata di dalam bentuk balon yang sebenarnya (bulat, lonjong, atau
    kotak), dengan jarak aman dari garis tepi dan tanpa menabrak teks balon lain.

    Semua penghapusan dilakukan sebelum ada teks yang ditulis, supaya penghapusan balon yang
    menempel tidak menghapus terjemahan balon lain. Gambar masukan tidak diubah. Teks yang
    tidak muat tetap ditulis pada ukuran terkecil dan indeksnya dilaporkan di ``overflowed``.

    Raises:
        InpaintError: inpainter gagal.
    """
    canvas = image.convert("RGB")
    selected = [
        (index, item, text)
        for index, (item, text) in enumerate(items)
        if item.kind is TextKind.BUBBLE or sfx is not SfxMode.SKIP
    ]
    methods = {index: _removal(canvas, item, sfx, inpainter) for index, item, _ in selected}
    backgrounds: dict[int, Color] = {}
    for index, item, _ in selected:
        if methods[index] is _Removal.ERASE:
            backgrounds[index] = erase_text(canvas, item)
        elif methods[index] is _Removal.INPAINT and inpainter is not None:
            inpainter.inpaint(canvas, item.text)
            backgrounds[index] = _median_color(canvas, item.text)
    bubbles = [item for _, item, _ in selected]
    rects = layout_rects(canvas, bubbles)
    areas = [
        _writable(canvas, position, bubbles, rect, backgrounds.get(index))
        for position, ((index, _, _), rect) in enumerate(zip(selected, rects, strict=True))
    ]
    overflowed: list[int] = []
    drawn: list[Box] = []
    for (index, item, translation), (mask, origin, anchor) in zip(selected, areas, strict=True):
        is_sfx = item.kind is TextKind.FREE
        typeface = fonts.typeface(sfx=is_sfx)
        _block(mask, origin, drawn)
        text = fonts.prepare(translation, sfx=is_sfx)
        placed = fit_in_mask(text, typeface, mask, origin, anchor)
        _draw(canvas, placed, typeface, *_colors(methods[index], backgrounds.get(index)))
        drawn.append(block_box(placed, typeface))
        if not placed.fits:
            overflowed.append(index)
    return RenderResult(canvas, tuple(overflowed))


Writable = tuple[npt.NDArray[np.bool_], tuple[int, int], tuple[float, float]]


def _writable(
    canvas: Image.Image,
    position: int,
    items: Sequence[BubbleText],
    rect: Box,
    background: Color | None,
) -> Writable:
    """Mask area tulis, sudut kiri-atasnya, dan titik tengah yang diinginkan untuk satu item.

    Balon memakai bentuk bagian dalamnya. Teks bebas, balon tanpa kotak balon, atau balon yang
    bentuknya tidak terdeteksi memakai persegi ``rect`` dari ``layout_rects``.
    """
    item = items[position]
    shaped = item.kind is TextKind.BUBBLE and item.bubble != item.text and background is not None
    interior = bubble_interior(canvas, item, background) if shaped and background else None
    if interior is None:
        mask = np.ones((max(rect.height, 1), max(rect.width, 1)), dtype=bool)
        return mask, (rect.x0, rect.y0), rect.center
    mask, box = interior
    mask = mask.copy()
    # Teks balon lain hanya jadi penghalang bila berada di ruang yang sama (balon menempel
    # tanpa garis tepi); balon yang dipisahkan garis tepi sudah terpisah oleh mask itu sendiri.
    others = [
        other.text
        for number, other in enumerate(items)
        if number != position and _contains(mask, (box.x0, box.y0), other.text.center)
    ]
    _block(mask, (box.x0, box.y0), others)
    return mask, (box.x0, box.y0), item.text.center


def _contains(
    mask: npt.NDArray[np.bool_], origin: tuple[int, int], point: tuple[float, float]
) -> bool:
    column, row = int(point[0]) - origin[0], int(point[1]) - origin[1]
    return 0 <= row < mask.shape[0] and 0 <= column < mask.shape[1] and bool(mask[row, column])


def _block(mask: npt.NDArray[np.bool_], origin: tuple[int, int], boxes: Sequence[Box]) -> None:
    """Tandai ``boxes`` (koordinat halaman, plus jarak kecil) sebagai tidak boleh ditulisi."""
    for box in boxes:
        x0 = max(box.x0 - OBSTACLE_GAP - origin[0], 0)
        y0 = max(box.y0 - OBSTACLE_GAP - origin[1], 0)
        x1 = min(box.x1 + OBSTACLE_GAP - origin[0], mask.shape[1])
        y1 = min(box.y1 + OBSTACLE_GAP - origin[1], mask.shape[0])
        if x0 < x1 and y0 < y1:
            mask[y0:y1, x0:x1] = False


def _colors(method: "_Removal", background: Color | None) -> tuple[Color, Color | None]:
    """Warna teks dan garis tepi (None = tanpa garis tepi)."""
    if method is _Removal.LABEL or background is None:
        return _BLACK, _WHITE
    color = _text_color(background)
    if method is _Removal.INPAINT:
        # Area tulis bisa melewati batas latar hasil inpainting, jadi beri garis tepi kontras.
        return color, _WHITE if color == _BLACK else _BLACK
    return color, None


class _Removal(Enum):
    ERASE = "erase"
    INPAINT = "inpaint"
    LABEL = "label"


def _removal(
    canvas: Image.Image, item: BubbleText, sfx: SfxMode, inpainter: Inpainter | None
) -> _Removal:
    if item.kind is TextKind.BUBBLE:
        return _Removal.ERASE
    if sfx is SfxMode.LABEL:
        return _Removal.LABEL
    if is_plain_background(canvas, item.text):
        return _Removal.ERASE
    return _Removal.LABEL if inpainter is None else _Removal.INPAINT


def _median_color(canvas: Image.Image, box: Box) -> Color:
    pixels = np.asarray(canvas.crop((box.x0, box.y0, box.x1, box.y1))).reshape(-1, 3)
    red, green, blue = (int(value) for value in np.median(pixels, axis=0))
    return (red, green, blue)


def _text_color(background: Color) -> Color:
    red, green, blue = background
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    return _WHITE if luma < _DARK_LUMA else _BLACK


def _draw(
    canvas: Image.Image,
    placed: PlacedText,
    typeface: Typeface,
    color: Color,
    outline: Color | None,
) -> None:
    font = typeface.font(placed.font_size)
    top = placed.center[1] - len(placed.lines) * placed.pitch / 2
    stroke = max(_MIN_STROKE, round(placed.font_size * _STROKE_RATIO)) if outline else 0
    draw = ImageDraw.Draw(canvas)
    for number, line in enumerate(placed.lines):
        draw.text(
            (placed.center[0], top + (number + 0.5) * placed.pitch),
            line,
            font=font,
            fill=color,
            anchor="mm",
            stroke_width=stroke,
            stroke_fill=outline,
        )
