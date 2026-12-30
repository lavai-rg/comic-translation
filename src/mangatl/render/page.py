"""Menggambar terjemahan ke halaman: hapus teks asli lalu tulis teks Indonesia."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from PIL import Image, ImageDraw

from mangatl.inpaint.base import Inpainter
from mangatl.models import Box, BubbleText, SfxMode, TextKind
from mangatl.render.erase import Color, erase_area, erase_text, is_plain_background
from mangatl.render.fonts import font_for_size, measure
from mangatl.render.layout import TextLayout, fit_text

INNER_RATIO = 0.7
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


def render_page(
    image: Image.Image,
    items: Sequence[tuple[BubbleText, str]],
    *,
    sfx: SfxMode = SfxMode.AUTO,
    inpainter: Inpainter | None = None,
) -> RenderResult:
    """Salin ``image``, hapus teks yang akan diganti, lalu tulis terjemahannya.

    Teks bebas (``TextKind.FREE``) dengan ``sfx`` ``AUTO``: di latar polos dihapus seperti
    teks balon; di atas gambar dihapus dengan ``inpainter`` bila tersedia. Selain itu teks
    aslinya dibiarkan dan terjemahan ditulis sebagai label bergaris tepi putih. Item dengan
    ``sfx`` ``SKIP`` diabaikan.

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
    rects = layout_rects(canvas, [item for _, item, _ in selected])
    overflowed: list[int] = []
    for (index, _, translation), rect in zip(selected, rects, strict=True):
        layout = fit_text(translation, measure, rect.width, rect.height)
        if methods[index] is _Removal.LABEL:
            _draw(canvas, rect, layout, _BLACK, outline=_WHITE)
        elif methods[index] is _Removal.INPAINT:
            # Area tulis bisa melewati batas latar hasil inpainting, jadi beri garis tepi kontras.
            color = _text_color(backgrounds[index])
            _draw(canvas, rect, layout, color, outline=_WHITE if color == _BLACK else _BLACK)
        else:
            _draw(canvas, rect, layout, _text_color(backgrounds[index]))
        if not layout.fits:
            overflowed.append(index)
    return RenderResult(canvas, tuple(overflowed))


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
    canvas: Image.Image, rect: Box, layout: TextLayout, color: Color, outline: Color | None = None
) -> None:
    font = font_for_size(layout.font_size)
    pitch = layout.font_size * layout.line_spacing
    top = rect.center[1] - len(layout.lines) * pitch / 2
    stroke = max(_MIN_STROKE, round(layout.font_size * _STROKE_RATIO)) if outline else 0
    draw = ImageDraw.Draw(canvas)
    for number, line in enumerate(layout.lines):
        draw.text(
            (rect.center[0], top + number * pitch),
            line,
            font=font,
            fill=color,
            anchor="ma",
            stroke_width=stroke,
            stroke_fill=outline,
        )
