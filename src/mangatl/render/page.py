"""Menggambar terjemahan ke halaman: hapus teks asli lalu tulis teks Indonesia."""

from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw

from mangatl.models import Box, BubbleText
from mangatl.render.erase import Color, erase_area, erase_text
from mangatl.render.fonts import font_for_size, measure
from mangatl.render.layout import TextLayout, fit_text

_DARK_LUMA = 128
_BLACK: Color = (0, 0, 0)
_WHITE: Color = (255, 255, 255)


@dataclass(frozen=True, slots=True)
class RenderResult:
    """Halaman hasil dan indeks item yang teksnya tidak muat pada ukuran font terkecil."""

    image: Image.Image
    overflowed: tuple[int, ...]


def text_rect(image: Image.Image, item: BubbleText) -> Box:
    """Area penulisan: area teks asli (yang pasti muat di balon), dilebarkan seperti penghapusan."""
    return erase_area(image, item)


def render_page(image: Image.Image, items: Sequence[tuple[BubbleText, str]]) -> RenderResult:
    """Salin ``image``, hapus teks tiap balon, lalu tulis terjemahannya di tengah balon.

    Gambar masukan tidak diubah. Teks yang tidak muat tetap ditulis pada ukuran terkecil
    dan indeksnya dilaporkan di ``overflowed``.
    """
    canvas = image.convert("RGB")
    overflowed: list[int] = []
    for index, (item, translation) in enumerate(items):
        background = erase_text(canvas, item)
        rect = text_rect(canvas, item)
        layout = fit_text(translation, measure, rect.width, rect.height)
        _draw(canvas, rect, layout, _text_color(background))
        if not layout.fits:
            overflowed.append(index)
    return RenderResult(canvas, tuple(overflowed))


def _text_color(background: Color) -> Color:
    red, green, blue = background
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    return _WHITE if luma < _DARK_LUMA else _BLACK


def _draw(canvas: Image.Image, rect: Box, layout: TextLayout, color: Color) -> None:
    font = font_for_size(layout.font_size)
    pitch = layout.font_size * layout.line_spacing
    top = rect.center[1] - len(layout.lines) * pitch / 2
    draw = ImageDraw.Draw(canvas)
    for number, line in enumerate(layout.lines):
        draw.text((rect.center[0], top + number * pitch), line, font=font, fill=color, anchor="ma")
