"""Font bawaan (Comic Neue Bold, lisensi SIL OFL 1.1, lihat fonts/OFL.txt)."""

import io
from functools import cache
from importlib.resources import files

from PIL import ImageFont

_FONT_FILE = "ComicNeue-Bold.ttf"


@cache
def _font_bytes() -> bytes:
    return files("mangatl.render").joinpath("fonts", _FONT_FILE).read_bytes()


@cache
def font_for_size(size: int) -> ImageFont.FreeTypeFont:
    """Font bawaan pada ukuran ``size`` piksel, di-cache per ukuran."""
    return ImageFont.truetype(io.BytesIO(_font_bytes()), size)


def measure(text: str, size: int) -> float:
    """Lebar ``text`` dalam piksel pada ukuran ``size``."""
    return float(font_for_size(size).getlength(text))
