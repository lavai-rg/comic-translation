"""Font untuk terjemahan. Font bawaan berlisensi SIL OFL 1.1 (lihat fonts/OFL-*.txt)."""

import io
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from importlib.resources import files
from pathlib import Path

from PIL import ImageFont

from mangatl.errors import ConfigError
from mangatl.registry import Registry


class Typeface:
    """Satu file font, dimuat sekali lalu di-cache per ukuran."""

    def __init__(
        self,
        name: str,
        loader: Callable[[], bytes],
        *,
        license_file: str = "",
        caps_only: bool = False,
    ) -> None:
        self.name = name
        self.license_file = license_file
        self.caps_only = caps_only
        self._loader = loader
        self._sizes: dict[int, ImageFont.FreeTypeFont] = {}

    @cached_property
    def _data(self) -> bytes:
        return self._loader()

    def font(self, size: int) -> ImageFont.FreeTypeFont:
        """Font pada ukuran ``size`` piksel."""
        if size not in self._sizes:
            self._sizes[size] = ImageFont.truetype(io.BytesIO(self._data), size)
        return self._sizes[size]

    def measure(self, text: str, size: int) -> float:
        """Lebar ``text`` dalam piksel (jarak maju), dipakai untuk membungkus kata."""
        return float(self.font(size).getlength(text))

    def bbox(self, text: str, size: int) -> tuple[float, float, float, float]:
        """Kotak tinta ``text`` relatif terhadap titik tengahnya (anchor ``mm``)."""
        left, top, right, bottom = self.font(size).getbbox(text, anchor="mm")
        return (float(left), float(top), float(right), float(bottom))


def _bundled(filename: str) -> Callable[[], bytes]:
    return lambda: files("mangatl.render").joinpath("fonts", filename).read_bytes()


typefaces: Registry[Typeface] = Registry("font")
typefaces.register(
    "kalam", Typeface("kalam", _bundled("Kalam-Bold.ttf"), license_file="OFL-Kalam.txt")
)
typefaces.register(
    "comic-relief",
    Typeface("comic-relief", _bundled("ComicRelief-Bold.ttf"), license_file="OFL-ComicRelief.txt"),
)
typefaces.register(
    "comic-neue",
    Typeface("comic-neue", _bundled("ComicNeue-Bold.ttf"), license_file="OFL-ComicNeue.txt"),
)
typefaces.register(
    "patrick-hand",
    Typeface(
        "patrick-hand", _bundled("PatrickHand-Regular.ttf"), license_file="OFL-PatrickHand.txt"
    ),
)
typefaces.register(
    "bangers",
    Typeface(
        "bangers", _bundled("Bangers-Regular.ttf"), license_file="OFL-Bangers.txt", caps_only=True
    ),
)


def load_font_file(path: Path) -> Typeface:
    """Muat font TrueType/OpenType milik pengguna. Pastikan lisensinya mengizinkan pemakaian Anda.

    Raises:
        ConfigError: file tidak ada atau bukan font yang valid.
    """
    if not path.is_file():
        raise ConfigError(f"File font tidak ada: {path}")
    data = path.read_bytes()
    try:
        ImageFont.truetype(io.BytesIO(data), 12)
    except OSError as error:
        raise ConfigError(f"File font tidak valid: {path.name}") from error
    return Typeface(path.stem, lambda: data)


@dataclass(frozen=True, slots=True)
class FontSet:
    """Font percakapan, font efek suara, dan apakah teks percakapan ditulis kapital."""

    dialog: Typeface
    sfx: Typeface
    uppercase: bool = False

    def typeface(self, *, sfx: bool) -> Typeface:
        """Font untuk teks bebas (``sfx``) atau teks balon."""
        return self.sfx if sfx else self.dialog

    def prepare(self, text: str, *, sfx: bool) -> str:
        """Teks siap ditulis: kapital bila font hanya kapital atau opsi kapital aktif."""
        typeface = self.typeface(sfx=sfx)
        capital = typeface.caps_only or (self.uppercase and not sfx)
        return text.upper() if capital else text

    def with_uppercase(self, uppercase: bool) -> "FontSet":
        """Salinan dengan opsi kapital diganti."""
        return replace(self, uppercase=uppercase)


DEFAULT_FONTS = FontSet(dialog=typefaces.get("kalam"), sfx=typefaces.get("bangers"))
