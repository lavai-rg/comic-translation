"""Tata letak teks: bungkus kata dan cari ukuran font terbesar yang muat. Logika murni."""

from collections.abc import Callable
from dataclasses import dataclass

Measure = Callable[[str, int], float]
"""Lebar teks dalam piksel untuk ukuran font tertentu."""

LINE_SPACING = 1.15
DEFAULT_SIZES = range(9, 61)


@dataclass(frozen=True, slots=True)
class TextLayout:
    """Hasil tata letak. ``fits`` False berarti teks melebihi kotak pada ukuran terkecil."""

    lines: tuple[str, ...]
    font_size: int
    line_spacing: float
    fits: bool


def wrap_words(text: str, measure: Measure, size: int, width: int) -> list[str]:
    """Bungkus ``text`` per kata agar tiap baris tidak lebih lebar dari ``width``.

    Kata yang lebih lebar dari ``width`` dipecah per karakter. Spasi dinormalkan.
    """
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if measure(candidate, size) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
        *full, current = _break_word(word, measure, size, width)
        lines.extend(full)
    if current:
        lines.append(current)
    return lines


def _break_word(word: str, measure: Measure, size: int, width: int) -> list[str]:
    pieces: list[str] = [""]
    for char in word:
        if pieces[-1] and measure(pieces[-1] + char, size) > width:
            pieces.append(char)
        else:
            pieces[-1] += char
    return pieces


def fit_text(
    text: str,
    measure: Measure,
    width: int,
    height: int,
    *,
    sizes: range = DEFAULT_SIZES,
) -> TextLayout:
    """Cari ukuran font terbesar di ``sizes`` (pencarian biner, ukuran naik langkah 1).

    Ukuran yang muat tanpa memotong kata diutamakan. Kata baru dipotong jika tidak ada ukuran
    yang muat utuh. Jika tetap tidak muat, kembalikan ukuran terkecil dengan ``fits`` False.
    """
    smallest = sizes[0]
    if not text.split():
        return TextLayout((), smallest, LINE_SPACING, True)
    area = (width, height)
    whole_words = _largest_fitting(text, measure, area, sizes, allow_breaks=False)
    best = whole_words or _largest_fitting(text, measure, area, sizes, allow_breaks=True)
    return best or _layout_at(text, measure, smallest, width, height)


def _largest_fitting(
    text: str, measure: Measure, area: tuple[int, int], sizes: range, *, allow_breaks: bool
) -> TextLayout | None:
    width, height = area
    best: TextLayout | None = None
    low, high = sizes[0], sizes[-1]
    while low <= high:
        middle = (low + high) // 2
        layout = _layout_at(text, measure, middle, width, height)
        if layout.fits and (allow_breaks or not _breaks_words(text, measure, middle, width)):
            best, low = layout, middle + 1
        else:
            high = middle - 1
    return best


def _breaks_words(text: str, measure: Measure, size: int, width: int) -> bool:
    return any(measure(word, size) > width for word in text.split())


def _layout_at(text: str, measure: Measure, size: int, width: int, height: int) -> TextLayout:
    lines = wrap_words(text, measure, size, width)
    fits_width = all(measure(line, size) <= width for line in lines)
    fits_height = len(lines) * size * LINE_SPACING <= height
    return TextLayout(tuple(lines), size, LINE_SPACING, fits_width and fits_height)
