"""Tata letak teks di dalam bentuk balon yang sebenarnya. Logika murni (numpy)."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from mangatl.models import Box

Measure = Callable[[str, int], float]
"""Lebar teks dalam piksel untuk ukuran font tertentu."""

LINE_SPACING = 1.15
DEFAULT_SIZES = range(9, 61)
WIDTH_FRACTIONS = (1.0, 0.92, 0.84, 0.76, 0.68, 0.6, 0.5)
CENTER_SHIFTS = (0.0, -0.08, 0.08, -0.16, 0.16)
_PADDING = 1

Mask = npt.NDArray[np.bool_]


class Glyphs(Protocol):
    """Ukuran teks dari sebuah font."""

    def measure(self, text: str, size: int) -> float:
        """Lebar (jarak maju) ``text`` pada ukuran ``size``."""
        ...

    def bbox(self, text: str, size: int) -> tuple[float, float, float, float]:
        """Kotak tinta ``text`` relatif terhadap titik tengahnya."""
        ...


@dataclass(frozen=True, slots=True)
class PlacedText:
    """Baris teks, ukuran font, dan titik tengah blok (koordinat halaman).

    Baris ke-i ditulis berpusat di ``(center[0], top + (i + 0.5) * pitch)`` dengan
    ``top = center[1] - len(lines) * pitch / 2``. ``fits`` False berarti teks tidak muat
    pada ukuran terkecil dan ditulis apa adanya.
    """

    lines: tuple[str, ...]
    font_size: int
    center: tuple[float, float]
    pitch: float
    fits: bool


def wrap_words(text: str, measure: Measure, size: int, width: float) -> list[str]:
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


def _break_word(word: str, measure: Measure, size: int, width: float) -> list[str]:
    pieces: list[str] = [""]
    for char in word:
        if pieces[-1] and measure(pieces[-1] + char, size) > width:
            pieces.append(char)
        else:
            pieces[-1] += char
    return pieces


def fit_in_mask(  # noqa: PLR0913 - teks, font, bentuk, posisi, dan rentang ukuran
    text: str,
    glyphs: Glyphs,
    mask: Mask,
    origin: tuple[int, int],
    anchor: tuple[float, float],
    *,
    sizes: range = DEFAULT_SIZES,
) -> PlacedText:
    """Ukuran terbesar di ``sizes`` agar setiap baris berada di dalam ``mask``.

    ``mask`` adalah piksel yang boleh ditulisi, dengan sudut kiri-atas di ``origin``
    (koordinat halaman). Blok teks dipusatkan di ``anchor``; bila ``anchor`` di luar mask,
    dipakai titik berat mask. Lebar bungkus dicoba dari lebar mask di baris tengah hingga
    lebih sempit, karena balon lonjong menyempit di atas dan bawah. Ukuran yang muat tanpa
    memotong kata diutamakan.
    """
    smallest = sizes[0]
    words = text.split()
    center = _start(mask, origin, anchor)
    if not words:
        return PlacedText((), smallest, center, smallest * LINE_SPACING, True)
    space = _Space(mask, origin)
    centers = _centers(mask, origin, center)
    for allow_breaks in (False, True):
        placed = _largest(text, glyphs, space, centers, sizes, allow_breaks=allow_breaks)
        if placed is not None:
            return placed
    lines = wrap_words(text, glyphs.measure, smallest, max(space.row_width(center), 1.0))
    return PlacedText(tuple(lines), smallest, center, smallest * LINE_SPACING, False)


def _start(mask: Mask, origin: tuple[int, int], anchor: tuple[float, float]) -> tuple[float, float]:
    column, row = int(anchor[0]) - origin[0], int(anchor[1]) - origin[1]
    within = 0 <= row < mask.shape[0] and 0 <= column < mask.shape[1]
    if (within and mask[row, column]) or not mask.any():
        return anchor
    rows, columns = np.nonzero(mask)
    return (origin[0] + float(columns.mean()) + 0.5, origin[1] + float(rows.mean()) + 0.5)


def _centers(
    mask: Mask, origin: tuple[int, int], start: tuple[float, float]
) -> list[tuple[float, float]]:
    """Titik tengah yang dicoba: posisi teks asli, digeser naik/turun, lalu titik berat mask.

    Balon berlekuk (terpotong gambar atau ekor) sering lebih lega sedikit di atas atau bawah
    posisi teks asli, jadi pergeseran kecil memberi ukuran font yang lebih besar.
    """
    height = mask.shape[0]
    shifted = [(start[0], start[1] + fraction * height) for fraction in CENTER_SHIFTS]
    centroid = _start(mask, origin, (-1.0, -1.0)) if mask.any() else start
    return [*shifted, centroid]


def _largest(  # noqa: PLR0913 - pencarian biner atas ukuran untuk satu mode pemotongan kata
    text: str,
    glyphs: Glyphs,
    space: "_Space",
    centers: list[tuple[float, float]],
    sizes: range,
    *,
    allow_breaks: bool,
) -> PlacedText | None:
    best: PlacedText | None = None
    low, high = sizes[0], min(sizes[-1], space.height)
    while low <= high:
        middle = (low + high) // 2
        placed = next(
            (
                found
                for center in centers
                if (
                    found := _place_at(
                        text, glyphs, space, center, middle, allow_breaks=allow_breaks
                    )
                )
            ),
            None,
        )
        if placed is None:
            high = middle - 1
        else:
            best, low = placed, middle + 1
    return best


def _place_at(  # noqa: PLR0913 - satu percobaan tata letak pada satu ukuran
    text: str,
    glyphs: Glyphs,
    space: "_Space",
    center: tuple[float, float],
    size: int,
    *,
    allow_breaks: bool,
) -> PlacedText | None:
    base = space.row_width(center)
    for width in (base * fraction for fraction in WIDTH_FRACTIONS):
        if not allow_breaks and any(glyphs.measure(w, size) > width for w in text.split()):
            continue
        lines = tuple(wrap_words(text, glyphs.measure, size, width))
        placed = PlacedText(lines, size, center, size * LINE_SPACING, True)
        if all(space.free(box) for box in _line_boxes(placed, glyphs)):
            return placed
    return None


def _line_boxes(placed: PlacedText, glyphs: Glyphs) -> Iterator[tuple[float, float, float, float]]:
    top = placed.center[1] - len(placed.lines) * placed.pitch / 2
    for number, line in enumerate(placed.lines):
        left, upper, right, lower = glyphs.bbox(line, placed.font_size)
        row = top + (number + 0.5) * placed.pitch
        yield (placed.center[0] + left, row + upper, placed.center[0] + right, row + lower)


def block_box(placed: PlacedText, glyphs: Glyphs) -> Box:
    """Kotak halaman yang ditempati seluruh baris ``placed`` (kosong bila tanpa baris)."""
    boxes = list(_line_boxes(placed, glyphs))
    if not boxes:
        return Box(0, 0, 0, 0)
    return Box(
        int(np.floor(min(b[0] for b in boxes))), int(np.floor(min(b[1] for b in boxes))),
        int(np.ceil(max(b[2] for b in boxes))), int(np.ceil(max(b[3] for b in boxes))),
    )  # fmt: skip


class _Space:
    """Mask dengan integral image untuk cek "persegi ini seluruhnya boleh ditulisi" O(1)."""

    def __init__(self, mask: Mask, origin: tuple[int, int]) -> None:
        self._mask = mask
        self._origin = origin
        self.height = mask.shape[0]
        self._sums = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def free(self, box: tuple[float, float, float, float]) -> bool:
        x0 = int(np.floor(box[0])) - self._origin[0] - _PADDING
        y0 = int(np.floor(box[1])) - self._origin[1] - _PADDING
        x1 = int(np.ceil(box[2])) - self._origin[0] + _PADDING
        y1 = int(np.ceil(box[3])) - self._origin[1] + _PADDING
        rows, columns = self._mask.shape
        if x0 < 0 or y0 < 0 or x1 > columns or y1 > rows:
            return False
        sums = self._sums
        total = sums[y1, x1] - sums[y0, x1] - sums[y1, x0] + sums[y0, x0]
        return bool(total == (x1 - x0) * (y1 - y0))

    def row_width(self, center: tuple[float, float]) -> float:
        """Lebar bagian mask yang bersambung melewati ``center`` pada barisnya."""
        row = int(center[1]) - self._origin[1]
        column = int(center[0]) - self._origin[0]
        if not (0 <= row < self._mask.shape[0] and 0 <= column < self._mask.shape[1]):
            return 0.0
        line = self._mask[row]
        if not line[column]:
            return 0.0
        left = right = column
        while left > 0 and line[left - 1]:
            left -= 1
        while right < len(line) - 1 and line[right + 1]:
            right += 1
        return float(right - left + 1)
