import numpy as np
import numpy.typing as npt
from hypothesis import given
from hypothesis import strategies as st

from mangatl.render.layout import LINE_SPACING, PlacedText, fit_in_mask, wrap_words


class FakeGlyphs:
    def measure(self, text: str, size: int) -> float:
        return 0.5 * size * len(text)

    def bbox(self, text: str, size: int) -> tuple[float, float, float, float]:
        half = self.measure(text, size) / 2
        return (-half, -size / 2, half, size / 2)


GLYPHS = FakeGlyphs()


def full(width: int, height: int) -> npt.NDArray[np.bool_]:
    return np.ones((height, width), dtype=bool)


def fit_rect(text: str, width: int, height: int, sizes: range | None = None) -> PlacedText:
    mask = full(width, height)
    anchor = (width / 2, height / 2)
    if sizes is None:
        return fit_in_mask(text, GLYPHS, mask, (0, 0), anchor)
    return fit_in_mask(text, GLYPHS, mask, (0, 0), anchor, sizes=sizes)


def line_boxes(placed: PlacedText) -> list[tuple[float, float, float, float]]:
    top = placed.center[1] - len(placed.lines) * placed.pitch / 2
    boxes = []
    for number, line in enumerate(placed.lines):
        left, upper, right, lower = GLYPHS.bbox(line, placed.font_size)
        row = top + (number + 0.5) * placed.pitch
        boxes.append((placed.center[0] + left, row + upper, placed.center[0] + right, row + lower))
    return boxes


def inside(mask: npt.NDArray[np.bool_], box: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = (int(np.floor(box[0])), int(np.floor(box[1])),
                      int(np.ceil(box[2])), int(np.ceil(box[3])))  # fmt: skip
    if x0 < 0 or y0 < 0 or x1 > mask.shape[1] or y1 > mask.shape[0]:
        return False
    return bool(mask[y0:y1, x0:x1].all())


def test_wraps_words_within_width() -> None:
    lines = wrap_words("aku tidak tahu apa itu", GLYPHS.measure, size=10, width=60)
    assert lines == ["aku tidak", "tahu apa itu"]


def test_overlong_word_is_broken_by_characters() -> None:
    assert wrap_words("abcdefghij", GLYPHS.measure, size=10, width=25) == ["abcde", "fghij"]


def test_single_character_wider_than_width_is_still_placed() -> None:
    assert wrap_words("ab", GLYPHS.measure, size=10, width=2) == ["a", "b"]


def test_whitespace_is_normalised() -> None:
    assert wrap_words("  a \n\n b  ", GLYPHS.measure, size=10, width=100) == ["a b"]


def test_empty_text_has_no_lines_and_fits() -> None:
    placed = fit_rect("   ", 50, 50)
    assert placed.lines == () and placed.fits


def test_picks_the_largest_size_that_fits() -> None:
    placed = fit_rect("halo", 100, 100)
    assert placed.fits
    bigger = placed.font_size + 1
    assert not fit_rect("halo", 100, 100, sizes=range(bigger, bigger + 1)).fits


def test_reports_overflow_at_minimum_size() -> None:
    placed = fit_rect("kata " * 200, 40, 20)
    assert not placed.fits
    assert placed.font_size == 9


def test_prefers_a_smaller_font_over_breaking_a_word() -> None:
    placed = fit_rect("mempermalukan", 100, 400)
    assert placed.fits and placed.lines == ("mempermalukan",)


def test_punctuation_stays_with_its_word() -> None:
    assert fit_rect("Baik!", 40, 400).lines == ("Baik!",)


def test_breaks_a_word_only_when_no_size_fits_whole_words() -> None:
    placed = fit_rect("abcdefghijklmnopqrstuvwxyz", 60, 400)
    assert placed.fits and len(placed.lines) > 1


def ellipse(width: int, height: int) -> npt.NDArray[np.bool_]:
    yy, xx = np.mgrid[:height, :width]
    distance = ((xx + 0.5 - width / 2) / (width / 2)) ** 2 + (
        (yy + 0.5 - height / 2) / (height / 2)
    ) ** 2
    return np.asarray(distance <= 1, dtype=bool)


def test_every_line_stays_inside_an_elliptical_bubble() -> None:
    mask = ellipse(300, 160)
    text = "Sepertinya aku harus mengurus anggaran keluarga kita! Kau terlalu boros!"
    placed = fit_in_mask(text, GLYPHS, mask, (0, 0), (150, 80))
    assert placed.fits and len(placed.lines) > 1
    assert all(inside(mask, box) for box in line_boxes(placed))


def test_text_avoids_holes_in_the_mask() -> None:
    mask = full(200, 200)
    mask[90:110, :] = False
    placed = fit_in_mask("halo apa kabar", GLYPHS, mask, (0, 0), (100, 50))
    assert placed.fits
    assert all(inside(mask, box) for box in line_boxes(placed))


def test_anchor_outside_the_mask_falls_back_to_the_mask_centroid() -> None:
    mask = np.zeros((100, 300), dtype=bool)
    mask[:, 200:] = True
    placed = fit_in_mask("halo", GLYPHS, mask, (0, 0), (20, 50))
    assert placed.fits
    assert 200 <= placed.center[0] <= 300


def test_origin_offsets_the_returned_center() -> None:
    placed = fit_in_mask("halo", GLYPHS, full(100, 100), (500, 300), (550, 350))
    assert placed.center == (550, 350)


@given(
    text=st.text(alphabet="abcdef ", min_size=0, max_size=80),
    width=st.integers(20, 200),
    height=st.integers(20, 200),
)
def test_when_it_fits_every_line_is_inside_the_box(text: str, width: int, height: int) -> None:
    placed = fit_rect(text, width, height)
    if placed.fits:
        assert all(inside(full(width, height), box) for box in line_boxes(placed))
    assert placed.pitch == placed.font_size * LINE_SPACING


def test_block_may_shift_vertically_into_the_wider_part_of_the_bubble() -> None:
    mask = full(300, 200)
    mask[120:, 150:] = False  # lekukan di kanan bawah, seperti balon terpotong kepala tokoh
    text = "Sampai jumpa di perjalanan berikutnya..."
    # Dipusatkan tepat di (150, 130) setiap baris menabrak lekukan; bergeser naik harus muat.
    placed = fit_in_mask(text, GLYPHS, mask, (0, 0), (150, 130))
    assert placed.fits and placed.font_size >= 25
    assert placed.center[1] < 130
    assert all(inside(mask, box) for box in line_boxes(placed))
