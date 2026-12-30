from hypothesis import given
from hypothesis import strategies as st

from mangatl.render.layout import fit_text, wrap_words


def fake_measure(text: str, size: int) -> float:
    return 0.5 * size * len(text)


def test_wraps_words_within_width() -> None:
    lines = wrap_words("aku tidak tahu apa itu", fake_measure, size=10, width=60)
    assert lines == ["aku tidak", "tahu apa itu"]


def test_overlong_word_is_broken_by_characters() -> None:
    lines = wrap_words("abcdefghij", fake_measure, size=10, width=25)
    assert lines == ["abcde", "fghij"]


def test_single_character_wider_than_width_is_still_placed() -> None:
    assert wrap_words("ab", fake_measure, size=10, width=2) == ["a", "b"]


def test_whitespace_is_normalised() -> None:
    assert wrap_words("  a \n\n b  ", fake_measure, size=10, width=100) == ["a b"]


def test_empty_text_has_no_lines_and_fits() -> None:
    layout = fit_text("   ", fake_measure, width=50, height=50)
    assert layout.lines == () and layout.fits


def test_picks_the_largest_size_that_fits() -> None:
    layout = fit_text("halo", fake_measure, width=100, height=100)
    assert layout.fits
    next_size = layout.font_size + 1
    too_big = fit_text(
        "halo", fake_measure, width=100, height=100, sizes=range(next_size, next_size + 1)
    )
    assert not too_big.fits


def test_reports_overflow_at_minimum_size() -> None:
    layout = fit_text("kata " * 200, fake_measure, width=40, height=20)
    assert not layout.fits
    assert layout.font_size == 9


@given(
    text=st.text(alphabet="abcdef ", min_size=0, max_size=80),
    width=st.integers(20, 200),
    height=st.integers(20, 200),
)
def test_when_it_fits_every_line_is_inside_the_box(text: str, width: int, height: int) -> None:
    layout = fit_text(text, fake_measure, width=width, height=height)
    if not layout.fits:
        return
    assert all(fake_measure(line, layout.font_size) <= width for line in layout.lines)
    assert len(layout.lines) * layout.font_size * layout.line_spacing <= height


def test_prefers_a_smaller_font_over_breaking_a_word() -> None:
    layout = fit_text("mempermalukan", fake_measure, width=100, height=400)
    assert layout.fits
    assert layout.lines == ("mempermalukan",)


def test_punctuation_stays_with_its_word() -> None:
    layout = fit_text("Baik!", fake_measure, width=40, height=400)
    assert layout.lines == ("Baik!",)


def test_breaks_a_word_only_when_no_size_fits_whole_words() -> None:
    layout = fit_text("abcdefghijklmnopqrstuvwxyz", fake_measure, width=60, height=400)
    assert layout.fits
    assert len(layout.lines) > 1
