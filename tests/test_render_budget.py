from mangatl.models import Box, BubbleText, TextKind
from mangatl.render.budget import MIN_BUDGET, char_budget


def measure(text: str, size: int) -> float:
    return 0.5 * size * len(text)


def bubble(width: int, height: int) -> BubbleText:
    return BubbleText(Box(0, 0, width, height), Box(10, 10, width - 10, height - 10))


def test_bigger_bubble_holds_more_characters() -> None:
    assert char_budget(bubble(400, 250), 2500, measure) > char_budget(
        bubble(200, 150), 2500, measure
    )


def test_higher_resolution_page_means_bigger_font_and_fewer_characters() -> None:
    assert char_budget(bubble(300, 200), 4000, measure) < char_budget(
        bubble(300, 200), 2000, measure
    )


def test_tiny_bubble_still_gets_a_minimum_budget() -> None:
    assert char_budget(bubble(30, 30), 2500, measure) == MIN_BUDGET


def test_narrow_vertical_free_text_is_treated_as_widened() -> None:
    column = BubbleText(Box(0, 0, 40, 400), Box(0, 0, 40, 400), TextKind.FREE)
    narrow = BubbleText(Box(0, 0, 40, 400), Box(0, 0, 40, 400), TextKind.BUBBLE)
    assert char_budget(column, 2500, measure) > char_budget(narrow, 2500, measure)
