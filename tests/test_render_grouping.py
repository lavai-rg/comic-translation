from mangatl.models import Box, BubbleText, Region, RegionKind, TextKind
from mangatl.render.grouping import group_regions, reading_order


def region(kind: RegionKind, x0: int, y0: int, x1: int, y1: int) -> Region:
    return Region(kind, Box(x0, y0, x1, y1), 0.9)


B = RegionKind.BUBBLE
T = RegionKind.TEXT_BUBBLE
F = RegionKind.TEXT_FREE


def test_texts_inside_one_bubble_are_merged_into_one_union_box() -> None:
    items = group_regions(
        [region(B, 0, 0, 100, 100), region(T, 20, 20, 50, 50), region(T, 55, 40, 80, 70)]
    )
    assert items == [BubbleText(Box(0, 0, 100, 100), Box(20, 20, 80, 70))]


def test_text_without_bubble_becomes_its_own_bubble() -> None:
    items = group_regions([region(T, 400, 400, 450, 450)])
    assert items == [BubbleText(Box(400, 400, 450, 450), Box(400, 400, 450, 450))]


def test_empty_bubbles_are_ignored() -> None:
    assert group_regions([region(B, 200, 200, 300, 300)]) == []


def test_free_text_outside_bubbles_becomes_a_free_item() -> None:
    items = group_regions([region(F, 0, 0, 50, 50), region(B, 200, 200, 300, 300)])
    assert items == [BubbleText(Box(0, 0, 50, 50), Box(0, 0, 50, 50), TextKind.FREE)]


def test_free_text_inside_a_bubble_merges_into_that_bubble() -> None:
    items = group_regions(
        [region(B, 0, 0, 200, 200), region(T, 20, 20, 80, 80), region(F, 100, 100, 180, 180)]
    )
    assert items == [BubbleText(Box(0, 0, 200, 200), Box(20, 20, 180, 180))]


def test_text_goes_to_the_smallest_bubble_containing_its_center() -> None:
    outer = region(B, 0, 0, 300, 300)
    inner = region(B, 100, 100, 200, 200)
    items = group_regions([outer, inner, region(T, 120, 120, 180, 180)])
    assert items == [BubbleText(inner.box, Box(120, 120, 180, 180))]


def test_each_bubble_gets_its_own_text() -> None:
    items = group_regions(
        [
            region(B, 0, 0, 100, 100),
            region(B, 200, 0, 300, 100),
            region(T, 20, 20, 60, 60),
            region(T, 220, 20, 260, 60),
        ]
    )
    assert {item.text for item in items} == {Box(20, 20, 60, 60), Box(220, 20, 260, 60)}


def item(x0: int, y0: int) -> BubbleText:
    box = Box(x0, y0, x0 + 50, y0 + 50)
    return BubbleText(box, box)


def test_reading_order_right_to_left_then_top_to_bottom() -> None:
    top_right, top_left, bottom = item(300, 10), item(50, 20), item(200, 700)
    ordered = reading_order([bottom, top_left, top_right], rtl=True, page_height=1000)
    assert ordered == [top_right, top_left, bottom]


def test_reading_order_left_to_right() -> None:
    top_right, top_left, bottom = item(300, 10), item(50, 20), item(200, 700)
    ordered = reading_order([bottom, top_right, top_left], rtl=False, page_height=1000)
    assert ordered == [top_left, top_right, bottom]


def test_free_text_carries_known_text_from_the_detector() -> None:
    items = group_regions([Region(F, Box(0, 0, 50, 50), 1.0, "ドン")])
    assert items[0].known_text == "ドン"
