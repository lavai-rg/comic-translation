import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from mangatl.detect import detectors
from mangatl.detect.rtdetr import INPUT_SIZE, postprocess, preprocess
from mangatl.errors import DetectionError
from mangatl.models import Box, Region, RegionKind
from tests.synthetic import BUBBLES, bubble_page

RawOutput = tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], npt.NDArray[np.float32]]


def raw(labels: list[int], boxes: list[list[float]], scores: list[float]) -> RawOutput:
    return (
        np.array([labels], dtype=np.int64),
        np.array([boxes], dtype=np.float32),
        np.array([scores], dtype=np.float32),
    )


def test_postprocess_maps_labels_and_filters_by_score() -> None:
    labels, boxes, scores = raw(
        [0, 1, 2, 1],
        [[0, 0, 50, 50], [5, 5, 20, 20], [60, 60, 90, 90], [1, 1, 9, 9]],
        [0.9, 0.8, 0.7, 0.1],
    )
    regions = postprocess(labels, boxes, scores, (100, 100), threshold=0.5)
    assert [r.kind for r in regions] == [
        RegionKind.BUBBLE,
        RegionKind.TEXT_BUBBLE,
        RegionKind.TEXT_FREE,
    ]
    assert [r.score for r in regions] == pytest.approx([0.9, 0.8, 0.7])


def test_postprocess_clamps_to_image_and_drops_degenerate() -> None:
    labels, boxes, scores = raw([0, 0], [[-10, -5, 130, 120], [30, 30, 30.2, 80]], [0.9, 0.9])
    regions = postprocess(labels, boxes, scores, (100, 100), threshold=0.5)
    assert [r.box for r in regions] == [Box(0, 0, 100, 100)]


def test_postprocess_unknown_label_is_an_error() -> None:
    labels, boxes, scores = raw([7], [[0, 0, 10, 10]], [0.9])
    with pytest.raises(DetectionError, match="7"):
        postprocess(labels, boxes, scores, (100, 100), threshold=0.5)


@given(
    boxes=st.lists(
        st.tuples(*[st.floats(-500, 500, allow_nan=False)] * 4), min_size=0, max_size=20
    ),
    size=st.tuples(st.integers(1, 400), st.integers(1, 400)),
)
def test_postprocess_boxes_always_valid(
    boxes: list[tuple[float, float, float, float]], size: tuple[int, int]
) -> None:
    count = len(boxes)
    labels, array, scores = raw([0] * count, [list(b) for b in boxes], [0.9] * count)
    for region in postprocess(labels, array, scores, size, threshold=0.5):
        assert 0 <= region.box.x0 < region.box.x1 <= size[0]
        assert 0 <= region.box.y0 < region.box.y1 <= size[1]


def test_preprocess_shape_and_range() -> None:
    tensor = preprocess(Image.new("RGB", (300, 700), (255, 0, 128)))
    assert tensor.shape == (1, 3, INPUT_SIZE, INPUT_SIZE)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(detectors.names()))
def test_detector_contract(name: str) -> None:
    image = bubble_page()
    regions = detectors.get(name).detect(image)
    assert isinstance(regions, list)
    for region in regions:
        assert isinstance(region, Region)
        assert 0 <= region.box.x0 < region.box.x1 <= image.width
        assert 0 <= region.box.y0 < region.box.y1 <= image.height
        assert 0.0 <= region.score <= 1.0


def overlaps(region: Region, expected: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = expected
    box = region.box
    inter_w = min(box.x1, x1) - max(box.x0, x0)
    inter_h = min(box.y1, y1) - max(box.y0, y0)
    return inter_w > 0 and inter_h > 0 and inter_w * inter_h >= 0.7 * box.area


@pytest.mark.integration
def test_rtdetr_finds_both_synthetic_bubbles_with_their_text() -> None:
    regions = detectors.get("rtdetr-ogkalu").detect(bubble_page())
    for bubble in BUBBLES:
        kinds = {r.kind for r in regions if overlaps(r, bubble.box)}
        assert {RegionKind.BUBBLE, RegionKind.TEXT_BUBBLE} <= kinds
