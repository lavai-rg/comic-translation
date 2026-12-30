import base64
import io
import json
from collections.abc import Callable

import pytest
from PIL import Image

from mangatl.detect.gemini_sfx import GeminiSfxDetector, create, parse_reply
from mangatl.detect.merge import SfxAugmentedDetector
from mangatl.errors import ConfigError, DetectionError
from mangatl.models import Box, Region, RegionKind
from tests.fake_llm import fake_llm

SIZE = (500, 1000)


def reply(items: list[dict[str, object]]) -> str:
    return json.dumps({"sfx": items})


def test_parse_converts_normalized_yx_boxes_to_pixels() -> None:
    regions = parse_reply(reply([{"box_2d": [100, 200, 300, 600], "text": "ドン"}]), SIZE)
    assert regions == [Region(RegionKind.TEXT_FREE, Box(100, 100, 300, 300), 1.0, "ドン")]


def test_parse_fixes_swapped_corners_and_clamps() -> None:
    regions = parse_reply(reply([{"box_2d": [300, 600, -50, 1200], "text": "a"}]), SIZE)
    assert regions[0].box == Box(300, 0, 500, 300)


def test_parse_drops_degenerate_and_empty_items() -> None:
    items: list[dict[str, object]] = [
        {"box_2d": [100, 100, 100, 400], "text": "x"},
        {"box_2d": [100, 100, 200, 200], "text": "  "},
    ]
    assert parse_reply(reply(items), SIZE) == []


def test_parse_accepts_fence_and_empty_list() -> None:
    assert parse_reply("```json\n" + reply([]) + "\n```", SIZE) == []


@pytest.mark.parametrize("text", ["bukan json", json.dumps({"x": []}), reply([{"box_2d": [1]}])])
def test_parse_rejects_bad_replies(text: str) -> None:
    with pytest.raises(DetectionError):
        parse_reply(text, SIZE)


def gemini_reply(text: str) -> Callable[[str, object], tuple[int, object]]:
    def respond(_path: str, _body: object) -> tuple[int, object]:
        return 200, {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    return respond


def test_detector_sends_downscaled_page_and_maps_boxes_to_original_size() -> None:
    page = Image.new("RGB", (2000, 4000), (255, 255, 255))
    answer = reply([{"box_2d": [0, 0, 500, 500], "text": "ガチャ"}])
    with fake_llm(gemini_reply(answer)) as server:
        env = {"GEMINI_API_KEY": "k", "MANGATL_GEMINI_BASE_URL": server.url}
        regions = create(env).detect(page)
        parts = server.requests[0].body["contents"][0]["parts"]  # type: ignore[index]
        inline = next(part["inlineData"] for part in parts if "inlineData" in part)
        sent = Image.open(io.BytesIO(base64.b64decode(inline["data"])))
        assert max(sent.size) <= 1600
    assert regions == [Region(RegionKind.TEXT_FREE, Box(0, 0, 1000, 2000), 1.0, "ガチャ")]


def test_missing_key_names_the_variable() -> None:
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        create({})


class Fixed:
    def __init__(self, regions: list[Region]) -> None:
        self.regions = regions

    def detect(self, image: Image.Image) -> list[Region]:
        return list(self.regions)


def test_merge_keeps_new_sfx_and_drops_ones_already_covered() -> None:
    primary = [
        Region(RegionKind.BUBBLE, Box(0, 0, 200, 200), 0.9),
        Region(RegionKind.TEXT_FREE, Box(300, 300, 400, 400), 0.9),
    ]
    sfx = [
        Region(RegionKind.TEXT_FREE, Box(50, 50, 120, 120), 1.0, "in bubble"),
        Region(RegionKind.TEXT_FREE, Box(305, 305, 395, 395), 1.0, "duplicate"),
        Region(RegionKind.TEXT_FREE, Box(600, 600, 700, 700), 1.0, "new"),
    ]
    merged = SfxAugmentedDetector(Fixed(primary), Fixed(sfx)).detect(Image.new("RGB", (800, 800)))
    assert [r.text for r in merged if r.text] == ["new"]
    assert len(merged) == 3


def test_gemini_detector_is_a_detector() -> None:
    assert hasattr(GeminiSfxDetector, "detect")
