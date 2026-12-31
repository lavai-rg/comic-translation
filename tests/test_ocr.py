import base64
import io
import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from mangatl.errors import ConfigError, OcrError
from mangatl.imaging import crop_with_padding, decode_page
from mangatl.models import Box, Language
from mangatl.ocr import choose_ocr, ocr_engines
from mangatl.ocr.gemini_vision import BATCH_SIZE
from mangatl.ocr.prompt import parse_reply
from mangatl.sources import open_pages
from tests.fake_llm import fake_llm


def ocr_text(items: list[dict[str, object]]) -> str:
    return json.dumps({"texts": items})


def gemini_reply_with(text: str) -> Callable[[str, object], tuple[int, object]]:
    def respond(_path: str, _body: object) -> tuple[int, object]:
        return 200, {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    return respond


def test_parse_reply_orders_by_id_and_allows_empty_text() -> None:
    text = ocr_text([{"id": 1, "text": ""}, {"id": 0, "text": "こんにちは"}])
    assert parse_reply(text, count=2) == ("こんにちは", "")


def test_parse_reply_accepts_fence() -> None:
    assert parse_reply("```json\n" + ocr_text([{"id": 0, "text": "a"}]) + "\n```", 1) == ("a",)


@pytest.mark.parametrize(
    "text",
    [
        "bukan json",
        json.dumps({"hasil": []}),
        ocr_text([{"id": 0, "text": "a"}]),
        ocr_text([{"id": 0, "text": "a"}, {"id": 0, "text": "b"}]),
        ocr_text([{"id": 0, "text": "a"}, {"id": 5, "text": "b"}]),
    ],
)
def test_parse_reply_rejects_bad_replies(text: str) -> None:
    with pytest.raises(OcrError):
        parse_reply(text, count=2)


def images(count: int) -> list[Image.Image]:
    return [Image.new("RGB", (40, 30), (255, 255, 255)) for _ in range(count)]


def test_every_ocr_engine_has_a_contract_case() -> None:
    assert set(ocr_engines.names()) == {"gemini-vision", "manga-ocr"}


TESTDATA = Path(os.environ.get("MANGATL_TESTDATA", "/nonexistent"))
JAPANESE_PAGE = TESTDATA / "bj001-ja.cbz"
# Halaman 3 bj001-ja.cbz: balon kiri atas, dengan furigana エーダイ di atas 永大.
JAPANESE_BOX = Box(203, 376, 401, 678)


@pytest.mark.integration
def test_manga_ocr_contract_on_real_japanese_bubble() -> None:
    pytest.importorskip("manga_ocr")
    if not JAPANESE_PAGE.is_file():
        pytest.skip("bj001-ja.cbz tidak ada di MANGATL_TESTDATA")
    page = decode_page(list(open_pages(JAPANESE_PAGE))[2])
    crop = crop_with_padding(page, JAPANESE_BOX, 6)
    blank = Image.new("RGB", (60, 60), (255, 255, 255))
    texts = ocr_engines.get("manga-ocr")({}).read([crop, blank], Language.JA)
    assert len(texts) == 2
    assert "永大" in texts[0] and "がんばります" in texts[0]
    assert "エーダイ" not in texts[0]


def test_manga_ocr_rejects_non_japanese() -> None:
    with pytest.raises(ConfigError, match="Jepang"):
        ocr_engines.get("manga-ocr")({}).read(images(1), Language.EN)


@pytest.mark.parametrize(
    ("language", "installed", "expected"),
    [
        (Language.JA, True, "manga-ocr"),
        (Language.JA, False, "gemini-vision"),
        (Language.EN, True, "gemini-vision"),
    ],
)
def test_auto_ocr_choice(language: Language, installed: bool, expected: str) -> None:
    assert choose_ocr("auto", language, local_available=installed) == expected


def test_explicit_ocr_choice_is_kept() -> None:
    assert choose_ocr("gemini-vision", Language.JA, local_available=True) == "gemini-vision"


def test_gemini_vision_contract() -> None:
    reply = ocr_text([{"id": 0, "text": "こんにちは"}, {"id": 1, "text": "誰?"}])
    with fake_llm(gemini_reply_with(reply)) as server:
        env = {"GEMINI_API_KEY": "kunci-uji", "MANGATL_GEMINI_BASE_URL": server.url}
        result = ocr_engines.get("gemini-vision")(env).read(images(2), Language.JA)
        assert result == ("こんにちは", "誰?")
        request = server.requests[0]
        assert request.headers["x-goog-api-key"] == "kunci-uji"
        parts = request.body["contents"][0]["parts"]  # type: ignore[index]
        inline = [part["inlineData"] for part in parts if "inlineData" in part]
        assert len(inline) == 2
        assert inline[0]["mimeType"] == "image/png"
        assert Image.open(io.BytesIO(base64.b64decode(inline[0]["data"]))).size == (40, 30)
        assert "Japanese" in json.dumps(request.body, ensure_ascii=False)


def test_requests_are_batched_with_a_bounded_size() -> None:
    def respond(_path: str, body: object) -> tuple[int, object]:
        parts = body["contents"][0]["parts"]  # type: ignore[index]
        count = sum(1 for part in parts if "inlineData" in part)
        text = ocr_text([{"id": i, "text": f"t{i}"} for i in range(count)])
        return 200, {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    with fake_llm(respond) as server:
        env = {"GEMINI_API_KEY": "k", "MANGATL_GEMINI_BASE_URL": server.url}
        result = ocr_engines.get("gemini-vision")(env).read(images(BATCH_SIZE + 1), Language.EN)
        assert len(result) == BATCH_SIZE + 1
        assert len(server.requests) == 2


def test_no_images_means_no_request() -> None:
    with fake_llm(gemini_reply_with("{}")) as server:
        env = {"GEMINI_API_KEY": "k", "MANGATL_GEMINI_BASE_URL": server.url}
        assert ocr_engines.get("gemini-vision")(env).read([], Language.EN) == ()
        assert server.requests == []


def test_missing_key_names_the_variable() -> None:
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        ocr_engines.get("gemini-vision")({})


def test_gemini_vision_default_model_is_current() -> None:
    reply = ocr_text([{"id": 0, "text": "a"}])
    with fake_llm(gemini_reply_with(reply)) as server:
        env = {"GEMINI_API_KEY": "k", "MANGATL_GEMINI_BASE_URL": server.url}
        ocr_engines.get("gemini-vision")(env).read(images(1), Language.EN)
        assert server.requests[0].path.endswith("/models/gemini-helium:generateContent")


def test_parse_reply_error_shows_what_the_model_said() -> None:
    with pytest.raises(OcrError, match="Maaf, saya tidak bisa"):
        parse_reply("Maaf, saya tidak bisa membaca gambar ini.", count=1)


def test_parse_reply_tolerates_text_around_json() -> None:
    text = "Berikut hasilnya: " + ocr_text([{"id": 0, "text": "a"}]) + " Selesai."
    assert parse_reply(text, count=1) == ("a",)
