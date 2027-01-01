import io
import json
import zipfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mangatl.errors import TranslationError
from mangatl.exporters import exporters
from mangatl.models import (
    Box,
    Language,
    Region,
    RegionKind,
    SfxMode,
    TextKind,
    TranslationRequest,
)
from mangatl.pipeline import Job, JobStatus, Stages, run_job
from mangatl.render.fonts import DEFAULT_FONTS, FontSet, typefaces
from mangatl.translate.file import FileTranslator
from tests.synthetic import BUBBLES, bubble_page

TEXT_BOXES = (Box(80, 138, 184, 203), Box(338, 562, 462, 630))


class FakeDetector:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, image: Image.Image) -> list[Region]:
        self.calls += 1
        regions = [Region(RegionKind.BUBBLE, Box(*b.box), 0.9) for b in BUBBLES]
        return regions + [Region(RegionKind.TEXT_BUBBLE, box, 0.9) for box in TEXT_BOXES]


class FakeOcr:
    def __init__(self, texts: Sequence[str] = ("I DON'T KNOW", "WHAT IS THAT?!")) -> None:
        self.calls = 0
        self.texts = tuple(texts)

    def read(self, images: Sequence[Image.Image], language: Language) -> tuple[str, ...]:
        self.calls += 1
        assert len(images) == len(self.texts)
        return self.texts


class FakeTranslator:
    def __init__(self) -> None:
        self.requests: list[TranslationRequest] = []

    def translate(self, request: TranslationRequest) -> tuple[str, ...]:
        self.requests.append(request)
        return tuple(f"ID {line.text}" for line in request.lines)


def make_cbz(path: Path, pages: int = 2) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for index in range(pages):
            buffer = io.BytesIO()
            bubble_page().save(buffer, format="PNG")
            archive.writestr(f"{index + 1}.png", buffer.getvalue())
    return path


def job(tmp_path: Path, **overrides: object) -> Job:
    source = tmp_path / "komik.cbz"
    values: dict[str, object] = {
        "source": source if source.exists() else make_cbz(source),
        "destination": tmp_path / "komik.id.cbz",
        "work_dir": tmp_path / "cache",
        "language": Language.EN,
        "glossary": {"Alex": "Alex"},
    }
    values.update(overrides)
    return Job(**values)  # type: ignore[arg-type]


def stages(
    translator: object, ocr: FakeOcr | None = None, detector: FakeDetector | None = None
) -> Stages:
    return Stages(
        detector=detector or FakeDetector(),
        ocr=ocr or FakeOcr(),
        ocr_name="fake-ocr",
        translator=translator,  # type: ignore[arg-type]
        translator_name="fake",
        exporter=exporters.get("cbz"),
    )


def output_pages(path: Path) -> list[Image.Image]:
    with zipfile.ZipFile(path) as archive:
        return [Image.open(io.BytesIO(archive.read(n))).convert("RGB") for n in archive.namelist()]


def test_full_run_translates_every_page_and_writes_output(tmp_path: Path) -> None:
    translator = FakeTranslator()
    result = run_job(job(tmp_path), stages(translator))
    assert result.status is JobStatus.COMPLETED
    assert result.pages == 2
    pages = output_pages(tmp_path / "komik.id.cbz")
    assert len(pages) == 2
    assert not np.array_equal(np.asarray(pages[0]), np.asarray(bubble_page()))
    assert [line.text for line in translator.requests[0].lines] == [
        "I DON'T KNOW",
        "WHAT IS THAT?!",
    ]
    assert translator.requests[0].glossary == {"Alex": "Alex"}
    assert translator.requests[1].context == ("ID I DON'T KNOW", "ID WHAT IS THAT?!")


def test_rerun_reuses_cache_and_calls_nothing_again(tmp_path: Path) -> None:
    run_job(job(tmp_path), stages(FakeTranslator()))
    detector, ocr, translator = FakeDetector(), FakeOcr(), FakeTranslator()
    result = run_job(job(tmp_path), stages(translator, ocr, detector))
    assert result.status is JobStatus.COMPLETED
    assert (detector.calls, ocr.calls, translator.requests) == (0, 0, [])


def test_changing_translator_retranslates_but_keeps_ocr(tmp_path: Path) -> None:
    run_job(job(tmp_path), stages(FakeTranslator()))
    ocr, translator = FakeOcr(), FakeTranslator()
    run_job(job(tmp_path), replace(stages(translator, ocr), translator_name="lain"))
    assert ocr.calls == 0
    assert len(translator.requests) == 2


def test_bubbles_without_text_are_left_untouched(tmp_path: Path) -> None:
    translator = FakeTranslator()
    run_job(job(tmp_path), stages(translator, FakeOcr(("", "WHAT IS THAT?!"))))
    assert [line.text for line in translator.requests[0].lines] == ["WHAT IS THAT?!"]
    page = np.asarray(output_pages(tmp_path / "komik.id.cbz")[0]).astype(int)
    original = np.asarray(bubble_page()).astype(int)
    first = BUBBLES[0].box
    region = (slice(first[1], first[3]), slice(first[0], first[2]))
    assert np.abs(page[region] - original[region]).mean() < 3


def test_file_translator_collects_all_pages_then_completes(tmp_path: Path) -> None:
    answers = tmp_path / "translations.json"
    translator = FileTranslator(answers)
    first = run_job(job(tmp_path), stages(translator))
    assert first.status is JobStatus.PENDING
    assert first.pending_pages == (0, 1)
    assert not (tmp_path / "komik.id.cbz").exists()
    pending = json.loads(answers.read_text())
    assert pending == {"I DON'T KNOW": "", "WHAT IS THAT?!": ""}

    answers.write_text(
        json.dumps({"I DON'T KNOW": "Aku tidak tahu", "WHAT IS THAT?!": "Apa itu?!"})
    )
    second = run_job(job(tmp_path), stages(translator))
    assert second.status is JobStatus.COMPLETED
    assert (tmp_path / "komik.id.cbz").exists()


def test_translation_error_propagates_and_keeps_ocr_cache(tmp_path: Path) -> None:
    class Failing:
        def translate(self, request: TranslationRequest) -> tuple[str, ...]:
            raise TranslationError("API mati")

    with pytest.raises(TranslationError):
        run_job(job(tmp_path), stages(Failing()))
    ocr = FakeOcr()
    run_job(job(tmp_path), stages(FakeTranslator(), ocr))
    assert ocr.calls == 0


def test_changed_page_content_invalidates_cache(tmp_path: Path) -> None:
    run_job(job(tmp_path), stages(FakeTranslator()))
    source = tmp_path / "komik.cbz"
    with zipfile.ZipFile(source, "w") as archive:
        buffer = io.BytesIO()
        Image.new("RGB", (600, 900), (1, 2, 3)).save(buffer, format="PNG")
        archive.writestr("1.png", buffer.getvalue())
    ocr = FakeOcr()
    run_job(job(tmp_path, source=source), stages(FakeTranslator(), ocr))
    assert ocr.calls == 1


class SfxDetector(FakeDetector):
    def detect(self, image: Image.Image) -> list[Region]:
        return [*super().detect(image), Region(RegionKind.TEXT_FREE, Box(20, 400, 200, 480), 0.9)]


# Urutan baca: balon atas, teks bebas (tengah), balon bawah.
SFX_OCR = FakeOcr(("I DON'T KNOW", "KRAK", "WHAT IS THAT?!"))


def test_free_text_is_translated_as_sfx(tmp_path: Path) -> None:
    translator = FakeTranslator()
    run_job(job(tmp_path), stages(translator, SFX_OCR, SfxDetector()))
    lines = translator.requests[0].lines
    assert [(line.text, line.kind) for line in lines] == [
        ("I DON'T KNOW", TextKind.BUBBLE),
        ("KRAK", TextKind.FREE),
        ("WHAT IS THAT?!", TextKind.BUBBLE),
    ]


def test_sfx_skip_neither_translates_nor_renders_free_text(tmp_path: Path) -> None:
    translator = FakeTranslator()
    run_job(job(tmp_path, sfx=SfxMode.SKIP), stages(translator, SFX_OCR, SfxDetector()))
    assert all(line.kind is TextKind.BUBBLE for r in translator.requests for line in r.lines)

    later = FakeTranslator()
    run_job(job(tmp_path), stages(later, FakeOcr(), SfxDetector()))
    assert [[line.text for line in r.lines] for r in later.requests] == [["KRAK"], ["KRAK"]]


class KnownSfxDetector(FakeDetector):
    def detect(self, image: Image.Image) -> list[Region]:
        known = Region(RegionKind.TEXT_FREE, Box(20, 400, 200, 480), 1.0, "ドン")
        return [*super().detect(image), known]


def test_known_text_skips_ocr_for_that_region(tmp_path: Path) -> None:
    translator = FakeTranslator()
    run_job(job(tmp_path), stages(translator, FakeOcr(), KnownSfxDetector()))
    texts = [line.text for line in translator.requests[0].lines]
    assert texts == ["I DON'T KNOW", "ドン", "WHAT IS THAT?!"]


def test_changing_detector_reanalyses_but_reuses_translations(tmp_path: Path) -> None:
    run_job(job(tmp_path), stages(FakeTranslator()))
    ocr, translator = FakeOcr(), FakeTranslator()
    run_job(
        job(tmp_path),
        replace(stages(translator, ocr, KnownSfxDetector()), detector_name="lain"),
    )
    assert ocr.calls == 2
    assert [[line.text for line in r.lines] for r in translator.requests] == [["ドン"], ["ドン"]]


def test_overflow_is_reported_per_page(tmp_path: Path) -> None:
    class Wordy:
        def translate(self, request: TranslationRequest) -> tuple[str, ...]:
            return tuple("kata " * 300 for _ in request.lines)

    result = run_job(job(tmp_path), stages(Wordy()))
    assert result.overflowed == {0: (0, 1), 1: (0, 1)}


def test_job_fonts_reach_the_renderer(tmp_path: Path) -> None:
    default = output_pages(_run_with(tmp_path / "a", DEFAULT_FONTS))
    other = output_pages(
        _run_with(tmp_path / "b", FontSet(typefaces.get("patrick-hand"), typefaces.get("bangers")))
    )
    assert not np.array_equal(np.asarray(default[0]), np.asarray(other[0]))


def _run_with(folder: Path, fonts: FontSet) -> Path:
    folder.mkdir()
    run_job(job(folder, fonts=fonts), stages(FakeTranslator()))
    return folder / "komik.id.cbz"


class Wordy:
    def __init__(self) -> None:
        self.requests: list[TranslationRequest] = []

    def translate(self, request: TranslationRequest) -> tuple[str, ...]:
        self.requests.append(request)
        return tuple("kata " * 300 for _ in request.lines)


def test_requests_carry_a_character_budget_per_line(tmp_path: Path) -> None:
    translator = FakeTranslator()
    run_job(job(tmp_path), stages(translator))
    budgets = [line.max_chars for line in translator.requests[0].lines]
    assert all(isinstance(value, int) and value > 0 for value in budgets)
    assert all(line.previous == "" for line in translator.requests[0].lines)


def test_shorten_retranslates_only_over_budget_lines_with_the_old_text(tmp_path: Path) -> None:
    run_job(job(tmp_path), stages(Wordy()))
    plain = FakeTranslator()
    run_job(job(tmp_path), stages(plain))
    assert plain.requests == [], "tanpa --shorten cache lama tetap dipakai"

    shorter = FakeTranslator()
    run_job(job(tmp_path, shorten=True), stages(shorter))
    assert len(shorter.requests) == 2
    assert all(line.previous.startswith("kata kata") for r in shorter.requests for line in r.lines)

    again = FakeTranslator()
    run_job(job(tmp_path, shorten=True), stages(again))
    assert again.requests == [], "terjemahan yang sudah ringkas tidak dikirim ulang"
