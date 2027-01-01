"""Menjalankan satu pekerjaan terjemahan: analisis, terjemahan, lalu render dan ekspor."""

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from PIL import Image

from mangatl.detect.base import Detector
from mangatl.errors import TranslationPendingError
from mangatl.exporters.base import Exporter, RenderedPage
from mangatl.imaging import crop_with_padding, decode_page, page_size
from mangatl.inpaint.base import Inpainter
from mangatl.models import (
    BubbleText,
    Language,
    Page,
    SfxMode,
    TextKind,
    TextLine,
    TranslationRequest,
)
from mangatl.ocr.base import Ocr
from mangatl.pipeline import cache
from mangatl.render import group_regions, reading_order, render_page
from mangatl.render.budget import char_budget
from mangatl.render.fonts import DEFAULT_FONTS, FontSet
from mangatl.sources import open_pages
from mangatl.translate.base import Translator

logger = logging.getLogger(__name__)

CONTEXT_LINES = 8
# Terjemahan boleh sedikit melebihi perkiraan sebelum dianggap terlalu panjang.
SHORTEN_TOLERANCE = 1.15
OCR_PADDING = 6
_RIGHT_TO_LEFT = frozenset({Language.JA})


class JobStatus(Enum):
    """Hasil akhir pekerjaan."""

    COMPLETED = "completed"
    PENDING = "pending"


@dataclass(frozen=True, slots=True)
class Job:
    """Apa yang dikerjakan: file masukan, tujuan, folder cache, bahasa, dan glosarium."""

    source: Path
    destination: Path
    work_dir: Path
    language: Language
    glossary: Mapping[str, str] = field(default_factory=dict)
    sfx: SfxMode = SfxMode.AUTO
    fonts: FontSet = DEFAULT_FONTS
    shorten: bool = False


@dataclass(frozen=True, slots=True)
class Stages:
    """Implementasi tiap tahap. Nama dipakai untuk validasi cache."""

    detector: Detector
    ocr: Ocr
    ocr_name: str
    translator: Translator
    translator_name: str
    exporter: Exporter
    inpainter: Inpainter | None = None
    detector_name: str = "rtdetr-ogkalu"


@dataclass(frozen=True, slots=True)
class JobResult:
    """Ringkasan hasil. ``overflowed``: indeks halaman -> indeks balon yang teksnya tidak muat."""

    status: JobStatus
    pages: int
    pending_pages: tuple[int, ...] = ()
    overflowed: Mapping[int, tuple[int, ...]] = field(default_factory=dict)


def run_job(job: Job, stages: Stages) -> JobResult:
    """Jalankan ``job``. Bisa diulang: hasil per halaman diambil dari cache bila masih cocok.

    Jika penerjemah menunggu input manual, semua halaman tetap diproses agar semua teks
    terkumpul sekaligus, lalu status ``PENDING`` dikembalikan tanpa menulis keluaran.

    Raises:
        MangaTlError: sumber tidak terbaca, atau API/OCR/penerjemah gagal (cache tetap tersimpan).
    """
    analyzed = [(_analyze(page, job, stages), page_size(page)) for page in open_pages(job.source)]
    pages = [cached for cached, _ in analyzed]
    pending = _translate_all(analyzed, job, stages)
    if pending:
        return JobResult(JobStatus.PENDING, len(pages), pending_pages=pending)
    overflowed: dict[int, tuple[int, ...]] = {}
    stages.exporter.write(_render_all(pages, job, stages, overflowed), job.destination)
    return JobResult(JobStatus.COMPLETED, len(pages), overflowed=overflowed)


def _analyze(page: Page, job: Job, stages: Stages) -> cache.PageCache:
    path = cache.cache_path(job.work_dir, page.index)
    sha256 = cache.page_hash(page.data)
    previous = cache.read(path)
    if previous and cache.is_current(previous, sha256, stages.ocr_name, stages.detector_name):
        return previous
    image = decode_page(page)
    groups = reading_order(
        group_regions(stages.detector.detect(image)),
        rtl=job.language in _RIGHT_TO_LEFT,
        page_height=image.height,
    )
    texts = _read_texts(image, groups, job, stages)
    reusable = cache.known_translations(previous) if previous and previous.sha256 == sha256 else {}
    bubbles = [
        cache.CachedBubble(
            bubble=(g.bubble.x0, g.bubble.y0, g.bubble.x1, g.bubble.y1),
            text=(g.text.x0, g.text.y0, g.text.x1, g.text.y1),
            kind=g.kind,
            source=text,
            translation=reusable.get((g.kind, text)),
        )
        for g, text in zip(groups, texts, strict=True)
        if text.strip()
    ]
    analyzed = cache.PageCache(
        sha256=sha256,
        ocr=stages.ocr_name,
        detector=stages.detector_name,
        bubbles=bubbles,
        translator=previous.translator if previous and reusable else None,
    )
    cache.save(path, analyzed)
    logger.info("halaman dianalisis", extra={"page": page.index, "bubbles": len(bubbles)})
    return analyzed


def _read_texts(
    image: Image.Image, groups: list[BubbleText], job: Job, stages: Stages
) -> list[str]:
    """Teks tiap kelompok: dari detektor bila sudah diketahui, sisanya lewat OCR sekaligus."""
    unknown = [index for index, group in enumerate(groups) if not group.known_text]
    crops = [crop_with_padding(image, groups[index].text, OCR_PADDING) for index in unknown]
    read = stages.ocr.read(crops, job.language) if crops else ()
    texts = [group.known_text for group in groups]
    for index, text in zip(unknown, read, strict=True):
        texts[index] = text
    return texts


def _wanted(bubble: cache.CachedBubble, job: Job) -> bool:
    return bubble.kind is TextKind.BUBBLE or job.sfx is not SfxMode.SKIP


def _translate_all(
    pages: list[tuple[cache.PageCache, tuple[int, int]]], job: Job, stages: Stages
) -> tuple[int, ...]:
    pending: list[int] = []
    context: list[str] = []
    for index, (page, (_, height)) in enumerate(pages):
        page.use_translator(stages.translator_name)
        budgets = [_budget(bubble, height, job) for bubble in page.bubbles]
        todo = [
            (bubble, budget)
            for bubble, budget in zip(page.bubbles, budgets, strict=True)
            if _wanted(bubble, job) and _needs_translation(bubble, budget, job)
        ]
        if todo:
            if not _translate(
                [b for b, _ in todo], _request(todo, context, job), stages.translator
            ):
                pending.append(index)
                continue
            cache.save(cache.cache_path(job.work_dir, index), page)
        done = [b.translation for b in page.bubbles if b.kind is TextKind.BUBBLE and b.translation]
        context = (context + done)[-CONTEXT_LINES:]
    return tuple(pending)


def _budget(bubble: cache.CachedBubble, page_height: int, job: Job) -> int:
    typeface = job.fonts.typeface(sfx=bubble.kind is TextKind.FREE)
    return char_budget(bubble.to_bubble_text(), page_height, typeface.measure)


def _too_long(bubble: cache.CachedBubble, budget: int) -> bool:
    return bubble.translation is not None and len(bubble.translation) > SHORTEN_TOLERANCE * budget


def _needs_translation(bubble: cache.CachedBubble, budget: int, job: Job) -> bool:
    """Belum diterjemahkan, atau (dengan ``job.shorten``) terjemahannya melebihi kapasitas."""
    return bubble.translation is None or (job.shorten and _too_long(bubble, budget))


def _request(
    todo: list[tuple[cache.CachedBubble, int]], context: list[str], job: Job
) -> TranslationRequest:
    lines = tuple(
        TextLine(
            i,
            bubble.source,
            bubble.kind,
            max_chars=budget,
            previous=bubble.translation or "" if _too_long(bubble, budget) else "",
        )
        for i, (bubble, budget) in enumerate(todo)
    )
    return TranslationRequest(
        source=job.language, lines=lines, context=tuple(context), glossary=job.glossary
    )


def _translate(
    missing: list[cache.CachedBubble], request: TranslationRequest, translator: Translator
) -> bool:
    """Isi terjemahan ``missing``. False jika penerjemah menunggu terjemahan manual."""
    try:
        translations = translator.translate(request)
    except TranslationPendingError:
        return False
    for bubble, translation in zip(missing, translations, strict=True):
        bubble.translation = translation
    return True


def _render_all(
    pages: list[cache.PageCache],
    job: Job,
    stages: Stages,
    overflowed: dict[int, tuple[int, ...]],
) -> Iterator[RenderedPage]:
    for page, cached in zip(open_pages(job.source), pages, strict=True):
        items = [
            (bubble.to_bubble_text(), bubble.translation)
            for bubble in cached.bubbles
            if _wanted(bubble, job) and bubble.translation
        ]
        result = render_page(
            decode_page(page), items, sfx=job.sfx, inpainter=stages.inpainter, fonts=job.fonts
        )
        if result.overflowed:
            overflowed[page.index] = result.overflowed
        yield RenderedPage(f"{page.index + 1:04d}.jpg", result.image)
