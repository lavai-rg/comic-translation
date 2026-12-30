"""Menjalankan satu pekerjaan terjemahan: analisis, terjemahan, lalu render dan ekspor."""

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from mangatl.detect.base import Detector
from mangatl.errors import TranslationPendingError
from mangatl.exporters.base import Exporter, RenderedPage
from mangatl.imaging import crop_with_padding, decode_page
from mangatl.models import Language, Page, TextLine, TranslationRequest
from mangatl.ocr.base import Ocr
from mangatl.pipeline import cache
from mangatl.render import group_regions, reading_order, render_page
from mangatl.sources import open_pages
from mangatl.translate.base import Translator

logger = logging.getLogger(__name__)

CONTEXT_LINES = 8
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


@dataclass(frozen=True, slots=True)
class Stages:
    """Implementasi tiap tahap. Nama dipakai untuk validasi cache."""

    detector: Detector
    ocr: Ocr
    ocr_name: str
    translator: Translator
    translator_name: str
    exporter: Exporter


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
    pages = [_analyze(page, job, stages) for page in open_pages(job.source)]
    pending = _translate_all(pages, job, stages)
    if pending:
        return JobResult(JobStatus.PENDING, len(pages), pending_pages=pending)
    overflowed: dict[int, tuple[int, ...]] = {}
    stages.exporter.write(_render_all(pages, job, overflowed), job.destination)
    return JobResult(JobStatus.COMPLETED, len(pages), overflowed=overflowed)


def _analyze(page: Page, job: Job, stages: Stages) -> cache.PageCache:
    path = cache.cache_path(job.work_dir, page.index)
    sha256 = cache.page_hash(page.data)
    cached = cache.load(path, sha256, stages.ocr_name)
    if cached is not None:
        return cached
    image = decode_page(page)
    groups = reading_order(
        group_regions(stages.detector.detect(image)),
        rtl=job.language in _RIGHT_TO_LEFT,
        page_height=image.height,
    )
    crops = [crop_with_padding(image, group.text, OCR_PADDING) for group in groups]
    texts = stages.ocr.read(crops, job.language) if crops else ()
    bubbles = [
        cache.CachedBubble(
            bubble=(g.bubble.x0, g.bubble.y0, g.bubble.x1, g.bubble.y1),
            text=(g.text.x0, g.text.y0, g.text.x1, g.text.y1),
            source=text,
        )
        for g, text in zip(groups, texts, strict=True)
        if text.strip()
    ]
    analyzed = cache.PageCache(sha256=sha256, ocr=stages.ocr_name, bubbles=bubbles)
    cache.save(path, analyzed)
    logger.info("halaman dianalisis", extra={"page": page.index, "bubbles": len(bubbles)})
    return analyzed


def _translate_all(pages: list[cache.PageCache], job: Job, stages: Stages) -> tuple[int, ...]:
    pending: list[int] = []
    context: list[str] = []
    for index, page in enumerate(pages):
        translations = page.translations_for(stages.translator_name)
        if translations is None and page.bubbles:
            translations = _translate_page(index, page, context, job, stages)
        if translations is None and page.bubbles:
            pending.append(index)
            continue
        context = (context + list(translations or []))[-CONTEXT_LINES:]
    return tuple(pending)


def _translate_page(
    index: int, page: cache.PageCache, context: list[str], job: Job, stages: Stages
) -> list[str] | None:
    request = TranslationRequest(
        source=job.language,
        lines=tuple(TextLine(i, bubble.source) for i, bubble in enumerate(page.bubbles)),
        context=tuple(context),
        glossary=job.glossary,
    )
    try:
        translations = list(stages.translator.translate(request))
    except TranslationPendingError:
        return None
    page.translator, page.translations = stages.translator_name, translations
    cache.save(cache.cache_path(job.work_dir, index), page)
    return translations


def _render_all(
    pages: list[cache.PageCache], job: Job, overflowed: dict[int, tuple[int, ...]]
) -> Iterator[RenderedPage]:
    for page, cached in zip(open_pages(job.source), pages, strict=True):
        items = [
            (bubble.to_bubble_text(), translation)
            for bubble, translation in zip(cached.bubbles, cached.translations or [], strict=True)
        ]
        result = render_page(decode_page(page), items)
        if result.overflowed:
            overflowed[page.index] = result.overflowed
        yield RenderedPage(f"{page.index + 1:04d}.jpg", result.image)
