"""Antarmuka baris perintah ``mangatl``."""

import logging
import os
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from pydantic import TypeAdapter, ValidationError

from mangatl.config import load_env
from mangatl.detect import detectors, gemini_sfx
from mangatl.detect.base import Detector
from mangatl.detect.merge import SfxAugmentedDetector
from mangatl.errors import MangaTlError
from mangatl.exporters import exporters
from mangatl.inpaint.lama import LamaInpainter
from mangatl.models import Language, SfxMode
from mangatl.ocr import AUTO, choose_ocr, manga_ocr, ocr_engines
from mangatl.pipeline import Job, JobResult, JobStatus, Stages, run_job
from mangatl.render.fonts import FontSet, load_font_file, typefaces
from mangatl.sources import sources
from mangatl.translate import translators

EXIT_ERROR = 1
EXIT_PENDING = 3
DEFAULT_DETECTOR = "rtdetr-ogkalu"
_SUFFIXES = {"cbz": ".cbz", "folder": ""}

app = typer.Typer(help="Terjemahkan komik/manga (Inggris/Jepang) ke bahasa Indonesia.")


class SourceLanguage(Enum):
    """Kode bahasa sumber di baris perintah."""

    EN = "en"
    JA = "ja"


_LANGUAGES = {SourceLanguage.EN: Language.EN, SourceLanguage.JA: Language.JA}


@app.command("list")
def list_variants() -> None:
    """Tampilkan format masukan, mesin OCR, penerjemah, dan format keluaran yang tersedia."""
    for title, names in (
        ("Sumber masukan", sources.names()),
        ("Mesin OCR", ocr_engines.names()),
        ("Penerjemah", translators.names()),
        ("Format keluaran", exporters.names()),
        ("Font", typefaces.names()),
    ):
        typer.echo(f"{title}: {', '.join(names)}")


@app.command()
def translate(
    source: Annotated[Path, typer.Argument(help="File komik (CBZ, CBR, PDF, ...) atau folder.")],
    *,
    language: Annotated[
        SourceLanguage, typer.Option("--from", help="Bahasa sumber.")
    ] = SourceLanguage.EN,
    translator: Annotated[str, typer.Option(help="Penerjemah (lihat: mangatl list).")] = "gemini",
    ocr: Annotated[
        str, typer.Option(help="Mesin OCR. auto: manga-ocr untuk Jepang bila terpasang.")
    ] = AUTO,
    sfx: Annotated[
        SfxMode,
        typer.Option(
            help="Efek suara: auto (ganti jika latar polos, label jika di atas gambar), "
            "label, atau skip."
        ),
    ] = SfxMode.AUTO,
    sfx_detect: Annotated[
        bool,
        typer.Option(help="Cari SFX bergaya gambar dengan Gemini (1 panggilan API per halaman)."),
    ] = False,
    inpaint: Annotated[
        bool,
        typer.Option(help="Hapus efek suara di atas gambar dengan LaMa (unduh model ~200 MB)."),
    ] = True,
    font: Annotated[
        str, typer.Option(help="Font percakapan: kalam, comic-relief, comic-neue, patrick-hand.")
    ] = "kalam",
    sfx_font: Annotated[str, typer.Option(help="Font efek suara.")] = "bangers",
    font_file: Annotated[
        Path | None, typer.Option(help="File .ttf/.otf sendiri untuk percakapan.")
    ] = None,
    uppercase: Annotated[bool, typer.Option(help="Tulis percakapan dengan huruf kapital.")] = False,
    shorten: Annotated[
        bool,
        typer.Option(
            help="Terjemahkan ulang teks tersimpan yang terlalu panjang untuk balonnya "
            "(memakai kuota API, hanya untuk baris yang kepanjangan)."
        ),
    ] = False,
    output_format: Annotated[str, typer.Option("--format", help="Format keluaran.")] = "cbz",
    output: Annotated[Path | None, typer.Option(help="Lokasi hasil.")] = None,
    glossary: Annotated[
        Path | None, typer.Option(help='JSON {"istilah asli": "terjemahan"}.')
    ] = None,
    work_dir: Annotated[Path | None, typer.Option(help="Folder cache per halaman.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log lebih rinci.")] = False,
) -> None:
    """Terjemahkan satu file komik. Aman dijalankan ulang: hasil per halaman di-cache."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    try:
        make_translator = translators.get(translator)
        ocr_name = choose_ocr(ocr, _LANGUAGES[language], local_available=manga_ocr.is_available())
        make_ocr = ocr_engines.get(ocr_name)
        exporter = exporters.get(output_format)
        terms = _read_glossary(glossary)
        fonts = FontSet(
            dialog=load_font_file(font_file) if font_file else typefaces.get(font),
            sfx=typefaces.get(sfx_font),
            uppercase=uppercase,
        )
        destination = output or _default_output(source, output_format)
        cache_dir = work_dir or destination.with_name(destination.name + ".mangatl")
        env = load_env(os.environ, Path.cwd() / ".env")
        env.setdefault("MANGATL_TRANSLATIONS", str(cache_dir / "translations.json"))
        detector, detector_name = _detector(env, sfx_detect=sfx_detect)
        stages = Stages(
            detector=detector,
            detector_name=detector_name,
            ocr=make_ocr(env),
            ocr_name=ocr_name,
            translator=make_translator(env),
            translator_name=translator,
            exporter=exporter,
            inpainter=LamaInpainter() if inpaint else None,
        )
        job = Job(source, destination, cache_dir, _LANGUAGES[language], terms, sfx, fonts, shorten)
        result = run_job(job, stages)
    except MangaTlError as error:
        typer.echo(f"Gagal: {error}", err=True)
        raise typer.Exit(EXIT_ERROR) from error
    _report(result, job, env["MANGATL_TRANSLATIONS"])


def _detector(env: Mapping[str, str], *, sfx_detect: bool) -> tuple[Detector, str]:
    primary = detectors.get(DEFAULT_DETECTOR)
    if not sfx_detect:
        return primary, DEFAULT_DETECTOR
    combined = SfxAugmentedDetector(primary, gemini_sfx.create(env))
    return combined, f"{DEFAULT_DETECTOR}+{gemini_sfx.NAME}"


def _default_output(source: Path, output_format: str) -> Path:
    stem = source.name if source.is_dir() else source.stem
    return source.with_name(f"{stem}.id{_SUFFIXES.get(output_format, '')}")


_GLOSSARY = TypeAdapter(dict[str, str])


def _read_glossary(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    try:
        return _GLOSSARY.validate_json(path.read_bytes())
    except OSError as error:
        raise MangaTlError(f"Glosarium tidak bisa dibaca: {path}") from error
    except ValidationError as error:
        raise MangaTlError('Glosarium harus objek JSON {"asli": "terjemahan"}') from error


def _report(result: JobResult, job: Job, translations_file: str) -> None:
    if result.status is JobStatus.PENDING:
        typer.echo(
            f"{len(result.pending_pages)} dari {result.pages} halaman menunggu terjemahan.\n"
            f"Isi nilai kosong di {translations_file} lalu jalankan perintah yang sama lagi."
        )
        raise typer.Exit(EXIT_PENDING)
    typer.echo(f"Selesai: {result.pages} halaman -> {job.destination}")
    for page, bubbles in sorted(result.overflowed.items()):
        typer.echo(f"  Halaman {page + 1}: teks terlalu panjang di balon {list(bubbles)}")
