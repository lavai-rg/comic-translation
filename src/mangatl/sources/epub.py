"""Sumber: EPUB komik (fixed-layout), halaman diambil dari gambar tiap dokumen di spine."""

import posixpath
import zipfile
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from mangatl.errors import SourceError
from mangatl.models import Page
from mangatl.sources import common

MAX_XML_BYTES = 10 * 1024 * 1024
_CONTAINER = "META-INF/container.xml"


class EpubSource:
    """Mengikuti urutan spine di OPF; gambar yang sama tidak diulang."""

    def can_open(self, path: Path) -> bool:
        return path.suffix.lower() == ".epub"

    def pages(self, path: Path) -> Iterator[Page]:
        try:
            with zipfile.ZipFile(path) as archive:
                names = _page_images(archive)
                for index, name in enumerate(names):
                    yield Page(index, PurePosixPath(name).name, _read(archive, name))
        except zipfile.BadZipFile as error:
            raise SourceError(f"EPUB rusak: {path.name}") from error


def _page_images(archive: zipfile.ZipFile) -> list[str]:
    opf_path = _rootfile(archive)
    package = _parse_xml(archive, opf_path)
    manifest = {
        item.get("id", ""): (item.get("href", ""), item.get("media-type", ""))
        for item in package.iter()
        if _local(item.tag) == "item"
    }
    images: list[str] = []
    for ref in (el for el in package.iter() if _local(el.tag) == "itemref"):
        href, media_type = manifest.get(ref.get("idref", ""), ("", ""))
        if not href:
            continue
        document = _resolve(opf_path, href)
        found = [document] if media_type.startswith("image/") else _images_in(archive, document)
        images.extend(name for name in found if name not in images)
    if not images:
        raise SourceError("EPUB tidak berisi gambar halaman")
    if len(images) > common.MAX_PAGES:
        raise SourceError(f"Terlalu banyak halaman ({len(images)} > {common.MAX_PAGES})")
    return images


def _rootfile(archive: zipfile.ZipFile) -> str:
    try:
        container = _parse_xml(archive, _CONTAINER)
    except KeyError as error:
        raise SourceError("EPUB tanpa META-INF/container.xml") from error
    for element in container.iter():
        if _local(element.tag) == "rootfile" and element.get("full-path"):
            return _resolve("", element.get("full-path", ""))
    raise SourceError("container.xml tidak menyebut file OPF")


def _images_in(archive: zipfile.ZipFile, document: str) -> list[str]:
    collector = _ImageCollector()
    collector.feed(_read_text(archive, document))
    return [_resolve(document, source) for source in collector.sources]


class _ImageCollector(HTMLParser):
    """Mengambil ``<img src>`` dan ``<image href|xlink:href>`` (SVG) dari XHTML."""

    def __init__(self) -> None:
        super().__init__()
        self.sources: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        wanted = {"img": ("src",), "image": ("href", "xlink:href")}.get(tag.lower(), ())
        self.sources.extend(value for key, value in attrs if key in wanted and value)


def _resolve(base: str, href: str) -> str:
    """Path di dalam arsip relatif terhadap dokumen ``base``. Menolak path keluar arsip."""
    target = unquote(urlsplit(href).path)
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(base), target))
    if joined.startswith(("../", "/")) or joined == "..":
        raise SourceError(f"Referensi di luar arsip: {href}")
    return joined


def _parse_xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    # expat >= 2.4.1 (dibundel Python 3.11+) membatasi ekspansi entitas ("billion laughs").
    try:
        return ElementTree.fromstring(_read_text(archive, name))
    except ElementTree.ParseError as error:
        raise SourceError(f"XML tidak valid di EPUB: {name}") from error


def _read_text(archive: zipfile.ZipFile, name: str) -> str:
    with archive.open(name) as entry:
        data = entry.read(MAX_XML_BYTES + 1)
    if len(data) > MAX_XML_BYTES:
        raise SourceError(f"Dokumen terlalu besar: {name}")
    return data.decode("utf-8", errors="replace")


def _read(archive: zipfile.ZipFile, name: str) -> bytes:
    try:
        with archive.open(name) as entry:
            data = entry.read(common.MAX_PAGE_BYTES + 1)
    except KeyError as error:
        raise SourceError(f"Gambar tidak ada di EPUB: {name}") from error
    if len(data) > common.MAX_PAGE_BYTES:
        raise SourceError(f"Halaman terlalu besar: {name}")
    return data


def _local(tag: str) -> str:
    """Nama tag tanpa namespace ``{uri}``."""
    return tag.rsplit("}", 1)[-1]
