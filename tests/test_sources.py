import io
import os
import subprocess
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from mangatl.errors import SourceError, UnsupportedFormatError
from mangatl.sources import open_pages, sources
from mangatl.sources.djvu import DjvuSource, find_ddjvu
from mangatl.sources.seven_zip import ListedEntry, SevenZipSource, find_seven_zip, parse_listing
from mangatl.sources.tools import find_tool

PageNames = list[str]


def png_bytes(color: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (color, color, color)).save(buffer, format="PNG")
    return buffer.getvalue()


ENTRIES = {"10.png": 3, "2.png": 2, "1.png": 1}  # urutan alami: 1, 2, 10


def build_folder(base: Path) -> Path:
    folder = base / "komik"
    folder.mkdir()
    for name, color in ENTRIES.items():
        (folder / name).write_bytes(png_bytes(color))
    (folder / "catatan.txt").write_text("bukan gambar")
    return folder


def build_cbz(base: Path) -> Path:
    path = base / "komik.cbz"
    with zipfile.ZipFile(path, "w") as archive:
        for name, color in ENTRIES.items():
            archive.writestr(name, png_bytes(color))
        archive.writestr("__MACOSX/1.png", b"sampah")
        archive.writestr("Thumbs.db", b"sampah")
    return path


def build_pdf(base: Path) -> Path:
    path = base / "komik.pdf"
    images = [Image.new("RGB", (8, 8), (color, color, color)) for color in (1, 2, 3)]
    images[0].save(path, "PDF", save_all=True, append_images=images[1:])
    return path


def build_cb7(base: Path) -> Path:
    tool = find_seven_zip(os.environ)
    if tool is None:
        pytest.skip("7-Zip tidak ditemukan (pasang 7z atau set MANGATL_7Z)")
    source = base / "isi"
    (source / "vol1").mkdir(parents=True)
    for name, color in ENTRIES.items():
        (source / "vol1" / name).write_bytes(png_bytes(color))
    (source / "vol1" / "catatan.txt").write_text("bukan gambar")
    path = base / "komik.cb7"
    subprocess.run(
        [str(tool), "a", "-bd", str(path), "vol1"], cwd=source, check=True, capture_output=True
    )
    return path


CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""


def opf(spine: list[str]) -> str:
    items = "".join(
        f'<item id="{page}" href="text/{page}.xhtml" media-type="application/xhtml+xml"/>'
        for page in spine
    )
    refs = "".join(f'<itemref idref="{page}"/>' for page in spine)
    return (
        '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        f"<manifest>{items}</manifest><spine>{refs}</spine></package>"
    )


def xhtml(image: str, svg: bool) -> str:
    body = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
        f'<image xlink:href="../images/{image}"/></svg>'
        if svg
        else f'<img src="../images/{image}" alt=""/>'
    )
    return f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>'


def write_epub(path: Path, order: list[tuple[str, int]]) -> Path:
    """``order``: (nama gambar, warna) sesuai urutan spine."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", CONTAINER)
        spine = [f"p{index}" for index in range(len(order))]
        archive.writestr("OEBPS/content.opf", opf(spine))
        for index, (name, color) in enumerate(order):
            archive.writestr(f"OEBPS/text/p{index}.xhtml", xhtml(name, svg=index % 2 == 1))
            archive.writestr(f"OEBPS/images/{name}", png_bytes(color))
        archive.writestr("OEBPS/images/unused.png", png_bytes(99))
    return path


def build_epub(base: Path) -> Path:
    return write_epub(base / "komik.epub", [(name, ENTRIES[name]) for name in IMAGE_NAMES])


def build_djvu(base: Path) -> Path:
    ddjvu = find_ddjvu(os.environ)
    if ddjvu is None:
        pytest.skip("DjVuLibre tidak ditemukan (pasang DjVuLibre atau set MANGATL_DDJVU)")
    tools = ddjvu.parent
    pages = []
    for color in (1, 2, 3):
        ppm = base / f"{color}.ppm"
        Image.new("RGB", (8, 8), (color, color, color)).save(ppm)
        page = base / f"{color}.djvu"
        subprocess.run([str(tools / "c44"), str(ppm), str(page)], check=True, capture_output=True)
        pages.append(str(page))
    path = base / "komik.djvu"
    subprocess.run([str(tools / "djvm"), "-c", str(path), *pages], check=True, capture_output=True)
    return path


IMAGE_NAMES = ["1.png", "2.png", "10.png"]


BUILDERS: dict[str, Callable[[Path], Path]] = {
    "folder": build_folder,
    "cbz": build_cbz,
    "pdf": build_pdf,
    "archive-7z": build_cb7,
    "epub": build_epub,
    "djvu": build_djvu,
}
EXPECTED_NAMES = {
    "folder": IMAGE_NAMES,
    "cbz": IMAGE_NAMES,
    "pdf": ["page-0001.png", "page-0002.png", "page-0003.png"],
    "archive-7z": IMAGE_NAMES,
    "epub": IMAGE_NAMES,
    "djvu": ["page-0001.ppm", "page-0002.ppm", "page-0003.ppm"],
}
COLOR_TOLERANCE = 3


def test_every_registered_source_has_a_contract_builder() -> None:
    assert set(sources.names()) == set(BUILDERS) == set(EXPECTED_NAMES)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_source_contract(name: str, tmp_path: Path) -> None:
    path = BUILDERS[name](tmp_path)
    pages = list(open_pages(path))
    assert [page.name for page in pages] == EXPECTED_NAMES[name]
    assert [page.index for page in pages] == [0, 1, 2]
    for page, color in zip(pages, (1, 2, 3), strict=True):
        pixel = Image.open(io.BytesIO(page.data)).convert("RGB").getpixel((0, 0))
        assert isinstance(pixel, tuple)
        assert all(abs(channel - color) <= COLOR_TOLERANCE for channel in pixel)


def test_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "komik.xyz"
    path.write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError, match=r"\.xyz"):
        list(open_pages(path))


def test_missing_path(tmp_path: Path) -> None:
    with pytest.raises(SourceError, match="tidak ditemukan"):
        list(open_pages(tmp_path / "tidak-ada.cbz"))


def test_corrupt_archive(tmp_path: Path) -> None:
    path = tmp_path / "rusak.cbz"
    path.write_bytes(b"bukan zip")
    with pytest.raises(SourceError, match="rusak"):
        list(open_pages(path))


def test_archive_without_images(tmp_path: Path) -> None:
    path = tmp_path / "kosong.cbz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.txt", "x")
    with pytest.raises(SourceError, match="tidak berisi gambar"):
        list(open_pages(path))


def test_oversized_page_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mangatl.sources.common.MAX_PAGE_BYTES", 10)
    with pytest.raises(SourceError, match="terlalu besar"):
        list(open_pages(build_cbz(tmp_path)))


def test_corrupt_pdf(tmp_path: Path) -> None:
    path = tmp_path / "rusak.pdf"
    path.write_bytes(b"bukan pdf")
    with pytest.raises(SourceError, match="PDF"):
        list(open_pages(path))


def test_corrupt_7z_archive(tmp_path: Path) -> None:
    if find_seven_zip(os.environ) is None:
        pytest.skip("7-Zip tidak ditemukan")
    path = tmp_path / "rusak.cbr"
    path.write_bytes(b"bukan rar")
    with pytest.raises(SourceError, match="rusak"):
        list(open_pages(path))


def test_missing_seven_zip_gives_install_hint(tmp_path: Path) -> None:
    source = SevenZipSource({"PATH": ""})
    path = tmp_path / "komik.cbr"
    path.write_bytes(b"x")
    with pytest.raises(SourceError, match="MANGATL_7Z"):
        list(source.pages(path))


def test_seven_zip_env_override_must_exist(tmp_path: Path) -> None:
    assert find_seven_zip({"MANGATL_7Z": str(tmp_path / "tidak-ada")}) is None


LISTING = """Path = vol/001.jpg
Folder = -
Size = 1500

Path = vol
Folder = +
Size = 0

Path = vol/readme.txt
Folder = -
Size = 5
"""


def test_parse_listing_reads_name_size_and_folder_flag() -> None:
    assert parse_listing(LISTING) == [
        ListedEntry("vol/001.jpg", 1500, False),
        ListedEntry("vol", 0, True),
        ListedEntry("vol/readme.txt", 5, False),
    ]


def test_oversized_7z_entry_is_rejected_before_extraction(tmp_path: Path) -> None:
    if find_seven_zip(os.environ) is None:
        pytest.skip("7-Zip tidak ditemukan")
    path = build_cb7(tmp_path)
    with (
        pytest.MonkeyPatch.context() as patch,
        pytest.raises(SourceError, match="terlalu besar"),
    ):
        patch.setattr("mangatl.sources.common.MAX_PAGE_BYTES", 10)
        list(open_pages(path))


TESTDATA = Path(os.environ.get("MANGATL_TESTDATA", "/nonexistent"))


@pytest.mark.integration
@pytest.mark.parametrize("filename", ["msm008.cbr", "msm008.pdf", "msm008.epub", "msm008.djvu"])
def test_real_comic_file_opens_and_decodes(filename: str) -> None:
    path = TESTDATA / filename
    if not path.is_file():
        pytest.skip(f"{filename} tidak ada di MANGATL_TESTDATA")
    pages = list(open_pages(path))
    assert len(pages) >= 30
    assert [page.index for page in pages] == list(range(len(pages)))
    first = Image.open(io.BytesIO(pages[0].data))
    assert first.width > 300 and first.height > 300


def test_epub_follows_spine_order_not_file_names(tmp_path: Path) -> None:
    path = write_epub(tmp_path / "komik.epub", [("z.png", 1), ("a.png", 2), ("m.png", 3)])
    assert [page.name for page in open_pages(path)] == ["z.png", "a.png", "m.png"]


def test_epub_without_container_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rusak.epub"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
    with pytest.raises(SourceError, match="container"):
        list(open_pages(path))


def test_epub_reference_outside_archive_is_rejected(tmp_path: Path) -> None:
    path = write_epub(tmp_path / "komik.epub", [("../../../../etc/passwd", 1)])
    with pytest.raises(SourceError):
        list(open_pages(path))


def test_corrupt_djvu(tmp_path: Path) -> None:
    if find_ddjvu(os.environ) is None:
        pytest.skip("DjVuLibre tidak ditemukan")
    path = tmp_path / "rusak.djvu"
    path.write_bytes(b"bukan djvu")
    with pytest.raises(SourceError, match="rusak"):
        list(open_pages(path))


def test_missing_ddjvu_gives_install_hint(tmp_path: Path) -> None:
    path = tmp_path / "komik.djvu"
    path.write_bytes(b"x")
    with pytest.raises(SourceError, match="MANGATL_DDJVU"):
        list(DjvuSource({"PATH": ""}).pages(path))


def test_find_tool_prefers_override_then_path_then_windows_default(tmp_path: Path) -> None:
    override = tmp_path / "custom" / "tool.exe"
    override.parent.mkdir()
    override.write_text("")
    on_path = tmp_path / "bin" / "tool"
    on_path.parent.mkdir()
    on_path.write_text("")
    on_path.chmod(0o755)
    windows = tmp_path / "Program Files" / "Tool" / "tool.exe"
    windows.parent.mkdir(parents=True)
    windows.write_text("")
    defaults = (Path("Program Files") / "Tool" / "tool.exe",)
    env = {"OVERRIDE": str(override), "PATH": str(on_path.parent), "ProgramFiles": str(tmp_path)}

    def find(values: dict[str, str]) -> Path | None:
        return find_tool(values, "OVERRIDE", ("tool",), defaults)

    assert find(env) == override
    assert find({**env, "OVERRIDE": ""}) == on_path
    assert find({"ProgramFiles": str(tmp_path)}) == windows
    assert find({"OVERRIDE": str(tmp_path / "tidak-ada")}) is None
