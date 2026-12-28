import io
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from mangatl.errors import SourceError, UnsupportedFormatError
from mangatl.sources import open_pages, sources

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


BUILDERS: dict[str, Callable[[Path], Path]] = {"folder": build_folder, "cbz": build_cbz}


def test_every_registered_source_has_a_contract_builder() -> None:
    assert set(sources.names()) == set(BUILDERS)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_source_contract(name: str, tmp_path: Path) -> None:
    path = BUILDERS[name](tmp_path)
    pages = list(open_pages(path))
    assert [page.name for page in pages] == ["1.png", "2.png", "10.png"]
    assert [page.index for page in pages] == [0, 1, 2]
    for page, color in zip(pages, (1, 2, 3), strict=True):
        assert Image.open(io.BytesIO(page.data)).getpixel((0, 0)) == (color, color, color)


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
