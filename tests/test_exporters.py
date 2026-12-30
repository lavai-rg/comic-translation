import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from mangatl.exporters import exporters
from mangatl.exporters.base import RenderedPage

PAGES = [RenderedPage(f"{i + 1:04d}.jpg", Image.new("RGB", (20, 30), (i, i, i))) for i in range(3)]


def read_cbz(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        return archive.namelist()


def read_folder(path: Path) -> list[str]:
    return sorted(entry.name for entry in path.iterdir())


READERS: dict[str, tuple[str, Callable[[Path], list[str]]]] = {
    "cbz": ("hasil.cbz", read_cbz),
    "folder": ("hasil", read_folder),
}


def test_every_exporter_has_a_contract_case() -> None:
    assert set(exporters.names()) == set(READERS)


@pytest.mark.parametrize("name", sorted(READERS))
def test_exporter_contract(name: str, tmp_path: Path) -> None:
    filename, read = READERS[name]
    destination = tmp_path / filename
    exporters.get(name).write(iter(PAGES), destination)
    assert read(destination) == ["0001.jpg", "0002.jpg", "0003.jpg"]


def test_cbz_failure_leaves_no_partial_file(tmp_path: Path) -> None:
    def broken() -> object:
        yield PAGES[0]
        raise RuntimeError("halaman rusak")

    destination = tmp_path / "hasil.cbz"
    with pytest.raises(RuntimeError):
        exporters.get("cbz").write(broken(), destination)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []
