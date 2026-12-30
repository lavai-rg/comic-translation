"""Sumber: dokumen DjVu, dirender per halaman lewat program ``ddjvu`` dari DjVuLibre."""

import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path

from mangatl.errors import SourceError
from mangatl.models import Page
from mangatl.sources import common
from mangatl.sources.tools import find_tool, run_tool

TIMEOUT_SECONDS = 300
_INSTALL_HINT = (
    "Program ddjvu (DjVuLibre) tidak ditemukan. Pasang dari https://djvu.sourceforge.net lalu "
    "pastikan ddjvu ada di PATH, atau isi MANGATL_DDJVU dengan path lengkap ddjvu"
)
_WINDOWS_DEFAULTS = (Path("DjVuLibre") / "ddjvu.exe",)


def find_ddjvu(env: Mapping[str, str]) -> Path | None:
    """Cari ``ddjvu``: ``MANGATL_DDJVU``, lalu PATH, lalu lokasi bawaan Windows."""
    return find_tool(env, "MANGATL_DDJVU", ("ddjvu",), _WINDOWS_DEFAULTS)


class DjvuSource:
    """Menghitung halaman dengan ``djvused`` (satu folder dengan ``ddjvu``), lalu merender PPM."""

    def __init__(self, env: Mapping[str, str]) -> None:
        self._env = env

    def can_open(self, path: Path) -> bool:
        return path.suffix.lower() in {".djvu", ".djv"}

    def pages(self, path: Path) -> Iterator[Page]:
        ddjvu = find_ddjvu(self._env)
        if ddjvu is None:
            raise SourceError(_INSTALL_HINT)
        count = _page_count(ddjvu.with_name("djvused" + ddjvu.suffix), path)
        with tempfile.TemporaryDirectory(prefix="mangatl-") as workdir:
            for index in range(count):
                yield Page(index, f"page-{index + 1:04d}.ppm", _render(ddjvu, path, index, workdir))


def _page_count(djvused: Path, path: Path) -> int:
    if not djvused.is_file():
        raise SourceError(f"djvused tidak ditemukan di sebelah ddjvu: {djvused}")
    output = run_tool([str(djvused), "-e", "n", str(path)], path, TIMEOUT_SECONDS).strip()
    if not output.isdigit() or not 0 < int(output) <= common.MAX_PAGES:
        raise SourceError(f"Jumlah halaman DjVu tidak valid: {output!r}")
    return int(output)


def _render(ddjvu: Path, path: Path, index: int, workdir: str) -> bytes:
    target = Path(workdir) / "page.ppm"
    target.unlink(missing_ok=True)
    args = [str(ddjvu), "-format=ppm", f"-page={index + 1}", str(path), str(target)]
    run_tool(args, path, TIMEOUT_SECONDS)
    # ddjvu keluar dengan kode 0 meski halaman tidak ada, jadi file hasil wajib dicek.
    if not target.is_file():
        raise SourceError(f"Halaman DjVu {index + 1} gagal dirender")
    if target.stat().st_size > common.MAX_PAGE_BYTES:
        raise SourceError(f"Halaman terlalu besar: {index + 1}")
    return target.read_bytes()
