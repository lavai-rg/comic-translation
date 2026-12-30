"""Sumber: arsip yang dibuka lewat program 7-Zip (CBR/RAR dan CB7/7z)."""

import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from mangatl.errors import SourceError
from mangatl.models import Page
from mangatl.sources import common
from mangatl.sources.tools import find_tool, run_tool

SUFFIXES = frozenset({".cbr", ".rar", ".cb7", ".7z"})
TIMEOUT_SECONDS = 600
_TOOL_NAMES = ("7z", "7zz", "7za")
_INSTALL_HINT = (
    "Program 7-Zip tidak ditemukan. Pasang dari https://www.7-zip.org lalu pastikan "
    "perintah 7z ada di PATH, atau isi MANGATL_7Z dengan path lengkap 7z"
)


@dataclass(frozen=True, slots=True)
class ListedEntry:
    """Satu entri dari daftar isi arsip."""

    name: str
    size: int
    is_folder: bool


def find_seven_zip(env: Mapping[str, str]) -> Path | None:
    """Cari program 7-Zip: ``MANGATL_7Z``, lalu PATH, lalu lokasi bawaan Windows."""
    return find_tool(env, "MANGATL_7Z", _TOOL_NAMES, (Path("7-Zip") / "7z.exe",))


def parse_listing(text: str) -> list[ListedEntry]:
    """Urai keluaran ``7z l -slt -ba`` (blok ``Kunci = Nilai`` dipisah baris kosong).

    Raises:
        SourceError: ukuran entri bukan angka.
    """
    entries: list[ListedEntry] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
        if "Path" not in fields:
            continue
        try:
            size = int(fields.get("Size") or 0)
        except ValueError as error:
            raise SourceError(f"Ukuran entri tidak valid: {fields['Path']}") from error
        entries.append(ListedEntry(fields["Path"], size, fields.get("Folder") == "+"))
    return entries


class SevenZipSource:
    """Mengekstrak hanya halaman gambar ke folder sementara, lalu membacanya berurutan."""

    def __init__(self, env: Mapping[str, str]) -> None:
        self._env = env

    def can_open(self, path: Path) -> bool:
        return path.suffix.lower() in SUFFIXES

    def pages(self, path: Path) -> Iterator[Page]:
        tool = find_seven_zip(self._env)
        if tool is None:
            raise SourceError(_INSTALL_HINT)
        entries = parse_listing(
            run_tool(
                [str(tool), "l", "-slt", "-ba", "-sccUTF-8", "--", str(path)], path, TIMEOUT_SECONDS
            )
        )
        originals = {e.name.replace("\\", "/"): e for e in entries if not e.is_folder}
        names = common.select_page_names(originals)
        _check_sizes([originals[name] for name in names])
        with tempfile.TemporaryDirectory(prefix="mangatl-") as workdir:
            output = Path(workdir) / "out"
            listfile = Path(workdir) / "list.txt"
            listfile.write_text("\n".join(originals[name].name for name in names), encoding="utf-8")
            _extract(tool, path, listfile, output)
            for index, name in enumerate(names):
                yield Page(index, PurePosixPath(name).name, _read(output, originals[name].name))


def _check_sizes(entries: Sequence[ListedEntry]) -> None:
    if any(entry.size > common.MAX_PAGE_BYTES for entry in entries):
        raise SourceError("Halaman terlalu besar di dalam arsip")
    if sum(entry.size for entry in entries) > common.MAX_TOTAL_BYTES:
        raise SourceError("Total ukuran halaman arsip terlalu besar")


def _extract(tool: Path, archive: Path, listfile: Path, output: Path) -> None:
    args = [
        str(tool), "x", f"-o{output}", "-y", "-bd", "-spd", "-scsUTF-8", f"-i@{listfile}",
        "--", str(archive),
    ]  # fmt: skip
    run_tool(args, archive, TIMEOUT_SECONDS)


def _read(output: Path, name: str) -> bytes:
    file = (output / name).resolve()
    if not file.is_relative_to(output.resolve()) or not file.is_file():
        raise SourceError(f"Halaman tidak berhasil diekstrak: {name}")
    return file.read_bytes()
