"""Aturan bersama untuk semua sumber halaman."""

import re
from collections.abc import Iterable
from pathlib import PurePosixPath

from mangatl.errors import SourceError

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MAX_PAGE_BYTES = 100 * 1024 * 1024
MAX_PAGES = 5000
MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024
_DIGITS = re.compile(r"(\d+)")


def natural_key(name: str) -> list[object]:
    """Kunci urut alami: ``2.png`` sebelum ``10.png``."""
    return [int(part) if part.isdigit() else part for part in _DIGITS.split(name.lower())]


def is_page_name(name: str) -> bool:
    """True untuk entri gambar asli. Menolak folder metadata dan file tersembunyi."""
    parts = PurePosixPath(name).parts
    if not parts or any(part.startswith((".", "__MACOSX")) for part in parts):
        return False
    return PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES


def select_page_names(names: Iterable[str]) -> list[str]:
    """Saring dan urutkan nama entri halaman.

    Raises:
        SourceError: tidak ada gambar, atau jumlah halaman melebihi ``MAX_PAGES``.
    """
    selected = sorted((name for name in names if is_page_name(name)), key=natural_key)
    if not selected:
        raise SourceError("Sumber tidak berisi gambar")
    if len(selected) > MAX_PAGES:
        raise SourceError(f"Terlalu banyak halaman ({len(selected)} > {MAX_PAGES})")
    return selected
