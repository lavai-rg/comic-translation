"""Mencari dan menjalankan program eksternal (7-Zip, DjVuLibre) tanpa shell."""

import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from mangatl.errors import SourceError

_WINDOWS_ROOTS = ("ProgramFiles", "ProgramFiles(x86)")
_DETAIL_CHARS = 200


def find_tool(
    env: Mapping[str, str],
    override_var: str,
    names: Sequence[str],
    windows_defaults: Sequence[Path],
) -> Path | None:
    """Cari program: ``env[override_var]``, lalu PATH, lalu ``windows_defaults``.

    ``windows_defaults`` relatif terhadap folder ``ProgramFiles`` dan ``ProgramFiles(x86)``.
    Override yang menunjuk ke file tidak ada menghasilkan None (tidak jatuh ke PATH).
    """
    override = env.get(override_var)
    if override:
        candidate = Path(override)
        return candidate if candidate.is_file() else None
    for name in names:
        found = shutil.which(name, path=env.get("PATH", ""))
        if found:
            return Path(found)
    roots = [Path(env[root]) for root in _WINDOWS_ROOTS if env.get(root)]
    candidates = (root / default for root in roots for default in windows_defaults)
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def run_tool(args: Sequence[str], subject: Path, timeout: float) -> str:
    """Jalankan ``args`` dan kembalikan stdout (UTF-8).

    Raises:
        SourceError: program gagal dijalankan, melewati ``timeout``, atau keluar dengan error.
    """
    try:
        result = subprocess.run(args, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SourceError(f"{Path(args[0]).name} gagal dijalankan untuk {subject.name}") from error
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-_DETAIL_CHARS:]
        raise SourceError(f"File rusak atau tidak bisa dibuka: {subject.name}. {detail}")
    return result.stdout.decode("utf-8", errors="replace")
