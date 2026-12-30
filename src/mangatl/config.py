"""Pembacaan konfigurasi penerjemah dari environment."""

from collections.abc import Mapping
from pathlib import Path

from mangatl.errors import ConfigError


def require_env(env: Mapping[str, str], name: str) -> str:
    """Ambil variabel wajib.

    Raises:
        ConfigError: variabel tidak ada atau kosong. Pesan hanya menyebut nama, bukan nilai.
    """
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"Variabel environment {name} belum diisi")
    return value


def setting(env: Mapping[str, str], provider: str, suffix: str, default: str) -> str:
    """Nilai ``MANGATL_<PROVIDER>_<SUFFIX>`` dari environment, atau ``default`` jika kosong."""
    return env.get(f"MANGATL_{provider.upper()}_{suffix}", "").strip() or default


def load_env(environ: Mapping[str, str], dotenv: Path) -> dict[str, str]:
    """Gabungkan ``.env`` (jika ada) dengan ``environ``. Nilai di ``environ`` selalu menang.

    Format: ``KUNCI=nilai`` per baris, boleh diawali ``export``, nilai boleh berkutip.
    Baris kosong, komentar ``#``, dan baris tanpa ``=`` diabaikan.
    """
    values: dict[str, str] = {}
    if dotenv.is_file():
        for raw in dotenv.read_text(encoding="utf-8").splitlines():
            line = raw.strip().removeprefix("export ").strip()
            key, separator, value = line.partition("=")
            if separator and key.strip() and not line.startswith("#"):
                values[key.strip()] = _unquote(value.strip())
    return {**values, **environ}


def _unquote(value: str) -> str:
    for quote in ("'", '"'):
        if len(value) > 1 and value.startswith(quote) and value.endswith(quote):
            return value[1:-1]
    return value
