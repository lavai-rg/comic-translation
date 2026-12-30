"""Pembacaan konfigurasi penerjemah dari environment."""

from collections.abc import Mapping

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
