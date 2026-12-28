"""Tipe data inti yang dipakai antar tahap pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Page:
    """Satu halaman komik dalam bentuk byte gambar ter-encode (JPG/PNG/WebP).

    Byte disimpan, bukan gambar ter-decode, supaya memori tetap kecil.
    """

    index: int
    name: str
    data: bytes
