"""Tipe data inti yang dipakai antar tahap pipeline."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True, slots=True)
class Page:
    """Satu halaman komik dalam bentuk byte gambar ter-encode (JPG/PNG/WebP).

    Byte disimpan, bukan gambar ter-decode, supaya memori tetap kecil.
    """

    index: int
    name: str
    data: bytes


class RegionKind(Enum):
    """Jenis area yang ditemukan detektor."""

    BUBBLE = "bubble"
    TEXT_BUBBLE = "text_bubble"
    TEXT_FREE = "text_free"


@dataclass(frozen=True, slots=True)
class Box:
    """Kotak piksel: kiri-atas (x0, y0), kanan-bawah (x1, y1) dengan x1 dan y1 eksklusif."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class Region:
    """Satu area hasil deteksi pada halaman."""

    kind: RegionKind
    box: Box
    score: float


class Language(Enum):
    """Bahasa sumber yang didukung. Nilainya nama bahasa untuk prompt. Target selalu Indonesia."""

    JA = "Japanese"
    EN = "English"


@dataclass(frozen=True, slots=True)
class TextLine:
    """Teks mentah satu balon, ``id`` unik dalam satu permintaan."""

    id: int
    text: str


@dataclass(frozen=True, slots=True)
class TranslationRequest:
    """Satu halaman teks yang diterjemahkan sekaligus supaya konteksnya terjaga."""

    source: Language
    lines: tuple[TextLine, ...]
    context: tuple[str, ...]
    glossary: Mapping[str, str]
