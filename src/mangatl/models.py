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


class TextKind(Enum):
    """Jenis teks: di dalam balon/kotak narasi, atau bebas di atas gambar (SFX, tulisan latar)."""

    BUBBLE = "bubble"
    FREE = "free"


class SfxMode(Enum):
    """Perlakuan teks bebas (``TextKind.FREE``).

    ``AUTO``: ganti jika latarnya polos, beri label jika di atas gambar.
    ``LABEL``: selalu beri label tanpa menghapus aslinya. ``SKIP``: abaikan.
    """

    AUTO = "auto"
    LABEL = "label"
    SKIP = "skip"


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

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    def contains(self, x: float, y: float) -> bool:
        """True jika titik (x, y) ada di dalam kotak."""
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def union(self, other: "Box") -> "Box":
        """Kotak terkecil yang memuat kedua kotak."""
        return Box(
            min(self.x0, other.x0), min(self.y0, other.y0),
            max(self.x1, other.x1), max(self.y1, other.y1),
        )  # fmt: skip


@dataclass(frozen=True, slots=True)
class Region:
    """Satu area hasil deteksi pada halaman. ``text`` diisi jika detektor sudah membaca teksnya."""

    kind: RegionKind
    box: Box
    score: float
    text: str = ""


class Language(Enum):
    """Bahasa sumber yang didukung. Nilainya nama bahasa untuk prompt. Target selalu Indonesia."""

    JA = "Japanese"
    EN = "English"


@dataclass(frozen=True, slots=True)
class TextLine:
    """Teks mentah satu balon, ``id`` unik dalam satu permintaan.

    ``max_chars`` perkiraan panjang terjemahan yang muat di balon. ``previous`` terjemahan
    lama yang terlalu panjang, bila baris ini diminta diringkas.
    """

    id: int
    text: str
    kind: TextKind = TextKind.BUBBLE
    max_chars: int | None = None
    previous: str = ""


@dataclass(frozen=True, slots=True)
class TranslationRequest:
    """Satu halaman teks yang diterjemahkan sekaligus supaya konteksnya terjaga."""

    source: Language
    lines: tuple[TextLine, ...]
    context: tuple[str, ...]
    glossary: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class BubbleText:
    """Satu balon beserta area teksnya, satuan yang diterjemahkan dan digambar ulang.

    ``bubble`` adalah area balon. ``text`` adalah gabungan kotak teks di dalamnya.
    Jika balon tidak terdeteksi, atau teksnya bebas (``TextKind.FREE``), keduanya sama.
    """

    bubble: Box
    text: Box
    kind: TextKind = TextKind.BUBBLE
    known_text: str = ""
