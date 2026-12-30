"""Mengelompokkan hasil deteksi menjadi balon berteks dan mengurutkannya untuk dibaca."""

from collections.abc import Sequence

from mangatl.models import Box, BubbleText, Region, RegionKind

_BAND_RATIO = 0.15


def group_regions(regions: Sequence[Region]) -> list[BubbleText]:
    """Kelompokkan teks dalam balon ke balon terkecil yang memuat pusat teksnya.

    Beberapa kotak teks dalam satu balon digabung menjadi satu. Teks tanpa balon menjadi
    balon sendiri. Balon tanpa teks dan teks di luar balon (``TEXT_FREE``) diabaikan.
    """
    bubbles = [r.box for r in regions if r.kind is RegionKind.BUBBLE]
    merged: dict[Box, Box] = {}
    standalone: list[BubbleText] = []
    for text in (r.box for r in regions if r.kind is RegionKind.TEXT_BUBBLE):
        bubble = _smallest_containing(bubbles, text)
        if bubble is None:
            standalone.append(BubbleText(text, text))
        else:
            merged[bubble] = merged[bubble].union(text) if bubble in merged else text
    return [BubbleText(bubble, text) for bubble, text in merged.items()] + standalone


def _smallest_containing(bubbles: Sequence[Box], text: Box) -> Box | None:
    cx, cy = text.center
    candidates = [bubble for bubble in bubbles if bubble.contains(cx, cy)]
    return min(candidates, key=lambda bubble: bubble.area, default=None)


def reading_order(items: Sequence[BubbleText], *, rtl: bool, page_height: int) -> list[BubbleText]:
    """Urutkan per pita baris dari atas, lalu kanan ke kiri (``rtl``) atau kiri ke kanan.

    Ini heuristik: pita setinggi 15% halaman. Tata letak panel yang rumit bisa salah urut.
    """
    band = max(page_height * _BAND_RATIO, 1.0)

    def key(item: BubbleText) -> tuple[int, float]:
        cx, cy = item.bubble.center
        return (int(cy // band), -cx if rtl else cx)

    return sorted(items, key=key)
