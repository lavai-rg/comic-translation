"""Mengelompokkan hasil deteksi menjadi balon berteks dan mengurutkannya untuk dibaca."""

from collections.abc import Sequence

from mangatl.models import Box, BubbleText, Region, RegionKind, TextKind

_BAND_RATIO = 0.15


def group_regions(regions: Sequence[Region]) -> list[BubbleText]:
    """Kelompokkan teks ke balon terkecil yang memuat pusat teksnya.

    Beberapa kotak teks dalam satu balon digabung menjadi satu. Teks balon tanpa balon
    terdeteksi menjadi balon sendiri. Teks bebas (``TEXT_FREE``) di luar balon menjadi item
    ``TextKind.FREE``. Balon tanpa teks diabaikan.
    """
    bubbles = [r.box for r in regions if r.kind is RegionKind.BUBBLE]
    merged: dict[Box, Box] = {}
    standalone: list[BubbleText] = []
    for region in regions:
        if region.kind is RegionKind.BUBBLE:
            continue
        bubble = _smallest_containing(bubbles, region.box)
        if bubble is not None:
            merged[bubble] = merged[bubble].union(region.box) if bubble in merged else region.box
            continue
        kind = TextKind.FREE if region.kind is RegionKind.TEXT_FREE else TextKind.BUBBLE
        standalone.append(BubbleText(region.box, region.box, kind, region.text))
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
