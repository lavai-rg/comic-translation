"""Menggabungkan detektor utama dengan detektor SFX tambahan."""

from PIL import Image

from mangatl.detect.base import Detector
from mangatl.models import Box, Region

DUPLICATE_OVERLAP = 0.5


class SfxAugmentedDetector:
    """Hasil detektor utama ditambah SFX yang belum tertangkap.

    SFX dibuang jika pusatnya ada di dalam region utama mana pun, atau jika minimal
    ``DUPLICATE_OVERLAP`` luasnya tertutup region utama.
    """

    def __init__(self, primary: Detector, sfx: Detector) -> None:
        self._primary = primary
        self._sfx = sfx

    def detect(self, image: Image.Image) -> list[Region]:
        primary = self._primary.detect(image)
        boxes = [region.box for region in primary]
        extra = [region for region in self._sfx.detect(image) if not _covered(region.box, boxes)]
        return primary + extra


def _covered(box: Box, others: list[Box]) -> bool:
    cx, cy = box.center
    return any(
        other.contains(cx, cy) or _overlap(box, other) >= DUPLICATE_OVERLAP for other in others
    )


def _overlap(box: Box, other: Box) -> float:
    width = min(box.x1, other.x1) - max(box.x0, other.x0)
    height = min(box.y1, other.y1) - max(box.y0, other.y0)
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / box.area
