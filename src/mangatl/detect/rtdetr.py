"""Detektor RT-DETRv2 ``ogkalu/comic-text-and-bubble-detector`` (Apache-2.0) lewat ONNX Runtime."""

from collections.abc import Mapping
from functools import cached_property
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image

from mangatl.errors import DetectionError
from mangatl.models import Box, Region, RegionKind

INPUT_SIZE = 640
LABELS: Mapping[int, RegionKind] = {
    0: RegionKind.BUBBLE,
    1: RegionKind.TEXT_BUBBLE,
    2: RegionKind.TEXT_FREE,
}
_HUB_TIMEOUT_SECONDS = 30

FloatArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]


def preprocess(image: Image.Image) -> FloatArray:
    """Ubah gambar menjadi tensor ``(1, 3, 640, 640)`` float32 berskala 0..1 (tanpa normalisasi)."""
    resized = image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


def postprocess(
    labels: IntArray,
    boxes: FloatArray,
    scores: FloatArray,
    size: tuple[int, int],
    threshold: float,
) -> list[Region]:
    """Ubah keluaran model (batch 1) menjadi region valid.

    Kotak dijepit ke ``size`` (lebar, tinggi), kotak yang runtuh dibuang, hasil diurut skor menurun.

    Raises:
        DetectionError: label model tidak dikenal.
    """
    regions = [
        region
        for label, box, score in zip(labels[0], boxes[0], scores[0], strict=True)
        if score >= threshold
        if (region := _to_region(int(label), box, float(score), size)) is not None
    ]
    return sorted(regions, key=lambda region: region.score, reverse=True)


def _to_region(label: int, box: FloatArray, score: float, size: tuple[int, int]) -> Region | None:
    kind = LABELS.get(label)
    if kind is None:
        raise DetectionError(f"Label model tidak dikenal: {label}")
    width, height = size
    x0, x1 = (min(max(int(round(value)), 0), width) for value in (box[0], box[2]))
    y0, y1 = (min(max(int(round(value)), 0), height) for value in (box[1], box[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    return Region(kind=kind, box=Box(x0, y0, x1, y1), score=min(score, 1.0))


class RtDetrDetector:
    """Memuat model ONNX saat pertama dipakai (unduh sekali, lalu dari cache Hugging Face)."""

    def __init__(
        self,
        repo_id: str = "ogkalu/comic-text-and-bubble-detector",
        filename: str = "detector_int8.onnx",
        threshold: float = 0.5,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold harus di antara 0 dan 1")
        self._repo_id = repo_id
        self._filename = filename
        self._threshold = threshold

    @cached_property
    def _session(self) -> ort.InferenceSession:
        try:
            path = hf_hub_download(self._repo_id, self._filename, etag_timeout=_HUB_TIMEOUT_SECONDS)
        except (HfHubHTTPError, OSError) as error:
            raise DetectionError(
                f"Gagal mengambil model {self._repo_id}/{self._filename}"
            ) from error
        return ort.InferenceSession(Path(path), providers=["CPUExecutionProvider"])

    def detect(self, image: Image.Image) -> list[Region]:
        sizes = np.array([[image.width, image.height]], dtype=np.int64)
        labels, boxes, scores = self._session.run(
            None, {"images": preprocess(image), "orig_target_sizes": sizes}
        )
        return postprocess(labels, boxes, scores, (image.width, image.height), self._threshold)
