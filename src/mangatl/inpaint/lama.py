"""Inpainting LaMa yang di-fine-tune untuk manga (``ogkalu/lama-manga-onnx-dynamic``).

Lisensi: big-lama (Apache-2.0), AnimeMangaInpainting (MIT), konversi ONNX (Apache-2.0).
Cara pakai mengikuti ogkalu2/comic-translate ``modules/inpainting/lama.py``: gambar dan mask
0..1 berformat CHW, mask biner, sisi dikelipatkan 8, keluaran RGB 0..1.
"""

from functools import cached_property
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from onnxruntime.capi.onnxruntime_pybind11_state import (
    Fail,
    InvalidArgument,
    InvalidProtobuf,
    NoSuchFile,
    RuntimeException,
)
from PIL import Image

from mangatl.errors import InpaintError
from mangatl.models import Box

MAX_SIDE = 512
PAD_MULTIPLE = 8
MASK_GROW = 4
_CONTEXT_RATIO = 0.5
_MIN_CONTEXT = 32
_HUB_TIMEOUT_SECONDS = 30

_RUN_ERRORS = (Fail, InvalidArgument, RuntimeException, ValueError)
_LOAD_ERRORS = (Fail, InvalidProtobuf, NoSuchFile)

FloatArray = npt.NDArray[np.float32]


def context_box(box: Box, page: Box) -> Box:
    """Kotak ``box`` ditambah margin konteks (setengah sisi terpanjang, minimal 32 px)."""
    margin = max(_MIN_CONTEXT, round(_CONTEXT_RATIO * max(box.width, box.height)))
    return Box(
        max(box.x0 - margin, page.x0), max(box.y0 - margin, page.y0),
        min(box.x1 + margin, page.x1), min(box.y1 + margin, page.y1),
    )  # fmt: skip


def pad_to_multiple(array: FloatArray, multiple: int) -> FloatArray:
    """Pad sumbu tinggi dan lebar (dua sumbu terakhir) ke kelipatan ``multiple`` secara reflect."""
    height, width = array.shape[-2:]
    pad_h, pad_w = -height % multiple, -width % multiple
    widths = [(0, 0)] * (array.ndim - 2) + [(0, pad_h), (0, pad_w)]
    return np.pad(array, widths, mode="reflect" if min(height, width) > 1 else "edge")


class LamaInpainter:
    """Memuat model ONNX (sekitar 200 MB) saat pertama dipakai, lalu dari cache Hugging Face."""

    def __init__(
        self,
        repo_id: str = "ogkalu/lama-manga-onnx-dynamic",
        filename: str = "lama-manga-dynamic.onnx",
    ) -> None:
        self._repo_id = repo_id
        self._filename = filename

    @cached_property
    def _session(self) -> ort.InferenceSession:
        try:
            path = hf_hub_download(self._repo_id, self._filename, etag_timeout=_HUB_TIMEOUT_SECONDS)
        except (HfHubHTTPError, OSError) as error:
            raise InpaintError(f"Gagal mengambil model {self._repo_id}/{self._filename}") from error
        try:
            return ort.InferenceSession(Path(path), providers=["CPUExecutionProvider"])
        except _LOAD_ERRORS as error:
            raise InpaintError(f"Model inpainting rusak: {path}") from error

    def inpaint(self, image: Image.Image, box: Box) -> None:
        page = Box(0, 0, image.width, image.height)
        target = context_box(Box(box.x0 - MASK_GROW, box.y0 - MASK_GROW,
                                 box.x1 + MASK_GROW, box.y1 + MASK_GROW), page)  # fmt: skip
        crop = image.convert("RGB").crop((target.x0, target.y0, target.x1, target.y1))
        mask = np.zeros((target.height, target.width), dtype=bool)
        mask[
            max(box.y0 - MASK_GROW - target.y0, 0) : box.y1 + MASK_GROW - target.y0,
            max(box.x0 - MASK_GROW - target.x0, 0) : box.x1 + MASK_GROW - target.x0,
        ] = True
        result = self._run(crop, mask)
        original = np.asarray(crop)
        merged = np.where(mask[..., None], result, original)
        image.paste(Image.fromarray(merged), (target.x0, target.y0))

    def _run(self, crop: Image.Image, mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint8]:
        """Jalankan model pada ``crop`` (diperkecil ke ``MAX_SIDE`` bila perlu), kembalikan RGB."""
        scale = min(1.0, MAX_SIDE / max(crop.size))
        size = (max(round(crop.width * scale), 1), max(round(crop.height * scale), 1))
        small = crop.resize(size, Image.Resampling.LANCZOS) if scale < 1 else crop
        small_mask = Image.fromarray(mask.astype(np.uint8) * 255).resize(
            size, Image.Resampling.NEAREST
        )
        image_tensor = pad_to_multiple(
            np.asarray(small, dtype=np.float32).transpose(2, 0, 1) / 255.0, PAD_MULTIPLE
        )
        mask_tensor = pad_to_multiple(
            (np.asarray(small_mask) > 0).astype(np.float32)[None], PAD_MULTIPLE
        )
        try:
            (output,) = self._session.run(
                None, {"image": image_tensor[None], "mask": mask_tensor[None]}
            )
        except _RUN_ERRORS as error:
            raise InpaintError("Model inpainting gagal dijalankan") from error
        rgb = np.clip(output[0, :, : size[1], : size[0]].transpose(1, 2, 0) * 255, 0, 255)
        restored = Image.fromarray(rgb.astype(np.uint8))
        if scale < 1:
            restored = restored.resize(crop.size, Image.Resampling.LANCZOS)
        return np.asarray(restored)
