"""Exporter folder gambar JPEG."""

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

from mangatl.errors import MangaTlError
from mangatl.exporters.base import JPEG_QUALITY, RenderedPage


class FolderExporter:
    """Menulis ke folder sementara lalu memindahkannya. Menolak menimpa folder yang sudah ada."""

    def write(self, pages: Iterator[RenderedPage], destination: Path) -> None:
        if destination.exists():
            raise MangaTlError(f"Folder tujuan sudah ada: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mangatl-") as temp:
            staging = Path(temp) / "out"
            staging.mkdir()
            for page in pages:
                page.image.save(staging / page.name, format="JPEG", quality=JPEG_QUALITY)
            shutil.move(staging, destination)
