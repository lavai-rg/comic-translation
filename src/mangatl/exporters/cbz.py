"""Exporter CBZ (zip berisi JPEG)."""

import io
import os
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

from mangatl.exporters.base import JPEG_QUALITY, RenderedPage


class CbzExporter:
    """Menulis ke file sementara di folder tujuan, lalu mengganti tujuan secara atomik."""

    def write(self, pages: Iterator[RenderedPage], destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(dir=destination.parent, suffix=".tmp")
        os.close(handle)
        temp = Path(temp_name)
        try:
            # JPEG sudah terkompresi, jadi ZIP_STORED: lebih cepat tanpa menambah ukuran.
            with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED) as archive:
                for page in pages:
                    buffer = io.BytesIO()
                    page.image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
                    archive.writestr(page.name, buffer.getvalue())
            os.replace(temp, destination)
        finally:
            temp.unlink(missing_ok=True)
