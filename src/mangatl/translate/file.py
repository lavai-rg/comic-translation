"""Penerjemah berbasis file: teks diekspor ke JSON, lalu diisi manusia atau agen (misalnya Kiro)."""

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

from mangatl.errors import TranslationError, TranslationPendingError
from mangatl.models import TranslationRequest
from mangatl.translate.base import Translator

DEFAULT_PATH = "translations.json"


class FileTranslator:
    """Memetakan teks sumber ke terjemahan lewat satu file JSON ``{"sumber": "terjemahan"}``.

    Teks yang belum terjawab ditambahkan ke file dengan nilai kosong, lalu
    ``TranslationPendingError`` dilempar. Jawaban yang sudah ada tidak diubah.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def translate(self, request: TranslationRequest) -> tuple[str, ...]:
        answers = self._load()
        sources = [line.text for line in request.lines]
        missing = sorted({text for text in sources if not answers.get(text, "").strip()})
        if missing:
            self._save({**answers, **dict.fromkeys(missing, "")})
            raise TranslationPendingError(
                f"{len(missing)} teks menunggu terjemahan di {self._path}. "
                "Isi nilai kosongnya lalu jalankan ulang."
            )
        return tuple(answers[text].strip() for text in sources)

    def _load(self) -> dict[str, str]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise TranslationError(f"File {self._path.name} tidak bisa dibaca") from error
        if not isinstance(data, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in data.items()
        ):
            raise TranslationError(
                f"File {self._path.name} harus berupa objek JSON string ke string"
            )
        return data

    def _save(self, answers: Mapping[str, str]) -> None:
        """Tulis atomik: file sementara di folder yang sama lalu ganti, jawaban lama aman."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self._path.parent, delete=False, suffix=".tmp"
        ) as handle:
            json.dump(answers, handle, ensure_ascii=False, indent=2)
        os.replace(handle.name, self._path)


def create(env: Mapping[str, str]) -> Translator:
    """Factory penerjemah file. Lokasi dari ``MANGATL_TRANSLATIONS``, bawaan ``translations.json``."""
    return FileTranslator(Path(env.get("MANGATL_TRANSLATIONS", DEFAULT_PATH)))
