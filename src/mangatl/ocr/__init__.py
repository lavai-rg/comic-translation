"""Registry mesin OCR. Mesin baru: satu file di folder ini dan satu baris di bawah."""

from mangatl.ocr import gemini_vision
from mangatl.ocr.base import OcrFactory
from mangatl.registry import Registry

ocr_engines: Registry[OcrFactory] = Registry("mesin OCR")
ocr_engines.register(gemini_vision.NAME, gemini_vision.create)
