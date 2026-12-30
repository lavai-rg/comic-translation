"""Hierarki error aplikasi."""


class MangaTlError(Exception):
    """Basis semua error aplikasi."""


class UnknownVariantError(MangaTlError):
    """Nama varian tidak terdaftar di registry."""


class UnsupportedFormatError(MangaTlError):
    """Format file masukan belum didukung."""


class SourceError(MangaTlError):
    """File masukan tidak bisa dibaca."""


class ImageError(MangaTlError):
    """Byte halaman bukan gambar yang valid atau terlalu besar."""


class DetectionError(MangaTlError):
    """Detektor gagal memuat model atau mengeluarkan hasil yang tidak valid."""


class ConfigError(MangaTlError):
    """Konfigurasi wajib (misalnya API key) tidak ada atau tidak valid."""


class TranslationError(MangaTlError):
    """Penerjemahan gagal: jaringan, API, atau balasan tidak valid."""


class TranslationPendingError(TranslationError):
    """Terjemahan belum lengkap dan menunggu diisi manual lewat file."""


class ApiError(MangaTlError):
    """Panggilan ke API jarak jauh gagal: jaringan, status HTTP, atau bentuk respons."""


class OcrError(MangaTlError):
    """OCR menghasilkan balasan yang tidak valid."""


class InpaintError(MangaTlError):
    """Model inpainting gagal dimuat atau dijalankan."""
