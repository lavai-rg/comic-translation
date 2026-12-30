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
