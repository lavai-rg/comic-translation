"""Hierarki error aplikasi."""


class MangaTlError(Exception):
    """Basis semua error aplikasi."""


class UnknownVariantError(MangaTlError):
    """Nama varian tidak terdaftar di registry."""


class UnsupportedFormatError(MangaTlError):
    """Format file masukan belum didukung."""


class SourceError(MangaTlError):
    """File masukan tidak bisa dibaca."""
