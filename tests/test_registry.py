import pytest

from mangatl.errors import UnknownVariantError
from mangatl.registry import Registry


def test_register_and_get() -> None:
    registry: Registry[int] = Registry("angka")
    registry.register("satu", 1)
    assert registry.get("satu") == 1
    assert registry.names() == ("satu",)


def test_unknown_name_lists_available() -> None:
    registry: Registry[int] = Registry("angka")
    registry.register("satu", 1)
    with pytest.raises(UnknownVariantError, match="satu"):
        registry.get("dua")


def test_duplicate_registration_is_rejected() -> None:
    registry: Registry[int] = Registry("angka")
    registry.register("satu", 1)
    with pytest.raises(ValueError, match="sudah terdaftar"):
        registry.register("satu", 2)
