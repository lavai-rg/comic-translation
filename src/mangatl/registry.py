"""Registry generik untuk konsep yang punya banyak varian."""

from typing import Generic, TypeVar

from mangatl.errors import UnknownVariantError

T = TypeVar("T")


class Registry(Generic[T]):
    """Kumpulan varian bernama. Menambah varian cukup satu registrasi."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T) -> None:
        """Daftarkan ``item`` dengan ``name``. Error jika nama sudah dipakai."""
        if name in self._items:
            raise ValueError(f"{self._kind} '{name}' sudah terdaftar")
        self._items[name] = item

    def get(self, name: str) -> T:
        """Ambil varian bernama ``name``. Error menyebut daftar yang tersedia."""
        try:
            return self._items[name]
        except KeyError as error:
            available = ", ".join(self._items) or "(kosong)"
            raise UnknownVariantError(
                f"{self._kind} '{name}' tidak dikenal. Tersedia: {available}"
            ) from error

    def names(self) -> tuple[str, ...]:
        """Nama semua varian terdaftar, urut registrasi."""
        return tuple(self._items)

    def items(self) -> tuple[T, ...]:
        """Semua varian terdaftar, urut registrasi."""
        return tuple(self._items.values())
