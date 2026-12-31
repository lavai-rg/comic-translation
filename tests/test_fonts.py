from pathlib import Path

import pytest

from mangatl.errors import ConfigError
from mangatl.render.fonts import DEFAULT_FONTS, load_font_file, typefaces


def test_bundled_typefaces_load_and_measure() -> None:
    assert set(typefaces.names()) == {
        "kalam",
        "comic-relief",
        "comic-neue",
        "patrick-hand",
        "bangers",
    }
    for typeface in typefaces.items():
        assert typeface.measure("Halo, apa kabar? ééé", 30) > 0
        left, top, right, bottom = typeface.bbox("Halo", 30)
        assert left < 0 < right and top < 0 < bottom


def test_every_bundled_font_ships_its_license() -> None:
    folder = Path(__file__).parents[1] / "src" / "mangatl" / "render" / "fonts"
    for typeface in typefaces.items():
        assert (folder / typeface.license_file).is_file()


def test_defaults_use_comic_lettering_for_dialog_and_bangers_for_sfx() -> None:
    assert DEFAULT_FONTS.dialog.name == "kalam"
    assert DEFAULT_FONTS.sfx.name == "bangers"
    assert DEFAULT_FONTS.prepare("halo", sfx=True) == "HALO"
    assert DEFAULT_FONTS.prepare("halo", sfx=False) == "halo"


def test_uppercase_option_applies_to_dialog() -> None:
    fonts = DEFAULT_FONTS.with_uppercase(True)
    assert fonts.prepare("halo", sfx=False) == "HALO"


def test_custom_font_file_is_loaded() -> None:
    bundled = Path(__file__).parents[1] / "src" / "mangatl" / "render" / "fonts"
    typeface = load_font_file(bundled / "ComicNeue-Bold.ttf")
    assert typeface.measure("abc", 20) > 0


def test_invalid_font_file_is_a_config_error(tmp_path: Path) -> None:
    bad = tmp_path / "rusak.ttf"
    bad.write_bytes(b"bukan font")
    with pytest.raises(ConfigError, match="rusak.ttf"):
        load_font_file(bad)
    with pytest.raises(ConfigError, match="tidak ada"):
        load_font_file(tmp_path / "tidak-ada.ttf")
