import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from mangatl.cli import EXIT_PENDING, app
from tests.fake_llm import fake_llm
from tests.synthetic import bubble_page

runner = CliRunner()


def make_cbz(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        buffer = io.BytesIO()
        bubble_page().save(buffer, format="PNG")
        archive.writestr("1.png", buffer.getvalue())
    return path


def test_list_shows_every_registry() -> None:
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    for name in ("cbz", "pdf", "archive-7z", "gemini-vision", "kiro", "gemini", "anthropic"):
        assert name in result.output


def test_unknown_translator_is_a_clear_error(tmp_path: Path) -> None:
    source = make_cbz(tmp_path / "komik.cbz")
    result = runner.invoke(app, ["translate", str(source), "--translator", "tidak-ada"])
    assert result.exit_code == 1
    assert "tidak-ada" in result.output and "gemini" in result.output


def test_missing_api_key_names_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    source = make_cbz(tmp_path / "komik.cbz")
    result = runner.invoke(app, ["translate", str(source)])
    assert result.exit_code == 1
    assert "GEMINI_API_KEY" in result.output


def test_bad_glossary_is_rejected(tmp_path: Path) -> None:
    source = make_cbz(tmp_path / "komik.cbz")
    glossary = tmp_path / "glosarium.json"
    glossary.write_text("[1]")
    result = runner.invoke(
        app, ["translate", str(source), "--translator", "kiro", "--glossary", str(glossary)]
    )
    assert result.exit_code == 1
    assert "glosarium" in result.output.lower()


def ocr_reply(_path: str, _body: object) -> tuple[int, object]:
    texts = {"texts": [{"id": 0, "text": "I DON'T KNOW"}, {"id": 1, "text": "WHAT IS THAT?!"}]}
    return 200, {"candidates": [{"content": {"parts": [{"text": json.dumps(texts)}]}}]}


@pytest.mark.integration
def test_end_to_end_with_kiro_file_translator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    source = make_cbz(tmp_path / "komik.cbz")
    with fake_llm(ocr_reply) as server:
        (tmp_path / ".env").write_text(
            f"GEMINI_API_KEY=kunci-uji\nMANGATL_GEMINI_BASE_URL={server.url}\n"
        )
        args = ["translate", str(source), "--from", "en", "--translator", "kiro"]
        first = runner.invoke(app, args)
        assert first.exit_code == EXIT_PENDING, first.output
        answers = tmp_path / "komik.id.cbz.mangatl" / "translations.json"
        assert answers.is_file(), first.output
        assert str(answers) in first.output.replace("\n", "")
        filled = {key: f"[ID] {key}" for key in json.loads(answers.read_text())}
        answers.write_text(json.dumps(filled))

        second = runner.invoke(app, args)
        assert second.exit_code == 0, second.output
        assert len(server.requests) == 1

    output = tmp_path / "komik.id.cbz"
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist() == ["0001.jpg"]
        assert Image.open(io.BytesIO(archive.read("0001.jpg"))).size == (600, 900)


def test_sfx_detect_requires_gemini_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    source = make_cbz(tmp_path / "komik.cbz")
    args = ["translate", str(source), "--from", "ja", "--translator", "kiro", "--sfx-detect"]
    args += ["--ocr", "manga-ocr"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "GEMINI_API_KEY" in result.output


def ocr_and_sfx_reply(_path: str, body: object) -> tuple[int, object]:
    system = json.dumps(body, ensure_ascii=False)
    if "efek suara (SFX" in system:
        payload: object = {"sfx": [{"box_2d": [440, 30, 540, 330], "text": "BOOM"}]}
    else:
        payload = {
            "texts": [{"id": 0, "text": "I DON'T KNOW"}, {"id": 1, "text": "WHAT IS THAT?!"}]
        }
    return 200, {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}


@pytest.mark.integration
def test_sfx_detect_adds_gemini_sfx_to_translations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    source = make_cbz(tmp_path / "komik.cbz")
    with fake_llm(ocr_and_sfx_reply) as server:
        (tmp_path / ".env").write_text(
            f"GEMINI_API_KEY=kunci-uji\nMANGATL_GEMINI_BASE_URL={server.url}\n"
        )
        args = ["translate", str(source), "--from", "en", "--translator", "kiro", "--sfx-detect"]
        result = runner.invoke(app, args)
        assert result.exit_code == EXIT_PENDING, result.output
        assert len(server.requests) == 2
    answers = json.loads((tmp_path / "komik.id.cbz.mangatl" / "translations.json").read_text())
    assert set(answers) == {"I DON'T KNOW", "WHAT IS THAT?!", "BOOM"}


def test_list_shows_fonts() -> None:
    result = runner.invoke(app, ["list"])
    assert "kalam" in result.output and "bangers" in result.output


def test_unknown_font_is_a_clear_error(tmp_path: Path) -> None:
    source = make_cbz(tmp_path / "komik.cbz")
    result = runner.invoke(
        app, ["translate", str(source), "--translator", "kiro", "--font", "tidak-ada"]
    )
    assert result.exit_code == 1
    assert "tidak-ada" in result.output and "kalam" in result.output
