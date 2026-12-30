from pathlib import Path

from mangatl.config import load_env


def test_dotenv_fills_missing_values_without_overriding_real_env(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# komentar\n\nGEMINI_API_KEY='dari-file'\n"
        'export MANGATL_X="satu"\nRUSAK\nOPENAI_API_KEY=x\n'
    )
    env = load_env({"OPENAI_API_KEY": "dari-env"}, dotenv)
    assert env["GEMINI_API_KEY"] == "dari-file"
    assert env["MANGATL_X"] == "satu"
    assert env["OPENAI_API_KEY"] == "dari-env"
    assert "RUSAK" not in env


def test_missing_dotenv_is_fine(tmp_path: Path) -> None:
    assert load_env({"A": "1"}, tmp_path / ".env") == {"A": "1"}
