"""Локальные регрессии кодов завершения и безопасного поиска секретов."""

import subprocess
import sys
from unittest.mock import patch

import pytest

from tools import quality_gates as gates


@pytest.mark.parametrize(
    ("code", "informational", "expected", "status"),
    [(0, False, True, "PASS"), (1, False, False, "FAIL"),
     (1, True, True, "WARN"), (2, True, False, "FAIL")],
)
def test_command_status(code, informational, expected, status):
    gates.RESULTS.clear()
    with patch.object(gates.subprocess, "run", return_value=subprocess.CompletedProcess([], code)):
        assert gates.run("check", ["tool"], informational=informational) is expected
    assert gates.RESULTS[-1][1] == status


def test_missing_tool_is_failure():
    with patch.object(gates.subprocess, "run", side_effect=FileNotFoundError):
        assert not gates.run("check", ["tool"], informational=True)
    assert gates.RESULTS[-1][1] == "FAIL"


@pytest.mark.parametrize("failed", [False, True])
def test_main_exit_code(failed):
    def fake_run(name, cmd, **kwargs):
        return not (failed and cmd == ["git", "diff", "--check"])

    with patch.object(gates, "run", side_effect=fake_run), patch.object(
        gates, "check_no_secrets_in_changes", return_value=True
    ):
        assert gates.main() == int(failed)


def test_secrets_git_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "ROOT", tmp_path)
    assert not gates.check_no_secrets_in_changes()
    assert gates.RESULTS[-1][1] == "FAIL"


@pytest.mark.parametrize("staged", [False, True])
def test_secrets_paths_and_ignored_env(tmp_path, monkeypatch, capsys, staged):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text(".env\nignored.txt\n")
    (tmp_path / ".env").write_text("never read")
    (tmp_path / "ignored.txt").write_text("never read")
    folder = tmp_path / "new folder"
    folder.mkdir()
    target = folder / 'новый "файл".txt'
    secret = "sk-" + "a" * 24
    target.write_text(secret)
    if staged:
        subprocess.run(["git", "add", "--", str(target)], cwd=tmp_path, check=True)
    original_read = type(target).read_text

    def guarded_read(path, *args, **kwargs):
        assert path.name not in {".env", "ignored.txt"}
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(gates, "ROOT", tmp_path)
    monkeypatch.setattr(type(target), "read_text", guarded_read)
    assert not gates.check_no_secrets_in_changes()
    output = capsys.readouterr().out
    assert secret not in output
    assert repr(str(target.relative_to(tmp_path))) in output


def test_missing_ruff_module_is_failure():
    # -S убирает site-packages, включая установленный Ruff.
    assert not gates.run(
        "missing Ruff", [sys.executable, "-S", "-m", "ruff"], informational=True
    )
