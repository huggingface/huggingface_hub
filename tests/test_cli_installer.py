"""Tests for helper functions in utils/installers/install.sh."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest


INSTALL_SH = Path(__file__).resolve().parent.parent / "utils" / "installers" / "install.sh"


def _extract_expand_path() -> str:
    content = INSTALL_SH.read_text(encoding="utf-8")
    match = re.search(r"(?ms)^expand_path\(\) \{.*?^\}", content)
    assert match is not None, f"Could not find expand_path() in {INSTALL_SH}"
    return match.group(0)


def _run_expand_path(value: str, *, home: Path | str, cwd: Path) -> str:
    func = _extract_expand_path()
    script = f'{func}\nexpand_path "$1"\n'
    env = os.environ.copy()
    env["HOME"] = str(home)
    result = subprocess.run(
        ["bash", "-c", script, "--", value],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.removesuffix("\n")


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="requires bash")
class TestInstallShExpandPath:
    @pytest.mark.parametrize(
        ("raw", "expected_template"),
        [
            ("~", "{home}"),
            ("~/bin", "{home}/bin"),
            ("~/hfhome/cli", "{home}/hfhome/cli"),
            ("~other/bin", "{cwd}/~other/bin"),
            ("/abs/path", "/abs/path"),
            ("rel/path", "{cwd}/rel/path"),
            ("", ""),
        ],
    )
    def test_expand_path(self, tmp_path: Path, raw: str, expected_template: str):
        fake_home = tmp_path / "home"
        work_dir = tmp_path / "work"
        fake_home.mkdir()
        work_dir.mkdir()

        actual = _run_expand_path(raw, home=fake_home, cwd=work_dir)
        assert actual == expected_template.format(home=fake_home, cwd=work_dir)

    def test_expand_path_trailing_slash_in_home(self, tmp_path: Path):
        fake_home = tmp_path / "home"
        work_dir = tmp_path / "work"
        fake_home.mkdir()
        work_dir.mkdir()

        actual = _run_expand_path("~/bin", home=f"{fake_home}/", cwd=work_dir)
        assert actual == f"{fake_home}/bin"
