import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


INSTALL_SH = Path(__file__).resolve().parent.parent / "utils" / "installers" / "install.sh"


def _extract_expand_path() -> str:
    content = INSTALL_SH.read_text(encoding="utf-8")
    match = re.search(r"^expand_path\(\) \{.*?^\}", content, flags=re.MULTILINE | re.DOTALL)
    assert match is not None, "expand_path() not found in utils/installers/install.sh"
    return match.group(0)


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None, reason="Requires bash")
def test_expand_path(tmp_path: Path) -> None:
    helper = _extract_expand_path()
    home = "/fake/home"
    work = str(tmp_path)
    cases = [
        ("~", home, home),
        ("~/bin", home, f"{home}/bin"),
        ("~/hf/cli", home, f"{home}/hf/cli"),
        ("~/bin", "/", "/bin"),
        ("~other/dir", home, f"{work}/~other/dir"),
        ("/abs/path", home, "/abs/path"),
        ("rel/path", home, f"{work}/rel/path"),
        ("", home, ""),
    ]
    for raw, case_home, expected in cases:
        result = subprocess.run(
            ["bash", "-c", f'{helper}\nexpand_path "$1"', "bash", raw],
            cwd=work,
            env={**os.environ, "HOME": case_home},
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.rstrip("\n") == expected, f"expand_path({raw!r}) returned {result.stdout!r}"
