"""The README is executable: every Python example runs, and shown output matches."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_installed_demo import EXPECTED_OUTPUT

README = Path(__file__).resolve().parents[1] / "README.md"
FENCE = re.compile(r"```(\w+)\n(.*?)```", re.DOTALL)


def _blocks() -> list[tuple[str, str]]:
    return FENCE.findall(README.read_text(encoding="utf-8"))


def _python_examples() -> list[tuple[str, str | None]]:
    """Each Python block, paired with the text block right after it, if any."""
    blocks = _blocks()
    examples = []
    for i, (lang, code) in enumerate(blocks):
        if lang == "python":
            following = blocks[i + 1] if i + 1 < len(blocks) else None
            shown = following[1] if following and following[0] == "text" else None
            examples.append((code, shown))
    return examples


def test_readme_has_python_examples() -> None:
    assert _python_examples()


@pytest.mark.parametrize(("code", "shown"), _python_examples())
def test_readme_python_example_runs_and_prints_what_it_shows(
    code: str, shown: str | None, tmp_path: Path
) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    if shown is not None:
        assert completed.stdout == shown


def test_readme_demo_output_matches_the_installed_demo() -> None:
    shown = [code for lang, code in _blocks() if lang == "text" and "signals_in=" in code]
    assert shown == [EXPECTED_OUTPUT]


def test_readme_installs_the_published_package() -> None:
    text = README.read_text(encoding="utf-8")
    assert "pip install signal-gating\n" in text
    assert "git+https" not in text


def test_readme_links_work_on_pypi() -> None:
    """PyPI shows this file on its own, so a link to a neighbor goes nowhere there."""
    links = re.findall(r"\]\(([^)\s]+)", README.read_text(encoding="utf-8"))
    assert links
    assert [link for link in links if not link.startswith("https://")] == []
