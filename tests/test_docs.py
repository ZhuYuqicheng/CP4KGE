"""The documentation: the examples of its pages run and print what the pages show, and the
site builds without a warning.

In a page, a block that starts with ```python is run, the blocks of a page one after the
other. A ```text block right after it is what it prints. A page that loads a model is
skipped if the model is not downloaded.
"""

import contextlib
import io
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cp4kge.models import data_folder

DOCS = Path(__file__).parent.parent / "docs"
PAGES = [*sorted(DOCS.rglob("*.md")), DOCS.parent / "README.md"]
BLOCK = re.compile(r"^```(python|text)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
LOADED = re.compile(r'cp4kge\.load\("([\w-]+)"')


def blocks(page: Path) -> list[tuple[str, str]]:
    """(python or text, body) of the blocks of a page."""
    return BLOCK.findall(page.read_text())


def run(page: Path) -> list[tuple[str, str | None]]:
    """(what a python block of the page prints, what the page says it prints or None)."""
    namespace: dict = {}
    outputs: list[tuple[str, str | None]] = []
    for kind, body in blocks(page):
        if kind == "python":
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(body, str(page), "exec"), namespace)
            outputs.append((printed.getvalue(), None))
        elif outputs and outputs[-1][1] is None:
            outputs[-1] = (outputs[-1][0], body)
    return outputs


@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(DOCS.parent)))
def test_examples_print_what_the_page_shows(page):
    code = "".join(body for kind, body in blocks(page) if kind == "python")
    for model in LOADED.findall(code):
        if not (data_folder() / "models" / f"{model}.pt").is_file():
            pytest.skip(f"needs the model {model}: python scripts/download_models.py {model}")
    for printed, shown in run(page):
        if shown is not None:
            assert printed.strip() == shown.strip()


def test_pages_have_examples():
    examples = [kind for page in PAGES for kind, _ in blocks(page)]
    assert examples.count("python") > 30 and examples.count("text") > 20


def test_site_builds_without_warnings(tmp_path):
    for package in ("sphinx", "myst_parser", "furo"):
        pytest.importorskip(package)
    command = [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-q", "-b", "html"]
    result = subprocess.run([*command, str(DOCS), str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
