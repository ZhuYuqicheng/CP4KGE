"""The demo page's data files (docs/demo/data/) are what scripts/export_demo.py writes.

The page repeats kgcp's calibration in JavaScript and can check itself against the metrics
of kgcp that its model file holds. If a change of kgcp or of the results changes these
files, they must be exported again: this test notices it.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DATA = ROOT / "docs" / "demo" / "data"


@pytest.fixture(scope="module")
def export():
    spec = importlib.util.spec_from_file_location("export_demo", ROOT / "scripts/export_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stored(key: str) -> dict:
    """The value that docs/demo/data/<key>.js registers (a JavaScript file)."""
    text = (DATA / f"{key}.js").read_text().split("] = ", 1)[1].rstrip().removesuffix(";")
    return json.loads(re.sub(r"\bNaN\b", "null", text))


def same(ours, theirs) -> bool:
    """Equal, with NaN (no relation with enough queries) stored as null."""
    return json.loads(re.sub(r"\bNaN\b", "null", json.dumps(ours))) == theirs


def test_model_file_is_current(export):
    if not export.MODEL.exists():
        pytest.skip("no trained model (see docs/demo/README.md)")
    assert same(export.export_sets(), stored("sets-umls-transe"))


def test_benchmark_is_current(export):
    assert same(export.benchmark(), stored("benchmark"))


def test_page_loads_every_data_file():
    page = (ROOT / "docs" / "demo" / "index.html").read_text()
    loaded = set(re.findall(r'<script src="data/([\w-]+)\.js[?"]', page))
    assert loaded == {file.stem for file in DATA.glob("*.js")}


def test_page_addresses_its_files_by_their_content(export):
    """A changed style or script needs a new address, or a browser cache serves the old
    file to the new page."""
    page = export.PAGE.read_text()
    assert export.stamped(page) == page, "run: uv run scripts/export_demo.py --stamp"
