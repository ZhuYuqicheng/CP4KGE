"""The demo page (demo/): its data files are what demo/export.py writes, and its addresses
are stamped.

The page repeats the calibration of cp4kge in JavaScript and can check itself against the
metrics of cp4kge that its model file holds. If a change of cp4kge changes these files,
they must be exported again: this test notices it. The demo is not part of the package,
so these tests are skipped where the repository is not.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DEMO = ROOT / "demo"
DATA = DEMO / "data"

pytestmark = pytest.mark.skipif(not DEMO.is_dir(), reason="no demo/: not in a clone")


@pytest.fixture(scope="module")
def export():
    spec = importlib.util.spec_from_file_location("export", DEMO / "export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stored(key: str) -> dict:
    """The value that demo/data/<key>.js registers (a JavaScript file)."""
    text = (DATA / f"{key}.js").read_text().split("] = ", 1)[1].rstrip().removesuffix(";")
    return json.loads(re.sub(r"\bNaN\b", "null", text))


def same(ours, theirs) -> bool:
    """Equal, with NaN (no relation with enough queries) stored as null."""
    return json.loads(re.sub(r"\bNaN\b", "null", json.dumps(ours))) == theirs


def test_model_file_is_current(export):
    umls = export.cp4kge.data_folder() / "datasets" / "umls"
    if not export.MODEL.exists() or not umls.is_dir():
        pytest.skip("no demo model or no UMLS (see demo/README.md)")
    assert same(export.export_sets(export.MODEL, umls), stored("sets-umls-transe"))


def test_benchmark_is_current(export):
    if not export.RESULTS.is_dir():
        pytest.skip("no results of the benchmark (see demo/export.py)")
    assert same(export.benchmark(), stored("benchmark"))


def test_page_loads_every_data_file():
    page = (DEMO / "index.html").read_text()
    loaded = set(re.findall(r'<script src="data/([\w-]+)\.js[?"]', page))
    assert loaded == {file.stem for file in DATA.glob("*.js")}


def test_page_addresses_its_files_by_their_content(export):
    """A changed style or script needs a new address, or a browser cache serves the old
    file to the new page."""
    page = export.PAGE.read_text()
    assert export.stamped(page) == page, "run: uv run demo/export.py --stamp"


def test_benchmark_counts_agree_with_the_table():
    """The numbers above the benchmark table of screen 17 are those of its rows."""
    page = (DEMO / "index.html").read_text()
    shown = dict(
        (label, int(number))
        for number, label in re.findall(r"<span><b>(\d+)</b>([\w ]+)</span>", page)
    )
    rows = stored("benchmark")["datasets"]
    assert shown["trained models"] == sum(row["models"] for row in rows)
    assert shown["datasets"] == len(rows)
    assert f"for all {shown['trained models']} models" in page
