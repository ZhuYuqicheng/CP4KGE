"""Export what the demo page (demo/) computes with in the browser.

    uv run demo/export.py

The page runs no model: it loads what one model predicted and repeats the calibration of
cp4kge in JavaScript. This script writes the two files of demo/data/:

- sets-umls-transe.js: the logits that TransE gives all candidates of every test query of
  UMLS, as 16-bit floats, with the known answers of train and valid filtered out. The
  model is models/umls-transe/seed1.pt, trained with demo/umls-transe.yaml
  (demo/README.md). The file also holds `reference`: the metrics that cp4kge computes from
  exactly these numbers for a fixed calibration split (the even rows calibrate, the odd
  rows are tested), for every nonconformity score. The page's engine recomputes them to
  check its JavaScript against cp4kge.
- benchmark.js: the benchmark table of the page, from the results of the benchmark
  (--results; they are in results/conformal/ of commit ff29453).

It then stamps the page: the address of every style and script in demo/index.html ends
in ?v=<hash of the file>, so that a changed file has a new address and no browser cache
serves the old one. After a change of the page's styles or scripts alone:

    uv run demo/export.py --stamp
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import fmean

import torch

import cp4kge

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "demo" / "index.html"
OUT = PAGE.parent / "data"
MODEL = ROOT / "models" / "umls-transe" / "seed1.pt"
# results/conformal/ of commit ff29453, the benchmark: by default where a local copy of that
# code keeps it (old/, which git ignores)
RESULTS = ROOT / "old" / "results" / "conformal"

SCORES: dict[str, cp4kge.ScoreFunction] = {
    "neg": cp4kge.Neg(),
    "minmax": cp4kge.MinMax(),
    "softmax": cp4kge.Softmax(),
    "aps": cp4kge.APS(randomized=False),  # the page draws its own u for the randomized scores
    "raps": cp4kge.RAPS(randomized=False),
    "rank": cp4kge.Rank(),
}
ALPHAS = (0.1, 0.2)  # of the reference results
DATASETS = {
    "nations": "Nations",
    "umls": "UMLS",
    "kinship": "Kinship",
    "fb15k": "FB15k",
    "fb15k-237": "FB15k-237",
    "wn18": "WN18",
    "wnrr": "WN18RR",
}


def encode(tensor: torch.Tensor, dtype: torch.dtype) -> str:
    """Little-endian values of the tensor, base64."""
    return base64.b64encode(tensor.to(dtype).contiguous().numpy().tobytes()).decode()


def rounded(metrics: dict[str, float]) -> dict[str, float]:
    return {name: round(float(value), 9) for name, value in metrics.items()}


def export_sets(checkpoint: Path = MODEL, dataset_folder: Path | None = None) -> dict:
    """The predictions of a model for the test queries of its dataset."""
    model = cp4kge.load(checkpoint, kind=cp4kge.Model, dataset_folder=dataset_folder)
    queries = model.queries("test")
    assert queries.answers is not None  # the queries of a split have their answers
    logits = model.logits(queries, known=["train", "valid"])
    logits = logits.half()  # what the page gets: the reference below starts from it too

    calibration = torch.arange(len(queries)) % 2 == 0
    reference = []
    for score_name, score in SCORES.items():
        for alpha in ALPHAS:
            cp = cp4kge.Conformal(score, alpha)
            scores = cp.score(
                logits.float(), queries.relations, queries.directions, queries.answers
            )
            cp.calibrate(scores[calibration])
            metrics = cp.evaluate(scores[~calibration])
            reference.append({"score": score_name, "alpha": alpha} | rounded(metrics))

    return {
        "dataset": model.dataset,
        "model": model.kind,
        "entities": list(model.entities),
        "relations": list(model.relations),
        "anchor": encode(queries.anchors, torch.int16),
        "relation": encode(queries.relations, torch.int16),
        "target": encode(queries.answers, torch.int16),
        "direction": encode(queries.directions, torch.uint8),
        "logits": encode(logits, torch.float16),
        "reference": reference,
    }


def benchmark(results: Path = RESULTS, alpha: float = 0.1) -> dict:
    """The benchmark of prediction sets under marginal calibration, from its results
    (results/conformal/ of commit ff29453): per dataset the number of models, the range of
    their coverage with the Softmax score, and the scores with the smallest sets (the mean
    over the models, as it is shown)."""
    rows = []
    for file in sorted([*results.glob("*-test.csv"), *(results / "libkge").glob("*-test.csv")]):
        rows += [
            row
            for row in csv.DictReader(file.open())
            if row["groups"] == "marginal" and float(row["alpha"]) == alpha
        ]
    datasets = []
    for dataset, name in DATASETS.items():
        mine = [row for row in rows if row["dataset"] == dataset]
        coverage = [float(row["coverage"]) for row in mine if row["score"] == "softmax"]
        shown = {}
        for score in SCORES:
            size = fmean(float(row["size"]) for row in mine if row["score"] == score)
            shown[score] = round(size) if size >= 100 else round(size, 1)
        smallest = min(shown.values())
        datasets.append(
            {
                "dataset": name,
                "models": len({(row["model"], row["seed"]) for row in mine}),
                "coverage": [round(min(coverage), 3), round(max(coverage), 3)],
                "smallest": [score for score, size in shown.items() if size == smallest],
                "size": smallest,
            }
        )
    return {"alpha": alpha, "datasets": datasets}


def stamped(page: str) -> str:
    """The page with ?v=<hash of the file> at the address of every style and script that it
    loads from its own folder."""

    def stamp(match: re.Match) -> str:
        digest = hashlib.sha256((PAGE.parent / match["path"]).read_bytes()).hexdigest()[:8]
        return f'{match["attribute"]}="{match["path"]}?v={digest}"'

    local = r'(?P<attribute>href|src)="(?P<path>[\w./-]+\.(?:css|js))(?:\?v=[0-9a-f]+)?"'
    return re.sub(local, stamp, page)


def write(key: str, value: dict) -> int:
    """demo/data/<key>.js, which registers the value under KGCP_DATA[key]."""
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    file = OUT / f"{key}.js"
    file.write_text(
        "// Written by demo/export.py: do not edit.\n"
        f"(window.KGCP_DATA = window.KGCP_DATA || {{}})[{json.dumps(key)}] = {text};\n"
    )
    return file.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MODEL,
        help="the model to export (default: models/umls-transe/seed1.pt)",
    )
    parser.add_argument(
        "--dataset-folder",
        type=Path,
        help="the folder of UMLS, if it is not where `cp4kge download umls` stores it",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS,
        help="the results of the benchmark, results/conformal/ of commit ff29453 (default: "
        "old/results/conformal); without them, data/benchmark.js is kept as it is",
    )
    parser.add_argument(
        "--stamp",
        action="store_true",
        help="only stamp the addresses in the page, without exporting the data again",
    )
    args = parser.parse_args()
    if not args.stamp:
        OUT.mkdir(parents=True, exist_ok=True)
        folder = args.dataset_folder or cp4kge.data_folder() / "datasets" / "umls"
        sets = export_sets(args.checkpoint, folder)
        key = f"sets-{sets['dataset']}-{sets['model']}"
        size = write(key, sets)
        print(f"{key}: {size / 1024:.0f} KiB, {len(sets['reference'])} reference results")
        if args.results.is_dir():
            size = write("benchmark", benchmark(args.results))
            print(f"benchmark: {size / 1024:.1f} KiB")
        else:
            print(f"benchmark: kept, no results in {args.results}")
    PAGE.write_text(stamped(PAGE.read_text()))
    print(f"{PAGE.relative_to(ROOT)}: addresses stamped")


if __name__ == "__main__":
    main()
