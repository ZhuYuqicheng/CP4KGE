"""The tables of docs/benchmarks.md, from the results of run.py.

    python benchmarks/summary.py [benchmarks/results] [docs/benchmarks.md]

Replaces what is between the lines `<!-- tables: start -->` and `<!-- tables: end -->` of
the page with tables at alpha 0.1, over the random splits of the test queries (the
`splits` protocol): one table of prediction sets per score function, one of prediction
intervals, and one of the time and memory each model took. A model trained with several
seeds is one row, the mean over its seeds.
"""

from __future__ import annotations

import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.1
START, END = "<!-- tables: start -->", "<!-- tables: end -->"

DATASETS = {
    "fb15k-237": "FB15k-237",
    "wnrr": "WN18RR",
    "fb15k": "FB15k",
    "wn18": "WN18",
    "nations": "Nations",
    "umls": "UMLS",
    "kinship": "Kinship",
    "cn15k": "CN15k",
    "nl27k": "NL27k",
    "ppi5k": "PPI5k",
}
MODELS = {
    "distmult": "DistMult",
    "complex": "ComplEx",
    "rescal": "RESCAL",
    "transe": "TransE",
    "rotate": "RotatE",
    "conve": "ConvE",
    "ukge_logi": "UKGE (logistic)",
    "ukge_rect": "UKGE (rectifier)",
    "passleaf": "PASSLEAF",
    "beurre": "BEUrRE",
}
SCORES = {
    "neg": "Neg",
    "minmax": "MinMax",
    "softmax": "Softmax",
    "aps": "APS",
    "raps": "RAPS",
    "rank": "Rank",
}
SET_METHODS = {
    "marginal": "Marginal",
    "relation": "Per relation",
    "direction": "Per direction",
    "condkgcp": "CondKGCP",
}
RESIDUALS = {"absolute": "AbsoluteResidual", "entropy": "EntropyResidual"}
INTERVAL_METHODS = {"marginal": "marginal", "relation": "per relation"}


def read(file: Path) -> list[dict[str, str]]:
    with open(file, newline="") as f:
        return list(csv.DictReader(f))


def split_name(model: str) -> tuple[str, str, int | None]:
    """(dataset, model, seed or None) of a name such as nations-complex-seed1."""
    found = re.fullmatch(r"(.+)-([a-z_]+?)(?:-seed(\d+))?", model)
    if found is None:
        raise ValueError(model)
    dataset, kind, seed = found.groups()
    return dataset, kind, None if seed is None else int(seed)


def order(key: tuple[str, str]) -> tuple[int, int]:
    return list(DATASETS).index(key[0]), list(MODELS).index(key[1])


def label(key: tuple[str, str], seeds: int) -> str:
    text = f"{DATASETS[key[0]]} {MODELS[key[1]]}"
    return text if seeds == 1 else f"{text} ({seeds} seeds)"


def models(results: Path) -> dict[str, dict[str, str]]:
    """The rows of models.csv, and of the models-<task>.csv of jobs that shared the models."""
    return {row["model"]: row for file in sorted(results.glob("models*.csv")) for row in read(file)}


def grouped(results: Path, kinds: set[str]) -> dict[tuple[str, str], list[str]]:
    """The model names of each (dataset, model), among the models of `kinds`."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in models(results).values():
        if row["kind"] in kinds:
            dataset, kind, _ = split_name(row["model"])
            groups[dataset, kind].append(row["model"])
    return dict(sorted(groups.items(), key=lambda item: order(item[0])))


def mean_metrics(results: Path, names: list[str]) -> dict[tuple[str, str], dict[str, float]]:
    """(score, method) -> metric -> its mean over the models, at ALPHA, of `splits`."""
    values: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for name in names:
        for row in read(results / f"{name}-splits.csv"):
            if float(row["alpha"]) == ALPHA:
                for metric, value in row.items():
                    if metric not in ("score", "method", "alpha"):
                        values[row["score"], row["method"]][metric].append(float(value))
    return {
        key: {metric: statistics.mean(v) for metric, v in metrics.items()}
        for key, metrics in values.items()
    }


def size(value: float) -> str:
    return f"{value:,.1f}" if value < 100 else f"{value:,.0f}"


def table(header: list[str], rows: list[list[str]], right_from: int = 1) -> str:
    align = ["---" if i < right_from else "---:" for i in range(len(header))]
    lines = [header, align, *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def set_tables(results: Path) -> str:
    groups = grouped(results, {"Model"})
    means = {key: mean_metrics(results, names) for key, names in groups.items()}
    header = ["Model"]
    for method in SET_METHODS.values():
        header += [f"{method}: coverage", "size", "CovGap"]
    parts = []
    for score, title in SCORES.items():
        rows = []
        for key, names in groups.items():
            row = [label(key, len(names))]
            for method in SET_METHODS:
                found = means[key][score, method]
                row += [f"{found['coverage']:.3f}", size(found["size"]), f"{found['covgap']:.3f}"]
            rows.append(row)
        parts.append(f"#### {title}\n\n{table(header, rows)}")
    return "\n\n".join(parts)


def interval_table(results: Path) -> str:
    groups = grouped(results, {"UncertainModel"})
    header = ["Model"]
    for residual in RESIDUALS.values():
        for method in INTERVAL_METHODS.values():
            header += [f"{residual}, {method}: coverage", "width", "CovGap"]
    rows = []
    for key, names in groups.items():
        means = mean_metrics(results, names)
        row = [label(key, len(names))]
        for residual in RESIDUALS:
            for method in INTERVAL_METHODS:
                found = means[residual, method]
                row += [
                    f"{found['coverage']:.3f}",
                    f"{found['width']:.3f}",
                    f"{found['covgap']:.3f}",
                ]
        rows.append(row)
    return table(header, rows)


def cost_table(results: Path) -> str:
    rows_of = models(results)
    groups = grouped(results, {"Model", "UncertainModel"})
    rows = []
    for key, names in groups.items():
        found = [rows_of[name] for name in names]
        mrr = [float(row["mrr"]) for row in found if row["mrr"]]
        gpus = sorted({row["gpu"] for row in found})
        rows.append(
            [
                label(key, len(names)),
                f"{statistics.mean(mrr):.3f}" if mrr else "",
                f"{statistics.mean(float(row['seconds']) for row in found):,.0f}",
                f"{max(float(row['peak_gb']) for row in found):.2f}",
                ", ".join(gpus),
            ]
        )
    header = ["Model", "Test MRR", "Seconds", "Peak GPU memory (GB)", "GPU"]
    return table(header, rows, right_from=1)


def tables(results: Path) -> str:
    return "\n\n".join(
        [
            "### Prediction sets",
            "Coverage, mean set size and CovGap at alpha 0.1, for each score function. "
            "The target coverage is 0.9.",
            set_tables(results),
            "### Prediction intervals",
            "UnKGCP on the models of uncertain knowledge graphs: coverage, mean width and "
            "CovGap of the intervals at alpha 0.1. The target coverage is 0.9.",
            interval_table(results),
            "### Time and memory",
            "The filtered test MRR of each link prediction model, the seconds the whole "
            "benchmark of the model took (all scores, methods and levels alpha, both "
            "protocols), and the peak GPU memory that PyTorch allocated. The time depends "
            "on the GPU; for a model with several seeds it is the mean over the seeds, and "
            "the memory the largest.",
            cost_table(results),
        ]
    )


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks" / "results"
    page = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "benchmarks.md"
    text = page.read_text()
    start, end = text.index(START) + len(START), text.index(END)
    page.write_text(text[:start] + "\n\n" + tables(results) + "\n\n" + text[end:])


if __name__ == "__main__":
    main()
