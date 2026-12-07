"""The benchmark of CP4KGE: conformal prediction on all 129 downloadable models, the 69
link prediction models and the 60 models of uncertain knowledge graphs. See
docs/benchmarks.md for the settings and the results.

Link prediction models, 6 scores x 4 methods x 3 levels alpha:

  methods    marginal, relation (Mondrian per relation), direction (per direction),
             condkgcp: CondKGCP over MergedRelations(min_size=100), gamma=0.01
  splits     100 random splits of the test queries into calibration and evaluation
             halves (cp4kge.evaluate_splits). Answers of train and valid are not
             candidates.
  valid      calibrated on the validation queries, evaluated on all test queries, a batch
             at a time. Answers of train are not candidates.

Models of uncertain knowledge graphs, UnKGCP with 2 residual scores x 2 groupings
(marginal, relation) x 3 levels alpha, on the test triples over 100 random splits
(`splits`) and calibrated on the validation triples (`valid`).

    python benchmarks/run.py benchmarks/results --device cuda [--models wnrr-complex ...]

The models are read from the data folder (`--data`, else that of `cp4kge.data_folder`):
download them first with `cp4kge download`. Writes to OUT, per model,
<name>-<protocol>.csv, and one row per model to models.csv (models-<task>.csv with
--task): its kind, its filtered test MRR and Hits@k (link prediction), the seconds it
took, and the GPU and its peak memory. The seed of the splits of a model is its seed (0
for the models without one).
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import torch

import cp4kge

SCORES = {
    "neg": cp4kge.Neg(),
    "minmax": cp4kge.MinMax(),
    "softmax": cp4kge.Softmax(),
    "aps": cp4kge.APS(),
    "raps": cp4kge.RAPS(),
    "rank": cp4kge.Rank(),
}
GROUPS = {
    "marginal": cp4kge.marginal,
    "relation": cp4kge.by_relation,
    "direction": cp4kge.by_direction,
}
RESIDUALS = {"absolute": cp4kge.AbsoluteResidual(), "entropy": cp4kge.EntropyResidual()}
MIN_SIZE = 100  # of MergedRelations, for CondKGCP


def seed_of(name: str) -> int:
    found = re.search(r"-seed(\d+)$", name)
    return int(found.group(1)) if found else 0


def predictors(model: cp4kge.Model, score, alpha: float):
    for method, groups in GROUPS.items():
        yield method, cp4kge.Conformal(score, alpha, groups)
    merged = cp4kge.MergedRelations(model.relation_embeddings(), min_size=MIN_SIZE)
    yield "condkgcp", cp4kge.CondKGCP(score, alpha, merged)


def link_prediction(model: cp4kge.Model, batch_size: int) -> dict[str, float]:
    """Filtered test metrics as LibKGE computes them: ties share the mean rank."""
    ranks = []
    for logits, _, _, answers in model.batches(
        "test", known=["train", "valid", "test"], batch_size=batch_size
    ):
        true = logits.gather(1, answers[:, None])
        ties = torch.isclose(logits, true, rtol=1e-4, atol=1e-5)
        ranks.append(((logits > true) & ~ties).sum(1) + ties.sum(1) // 2 + 1)
    rank = torch.cat(ranks).double()
    out = {"mrr": (1 / rank).mean().item()}
    for k in (1, 3, 10):
        out[f"hits@{k}"] = (rank <= k).double().mean().item()
    return out


def sets_splits(model, seed: int, args) -> list[dict]:
    batches = model.batches("test", known=["train", "valid"], batch_size=args.batch_size)
    rows = []
    for name, score in SCORES.items():
        for alpha in args.alphas:
            for method, cp in predictors(model, score, alpha):
                found = cp4kge.evaluate_splits(cp, batches, splits=args.splits, seed=seed)
                rows.append({"score": name, "method": method, "alpha": alpha} | found)
    return rows


def sets_valid(model, seed: int, args) -> list[dict]:
    valid = model.batches("valid", known=["train"], batch_size=args.batch_size)
    test = model.batches("test", known=["train"], batch_size=args.batch_size)
    rows = []
    for name, score in SCORES.items():
        for alpha in args.alphas:
            for method, cp in predictors(model, score, alpha):
                generator = torch.Generator().manual_seed(seed)
                cp.calibrate(
                    cp4kge.Scores.concat(
                        [cp.score(*b, generator, answers_only=True) for b in valid]
                    )
                )
                covered, size, relations, directions = [], [], [], []
                for batch in test:
                    scores = cp.score(*batch, generator)
                    covered.append(cp.covers(scores))
                    size.append(cp.size(scores))
                    relations.append(scores.relations)
                    directions.append(scores.directions)
                found = cp4kge.metrics(
                    torch.cat(covered),
                    torch.cat(size),
                    torch.cat(relations),
                    alpha,
                    torch.cat(directions),
                )
                rows.append({"score": name, "method": method, "alpha": alpha} | found)
    return rows


def intervals(model, seed: int, args) -> dict[str, list[dict]]:
    test, valid = model.batch("test"), model.batch("valid")
    out = {"splits": [], "valid": []}
    for name, residual in RESIDUALS.items():
        for alpha in args.alphas:
            for method, groups in (("marginal", cp4kge.marginal), ("relation", cp4kge.by_relation)):
                cp = cp4kge.UnKGCP(residual, alpha, groups)
                found = cp.evaluate_splits(cp.score(*test), splits=args.splits, seed=seed)
                out["splits"].append({"score": name, "method": method, "alpha": alpha} | found)
                cp.calibrate(cp.score(*valid))
                found = cp.evaluate(cp.score(*test))
                out["valid"].append({"score": name, "method": method, "alpha": alpha} | found)
    return out


def write(rows: list[dict], file: Path) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(file, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, help="the data folder of cp4kge download")
    parser.add_argument("--models", nargs="+", help="names; default: all downloaded models")
    parser.add_argument("--task", type=int, help="of --tasks: every tasks-th model, from this one")
    parser.add_argument("--tasks", type=int, default=1)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    parser.add_argument("--splits", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    data = cp4kge.data_folder(args.data)
    names = args.models or sorted(p.stem for p in (data / "models").glob("*.pt"))
    if args.task is not None:
        names = names[args.task :: args.tasks]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = args.out / ("models.csv" if args.task is None else f"models-{args.task}.csv")
    rows = []
    for name in names:
        start = time.perf_counter()
        model = cp4kge.load(name, device=args.device, data=data)
        seed = seed_of(name)
        row = {"model": name, "kind": type(model).__name__}
        if isinstance(model, cp4kge.UncertainModel):
            for protocol, found in intervals(model, seed, args).items():
                write(found, args.out / f"{name}-{protocol}.csv")
        else:
            row |= link_prediction(model, args.batch_size)
            write(sets_splits(model, seed, args), args.out / f"{name}-splits.csv")
            write(sets_valid(model, seed, args), args.out / f"{name}-valid.csv")
        row["seconds"] = round(time.perf_counter() - start, 1)
        if args.device.startswith("cuda"):
            row["gpu"] = torch.cuda.get_device_name(model.device).removeprefix("NVIDIA ")
            row["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            torch.cuda.reset_peak_memory_stats()
        rows.append(row)
        write(rows, summary)
        print(row, flush=True)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
