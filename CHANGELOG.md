# Changes

## Unreleased

- A benchmark of all 129 downloadable models on GPUs, with its scripts and results in
  `benchmarks/`, and a page of its settings and results in the documentation.

## 0.1.1

- The code before the rewrite of 0.1.0 is no longer in the repository (it was in `old/`).
  Its last state, with its scripts and results, stays at commit
  [`ff29453`](https://github.com/ZhuYuqicheng/CP4KGE/tree/ff29453).
- The demo page is in `demo/` and says what the release offers.
- NumPy is a dependency. CP4KGE does not use it, but PyTorch printed `Failed to initialize
  NumPy` on import when it was missing, as after `pip install cp4kge` in a new environment.

## 0.1.0

The first release, and the first on PyPI. CP4KGE was rewritten before it: it does
conformal prediction on trained models and needs only PyTorch.

### Coming from the code before the release

Before this release, the code of the repository was installed from a clone and imported
as `kgcp`, a module name that differed from the name of the package. Now the package and
the module are both `cp4kge`, and the interface is new:

| Before (`import kgcp`) | 0.1.0 (`import cp4kge`) |
|---|---|
| `kgcp.LibKGE(file)`, which needed LibKGE installed from a clone | `cp4kge.load(name)`: the checkpoints of LibKGE are read and scored with PyTorch alone |
| `kgcp.PyKEEN(model, dataset)` | No PyKEEN backend: compute the logits with PyKEEN, and pass them to `Conformal.score` |
| `kgcp.nonconformity(model, queries, kgcp.Softmax(), known=...)` | `cp.score(*model.batch("test", known=["train", "valid"]))`, or `cp.score(logits, relations, directions, answers)` |
| `kgcp.SplitConformal(alpha)` | `cp4kge.Conformal(score, alpha)` |
| `kgcp.MondrianConformal(alpha, groups=kgcp.by_relation)` | `cp4kge.Conformal(score, alpha, groups=cp4kge.by_relation)` |
| `kgcp.CondKGCP(alpha, groups=merged, gamma=...)` | `cp4kge.CondKGCP(score, alpha, groups=merged, gamma=...)` |
| `cp.calibrate(cal).predict(test)`, a `PredictionSets` object | `cp.calibrate(cal)`, then `cp.predict(test)`: a tensor [queries, entities] of booleans |
| `kgcp.evaluate(sets, alpha)` | `cp.evaluate(test)`, or `cp4kge.metrics(covered, size, relations, alpha)` |
| `kgcp.residuals(model, triples, kgcp.EntropyResidual())` with `kgcp.SplitConformal` | `cp4kge.UnKGCP(cp4kge.EntropyResidual(), alpha)` and `cp.score(*model.batch("test"))` |
| `kgcp.evaluate_intervals(intervals, alpha)` | `cp.evaluate(test)`, or `cp4kge.interval_metrics(covered, width, relations, alpha)` |
| Models downloaded with the Hugging Face command line into `models/` | `cp4kge download <name>`, into the folder of `cp4kge.data_folder()` |

The score function is now given to the predictor, which scores, calibrates and predicts
in separate steps; prediction needs no answers.

### What it has

- Prediction sets for link prediction: `Conformal` (KGCP; with `groups`, Mondrian conformal
  prediction) and `CondKGCP`, with the scores `Neg`, `MinMax`, `Softmax`, `APS`, `RAPS` and
  `Rank`, and the groupings `marginal`, `by_relation`, `by_direction` and `MergedRelations`.
- Prediction intervals for the confidence of triples of uncertain knowledge graphs:
  `UnKGCP`, with `AbsoluteResidual` and `EntropyResidual`.
- Evaluation of coverage and size, also over random splits (`evaluate_splits`), a batch of
  queries at a time.
- `cp4kge.load` reads 129 downloadable models: DistMult, ComplEx, RESCAL, TransE, RotatE
  and ConvE for link prediction, and UKGE, PASSLEAF and BEUrRE for uncertain knowledge
  graphs.
- The command `cp4kge` lists and downloads the models and their ten datasets.

### What is gone

Training and tuning of models, the vendored LibKGE, the PyKEEN backend, and the notebooks
are not part of the package. The code before the rewrite is in `old/` of the repository,
and its last state is commit
[`ff29453`](https://github.com/ZhuYuqicheng/CP4KGE/tree/ff29453).
