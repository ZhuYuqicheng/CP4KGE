# Changes

## Unreleased

### Fixed

- `Rank` builds its ranks in single precision, whatever the precision of the logits.
  It built them in the precision of the logits, so ranks of float16 and bfloat16 logits
  collided, and in float16 every rank above 65,504 became infinite: the sets were not
  top-k sets. More than 2^24 candidates now raise an error.

## 0.2.0

The first release on PyPI. CP4KGE was rewritten: it does conformal prediction on trained
models and needs only PyTorch.

### Coming from 0.1

Version 0.1 was installed from the repository and imported as `kgcp`. Version 0.2 is
imported as `cp4kge`, and its interface is new:

| 0.1 (`import kgcp`) | 0.2 (`import cp4kge`) |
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
are not part of the package any more. The last state of version 0.1 is the tag `v0.1.0`
of the repository.
