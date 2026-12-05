> **Archived.** This is the README of the repository before the `cp-core` restructuring.
> Paths in it are those of that time: most of what it names is now under `old/`.

# CP4KGE: A Unified Library for Conformal Prediction on Knowledge Graph Embeddings

![CP4KGE: a knowledge graph with a missing link, the ranking of a KGE model cut where the prediction set ends, and the prediction set with its true answer](./cp4kge_cover.png)

CP4KGE (Python module `kgcp`) turns the scores of a trained knowledge graph embedding
(KGE) model into prediction sets that contain the true answer with a chosen probability
(e.g. 90%). For uncertain knowledge graphs, it turns a model's predicted confidence of a
triple into an interval that contains the true confidence with a chosen probability. It
loads models of [LibKGE](https://github.com/uma-pi1/kge) (vendored here, patched for
recent PyTorch and Apple Silicon) and of [PyKEEN](https://github.com/pykeen/pykeen);
other pipelines can plug in their scores.

CP4KGE unifies the conformal prediction methods for KGE models. Each method is a
combination of interchangeable components (six nonconformity scores, four groupings of
the queries and three conformal predictors), and all methods are evaluated under one
protocol:

| Method | Score | Grouping | Predictor | Paper |
|---|---|---|---|---|
| KGCP | any of six | marginal | `SplitConformal` | Zhu et al., [NAACL 2025](https://aclanthology.org/2025.naacl-long.32/) |
| Mondrian CP | any of six | relation | `MondrianConformal` | Vovk et al., *Algorithmic Learning in a Random World*, 2005 |
| CondKGCP | any of six | merged relations | `CondKGCP` | Zhu et al., [Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.215/) |
| UnKGCP | entropy residual | marginal | `SplitConformal` | Zhu, Wu et al., [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.441/) |

## Demo

The [live demo](https://zhuyuqicheng.github.io/CP4KGE/) explains conformal prediction for
knowledge graph embeddings step by step, on the outputs of a real model. In 19 screens it
shows what a ranking leaves open, what probability calibration needs that a knowledge
graph does not have, how calibration and set construction turn a ranking into a
prediction set with a coverage guarantee, and what the library provides. No model runs in
the browser: the page repeats kgcp's calibration in JavaScript on the exported scores of
a TransE model, and can be checked against kgcp. Its source is [docs/demo](docs/demo/):
to run it locally, open `docs/demo/index.html` in a browser (see
[docs/demo/README.md](docs/demo/README.md)).

## Layout

```
src/kgcp/             conformal prediction library
cloud/                hyperparameter tuning on cloud GPUs (Modal)
configs/              training configurations (tuned ones: see docs/)
models/               trained models (downloaded, git-ignored): see "Trained models"
docs/                 conformal prediction and hyperparameter tuning: protocols, results;
                      LibKGE's published models: sources, checks
docs/demo/            the demo page (static; data from scripts/export_demo.py)
notebooks/            Jupyter notebooks: a guide to kgcp and investigations
results/              conformal prediction and tuning results
scripts/              dataset download, hyperparameter tuning, conformal experiments
tests/                tests of kgcp
third_party/libkge/   LibKGE (upstream 9bca31f, with patches below)
  data/<dataset>/     preprocessed datasets (downloaded, git-ignored)
third_party/unkge/    UnKGCP's uncertain-KG models (UKGE, PASSLEAF, BEUrRE) as LibKGE
                      models, converted into models/unkgcp/ (see its README)
runs/                 training outputs (git-ignored)
```

## Install

CP4KGE itself needs only PyTorch. To calibrate the scores of your own models, from any
KGE pipeline (see [scores of another pipeline](#scores-of-another-pipeline)):

```bash
pip install "cp4kge @ git+https://github.com/ZhuYuqicheng/CP4KGE"
```

With the extra `pykeen`, it also installs PyKEEN, for [PyKEEN models](#pykeen-models):

```bash
pip install "cp4kge[pykeen] @ git+https://github.com/ZhuYuqicheng/CP4KGE"
```

To load LibKGE models, such as the [trained models](#trained-models) below, to train
models and to rerun the experiments, clone the repository. With
[uv](https://docs.astral.sh/uv/), this creates `.venv` with the locked dependencies, and
`kgcp`, LibKGE and the uncertain-KG models of `third_party/unkge` installed in editable
mode:

```bash
git clone https://github.com/ZhuYuqicheng/CP4KGE && cd CP4KGE
uv sync
```

LibKGE is not on PyPI, and it reads its datasets from its own folder, so `kgcp.LibKGE`
works from a clone only (without uv:
`pip install -e third_party/libkge -e third_party/unkge -e .`). `uv sync --no-group libkge`
leaves the two packages out.

On Linux x86_64, the locked PyTorch wheel targets CUDA 13. If your GPU driver is
older, point uv at a matching [PyTorch index](https://docs.astral.sh/uv/guides/integration/pytorch/).

## Trained models

The trained models are on Hugging Face:
[Yuqicheng/CP4KGE-models](https://huggingface.co/Yuqicheng/CP4KGE-models).
Download them into `models/`, which is git-ignored:

```bash
# the 5 models (seeds 1–5) of each tuned configuration in "KGE results": DistMult,
# ComplEx and RESCAL on Nations, UMLS and Kinship (31 MB)
uvx --from huggingface_hub hf download Yuqicheng/CP4KGE-models \
    --include "models/*" --exclude "models/unkgcp/*" --local-dir .

# the 60 models of uncertain knowledge graphs (843 MB): UKGE, PASSLEAF and BEUrRE on
# CN15k, NL27k and PPI5k, seeds 0–4, converted in third_party/unkge
uvx --from huggingface_hub hf download Yuqicheng/CP4KGE-models \
    --include "models/unkgcp/*" --local-dir .
```

Keep `--include`: without it, the model card of the Hugging Face repository overwrites
this README. `--include "models/umls-*"` downloads the models of one dataset. For the
tuned models, one folder per pair:

```
models/<dataset>-<model>/
  config.yaml           LibKGE configuration; seed<N>.pt was trained with
                        kge start config.yaml --random_seed.default <N>
  seed1.pt … seed5.pt   LibKGE packaged models: weights, configuration, entity/relation ids
```

The models need their dataset, since they hold the entity and relation ids but not the
triples (`uv run scripts/download_data.py nations umls kinship`). Load one with
`kgcp.LibKGE("models/umls-distmult/seed1.pt")`, or with LibKGE alone:
`KgeModel.create_from(load_checkpoint("models/umls-distmult/seed1.pt"))`.
`uv run pytest` checks that every model reproduces its recorded test metrics.

DistMult and ComplEx were trained on Apple MPS, RESCAL on an NVIDIA T4; retraining
from `config.yaml` on other hardware gives similar, not identical models. To rebuild
`models/` from the tuning runs in `runs/hpo/final/`, using the selection recorded in
`results/hpo/`:

```bash
uv run scripts/tune.py export --models distmult complex rescal
```

### LibKGE's published models

The experiments on FB15k-237, WN18RR, FB15k and WN18 use the 24 models that LibKGE's
authors published: RESCAL, TransE, DistMult, ComplEx, ConvE and RotatE, one model per
dataset. They are not redistributed here: download them from LibKGE's server into
`models/libkge/` (3.1 GB) with the commands in
[docs/libkge_models.md](docs/libkge_models.md), which also check the files against their
SHA-256 checksums. `kgcp.LibKGE("models/libkge/wnrr-complex.pt")` loads them as they are,
with the datasets of `uv run scripts/download_data.py fb15k-237 wnrr fb15k wn18`. The
same page records how the models were trained and what was checked: 21 of the 24
reproduce the test metrics that LibKGE reports to within 0.0015, and all 24 the validation
MRR stored in their checkpoints.

## Conformal prediction

```python
import kgcp

model = kgcp.LibKGE("models/umls-distmult/seed1.pt")  # device: cuda > mps > cpu
kg = model.kg  # splits and ids of the model's dataset

# nonconformity of every candidate answer of the test queries (s, p, ?) and (?, p, o);
# answers known from train and valid are filtered out
queries = kgcp.Queries.from_triples(kg.split("test"))
scores = kgcp.nonconformity(model, queries, kgcp.APS(), known=kg.known("train", "valid"))

# calibrate on half of the test queries, predict sets for the other half
cal, test = scores.split(0.5)
cp = kgcp.MondrianConformal(alpha=0.1, groups=kgcp.by_relation).calibrate(cal)
sets = cp.predict(test)  # sets.mask: [queries, entities] bool
kgcp.evaluate(sets, alpha=0.1)  # coverage, set size, per-relation coverage gaps, ...
```

Scores: `Neg`, `MinMax`, `Softmax`, `APS`, `RAPS`, `Rank` (top-k). Conformal predictors:
`SplitConformal(alpha)` (marginal), `MondrianConformal(alpha, groups)` with a threshold per
group (`by_relation`, `by_direction`, or relations merged by embedding similarity,
`MergedRelations`), and `CondKGCP(alpha, groups, gamma)`, which adds rank calibration:

```python
merged = kgcp.MergedRelations(model.relation_embeddings(), min_size=50)
cp = kgcp.CondKGCP(alpha=0.1, groups=merged, gamma=0.01).calibrate(cal)
```

### PyKEEN models

`kgcp.PyKEEN` wraps a trained PyKEEN model and its dataset; everything else is the same
as for `kgcp.LibKGE`. Nations ships with PyKEEN, so this runs after
`pip install "cp4kge[pykeen] @ ..."` alone, in about a minute on a laptop CPU:

```python
import kgcp
from pykeen.datasets import Nations
from pykeen.pipeline import pipeline

dataset = Nations()
result = pipeline(dataset=dataset, model="DistMult", training_kwargs={"num_epochs": 200})

model = kgcp.PyKEEN(result.model, dataset)
kg = model.kg
queries = kgcp.Queries.from_triples(kg.split("test"))
scores = kgcp.nonconformity(model, queries, kgcp.Softmax(), known=kg.known("train", "valid"))

cal, test = scores.split(0.5)
sets = kgcp.SplitConformal(alpha=0.1).calibrate(cal).predict(test)
kgcp.evaluate(sets, alpha=0.1)  # coverage, set size, per-relation coverage gaps, ...
[kg.entities[e] for e in sets.mask[0].nonzero().flatten()]  # the prediction set of a query
```

`tests/test_pykeen.py` checks that the filtered ranks of these scores give the metrics of
PyKEEN's own evaluator, for head and tail queries, also for models trained with inverse
triples.

### Scores of another pipeline

Another KGE pipeline only needs to provide `[queries, entities]` logits (higher = more
plausible): pass them to `nonconformity` instead of a model, and relation embeddings to
`MergedRelations`. This needs no KGE library, only PyTorch:

```python
import kgcp

# test and train: [m, 3] id triples (head, relation, tail), of E entities and R relations
queries = kgcp.Queries.from_triples(test)  # the tail queries, then the head queries
logits = ...  # [2m, E]: your model's scores of all entities for each of the queries
known = kgcp.KnownAnswers(train, num_entities=E, num_relations=R)
scores = kgcp.nonconformity(logits, queries, kgcp.Softmax(), known=known)

cal, test = scores.split(0.5)
sets = kgcp.SplitConformal(alpha=0.1).calibrate(cal).predict(test)
```

### Results

At α = 0.1, the tuned models give the following mean set sizes with the Softmax score,
calibrated on random halves of the test queries (5 seeds × 100 splits; marginal
calibration). Coverage is 0.90 for every model:

| Dataset | Entities | DistMult | ComplEx | RESCAL |
|---|---|---|---|---|
| Nations | 14 | 3.24 | 3.77 | 5.08 |
| UMLS | 135 | 3.12 | 3.10 | 2.88 |
| Kinship | 104 | 5.34 | 2.64 | 3.37 |

See [docs/conformal_prediction.md](docs/conformal_prediction.md) for the method, the
protocol and all results (per-relation coverage, other scores and α, set size against
model accuracy), reproduced with

```bash
uv run scripts/conformal.py  # the tuned models in models/
```

On the four standard benchmarks, with the
[24 KGE models published by LibKGE's authors](#libkges-published-models),
coverage is 0.90 too. With Softmax, the sets are small on WN18 and FB15k (1.1 to 1.2 and
19 to 46 entities for five of the six models), but large on their harder versions:
3,900 to 21,800 of the 40,943 entities on WN18RR, 240 to 310 of the 14,541 on FB15k-237.
[notebooks/02_benchmarks.ipynb](notebooks/02_benchmarks.ipynb) shows the results
(`results/conformal/libkge/`) and explains the difference.

### Intervals for uncertain knowledge graphs

In an uncertain knowledge graph (CN15k, NL27k, PPI5k), each triple has a confidence in
[0, 1]. With the models of UnKGCP (Zhu, Wu et al.,
[EMNLP 2025](https://aclanthology.org/2025.emnlp-main.441/)), converted to LibKGE in
[third_party/unkge](third_party/unkge/README.md) and downloaded as
[above](#trained-models):

```python
model = kgcp.LibKGE("models/unkgcp/nl27k-beurre/seed0.pt")
test = model.kg.uncertain_triples("test")  # (h, r, t) and confidence c

# nonconformity |c - M| / H(M) of the predicted confidence M (UnKGCP);
# kgcp.AbsoluteResidual() gives |c - M| (plain CP)
residuals = kgcp.residuals(model, test, kgcp.EntropyResidual())
cal, test = residuals.split(0.5)
intervals = kgcp.SplitConformal(alpha=0.1).calibrate(cal).predict(test)
intervals.lower, intervals.upper  # M ± q H(M), within [0, 1]
kgcp.evaluate_intervals(intervals, alpha=0.1)  # coverage, width, per-relation coverage gaps
```

`MondrianConformal` calibrates per relation here too. At α = 0.1, calibrated on random
halves of the test triples (5 seeds × 100 splits), coverage is 0.90 for every model, with
these mean interval widths (CP / UnKGCP):

| Dataset | UKGE | PASSLEAF | BEUrRE |
|---|---|---|---|
| CN15k | 0.845 / 0.917 | 0.861 / 0.926 | 0.864 / 0.893 |
| NL27k | 0.452 / 0.370 | 0.542 / 0.435 | 0.426 / 0.389 |
| PPI5k | 0.184 / 0.183 | 0.202 / 0.198 | 0.249 / 0.257 |

See [docs/prediction_intervals.md](docs/prediction_intervals.md) for the method, the
protocol, per-relation results and the comparison with the paper, reproduced with
`uv run scripts/intervals.py`.

Run the tests with `uv run pytest` (the LibKGE tests need the [trained models](#trained-models)).

## Training KGE models

Download and preprocess datasets (`nations`, `umls`, `kinship`, `fb15k-237`, `wnrr`,
`yago3-10`, `codex-{s,m,l}`, ...; see `scripts/download_data.py`):

```bash
uv run scripts/download_data.py nations
```

Train, then evaluate the best checkpoint on the test split:

```bash
uv run kge start configs/nations-transe.yaml --folder runs/nations-transe
uv run kge test runs/nations-transe
```

Any config key can be overridden on the command line, e.g. a quick debug run on a
small training subset:

```bash
uv run kge start configs/nations-transe.yaml --folder runs/debug \
    --train.split train_sample --train.max_epochs 2 --valid.every 1
```

See the [LibKGE README](third_party/libkge/README.md) for all commands and options.

### Hyperparameter tuning

`scripts/tune.py` tunes a model on a dataset with the protocol of LibKGE's authors
(Ruffinelli et al., ICLR 2020), adapted to small graphs. It runs a Sobol search, then
Bayesian optimization, then reruns the top 3 configurations with 5 seeds. See
[docs/hyperparameter_tuning.md](docs/hyperparameter_tuning.md) for the protocol and
results.

```bash
uv run scripts/tune.py sobol --datasets nations umls kinship --models distmult
```

`--device` (default `cpu`) runs the trials on `cuda` or `mps` instead. To tune on
cloud GPUs, see [cloud/](cloud/).

### Devices

`job.device` defaults to `auto`, which picks `cuda`, then `mps` (Apple Silicon), then
`cpu`. Set it explicitly with `--job.device cpu|cuda|cuda:1|mps`. Checkpoints can be
loaded on any device, e.g. `kge test runs/nations-transe --job.device cpu`.

For tiny datasets such as Nations, the CPU is about as fast as the GPU.

## KGE results

Filtered test metrics of the tuned configurations, mean ± std over 5 seeds (see
[docs/hyperparameter_tuning.md](docs/hyperparameter_tuning.md)). DistMult and ComplEx
were tuned on the Mac GPU (`--device mps`), RESCAL on a Modal T4 GPU:

| Dataset | Model | Config | MRR | Hits@1 | Hits@10 |
|---|---|---|---|---|---|
| Nations | DistMult | `configs/nations-distmult.yaml` | 0.813 ± 0.013 | 0.706 ± 0.018 | 0.997 ± 0.003 |
| UMLS | DistMult | `configs/umls-distmult.yaml` | 0.896 ± 0.016 | 0.825 ± 0.024 | 0.992 ± 0.004 |
| Kinship | DistMult | `configs/kinship-distmult.yaml` | 0.704 ± 0.007 | 0.572 ± 0.011 | 0.949 ± 0.002 |
| Nations | ComplEx | `configs/nations-complex.yaml` | 0.780 ± 0.006 | 0.667 ± 0.013 | 0.994 ± 0.002 |
| UMLS | ComplEx | `configs/umls-complex.yaml` | 0.925 ± 0.014 | 0.875 ± 0.027 | 0.992 ± 0.001 |
| Kinship | ComplEx | `configs/kinship-complex.yaml` | 0.882 ± 0.006 | 0.816 ± 0.010 | 0.986 ± 0.001 |
| Nations | RESCAL | `configs/nations-rescal.yaml` | 0.661 ± 0.007 | 0.468 ± 0.015 | 0.986 ± 0.004 |
| UMLS | RESCAL | `configs/umls-rescal.yaml` | 0.898 ± 0.006 | 0.807 ± 0.012 | 0.997 ± 0.001 |
| Kinship | RESCAL | `configs/kinship-rescal.yaml` | 0.847 ± 0.002 | 0.766 ± 0.003 | 0.977 ± 0.003 |

`configs/nations-transe.yaml` comes from an earlier, small manual sweep, not from this
protocol. It reaches test MRR 0.49 (MPS) and 0.50 (CPU) on Nations, in a single run.

## Changes to LibKGE

LibKGE is vendored without its git history. All changes against upstream 9bca31f are in
[third_party/libkge.patch](third_party/libkge.patch).

- **Devices**: new default `job.device: auto` (cuda > mps > cpu). Hits@k is accumulated
  on the CPU because MPS has no float64.
- **Optional dependencies**: Ax/GraSH hyperparameter search dependencies moved to the
  `libkge[search]` extra and are imported lazily, so training needs only
  torch, numpy, pandas, numba, pyyaml and path. Unused `torchviz`, `pytest-shutil` and
  `argparse` dependencies were removed.
- **Recent PyTorch (2.6+)**: checkpoints are loaded with `weights_only=False`, legacy
  sparse tensor constructors replaced by `torch.sparse_coo_tensor`, deprecated
  `torch.jit.script` dropped from RotatE helpers, and the torch version is stored in
  traces as a string so `trace.yaml` stays readable with `yaml.safe_load`.
- **Python 3.12+**: regex literals are raw strings (no invalid escape warnings).

Training was tested on CPU, Apple MPS and CUDA (an NVIDIA T4 on Modal, see
[cloud/](cloud/)). Not yet verified: the hyperparameter search extras with current Ax
releases.

## License

The code of this repository is released under the [MIT License](LICENSE), as are the
trained models on Hugging Face. Two parts keep the terms of their sources:

- **LibKGE** in `third_party/libkge/` has its own MIT license,
  [third_party/libkge/LICENSE](third_party/libkge/LICENSE), which the license of this
  repository does not replace.
- **Datasets** are not covered by the MIT License. The scripts download them from their
  sources. The demo page holds an excerpt of one of them in `docs/demo/` (names of
  entities and relations, a few training triples and the test queries of UMLS; Kok and
  Domingos, 2007). This excerpt stays under the terms of its source.
