# LibKGE's published models

The 24 models that LibKGE's authors (University of Mannheim) published for RESCAL, TransE,
DistMult, ComplEx, ConvE and RotatE on FB15k-237, WN18RR, FB15k and WN18: one model per
pair. `kgcp` uses them unchanged. They are not redistributed with this repository or its
Hugging Face models: they are downloaded from LibKGE's server into `models/libkge/`
(3.1 GB, git-ignored). Their configurations, checked against these files, are in
[configs/libkge/](../configs/libkge/) under the same names, and their conformal
prediction results in [results/conformal/libkge/](../results/conformal/libkge/).

This page records where the models come from, how they were trained, how to load them,
and what was checked: the evidence that the files evaluated here are the published ones.

## Source

The models are linked from the "Results and pretrained models" section of
[LibKGE's README](../third_party/libkge/README.md), which also reports their test metrics:

- `https://web.informatik.uni-mannheim.de/pi1/iclr2020-models/<name>.pt`: FB15k-237 and
  WN18RR, except RotatE
- `https://web.informatik.uni-mannheim.de/pi1/libkge-models/<name>.pt`: RotatE, FB15k and
  WN18

To download them:

```bash
B=https://web.informatik.uni-mannheim.de/pi1
for d in fb15k-237 wnrr; do for m in rescal transe distmult complex conve; do
  curl -fL -o models/libkge/$d-$m.pt $B/iclr2020-models/$d-$m.pt
done; done
for n in fb15k-237-rotate wnrr-rotate fb15k-{rescal,transe,distmult,complex,conve,rotate} \
         wn18-{rescal,transe,distmult,complex,conve,rotate}; do
  curl -fL -o models/libkge/$n.pt $B/libkge-models/$n.pt
done
(cd models/libkge && shasum -a 256 -c ../../configs/libkge/sha256sums.txt)
```

The last line compares the files with the SHA-256 checksums of the files evaluated here
([configs/libkge/sha256sums.txt](../configs/libkge/sha256sums.txt)), which were downloaded
on 2026-10-15. On 2026-11-30, all 24 links still served files of the same sizes.

## How they were trained

All 24 come from the hyperparameter search of Ruffinelli, Broscheit and Gemulla, *You CAN
Teach an Old Dog New Tricks! On Training Knowledge Graph Embeddings* (ICLR 2020). Its scripts
and search space are in [kge-iclr20](https://github.com/uma-pi1/kge-iclr20); our
`scripts/tune.py` follows the same protocol.

1. **Quasi-random search.** For each combination of training type (negative sampling,
   1vsAll, KvsAll) and loss, 30 Sobol trials over:
   - reciprocal relations;
   - batch size {128, 256, 512, 1024};
   - Adam or Adagrad, learning rate 3·10⁻⁴ to 1 (log scale);
   - LR-plateau patience 0–10;
   - embedding size {128, 256, 512};
   - initializer (normal, uniform, Xavier normal or uniform) and its scale;
   - no, L1, L2 or L3 regularization, weighted or not, with entity and relation weights
     from 10⁻²⁰ to 0.1 (log scale);
   - entity and relation dropout up to 0.5;
   - label smoothing up to 0.3 (KvsAll);
   - 1–1000 negatives each for head and tail (negative sampling, log scale).
2. **Bayesian optimization.** Ax refines the best combination (folders named `*-bo-best`).
3. **Retraining.** The best configuration is retrained 5 times, with all values fixed and no
   random seed (`random_seed.*: -1`). Each published model is the best validation epoch of
   one of these runs.

**Model selection.** Validation MRR is computed every 5 epochs, **filtered with train, valid
and test triples** (`valid.metric: mean_reciprocal_rank_filtered_with_test`). Training lasts
at most 400 epochs. It stops early after 10 validations without improvement, or if MRR is
below 0.05 at epoch 50.

**Two generations of runs.**

- **ICLR 2020 study**: 10 pairs, FB15k-237 and WN18RR × RESCAL, TransE, DistMult, ComplEx,
  ConvE. Trained with LibKGE 4b2414a (December 2019) and PyTorch 1.3. Their 5 reruns are
  listed in kge-iclr20's `data_dumps/*-best-trials.csv`. For all 10, the published model is
  the best of the 5 on validation.
- **Later LibKGE runs**: 14 pairs, RotatE and everything on FB15k and WN18. LibKGE's README
  says they used the same search. Only the configuration and the model are published. The
  checkpoints' own search settings (5 trials, all values fixed) show the retraining step, but
  not which run was published. They were trained in 2020, with LibKGE versions from after
  March 2020 (PyTorch 1.4) to September 2020 (c683e89, PyTorch 1.6).

In the table below, *validation MRR* is the selection metric at the stored epoch (filtered
with test), and *test MRR* is as reported by LibKGE. "?" means the LibKGE commit was not
recorded.

| Dataset | Model | File | MB | Folder | Training | Reciprocal | LibKGE, PyTorch | Epoch | Validation MRR | Test MRR |
|---|---|---|---|---|---|---|---|---|---|---|
| FB15k-237 | RESCAL | `fb15k-237-rescal.pt` | 70 | iclr2020 | 1vsAll + kl | no | 4b2414a, 1.3.0 | 370 | 0.364 | 0.356 |
| FB15k-237 | TransE | `fb15k-237-transe.pt` | 23 | iclr2020 | NegSamp + kl | yes | 4b2414a, 1.3.0 | 80 | 0.316 | 0.313 |
| FB15k-237 | DistMult | `fb15k-237-distmult.pt` | 31 | iclr2020 | NegSamp + kl | yes | 4b2414a, 1.3.0 | 360 | 0.350 | 0.343 |
| FB15k-237 | ComplEx | `fb15k-237-complex.pt` | 31 | iclr2020 | NegSamp + kl | yes | 4b2414a, 1.3.0 | 345 | 0.355 | 0.348 |
| FB15k-237 | ConvE | `fb15k-237-conve.pt` | 71 | iclr2020 | 1vsAll + kl | yes | 4b2414a, 1.3.0 | 390 | 0.344 | 0.339 |
| FB15k-237 | RotatE | `fb15k-237-rotate.pt` | 31 | libkge | NegSamp + bce | yes | ?, 1.6.0 | 355 | 0.340 | 0.333 |
| WN18RR | RESCAL | `wnrr-rescal.pt` | 68 | iclr2020 | KvsAll + kl | yes | 4b2414a, 1.3.0 | 400 | 0.470 | 0.467 |
| WN18RR | TransE | `wnrr-transe.pt` | 168 | iclr2020 | NegSamp + kl | yes | 4b2414a, 1.3.0 | 350 | 0.226 | 0.228 |
| WN18RR | DistMult | `wnrr-distmult.pt` | 168 | iclr2020 | KvsAll + kl | yes | 4b2414a, 1.3.0 | 165 | 0.455 | 0.452 |
| WN18RR | ComplEx | `wnrr-complex.pt` | 42 | iclr2020 | 1vsAll + kl | no | 4b2414a, 1.3.0 | 285 | 0.477 | 0.475 |
| WN18RR | ConvE | `wnrr-conve.pt` | 430 | iclr2020 | KvsAll + kl | yes | 4b2414a, 1.3.0 | 360 | 0.445 | 0.442 |
| WN18RR | RotatE | `wnrr-rotate.pt` | 84 | libkge | NegSamp + bce | yes | ?, 1.6.0 | 350 | 0.479 | 0.478 |
| FB15k | RESCAL | `fb15k-rescal.pt` | 736 | libkge | 1vsAll + kl | no | c683e89, 1.6.0 | 370 | 0.647 | 0.644 |
| FB15k | TransE | `fb15k-transe.pt` | 73 | libkge | NegSamp + bce | yes | c683e89, 1.6.0 | 395 | 0.683 | 0.676 |
| FB15k | DistMult | `fb15k-distmult.pt` | 109 | libkge | 1vsAll + kl | yes | ?, 1.4.0 | 65 | 0.841 | 0.841 |
| FB15k | ComplEx | `fb15k-complex.pt` | 33 | libkge | 1vsAll + kl | no | ?, 1.4.0 | 55 | 0.835 | 0.838 |
| FB15k | ConvE | `fb15k-conve.pt` | 191 | libkge | KvsAll + bce | yes | ?, 1.4.0 | 400 | 0.820 | 0.825 |
| FB15k | RotatE | `fb15k-rotate.pt` | 34 | libkge | NegSamp + kl | yes | ?, 1.6.0 | 400 | 0.784 | 0.783 |
| WN18 | RESCAL | `wn18-rescal.pt` | 103 | libkge | 1vsAll + kl | yes | 4b2414a, 1.4.0 | 325 | 0.948 | 0.948 |
| WN18 | TransE | `wn18-transe.pt` | 64 | libkge | NegSamp + bce | yes | ?, 1.4.0 | 385 | 0.568 | 0.553 |
| WN18 | DistMult | `wn18-distmult.pt` | 168 | libkge | 1vsAll + kl | yes | ?, 1.4.0 | 105 | 0.940 | 0.941 |
| WN18 | ComplEx | `wn18-complex.pt` | 168 | libkge | KvsAll + kl | yes | ?, 1.4.0 | 170 | 0.950 | 0.951 |
| WN18 | ConvE | `wn18-conve.pt` | 73 | libkge | 1vsAll + kl | yes | ?, 1.4.0 | 250 | 0.947 | 0.947 |
| WN18 | RotatE | `wn18-rotate.pt` | 84 | libkge | NegSamp + kl | yes | ?, 1.6.0 | 365 | 0.946 | 0.946 |

WN18 RESCAL records commit 4b2414a, but it also stores options under names that LibKGE
introduced in June 2020, so it was trained with a later or modified version.

## Using them

These are full training checkpoints: model, optimizer state, validation trace and complete
configuration. They are not packaged models like `models/<dataset>-<model>/seed<N>.pt`. Loading
one needs its dataset (`uv run scripts/download_data.py fb15k-237 wnrr fb15k wn18`), which
holds the entity and relation ids.

LibKGE's `load_checkpoint`, which `kgcp.LibKGE` also uses, unpickles the whole file. To only
read one, torch's restricted loader is enough, because all 24 reference nothing but tensors
and LibKGE's `Config`:

```python
import torch
from kge.config import Config

with torch.serialization.safe_globals([Config]):
    ck = torch.load("models/libkge/fb15k-237-rescal.pt", map_location="cpu", weights_only=True)
ck["config"].get("train.type"), ck["epoch"], ck["valid_trace"][-1]
```

`kgcp.LibKGE` loads all 24 (`kgcp.LibKGE("models/libkge/wnrr-complex.pt")`); it reads a
checkpoint's options into today's configuration and handles the issues below itself.
LibKGE alone loads and evaluates them after two changes to the stored configuration:

- `wn18-rescal.pt` stores `train.loss_reduction: sum`, an option that neither 4b2414a nor
  today's LibKGE has. LibKGE refuses the checkpoint until the key is deleted.
- The checkpoints name the dataset files as LibKGE did in 2019–2020 (e.g. `relation_map.del`,
  or keys like `dataset.relation_map`). Stored values take precedence over the dataset's
  `dataset.yaml`, so keep only `dataset.name`; LibKGE then reads the rest from
  `dataset.yaml`.

```python
import tempfile
from kge.job import EvaluationJob
from kge.model import KgeModel

options = ck["config"].options  # ck loaded as above
options["train"].pop("loss_reduction", None)
options["dataset"] = {"name": options["dataset"]["name"]}
ck["config"].set("job.device", "cuda")
ck["file"], ck["folder"] = "models/libkge/fb15k-237-rescal.pt", None
model = KgeModel.create_from(ck, use_tmp_log_folder=True)
config = model.config
config.folder = tempfile.mkdtemp()
config.set("job.type", "eval")
config.set("eval.split", "test")
trace = EvaluationJob.create(config, model.dataset, model=model).run()
trace["mean_reciprocal_rank_filtered"]  # on test, filtered with train, valid and test
```

On a Mac GPU (MPS), TransE needs `entity_ranking.chunk_size` (4096 works), and RotatE is
very slow: its `abs_complex` takes 2.4 s per evaluation chunk (256 queries × 5,000
entities) on MPS, against 14 ms with `torch.hypot`.
On CUDA, neither problem occurs.

## Evaluation

All 24 were evaluated on 2026-10-15 with our LibKGE (PyTorch 2.14.1) on a Modal T4 GPU, as in
the snippet above, with `eval.batch_size: 256`. The metrics are filtered with train, valid
and test triples, as LibKGE reports them. Evaluating all 24 on test took 7 minutes (9 with
loading), with at most 3.4 GB of GPU memory and 4.8 GB of RAM. On the Mac it would take
about 2 hours, most of it RotatE on MPS.

The results, at full precision and with timings, are in
[results/libkge/](../results/libkge/):

- `test.jsonl`: test split, our LibKGE;
- `test-libkge2020.jsonl`: test split, ranked as LibKGE did in 2019–2020 (see below);
- `valid-libkge2020.jsonl`: validation split, ranked as in 2019–2020.

Test metrics with our LibKGE; LibKGE's README reports the values in parentheses. Bold:
differs by more than 0.0015.

| Dataset | Model | Test triples | MRR | Hits@1 | Hits@3 | Hits@10 | Time (s) |
|---|---|---:|---|---|---|---|---:|
| FB15k-237 | RESCAL | 20,466 | 0.356 (0.356) | 0.263 (0.263) | 0.393 (0.393) | 0.541 (0.541) | 17 |
| FB15k-237 | TransE | 20,466 | 0.313 (0.313) | 0.220 (0.221) | 0.347 (0.347) | 0.497 (0.497) | 15 |
| FB15k-237 | DistMult | 20,466 | 0.343 (0.343) | 0.249 (0.250) | 0.378 (0.378) | 0.531 (0.531) | 10 |
| FB15k-237 | ComplEx | 20,466 | 0.348 (0.348) | 0.253 (0.253) | 0.384 (0.384) | 0.536 (0.536) | 10 |
| FB15k-237 | ConvE | 20,466 | 0.339 (0.339) | 0.248 (0.248) | 0.370 (0.369) | 0.521 (0.521) | 11 |
| FB15k-237 | RotatE | 20,466 | 0.333 (0.333) | 0.240 (0.240) | 0.368 (0.368) | 0.522 (0.522) | 26 |
| WN18RR | RESCAL | 3,134 | 0.467 (0.467) | 0.439 (0.439) | 0.480 (0.480) | 0.517 (0.517) | 11 |
| WN18RR | TransE | 3,134 | 0.228 (0.228) | 0.053 (0.053) | 0.368 (0.368) | 0.520 (0.520) | 10 |
| WN18RR | DistMult | 3,134 | 0.452 (0.452) | 0.414 (0.413) | 0.466 (0.466) | 0.530 (0.530) | 6 |
| WN18RR | ComplEx | 3,134 | 0.475 (0.475) | 0.438 (0.438) | 0.490 (0.490) | 0.547 (0.547) | 6 |
| WN18RR | ConvE | 3,134 | 0.442 (0.442) | 0.411 (0.411) | 0.451 (0.451) | 0.504 (0.504) | 7 |
| WN18RR | RotatE | 3,134 | 0.478 (0.478) | 0.439 (0.439) | 0.494 (0.494) | 0.552 (0.553) | 13 |
| FB15k | RESCAL | 59,071 | 0.644 (0.644) | 0.544 (0.544) | 0.708 (0.708) | 0.824 (0.824) | 31 |
| FB15k | TransE | 59,071 | **0.682 (0.676)** | **0.562 (0.542)** | **0.775 (0.787)** | **0.870 (0.875)** | 41 |
| FB15k | DistMult | 59,071 | 0.841 (0.841) | 0.806 (0.806) | 0.863 (0.863) | 0.903 (0.903) | 19 |
| FB15k | ComplEx | 59,071 | **0.835 (0.838)** | **0.803 (0.807)** | **0.853 (0.856)** | 0.892 (0.893) | 19 |
| FB15k | ConvE | 59,071 | **0.820 (0.825)** | **0.777 (0.781)** | **0.850 (0.855)** | **0.894 (0.896)** | 21 |
| FB15k | RotatE | 59,071 | 0.782 (0.783) | 0.727 (0.727) | 0.820 (0.820) | 0.877 (0.877) | 68 |
| WN18 | RESCAL | 5,000 | 0.948 (0.948) | 0.943 (0.943) | 0.951 (0.951) | 0.956 (0.956) | 14 |
| WN18 | TransE | 5,000 | 0.553 (0.553) | 0.315 (0.315) | 0.764 (0.764) | 0.924 (0.924) | 10 |
| WN18 | DistMult | 5,000 | 0.941 (0.941) | 0.932 (0.932) | 0.948 (0.948) | 0.954 (0.954) | 7 |
| WN18 | ComplEx | 5,000 | 0.951 (0.951) | 0.947 (0.947) | 0.953 (0.953) | 0.958 (0.958) | 7 |
| WN18 | ConvE | 5,000 | 0.947 (0.947) | 0.943 (0.943) | 0.949 (0.949) | 0.953 (0.953) | 7 |
| WN18 | RotatE | 5,000 | 0.946 (0.946) | 0.943 (0.943) | 0.948 (0.948) | 0.953 (0.953) | 18 |

- **21 models reproduce the reported metrics** to within 0.0015 (the largest difference:
  FB15k-237 DistMult, Hits@1 0.2486 against 0.250).
- **FB15k TransE, ComplEx and ConvE differ by up to 0.020** (TransE Hits@1). Their reported
  metrics are not those of the published checkpoints: our evaluation reproduces each
  checkpoint's stored validation MRR, and LibKGE's evaluation changes since 2020 move no
  metric by more than 0.0006 (both below). Most likely the reported metrics come from another
  of the five reruns; which run was published is not recorded for these pairs.
- **Validation MRR.** Evaluated on the validation split, filtered with test and ranked as in
  2019–2020, the MRR equals the one stored in the checkpoint to within 0.000001 for 23
  models. The exception is FB15k TransE, at 0.000005, from the old distance computation
  below. These are the models LibKGE validated, and our LibKGE scores them as LibKGE did
  then.
- **Ranking in 2019–2020.** Two later LibKGE changes affect the metrics:
  - Since September 2021 (PR #224), scores within a tolerance of the true answer's score
    (`entity_ranking.tie_handling`, rtol 1e-4, atol 1e-5) count as ties. Before, only equal
    scores did.
  - Since October 2021 (5127cf2), TransE computes distances without matrix multiplication,
    which is more precise.

  For the 2019–2020 results, the evaluation sets both tolerances to 0 and writes the true
  answers' scores into the score matrix, as LibKGE did then; otherwise, rounding can rank a
  true answer below itself. TransE uses the old `torch.cdist` call. These changes were made on
  the loaded model by the script of this evaluation, which is not part of the repository;
  the vendored LibKGE is unchanged. No test
  metric moves by more than 0.0006.

## What was checked

Checked on 2026-10-15, with the configurations stored in the checkpoints read as above.

- **Published configurations.** For all 24, every key of the published YAML equals the
  configuration stored in the model.
- **[configs/libkge/](../configs/libkge/).** Every value equals the stored configuration.
  Expanded with today's LibKGE defaults, each file also equals the stored configuration on
  every option except the environment (GPU ids, dataset file names, search workers).
  Compared with the published YAMLs, the files:
  - use today's key names;
  - drop `job.device` and the dataset sizes;
  - write out, with the stored values, the options the published files leave at LibKGE's
    defaults: training type, loss, optimizer, initializer, regularizer, validation protocol
    and negative sampling;
  - add `uniform_.b: 1.0` (see below).
- **Weights.** The embedding tables match the dataset sizes, the embedding sizes and the
  reciprocal relations of each configuration.
- **Training type and loss.** Each model's training trace matches its configuration. FB15k
  RESCAL was trained with 1vsAll and KL loss, not "NegSamp-kl" as LibKGE's README labels it.
- **BCE offset.** The offset (`train.loss_arg`, e.g. 10.6 for RotatE on FB15k-237) exists in
  LibKGE since 2020-03-02. The four BCE models with an offset store options added on
  2020-03-11 or later, so the offset was applied.
- **Metrics.** Our LibKGE reproduces every stored validation MRR and the reported test
  metrics of 21 models; three FB15k models were reported with other numbers (see
  [Evaluation](#evaluation)).

### Things to know

- **Regularization weights.** LibKGE 4b2414a added the penalty of reciprocal relation models
  twice. In the 8 reciprocal ICLR models, the stored weights are twice the values the run was
  started with; the run's own search settings, also stored in the checkpoint, hold the
  originals. With the doubled weights, today's LibKGE, which adds the penalty once, applies
  the same penalty.

  For the 11 models with an unweighted penalty, today's penalty was recomputed from these
  configurations and the stored weights. It matches the penalty logged at the stored epoch to
  within 1%, with two exceptions: WN18 DistMult and WN18 RESCAL were trained with twice
  today's penalty. Their weights were not adjusted, so double both `regularize_weight` values
  to reproduce their training.

  Not checked: the 8 weighted penalties (FB15k-237 ComplEx, ConvE and DistMult, WN18RR
  DistMult, FB15k ConvE, RESCAL and TransE, WN18 ComplEx), because that needs the training
  triples. Since 2022, LibKGE also penalizes reciprocal relation embeddings under weighted
  regularization, which these runs did not.
- **Uniform initialization** draws from [a, 1], not [a, −a]. LibKGE derives a missing `a`
  from `b`, but not the other way round, so `b` stays at PyTorch's default of 1. This affects
  8 models; configs/libkge sets `b: 1.0` explicitly. Our `scripts/tune.py` sets `b = −a`.
- **Model selection used test triples**, as validation MRR is filtered with test. Our tuning
  filters with train and valid only (see
  [hyperparameter_tuning.md](hyperparameter_tuning.md)).
