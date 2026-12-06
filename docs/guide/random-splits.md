# Random splits

To measure a conformal predictor, some queries with known answers are split at random
into a calibration part and an evaluation part. The metrics of one such split are noisy.
Experiments therefore repeat the split many times and pool the results.
{py:func}`cp4kge.evaluate_splits` does that without keeping the scores of the candidates.

<details>
<summary>The example data of this page</summary>

```python
import torch

import cp4kge

generator = torch.Generator().manual_seed(0)
num_queries, num_entities, num_relations = 2000, 100, 5
relations = torch.randint(num_relations, (num_queries,), generator=generator)
directions = torch.randint(2, (num_queries,), generator=generator)
answers = torch.randint(num_entities, (num_queries,), generator=generator)
logits = torch.randn(num_queries, num_entities, generator=generator)
logits[torch.arange(num_queries), answers] += 3  # the answer tends to get a high logit
```

</details>

## Why many splits

These are the metrics of single random splits of the test queries into two halves, for
two of the downloadable models with `Softmax` and `alpha=0.1`: the mean over 100 splits,
and how much one split deviates from it (its standard deviation).

| Metric | FB15k-237, RESCAL (40,932 queries) | WN18RR, ComplEx (6,268 queries) |
|---|---:|---:|
| Coverage, one threshold | 0.900 ± 0.003 | 0.901 ± 0.008 |
| Mean set size, one threshold | 240 ± 4 | 10,911 ± 423 |
| Mean set size, one threshold per relation | 556 ± 25 | 12,114 ± 317 |
| `cond_size`, one threshold per relation | 1,211 ± 191 | 13,121 ± 870 |

One split can be off by several percent, as much as two methods may differ. The mean of
100 splits is ten times as precise, and the mean of 10 splits about three times.

This matters for comparing methods. To use prediction sets, you calibrate once, on the
calibration queries you have.

## The protocol

{py:func}`cp4kge.evaluate_splits` takes a predictor and the queries a batch at a time.
Each batch is the arguments of {py:meth}`cp4kge.Conformal.score`: logits, relations,
directions (or `None`) and answers. With a loaded model, these are its batches:

```{code-block} python
model = cp4kge.load("fb15k-237-rescal", device="cuda")
batches = model.batches("test", known=["train", "valid"], batch_size=512)
metrics = cp4kge.evaluate_splits(cp, batches, splits=100)
```

With logits of your own, write a function that gives the batches, as on this page:

```python
def batches():
    for i in range(0, num_queries, 256):
        rows = slice(i, i + 256)
        yield logits[rows], relations[rows], directions[rows], answers[rows]


cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1, groups=cp4kge.by_relation)
metrics = cp4kge.evaluate_splits(cp, batches, splits=100)
print(f"coverage {metrics['coverage']:.3f}, mean set size {metrics['size']:.1f}")
```

```text
coverage 0.902, mean set size 4.2
```

For each split, the predictor is calibrated on a random `fraction` of the queries (half
of them by default) and evaluated on the others. The predictor you pass is left as it
is: it need not be calibrated, and what it has learned does not change. A grouping that
is learned, such as {py:class}`cp4kge.MergedRelations`, is learned anew from the
calibration queries of every split. The predictor may be a {py:class}`cp4kge.CondKGCP`.
For prediction intervals, {py:meth}`cp4kge.UnKGCP.evaluate_splits` does the same: see
[](intervals.md).

The batches are **read twice**: first for the score and the rank of the answer of each
query, which give what every split learns (the thresholds, and for `CondKGCP` the `k` of
every group); then for the set sizes, which are counted batch by batch and not kept.
Both readings must give the same batches. The batches of a model and a list of batches
can be read again. A generator can be read only once: pass the function that makes it,
as above, and not the generator it returned.

Memory is that of one batch, and of a few numbers per query and split. For the 100
splits of FB15k-237 with `Softmax` on an NVIDIA RTX 3090, that is 0.5 GB in batches of
512 queries, where keeping and splitting the scores of all candidates takes 16.7 GB; the
100 splits take 2 seconds, with the model.

## Pooled metrics

The metrics are those of all evaluations together (see [](evaluation.md)): a query counts
once for every split that evaluates it. The coverage of a relation is thus its average
over the splits.

The metrics per relation are over the relations with at least `min_queries` distinct
queries, 10 by default. A relation with 4 queries does not count, although it has about
200 rows over 100 splits.

## Reproducibility

The same `seed` gives the same splits and the same metrics:

```python
again = cp4kge.evaluate_splits(cp, batches, splits=100)
other = cp4kge.evaluate_splits(cp, batches, splits=100, seed=1)
print(again == metrics, other == metrics)
```

```text
True False
```

Split `i` is the one that {py:meth}`cp4kge.Scores.split` makes with a generator seeded
with `seed * splits + i`.

A randomized score (`APS`, `RAPS`) draws one random number per query, from the seed too.
The number is the same in every split: the queries are scored once, and split many
times.

## Small data

If the scores of all candidates fit in memory, you can also keep them and split them
yourself with {py:meth}`cp4kge.Scores.split`:

```python
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)
scores = cp.score(logits, relations, directions, answers)
calibration, test = scores.split(0.5, torch.Generator().manual_seed(0))
print(f"coverage {cp.calibrate(calibration).evaluate(test)['coverage']:.3f}")
```

```text
coverage 0.897
```
