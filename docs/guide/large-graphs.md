# Large knowledge graphs

The scores of all candidates of all queries are `queries x entities` numbers. For the
40,932 test queries of FB15k-237 and its 14,541 entities, that is 4.8 GB in double
precision, before any copy. This page shows how to work a batch of queries at a time
instead, so that memory does not grow with the number of queries.

<details>
<summary>The example data of this page</summary>

On this page the batches are slices of a tensor of logits. With a real model, compute
the logits of a batch when it is asked for, so that the logits of all queries never
exist at once: {py:meth}`cp4kge.Model.batches` does that, see
[the last section](#with-a-loaded-model).

```python
import torch

import cp4kge

generator = torch.Generator().manual_seed(0)
num_queries, num_entities, num_relations = 2000, 100, 5
relations = torch.randint(num_relations, (num_queries,), generator=generator)
answers = torch.randint(num_entities, (num_queries,), generator=generator)
logits = torch.randn(num_queries, num_entities, generator=generator)
logits[torch.arange(num_queries), answers] += 3  # the answer tends to get a high logit


def batches(start, stop, size=256):
    """(logits, relations, answers) of the queries from start to stop, a batch at a time."""
    for i in range(start, stop, size):
        rows = slice(i, min(i + size, stop))
        yield logits[rows], relations[rows], answers[rows]
```

</details>

## What takes the memory

Only two things need the scores of all candidates of a query: the size of its set, and
the set itself. Calibration and coverage need one number per query, the score of its
answer.

So the scores of the candidates never have to be kept. Calibrate on the scores of the
answers, then count sizes or build sets batch by batch, and drop each batch.

## Calibrating in batches

With `answers_only=True`, {py:meth}`~cp4kge.Conformal.score` keeps only the score of the
answer of each query, and its rank among the candidates.
{py:meth}`cp4kge.Scores.concat` joins the scores of the batches:

```python
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)

parts = [
    cp.score(batch_logits, batch_relations, answers=batch_answers, answers_only=True)
    for batch_logits, batch_relations, batch_answers in batches(0, 1000)
]
calibration = cp4kge.Scores.concat(parts)
cp.calibrate(calibration)
print(len(calibration), "queries;", "scores of candidates kept:", calibration.values is not None)
```

```text
1000 queries; scores of candidates kept: False
```

Such scores are enough for {py:meth}`~cp4kge.Conformal.calibrate` and
{py:meth}`~cp4kge.Conformal.covers`. {py:meth}`~cp4kge.Conformal.size`,
{py:meth}`~cp4kge.Conformal.predict` and {py:meth}`~cp4kge.Conformal.evaluate` need the
scores of the candidates, and raise an error without them.

## Evaluating in batches

Score a batch of test queries with its candidates, take coverage and size, and let the
batch go. {py:func}`cp4kge.metrics` turns the collected numbers into the metrics:

```python
covered, size = [], []
for batch_logits, batch_relations, batch_answers in batches(1000, 2000):
    scores = cp.score(batch_logits, batch_relations, answers=batch_answers)
    covered.append(cp.covers(scores))
    size.append(cp.size(scores))

metrics = cp4kge.metrics(torch.cat(covered), torch.cat(size), relations[1000:], cp.alpha)
print(f"coverage {metrics['coverage']:.3f}, mean set size {metrics['size']:.1f}")
```

```text
coverage 0.904, mean set size 4.0
```

The result is the same as with all scores kept, for a score that is not randomized. A
randomized score (`APS`, `RAPS`) draws its random numbers in the order of the queries,
so other batches give a query another random number.

## Predicting in batches

The sets of all queries are as large as the scores: one boolean per query and entity.
Build them a batch at a time too, and keep what you need of each, such as the entities
of every set:

```python
entities = []  # of the set of each query
for batch_logits, batch_relations, _ in batches(1000, 2000):
    sets = cp.predict(cp.score(batch_logits, batch_relations))
    entities += [row.nonzero().flatten().tolist() for row in sets]
print(len(entities), "sets; the first:", entities[0])
```

```text
1000 sets; the first: [43, 93]
```

## How much memory and time

The peak memory is that of a few tensors of `batch size x entities` numbers, of 8 bytes
each for `Softmax`, `APS` and `RAPS`. These are measurements on FB15k-237 (40,932 test
queries, 14,541 entities) with a RESCAL model on an NVIDIA RTX 3090: calibrating on half
of the test queries and evaluating on the other half, from the model to the metrics.

| | `Softmax` | `APS` |
|---|---:|---:|
| All scores kept | 12.5 GB | 12.5 GB |
| Batches of 2048 queries | 0.8 GB | 1.2 GB |
| Batches of 512 queries | 0.20 GB | 0.43 GB |
| Batches of 128 queries | 0.07 GB | 0.15 GB |

Working in batches of 512 takes about as long as keeping all scores: 0.3 seconds for
`Softmax` on the GPU, and under 2 seconds on 6 CPU threads, not counting the model.

On a CPU, the memory that the process holds can be two to four times what the tensors
need, because the system keeps freed memory for reuse. On Linux, setting the environment
variable `MALLOC_MMAP_THRESHOLD_=1048576` returns it at once, for some more time.

To measure a predictor over many random splits of the queries in the same low memory, see
[](random-splits.md).

## With a loaded model

{py:meth}`cp4kge.Model.batches` gives the queries of a loaded model a batch at a time.
Each batch is the arguments of {py:meth}`~cp4kge.Conformal.score`, and its logits are
computed when the batch is asked for:

```{code-block} python
model = cp4kge.load("fb15k-237-rescal", device="cuda")
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)

valid = model.batches("valid", known=["train"], batch_size=512)
cp.calibrate(cp4kge.Scores.concat([cp.score(*batch, answers_only=True) for batch in valid]))

covered, size, relations = [], [], []
for batch in model.batches("test", known=["train"], batch_size=512):
    scores = cp.score(*batch)
    covered.append(cp.covers(scores))
    size.append(cp.size(scores))
    relations.append(scores.relations)
metrics = cp4kge.metrics(torch.cat(covered), torch.cat(size), torch.cat(relations), cp.alpha)
```

See [](models.md) for an example that runs.
