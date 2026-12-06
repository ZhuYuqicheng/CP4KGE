# Evaluation

On queries whose answers are known, two numbers per query say how good the prediction
sets are: whether the set contains the answer, and how many entities it holds.

Evaluation is separate from prediction. The two numbers are read off the scores: the
sets are not built to measure them.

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

cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)
scores = cp.score(logits, relations, directions, answers)
calibration, test = scores[:1000], scores[1000:]
cp.calibrate(calibration)
```

</details>

## Coverage and size per query

{py:meth}`~cp4kge.Conformal.covers` says for each query whether its set contains its
answer, and {py:meth}`~cp4kge.Conformal.size` how many entities its set holds:

```python
covered = cp.covers(test)  # [queries] bool
size = cp.size(test)  # [queries] integers
print(covered[:5].tolist(), size[:5].tolist())
```

```text
[True, True, True, True, True] [6, 6, 1, 2, 4]
```

## Metrics

{py:meth}`~cp4kge.Conformal.evaluate` turns the two into metrics:

```python
for name, value in cp.evaluate(test).items():
    print(f"{name:14s} {value:.3f}")
```

```text
coverage       0.902
size           4.051
empty          0.000
singleton      0.037
coverage_tail  0.913
size_tail      3.998
coverage_head  0.891
size_head      4.105
covgap         0.016
ucr            0.200
ucg            0.035
cond_size      4.053
relations      5.000
```

It is short for {py:func}`cp4kge.metrics` on the output of `covers` and `size`:

```python
same = cp4kge.metrics(covered, size, test.relations, cp.alpha, test.directions)
print(same == cp.evaluate(test))
```

```text
True
```

## Definitions

Over all queries:

| Metric | Meaning |
|---|---|
| `coverage` | The share of queries whose set contains the answer. It should be close to `1 - alpha`. |
| `size` | The mean number of entities in a set. Smaller is better, at equal coverage. |
| `empty` | The share of queries whose set is empty. |
| `singleton` | The share of queries whose set holds exactly one entity. |

Per direction, if the directions of the queries are given:

| Metric | Meaning |
|---|---|
| `coverage_tail`, `coverage_head` | The coverage of the tail queries and of the head queries. |
| `size_tail`, `size_head` | The mean set size of the tail queries and of the head queries. |

Per relation. These say how evenly the relations are covered. They are computed over the
relations with at least `min_queries` queries (10 by default), because the coverage of a
relation with a handful of queries is mostly noise:

| Metric | Meaning |
|---|---|
| `covgap` | The mean, over the relations, of the absolute difference between the coverage of the relation and `1 - alpha`. |
| `ucr` | The share of relations whose coverage is below `1 - alpha`. |
| `ucg` | The mean shortfall of these relations: how far below `1 - alpha` their coverage is. 0 if there are none. |
| `cond_size` | The mean, over the relations, of the mean set size of the relation. Unlike `size`, every relation counts the same, however many queries it has. |
| `relations` | The number of relations that were counted. |

## Sets made elsewhere

{py:func}`cp4kge.metrics` does not depend on how the sets were made. It takes two numbers
per query, so it also measures the sets of another method:

```python
top_10 = logits[1000:].topk(10).indices  # the ten highest logits of each query
covered = (top_10 == answers[1000:, None]).any(1)
size = torch.full((1000,), 10)
metrics = cp4kge.metrics(covered, size, relations[1000:], alpha=0.1)
print(f"coverage {metrics['coverage']:.3f}, mean set size {metrics['size']:.1f}")
```

```text
coverage 0.959, mean set size 10.0
```

To evaluate many queries without keeping their scores, see [](large-graphs.md). To
average out the noise of one calibration set, see [](random-splits.md).
