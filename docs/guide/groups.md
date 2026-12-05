# Groups

By default, one threshold serves all queries, and the sets cover `1 - alpha` of the
answers on average over all queries. Some groups of queries may then be covered less
often than others. With one threshold **per group**, the guarantee holds within every
group. This is Mondrian conformal prediction (Vovk et al., 2005).

<details>
<summary>The example data of this page</summary>

The model of this example is better at some relations than at others: the answer stands
out most for relation 0, and least for relation 4.

```python
import torch

import cp4kge

generator = torch.Generator().manual_seed(0)
num_queries, num_entities, num_relations = 20000, 100, 5
relations = torch.randint(num_relations, (num_queries,), generator=generator)
directions = torch.randint(2, (num_queries,), generator=generator)
answers = torch.randint(num_entities, (num_queries,), generator=generator)
logits = torch.randn(num_queries, num_entities, generator=generator)
signal = torch.tensor([3.5, 3.0, 2.5, 2.0, 1.5])[relations]
logits[torch.arange(num_queries), answers] += signal


def coverage_per_relation(cp, queries):
    covered = cp.covers(queries)
    return [f"{covered[queries.relations == r].float().mean():.2f}" for r in range(5)]
```

</details>

## Marginal

`groups=cp4kge.marginal`, the default, puts all queries in one group. The coverage is
right overall, and uneven across relations: the relations the model is good at are
covered too often, the others too rarely.

```python
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)
scores = cp.score(logits, relations, directions, answers)
calibration, test = scores[:10000], scores[10000:]

cp.calibrate(calibration)
print("overall:", f"{cp.covers(test).float().mean():.2f}")
print("per relation:", coverage_per_relation(cp, test))
```

```text
overall: 0.90
per relation: ['1.00', '0.99', '0.95', '0.86', '0.71']
```

## Per relation

`groups=cp4kge.by_relation` learns one threshold per relation. Every relation is then
covered about `1 - alpha`:

```python
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1, groups=cp4kge.by_relation)
cp.calibrate(calibration)
print("thresholds:", {relation: round(t, 3) for relation, t in cp.thresholds.items()})
print("per relation:", coverage_per_relation(cp, test))
```

```text
thresholds: {0: 0.947, 1: 0.968, 2: 0.98, 3: 0.988, 4: 0.993}
per relation: ['0.91', '0.91', '0.90', '0.90', '0.90']
```

The relations the model is worse at get a higher threshold, and so larger sets.

## Per direction

A query asks for the tail of a triple, *(head, relation, ?)*, or for its head,
*(?, relation, tail)*. Models are often better in one direction.
`groups=cp4kge.by_direction` learns one threshold per direction. It needs the directions
of the queries, {py:data}`cp4kge.TAIL` or {py:data}`cp4kge.HEAD`, which
{py:meth}`~cp4kge.Conformal.score` takes as its third argument, `directions`:

```python
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1, groups=cp4kge.by_direction)
cp.calibrate(calibration)
print(sorted(cp.thresholds) == [cp4kge.TAIL, cp4kge.HEAD])
```

```text
True
```

## What grouping costs

A group's threshold is learned from the calibration queries of that group only. The
guarantee then holds within the group, but small groups make it expensive:

- A group with fewer calibration queries than a threshold needs (9 for `alpha=0.1`) gets
  an infinite threshold: its sets hold all candidates.
- A group with no calibration queries at all is treated the same way.

On FB15k-237 with the RESCAL model, `Softmax` and `alpha=0.1`, grouping by relation makes
the coverage of the relations much more even, and the sets more than twice as large:

| Groups | Coverage | Mean set size | `covgap` | `ucr` | Coverage of tail / head queries |
|---|---:|---:|---:|---:|---:|
| `marginal` | 0.900 | 240 | 0.100 | 0.41 | 0.921 / 0.879 |
| `by_relation` | 0.904 | 556 | 0.021 | 0.11 | 0.929 / 0.879 |
| `by_direction` | 0.900 | 253 | 0.103 | 0.39 | 0.900 / 0.900 |

`covgap` is the mean gap between the coverage of a relation and `1 - alpha`, and `ucr`
is the share of relations that are covered less than `1 - alpha`; see
[](evaluation.md). The numbers are those of 100 random splits of the test queries.

## Merged relations

Many relations of a knowledge graph have few queries. {py:class}`cp4kge.MergedRelations`
keeps a group for every relation that has at least `min_size` calibration queries, and
lets every other relation join the most similar of them: the relation whose embedding is
nearest in L1 distance. This is the merging step of CondKGCP (Zhu et al., 2025). A rare
relation then shares the threshold of a group that is large enough.

Here only 5 calibration queries of relation 4 are kept. Per relation, its sets hold all
candidates. Merged, it joins relation 3, whose embedding is nearest:

```python
rare = calibration.relations == 4
few = calibration[~rare | (rare.cumsum(0) <= 5)]

cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1, groups=cp4kge.by_relation)
cp.calibrate(few)
print("per relation:", cp.thresholds[4])

embeddings = torch.tensor([[0.0], [1.0], [2.0], [3.0], [3.4]])  # of the 5 relations
merged = cp4kge.MergedRelations(embeddings, min_size=100)
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1, groups=merged)
cp.calibrate(few)
print("group of each relation:", cp.grouping.table.tolist())
print("thresholds:", {group: round(t, 3) for group, t in cp.thresholds.items()})
```

```text
per relation: inf
group of each relation: [0, 1, 2, 3, 3]
thresholds: {0: 0.947, 1: 0.968, 2: 0.98, 3: 0.988}
```

The grouping is learned when the predictor is calibrated: `cp.grouping` is the result, a
{py:class}`cp4kge.RelationGroups`, and new queries get the threshold of the group of
their relation. A relation without any calibration query is merged too. If no relation
has `min_size` calibration queries, all relations share one group.

With a model, the embeddings are those of its relations,
{py:meth}`~cp4kge.Model.relation_embeddings`:

```text
merged = cp4kge.MergedRelations(model.relation_embeddings(), min_size=100)
```

The guarantee of a group is that of its queries together: a merged relation is covered
`1 - alpha` only as far as it resembles the relations it shares a threshold with.

## CondKGCP: merged relations and rank calibration

{py:class}`cp4kge.CondKGCP` (Zhu et al., 2025) is conformal prediction per group of
relations, usually merged relations, with one more rule, which makes the sets smaller
for a small `gamma`: **rank calibration**. Of every group, calibration also learns a number `k`: the
smallest `k` such that the answer ranks beyond `k` in fewer than a fraction `alpha` of
the calibration queries of the group. A set then holds only the candidates that rank
within the `k` of their group *and* score within its threshold:

```python
plain = cp
cp = cp4kge.CondKGCP(cp4kge.Softmax(), alpha=0.1, groups=merged)
cp.calibrate(few)
print("k of each group:", cp.top_k)
for name, predictor in (("merged relations", plain), ("CondKGCP", cp)):
    covered, size = predictor.covers(test).float().mean(), predictor.size(test).float().mean()
    print(f"{name}: coverage {covered:.3f}, mean set size {size:.1f}")
```

```text
k of each group: {0: 2, 1: 6, 2: 12, 3: 25}
merged relations: coverage 0.877, mean set size 13.0
CondKGCP: coverage 0.870, mean set size 12.7
```

The rank of a candidate is the number of candidates that score at most what it scores,
so candidates with equal scores count against each other.

Cutting the sets by rank costs coverage, which the threshold gives back in part: with
`eps` the share of calibration queries of the group whose answer ranks beyond `k`
(`cp.top_k_miscoverage`), the threshold is the conformal quantile at level
`alpha - gamma * eps` and not `alpha`. `gamma`, between 0 and 1, is `0.01` by default:

- `gamma=1` gives back all of it, and the sets can then be larger than without rank
  calibration: the coverage of a group is at least `1 - alpha`, as far
  as `eps` is the share among all queries of the group, and not only among the
  calibration queries.
- A smaller `gamma` gives smaller sets, and a coverage of a group of at least
  `1 - alpha - (1 - gamma) * eps`, under the same condition.

`eps` is learned from the calibration queries of the group, and it is too low for a group
with few of them. Merging relations keeps the groups large.

{py:func}`cp4kge.evaluate_splits` does not evaluate `CondKGCP` yet: calibrate and
evaluate it split by split, with {py:meth}`cp4kge.Scores.split`.

## Your own grouping

A grouping is a function that takes a {py:class}`cp4kge.Scores` object and returns the
group of each query as a tensor of integers. This one gives every relation two groups,
one per direction:

```python
def by_relation_and_direction(queries):
    return queries.relations * 2 + queries.directions


cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1, groups=by_relation_and_direction)
cp.calibrate(calibration)
print(len(cp.thresholds), "groups")
```

```text
10 groups
```

A grouping can also be learned from the calibration queries, as `MergedRelations` is: an
object with a method `fit`, which takes the scores of the calibration queries and returns
the grouping ({py:class}`cp4kge.LearnedGrouping`).
