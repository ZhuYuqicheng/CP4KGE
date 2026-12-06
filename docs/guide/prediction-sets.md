# Prediction sets

Conformal prediction has three steps, and CP4KGE keeps them apart: **score** the
candidates of queries, **calibrate** a threshold on queries whose answers are known, and
**predict** the sets of any queries.

<details>
<summary>The example data of this page</summary>

```python
import torch

import cp4kge

generator = torch.Generator().manual_seed(0)
num_queries, num_entities, num_relations = 2000, 100, 5
relations = torch.randint(num_relations, (num_queries,), generator=generator)
answers = torch.randint(num_entities, (num_queries,), generator=generator)
logits = torch.randn(num_queries, num_entities, generator=generator)
logits[torch.arange(num_queries), answers] += 3  # the answer tends to get a high logit
```

</details>

## The guarantee

Let $s(q, e)$ be the nonconformity score of entity $e$ as the answer of query $q$. From
$n$ calibration queries with known answers, split conformal prediction takes the
threshold

$$\hat{t} = \text{the } \lceil (n + 1)(1 - \alpha) \rceil \text{-th smallest score of the calibration answers,}$$

and the prediction set of a query holds its candidates within the threshold:

$$C(q) = \{\, e : s(q, e) \le \hat{t} \,\}$$

For a new query $q$ with answer $y$, the set contains the answer with probability at
least $1 - \alpha$:

$$P\big(y \in C(q)\big) \ge 1 - \alpha$$

This holds for any model and any score, under one assumption: the new query and the
calibration queries are **exchangeable**, as queries drawn at random from the same data
are. If no two scores are equal, the probability is also at most
$1 - \alpha + 1/(n + 1)$.

Two things follow from the assumption:

- **Calibrate on held-out queries.** The triples a model was trained on are not
  exchangeable with new queries: the model scores them better. Use queries of triples
  that were held out from training.
- **The guarantee is an average.** It is a probability over the calibration queries and
  the new query. It does not say that 90% of the queries of every relation are covered:
  for that, see [](groups.md).

## Score

{py:class}`cp4kge.Conformal` takes the score function and `alpha`. Its method
{py:meth}`~cp4kge.Conformal.score` turns the logits of queries into a
{py:class}`cp4kge.Scores` object, which holds the scores with what is known of the
queries: their relations, and their answers and directions if you give them.

```python
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)

calibration = cp.score(logits[:1000], relations[:1000], answers=answers[:1000])
print(len(calibration), "queries;", "scores:", tuple(calibration.values.shape))
```

```text
1000 queries; scores: (1000, 100)
```

The scores are on the device of the logits.

## Calibrate

{py:meth}`~cp4kge.Conformal.calibrate` learns the threshold from scored queries whose
answers are known. The threshold is all it keeps, in `thresholds`, by group of queries.
By default there is one group, `0`, of all queries:

```python
cp.calibrate(calibration)
print({group: round(threshold, 4) for group, threshold in cp.thresholds.items()})
```

```text
{0: 0.9663}
```

A threshold needs enough calibration queries: if $\lceil (n + 1)(1 - \alpha) \rceil$
exceeds $n$, it is infinite, and the sets hold all candidates. That happens below 9
queries for `alpha=0.1`, and below 99 for `alpha=0.01`.

## Predict

{py:meth}`~cp4kge.Conformal.predict` gives the sets of scored queries as a boolean
tensor, `[queries, entities]`. The queries need no answers:

```python
new = cp.score(logits[1000:], relations[1000:])
sets = cp.predict(new)
print(tuple(sets.shape), sets.dtype)
print("the set of the first query:", sets[0].nonzero().flatten().tolist())
```

```text
(1000, 100) torch.bool
the set of the first query: [43, 93]
```

An entity that is not a candidate of a query is in no set. A set can be empty, when no
candidate scores within the threshold; with `Rank` it never is.

## Choosing alpha

A smaller `alpha` asks for more coverage, and gets larger sets:

```python
test = cp.score(logits[1000:], relations[1000:], answers=answers[1000:])
for alpha in (0.2, 0.1, 0.05, 0.01):
    cp = cp4kge.Conformal(cp4kge.Softmax(), alpha).calibrate(calibration)
    metrics = cp.evaluate(test)
    print(f"alpha {alpha}: coverage {metrics['coverage']:.3f}, mean set size {metrics['size']:.1f}")
```

```text
alpha 0.2: coverage 0.797, mean set size 1.8
alpha 0.1: coverage 0.904, mean set size 4.0
alpha 0.05: coverage 0.961, mean set size 8.5
alpha 0.01: coverage 0.996, mean set size 22.8
```

The scores do not depend on `alpha` or on the calibration: the same `Scores` object can
be used with several predictors, as here.
