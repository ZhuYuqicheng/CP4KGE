# Nonconformity scores

A nonconformity score says how implausible a candidate answer is: the lower, the more
plausible. A prediction set holds the candidates whose score is at most a threshold, so
the score decides which candidates enter the sets first. CP4KGE has six scores, and any
function of the logits can be one.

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

## Logits and candidates

A score function turns the logits of a model into scores of the same shape. The logits
are a tensor with one row per query and one column per entity; a higher logit means a
more plausible answer.

An entity whose logit is `-inf` is **not a candidate** of its query. Use this for
answers that are already known, such as the other tails of *(head, relation, ?)* in the
training data. An entity that is not a candidate gets the score `+inf`, and enters no
prediction set. The other scores of the query are those of its candidates only: a
probability, for example, is a share of the candidates.

Scores are made by {py:meth}`cp4kge.Conformal.score`. Here is one query with four
entities, of which entity 2 is not a candidate, under each score:

```python
one_query = torch.tensor([[2.0, 0.5, -torch.inf, 1.0]])
relation = torch.tensor([0])

names = ("Neg", "MinMax", "Softmax", "APS", "RAPS", "Rank")
for name in names:
    function = getattr(cp4kge, name)()
    if name in ("APS", "RAPS"):
        function = getattr(cp4kge, name)(randomized=False)
    values = cp4kge.Conformal(function, alpha=0.1).score(one_query, relation).values
    print(f"{name:8s}", [round(value, 3) for value in values[0].tolist()])
```

```text
Neg      [-2.0, -0.5, inf, -1.0]
MinMax   [0.0, 1.0, inf, 0.667]
Softmax  [0.371, 0.86, inf, 0.769]
APS      [0.629, 1.0, inf, 0.86]
RAPS     [0.629, 1.0, inf, 0.86]
Rank     [1.0, 3.0, inf, 2.0]
```

`APS` and `RAPS` are the same here: the penalty of `RAPS` starts at the sixth rank.

Every query needs at least one candidate, and the answer of a query must be one of its
candidates: `score` raises an error otherwise.

## The scores

Below, $f_e$ is the logit of entity $e$ for a query, $C$ are the candidates of the query,
and $r_e$ is the rank of $e$ among them: 1 for the highest logit, and candidates with
equal logits in the order of the entities. The probability of a candidate is the softmax
of the logits over the candidates:

$$p_e = \frac{\exp f_e}{\sum_{c \in C} \exp f_c}$$

`Neg`
: The negative logit, $-f_e$. It compares logits across queries, which is meaningful if
  the model puts the logits of all queries on one scale.

`MinMax`
: One minus the logit, normalized between the lowest and the highest logit of the
  query: $(\max_{c} f_c - f_e) \,/\, (\max_{c} f_c - \min_{c} f_c)$. The best candidate
  scores 0 and the worst scores 1.

`Softmax`
: One minus the probability, $1 - p_e$ (Sadinle et al., 2019).

`APS`
: Adaptive prediction sets (Romano et al., 2020): the probability of the candidates that
  rank above, plus a random share of the candidate's own,
  $\sum_{c:\, r_c < r_e} p_c + u\, p_e$, with $u$ uniform in [0, 1] and drawn once per
  query. `APS(randomized=False)` takes $u = 1$.

`RAPS`
: Regularized adaptive prediction sets (Angelopoulos et al., 2021): the score of APS plus
  a penalty for a low rank, $\lambda \max(0,\, r_e - k_{\text{reg}})$.
  `RAPS(lam=0.01, k_reg=5)` are the defaults, and `randomized` is as for `APS`.

`Rank`
: The rank $r_e$. The sets are then the top $k$ candidates, with one $k$ for all queries
  of a group.

Which score gives the smallest sets depends on the model and the dataset. These are the
mean set sizes at `alpha=0.1`, with one threshold for all queries, for two of the
downloadable models. Every score covers 90% of the answers:

| Score | FB15k-237, RESCAL (14,541 entities) | WN18RR, ComplEx (40,943 entities) |
|---|---:|---:|
| `Softmax` | 240 | 10,911 |
| `MinMax` | 310 | 10,656 |
| `RAPS` | 402 | 19,492 |
| `Rank` | 422 | 19,498 |
| `APS` | 513 | 11,259 |
| `Neg` | 590 | 19,723 |

The sizes are those of 100 random splits of the test queries into a calibration and an
evaluation half; see [](random-splits.md), which is also the way to compare the scores
on your own model.

## Randomized scores

`APS` and `RAPS` draw one random number per query. Give
{py:meth}`cp4kge.Conformal.score` a generator to make them reproducible:

```python
cp = cp4kge.Conformal(cp4kge.APS(), alpha=0.1)
first = cp.score(logits, relations, generator=torch.Generator().manual_seed(0))
again = cp.score(logits, relations, generator=torch.Generator().manual_seed(0))
print(torch.equal(first.values, again.values))
```

```text
True
```

The numbers are drawn on the CPU in the order of the queries, so they are the same on
every device. Scoring the same queries in batches of another size gives each query
another random number.

## Precision

`Softmax`, `APS` and `RAPS` are computed and kept in double precision, whatever the
precision of the logits. Single precision cannot tell $1 - p$ from 1 for a probability
below $3 \cdot 10^{-8}$, which is common among thousands of candidates: their scores
would tie. `Rank` is in single precision, whatever the precision of the logits: it is
exact up to $2^{24}$ candidates, and half precision holds whole numbers exactly only up to
256 (bfloat16) or 2,048 (float16). `Neg` and `MinMax` keep the precision of the logits.

## Your own score

A score function is any callable that takes the logits and an optional generator, and
returns scores of the same shape, lower for more plausible candidates:

```python
class Tempered:
    """One minus the softmax probability at a temperature."""

    def __init__(self, temperature: float):
        self.temperature = temperature

    def __call__(self, logits, generator=None):
        return 1 - (logits.double() / self.temperature).softmax(1)


cp = cp4kge.Conformal(Tempered(2.0), alpha=0.1)
cp.calibrate(cp.score(logits[:1000], relations[:1000], answers=answers[:1000]))
test = cp.score(logits[1000:], relations[1000:], answers=answers[1000:])
print(f"coverage {cp.evaluate(test)['coverage']:.3f}")
```

```text
coverage 0.905
```

The function is called on batches of queries. A logit of `-inf` marks an entity that is
not a candidate: the function must not let it turn the scores of the candidates into
`nan`. What it returns for that entity does not matter, since `score` sets it to `+inf`.
The coverage guarantee holds for any score function; the score decides only how large
the sets are.
