# Prediction intervals for uncertain knowledge graphs

In an uncertain knowledge graph, every triple has a **confidence** in [0, 1]: how likely
the triple is to hold. A model of such a graph predicts the confidence of a triple.
{py:class}`cp4kge.UnKGCP` (Zhu, Wu et al., 2025) turns the predicted confidence into an
**interval** that contains the true confidence with probability at least `1 - alpha`.

A triple is to an interval what a query is to a prediction set, and its confidence what
the answer is. The predictor has the same three steps as {py:class}`cp4kge.Conformal`:
score, calibrate, predict.

## From a model to intervals

The 60 downloadable models of uncertain knowledge graphs (see
[](datasets-and-models.md)) load like any other model, as a
{py:class}`cp4kge.UncertainModel`:

```python
import cp4kge

model = cp4kge.load("ppi5k-ukge_logi-seed0")
print(model)
predicted, relations, confidences = model.batch("valid")
print(predicted[:3], confidences[:3])
```

```text
UncertainModel(ppi5k-ukge_logi-seed0: ukge, 4999 entities, 7 relations, on cpu)
tensor([0.3467, 0.4199, 0.1766]) tensor([0.3700, 0.4720, 0.1810], dtype=torch.float64)
```

{py:meth}`~cp4kge.UncertainModel.batch` gives the triples of a split as the arguments of
{py:meth}`~cp4kge.UnKGCP.score`: the confidences that the model predicts, the relations
of the triples, and their true confidences. Calibrate on the validation triples, and
predict the intervals of the test triples:

```python
cp = cp4kge.UnKGCP(cp4kge.EntropyResidual(), alpha=0.1)
cp.calibrate(cp.score(predicted, relations, confidences))

predicted, relations, confidences = model.batch("test")
test = cp.score(predicted, relations)  # prediction needs no true confidences
lower, upper = cp.predict(test)
for i in range(3):
    print(
        f"predicted {predicted[i]:.3f}: [{lower[i]:.3f}, {upper[i]:.3f}], true {confidences[i]:.3f}"
    )
```

```text
predicted 0.311: [0.210, 0.412], true 0.311
predicted 0.153: [0.083, 0.223], true 0.169
predicted 0.307: [0.206, 0.407], true 0.311
```

{py:meth}`~cp4kge.UncertainModel.confidence` predicts the confidence of any triples, given
as ids `[m, 3]` (head, relation, tail); {py:meth}`~cp4kge.UncertainModel.entity_ids` and
{py:meth}`~cp4kge.UncertainModel.relation_ids` give the ids of names.

For a model of your own, pass the confidences that it predicts to
{py:meth}`~cp4kge.UnKGCP.score` as a tensor: the predictor needs no more of a model.

{py:func}`cp4kge.load` returns a link prediction model or a model of an uncertain
knowledge graph, by the kind of the checkpoint. With `kind`, it refuses a model of the
other class, and a type checker knows the class of the result:

```python
model = cp4kge.load("ppi5k-ukge_logi-seed0", kind=cp4kge.UncertainModel)
```

## Residual scores

The interval of a triple is `M ± t * s(M)`, cut to [0, 1]: `M` is the predicted
confidence, `t` the threshold that calibration learns, and `s(M)` a scale that the
residual score gives. The threshold is the conformal quantile of `|c - M| / s(M)` over the
calibration triples, with `c` their true confidence.

| Residual score | Scale `s(M)` | Intervals |
|---|---|---|
| {py:class}`cp4kge.AbsoluteResidual` | 1 | all of the same width, `M ± t` |
| {py:class}`cp4kge.EntropyResidual` | the binary entropy of `M` | wider where the model is less certain: near 0.5 |

`EntropyResidual` is the score of UnKGCP. Any object with a method `scale`, which takes
the predicted confidences and returns a positive scale for each, is a residual score.

## Evaluation

Two numbers per triple say how good the intervals are: whether the interval contains the
true confidence, and how wide it is.

```python
test = cp.score(predicted, relations, confidences)
metrics = cp.evaluate(test)
print({name: round(value, 3) for name, value in metrics.items()})
```

```text
{'coverage': 0.903, 'width': 0.188, 'full': 0.0, 'covgap': 0.057, 'ucr': 0.286, 'ucg': 0.057, 'cond_width': 0.186, 'relations': 7}
```

`full` is the share of intervals that are all of [0, 1], and `cond_width` the mean over
the relations of their mean width. `covgap`, `ucr` and `ucg` compare the coverage of each
relation with `1 - alpha`, as for prediction sets: see [](evaluation.md).
{py:meth}`~cp4kge.UnKGCP.covers` and {py:meth}`~cp4kge.UnKGCP.width` give the two numbers
per triple.

{py:meth}`~cp4kge.UnKGCP.evaluate_splits` measures the predictor over random splits of
triples whose confidences are known: it calibrates on a random half and evaluates on the
other, many times, and pools the evaluations.

```python
metrics = cp.evaluate_splits(test, splits=100)
print(f"coverage {metrics['coverage']:.3f}, mean width {metrics['width']:.3f}")
```

```text
coverage 0.900, mean width 0.183
```

## Groups

With `groups`, every group of triples has its own threshold, and the guarantee holds
within every group, as for prediction sets ([](groups.md)).
{py:func}`cp4kge.by_relation` gives a threshold per relation, and
{py:class}`cp4kge.MergedRelations` merges the relations with few calibration triples:

```python
groups = cp4kge.MergedRelations(model.relation_embeddings(), min_size=100)
per_relation = cp4kge.UnKGCP(cp4kge.EntropyResidual(), alpha=0.1, groups=groups)
for name, predictor in (("marginal", cp), ("merged relations", per_relation)):
    metrics = predictor.evaluate_splits(test, splits=100)
    print(f"{name}: coverage {metrics['coverage']:.3f}, covgap {metrics['covgap']:.3f}")
```

```text
marginal: coverage 0.900, covgap 0.057
merged relations: coverage 0.901, covgap 0.001
```
