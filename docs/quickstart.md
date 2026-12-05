# Quickstart

From a trained model to prediction sets, in a few lines.

## Get a model

Download a small model: ComplEx trained on Nations, a knowledge graph of 14 countries and
55 relations between them. The model and its dataset take 0.3 MB.

```bash
python scripts/download_models.py nations-complex-seed1
```

{py:func}`cp4kge.load` reads the model and the triples of its dataset:

```python
import cp4kge

model = cp4kge.load("nations-complex-seed1")
print(model)
```

```text
Model(nations-complex-seed1: complex, 14 entities, 55 relations, on cpu)
```

A model answers link prediction **queries**: triples with one end missing, such as
*(netherlands, embassy, ?)*. For a query, it gives every entity a **logit**: a higher
logit means a more plausible answer. CP4KGE turns these logits into a set of entities.

## Calibrate

Choose a nonconformity score and the miscoverage level `alpha`: the sets are to contain
the answer with probability at least `1 - alpha`. Then learn the threshold from queries
whose answers are known and that the model was not trained on, here those of the
validation triples:

```python
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)

cp.calibrate(cp.score(*model.batch("valid", known=["train"])))
print(f"threshold: {cp.thresholds[0]:.4f}")
```

```text
threshold: 0.9294
```

{py:meth}`model.batch <cp4kge.Model.batch>` gives the queries of a split with their
logits, as {py:meth}`cp.score <cp4kge.Conformal.score>` takes them. `known` names the
triples that are known when the queries are asked: an answer that the training triples
already give is not a candidate. See [](guide/models.md).

The threshold is all that calibration keeps. `cp.thresholds` holds one per group of
queries; here there is one group, `0`, of all queries. See [](guide/groups.md) for one
threshold per relation.

## Predict

The prediction set of a query holds the entities whose score is at most the threshold.
Predicting needs no answers. Here are the sets of the first test queries, with the names
of their entities:

```python
queries = model.queries("test")
sets = cp.predict(cp.score(*model.batch(queries, known=["train"])))  # [queries, entities] bool
print(sets.shape)
for i in range(3):
    head, relation = model.entities[queries.anchors[i]], model.relations[queries.relations[i]]
    members = [model.entities[entity] for entity in sets[i].nonzero().flatten()]
    print(f"({head}, {relation}, ?): {members}")
print("answers:", [model.entities[entity] for entity in queries.answers[:3]])
```

```text
torch.Size([402, 14])
(poland, ngoorgs3, ?): ['netherlands', 'uk', 'egypt', 'poland', 'china']
(india, intergovorgs, ?): ['egypt', 'india', 'cuba', 'israel']
(israel, commonbloc1, ?): ['netherlands', 'cuba']
answers: ['ussr', 'israel', 'cuba']
```

The sets differ in size: a query whose candidates the model separates well gets a small
set, a query it is unsure about gets a large one. The first set misses its answer: the
guarantee is that about 90% of the sets contain theirs, not every one.

Calibration queries and new queries are scored in the same way, with the same `known`.
The guarantee needs them to be alike.

## Evaluate

On queries whose answers are known, measure how often the set contains the answer, and
how large the sets are:

```python
metrics = cp.evaluate(cp.score(*model.batch("test", known=["train"])))
print(f"coverage {metrics['coverage']:.3f}, mean set size {metrics['size']:.1f} of 14 entities")
```

```text
coverage 0.891, mean set size 4.3 of 14 entities
```

The coverage is close to the 90% asked for. It is not exactly 90%: it depends on which
queries happened to be in the calibration and in the test part, and Nations has only 402
test queries. [](guide/random-splits.md) shows how to average that out.

## With your own model

CP4KGE needs only logits. If your model is not one that {py:func}`cp4kge.load` reads,
compute its logits yourself, one row per query and one column per entity, and pass them
to {py:meth}`cp.score <cp4kge.Conformal.score>`:

```{code-block} python
cp.calibrate(cp.score(logits, relations, answers=answers))
sets = cp.predict(cp.score(new_logits, new_relations))
```

See [](guide/prediction-sets.md).

## Where to go next

- [](guide/models.md): loading models, queries, and known answers.
- [](guide/scores.md): the six scores, and how to write your own.
- [](guide/prediction-sets.md): the guarantee and the three steps in detail.
- [](guide/groups.md): coverage for the queries of every relation.
- [](guide/evaluation.md): the metrics.
- [](guide/large-graphs.md): many queries and entities, a batch at a time.
- [](guide/datasets-and-models.md): datasets and trained models to download.
