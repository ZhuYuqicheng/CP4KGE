# Trained models

{py:func}`cp4kge.load` reads a downloaded model. A link prediction model then gives the
logits of queries, which is what a conformal predictor of sets starts from. This page is
about these models; for the models of uncertain knowledge graphs, see [](intervals.md).

## Load a model

Download a model with its dataset (see [](datasets-and-models.md)), and load it by its
name:

```bash
python scripts/download_models.py nations-complex-seed1
```

```python
import torch

import cp4kge

model = cp4kge.load("nations-complex-seed1")
print(model)
print(model.kind, model.dataset, model.reciprocal)
```

```text
Model(nations-complex-seed1: complex, 14 entities, 55 relations, on cpu)
complex nations True
```

To compute on a GPU, name the device: `cp4kge.load("wnrr-complex", device="cuda")`.

A model is looked for in the folder of the download scripts: `data/` of the repository
that you installed CP4KGE from, or the folder that the environment variable `CP4KGE_HOME`
names. To use another folder, pass it as `data`. You can also pass the path of a
checkpoint file, and the folder of its dataset as `dataset_folder`:

```{code-block} python
model = cp4kge.load("wnrr-complex", data="/scratch/kge")
model = cp4kge.load("runs/best.pt", dataset_folder="runs/my-dataset")
```

`load` reads every model that CP4KGE supports, and returns a link prediction model
({py:class}`cp4kge.Model`) or a model of an uncertain knowledge graph
({py:class}`cp4kge.UncertainModel`), by the kind of the checkpoint. If your code needs
one of the two, say so with `kind`: a model of the other class is then refused, and a
type checker knows the class of the result.

```{code-block} python
model = cp4kge.load("wnrr-complex", kind=cp4kge.Model)
```

## Which models can be loaded

A link prediction model is a checkpoint of [LibKGE](https://github.com/uma-pi1/kge) of one
of six kinds.
CP4KGE reads and scores it with PyTorch alone: LibKGE does not need to be installed.

| Kind | Name in LibKGE | Downloadable models |
|---|---|---:|
| DistMult | `distmult` | 19 |
| ComplEx | `complex` | 19 |
| RESCAL | `rescal` | 19 |
| TransE | `transe` | 4 |
| RotatE | `rotate` | 4 |
| ConvE | `conve` | 4 |

These are the 69 link prediction models of the download scripts. Each one gives the
validation MRR that its checkpoint recorded when it was trained, to five digits: the
logits are those of LibKGE.

The 60 models of uncertain knowledge graphs (UKGE, PASSLEAF, BEUrRE) predict the
confidence of a triple, not a ranking of entities. {py:func}`cp4kge.load` loads them as
a {py:class}`cp4kge.UncertainModel`, for prediction intervals: see [](intervals.md).

A checkpoint that you trained with LibKGE loads in the same way, if it is of one of these
kinds. For any other model, compute the logits with your own code and pass them to the
predictor: see [](prediction-sets.md).

## What a model holds

A model knows the names of its entities and relations, in the order of their ids, and the
triples of its dataset as ids:

```python
print(model.num_entities, "entities:", model.entities[:4])
print(model.num_relations, "relations:", model.relations[:3])
print({split: tuple(triples.shape) for split, triples in model.triples.items()})
head, relation, tail = model.triples["test"][0].tolist()
print(
    "the first test triple:",
    (model.entities[head], model.relations[relation], model.entities[tail]),
)
```

```text
14 entities: ['netherlands', 'uk', 'egypt', 'usa']
55 relations: ['militaryalliance', 'intergovorgs3', 'relbooktranslations']
{'train': (1592, 3), 'valid': (199, 3), 'test': (201, 3)}
the first test triple: ('poland', 'ngoorgs3', 'ussr')
```

The names are those of the files of the dataset. {py:meth}`~cp4kge.Model.entity_ids` and
{py:meth}`~cp4kge.Model.relation_ids` give the ids of names.

## Queries

A triple gives two queries: a tail query *(head, relation, ?)*, whose answer is the tail,
and a head query *(?, relation, tail)*, whose answer is the head.
{py:meth}`~cp4kge.Model.queries` gives the queries of a split: the tail query of every
triple, then the head query of every triple.

```python
queries = model.queries("test")
print(len(queries), "queries of", len(model.triples["test"]), "triples")
print("directions:", queries.directions[:2].tolist(), "...", queries.directions[-2:].tolist())
```

```text
402 queries of 201 triples
directions: [0, 0] ... [1, 1]
```

A {py:class}`cp4kge.Queries` object holds, for each query, the entity it gives
(`anchors`), its relation, its direction ({py:data}`cp4kge.TAIL` or
{py:data}`cp4kge.HEAD`), and its answer if it is known. Index it like a tensor to take
some of the queries: `queries[:100]`, `queries[queries.directions == cp4kge.TAIL]`, or
`queries[0]` for the first one.

To ask your own queries, make the object from ids:

```python
mine = cp4kge.Queries(
    anchors=model.entity_ids(["netherlands", "china"]),
    relations=model.relation_ids(["embassy", "embassy"]),
    directions=torch.tensor([cp4kge.TAIL, cp4kge.HEAD]),
)
```

These are *(netherlands, embassy, ?)* and *(?, embassy, china)*. Their answers are not
known, so they can be predicted for, but not calibrated on.

## Known answers

A query can have several answers, and some are already known: the training triples may
say in which countries the Netherlands has an embassy. A prediction set is for the
answers that are not known yet, so the known ones are left out of the candidates.

`known` names the splits whose triples are known when the queries are asked. An entity
that these triples give as an answer of a query gets the logit `-inf`, which keeps it out
of every prediction set. The answer of the query itself always stays a candidate.

```python
everything = model.logits(mine, known=[])
unknown = model.logits(mine, known=["train", "valid", "test"])
print(everything.shape)
for i in range(len(mine)):
    left_out = [model.entities[entity] for entity in unknown[i].isneginf().nonzero().flatten()]
    print(f"query {i}: {len(left_out)} known answers left out, such as {left_out[:3]}")
```

```text
torch.Size([2, 14])
query 0: 13 known answers left out, such as ['uk', 'egypt', 'usa']
query 1: 9 known answers left out, such as ['netherlands', 'uk', 'egypt']
```

`known` has no default, because the right choice depends on what you do:

- **To calibrate on validation queries and predict for new queries**, use the same
  `known` for both, such as `["train"]`. Conformal prediction assumes that calibration
  queries and new queries are alike, and that includes which answers are left out.
- **To evaluate over random splits of the test queries**, as in the papers, use
  `["train", "valid"]`: every test query is scored in the same way, and the splits decide
  which of them calibrate.
- **To leave out nothing**, pass an empty list.

## Logits, all at once or in batches

{py:meth}`~cp4kge.Model.logits` gives the logits of queries as a tensor.
{py:meth}`~cp4kge.Model.batch` gives them together with the relations, directions and
answers of the queries, which are the arguments of
{py:meth}`cp.score <cp4kge.Conformal.score>`:

```python
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)
cp.calibrate(cp.score(*model.batch("valid", known=["train"])))

sets = cp.predict(cp.score(*model.batch(mine, known=["train"])))
for i, row in enumerate(sets):
    print(f"query {i}:", [model.entities[entity] for entity in row.nonzero().flatten()])
```

```text
query 0: ['usa', 'poland', 'ussr', 'india', 'china']
query 1: ['netherlands', 'usa', 'israel', 'brazil']
```

Both take a `Queries` object, or the name of a split for all its queries.

The logits of all queries are `queries x entities` numbers, which is too much for a large
knowledge graph. {py:meth}`~cp4kge.Model.batches` gives the same a batch at a time: the
logits of a batch are computed when the batch is asked for, and are not kept.

```python
batches = model.batches("test", known=["train", "valid"], batch_size=128)
print(len(batches), "batches;", "queries in each:", [len(batch[0]) for batch in batches])

metrics = cp4kge.evaluate_splits(cp, batches, splits=100)
print(f"coverage {metrics['coverage']:.3f}, mean set size {metrics['size']:.1f}")
```

```text
4 batches; queries in each: [128, 128, 128, 18]
coverage 0.907, mean set size 3.8
```

The batches are a sequence: `batches[0]` is the first one, and they can be read any
number of times, so {py:func}`cp4kge.evaluate_splits` takes them as they are. [](large-graphs.md) shows how to calibrate, evaluate and predict a
batch at a time, and [](random-splits.md) explains the evaluation over random splits.

## Check a model

To see that a model loaded as it should, compute its link prediction metrics. The usual
filtered ranking leaves out all other known answers of a query, those of the test triples
too:

```python
logits, _, _, answers = model.batch("test", known=["train", "valid", "test"])
ranks = (logits > logits.gather(1, answers[:, None])).sum(1) + 1
print(f"MRR {(1 / ranks).mean():.3f}, Hits@1 {(ranks == 1).float().mean():.3f}")
```

```text
MRR 0.789, Hits@1 0.689
```

## How a checkpoint is read

A checkpoint is a file written by Python's `pickle`, a format that can run code when a
file is opened. CP4KGE reads only what a checkpoint is made of, tensors and plain
containers, and refuses any other file. Opening a checkpoint runs no code of the file.
