# CP4KGE

Conformal prediction for knowledge graph embeddings.

![CP4KGE: a knowledge graph with a missing link, the ranking of a KGE model cut where the prediction set ends, and the prediction set with its true answer](cp4kge_cover.png)

A knowledge graph embedding (KGE) model answers a link prediction query, such as
*(Marie Curie, born in, ?)*, with a ranking of all entities. A ranking does not say how
many of its top entities to trust. CP4KGE turns the scores of a **trained** model into a
**prediction set**: a set of entities that contains the true answer with a probability
you choose, for example 90%.

The guarantee comes from conformal prediction. It holds for any model, and needs only
some held-out queries whose answers are known to calibrate on. The
[demo](https://zhuyuqicheng.github.io/CP4KGE/) shows it step by step, in the browser, on
the outputs of a real model.

```{code-block} python
import cp4kge

model = cp4kge.load("nations-complex-seed1")  # a downloaded model
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)  # sets that cover 90% of the answers
cp.calibrate(cp.score(*model.batch("valid", known=["train"])))  # held-out queries
sets = cp.predict(cp.score(*model.batch("test", known=["train"])))  # [queries, entities] bool
```

## What it offers

- **Trained models**: 69 downloadable models of six kinds (DistMult, ComplEx, RESCAL,
  TransE, RotatE, ConvE) load in one line, and the logits of any other model work too.
  See [](guide/models.md).
- **Six nonconformity scores**: `Neg`, `MinMax`, `Softmax`, `APS`, `RAPS` and `Rank`, and
  any function of the logits that you write. See [](guide/scores.md).
- **Guarantees for groups of queries**: coverage over all queries, or for the queries of
  every relation, or of every direction; and CondKGCP, for groups of similar relations
  with smaller sets. See [](guide/groups.md).
- **Prediction intervals** for the confidence of triples of uncertain knowledge graphs
  (UnKGCP), with 60 downloadable models of UKGE, PASSLEAF and BEUrRE. See
  [](guide/intervals.md).
- **Evaluation** of coverage and set size, overall and per relation, without building
  the sets. See [](guide/evaluation.md).
- **Low memory**: queries are processed a batch at a time, so a knowledge graph with many
  entities does not need the scores of all candidates at once. See
  [](guide/large-graphs.md) and [](guide/random-splits.md).
- **Datasets and trained models** to download: ten datasets and 129 models. See
  [](guide/datasets-and-models.md).

```{toctree}
:caption: Get started
:maxdepth: 1

installation
quickstart
```

```{toctree}
:caption: User guide
:maxdepth: 1

guide/datasets-and-models
guide/models
guide/scores
guide/prediction-sets
guide/groups
guide/evaluation
guide/large-graphs
guide/random-splits
guide/intervals
```

```{toctree}
:caption: Benchmarks
:maxdepth: 1

benchmarks
```

```{toctree}
:caption: Reference
:maxdepth: 1

api
papers
changes
```
