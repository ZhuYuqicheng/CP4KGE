# CP4KGE: conformal prediction for knowledge graph embeddings

![CP4KGE: a knowledge graph with a missing link, the ranking of a KGE model cut where the prediction set ends, and the prediction set with its true answer](https://raw.githubusercontent.com/ZhuYuqicheng/CP4KGE/main/cp4kge_cover.png)

CP4KGE turns the scores of a **trained** knowledge graph embedding (KGE) model into
prediction sets that contain the true answer of a link prediction query with a chosen
probability, for example 90%. Training is not part of it: it starts from trained models.

```python
import cp4kge

model = cp4kge.load("nations-complex-seed1")  # a downloaded model
cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)  # sets that cover 90% of the answers
cp.calibrate(cp.score(*model.batch("valid", known=["train"])))  # held-out queries
sets = cp.predict(cp.score(*model.batch("test", known=["train"])))  # [queries, entities] bool
```

It loads 69 downloadable models of six kinds (DistMult, ComplEx, RESCAL, TransE, RotatE,
ConvE), and it works on the logits of any other model: a tensor with one row per query
and one column per entity. For uncertain knowledge graphs, whose triples have a
confidence, it loads 60 models (UKGE, PASSLEAF, BEUrRE) and gives prediction intervals for
the confidence of a triple.

## Install

CP4KGE needs Python 3.10 or newer and PyTorch 2.0 or newer.

```bash
pip install cp4kge
```

## Get a model

The command `cp4kge` downloads datasets and trained models, ten datasets and 129 models
in all, and checks every file against its checksum:

```bash
cp4kge list                             # what there is, and which are downloaded
cp4kge download nations-complex-seed1   # a model, with its dataset
```

See [datasets and models](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/datasets-and-models.md).

## Documentation

- [Installation](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/installation.md) and [Quickstart](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/quickstart.md)
- User guide: [datasets and models](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/datasets-and-models.md),
  [trained models](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/models.md),
  [nonconformity scores](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/scores.md),
  [prediction sets](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/prediction-sets.md),
  [groups](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/groups.md),
  [evaluation](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/evaluation.md),
  [large knowledge graphs](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/large-graphs.md),
  [random splits](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/random-splits.md),
  [prediction intervals](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/intervals.md)
- [API reference](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/api.md), [papers](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/papers.md) and
  [changes](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/CHANGELOG.md)

The pages are the Markdown files of `docs/`; [Installation](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/installation.md) says
how to build the site.

## Citing

If you use CP4KGE, cite it together with the paper of the method you use: see
[papers](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/papers.md), which has the BibTeX entries, or
[CITATION.cff](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/CITATION.cff).

## Development

See [CONTRIBUTING.md](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/CONTRIBUTING.md).

## License

MIT ([LICENSE](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/LICENSE)). Datasets and downloaded models are not covered
by it: they come from their sources, under their terms, which
[datasets and models](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/docs/guide/datasets-and-models.md) lists.
