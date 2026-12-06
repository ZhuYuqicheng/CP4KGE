# CP4KGE: conformal prediction for knowledge graph embeddings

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

**This branch rebuilds the library from scratch, one step at a time.** The previous
version (library, tests, experiments, docs, results, training code) is in [old/](old/),
for reference.

## Install

CP4KGE needs Python 3.10 or newer and PyTorch 2.0 or newer.

```bash
git clone https://github.com/ZhuYuqicheng/CP4KGE.git
cd CP4KGE
pip install -e .
```

## Documentation

The documentation is in [docs/](docs/), as Markdown pages:

- [Installation](docs/installation.md) and [Quickstart](docs/quickstart.md)
- User guide: [datasets and models](docs/guide/datasets-and-models.md),
  [trained models](docs/guide/models.md),
  [nonconformity scores](docs/guide/scores.md),
  [prediction sets](docs/guide/prediction-sets.md), [groups](docs/guide/groups.md),
  [evaluation](docs/guide/evaluation.md),
  [large knowledge graphs](docs/guide/large-graphs.md),
  [random splits](docs/guide/random-splits.md),
  [prediction intervals](docs/guide/intervals.md)
- [API reference](docs/api.md) and [papers](docs/papers.md)

To build the site, see [Installation](docs/installation.md).

## Datasets and models

Two scripts download ten datasets and 129 trained models into `data/`:

```bash
python scripts/download_datasets.py wnrr
python scripts/download_models.py wnrr-complex  # with its dataset
```

See [datasets and models](docs/guide/datasets-and-models.md).

## Development

```bash
pip install pytest ruff mypy
pytest        # the tests, and the examples of the documentation
ruff check    # style
mypy          # types
```

## License

MIT ([LICENSE](LICENSE)). Datasets and downloaded models are not covered by it: they come
from their sources, under their terms.
