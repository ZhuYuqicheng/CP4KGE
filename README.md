# CP4KGE: conformal prediction for knowledge graph embeddings

[![PyPI](https://img.shields.io/pypi/v/cp4kge)](https://pypi.org/project/cp4kge/)
[![Python](https://img.shields.io/pypi/pyversions/cp4kge)](https://pypi.org/project/cp4kge/)
[![CI](https://github.com/ZhuYuqicheng/CP4KGE/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ZhuYuqicheng/CP4KGE/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/cp4kge/badge/?version=latest)](https://cp4kge.readthedocs.io)
[![License: MIT](https://img.shields.io/pypi/l/cp4kge)](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24909213.svg)](https://doi.org/10.5281/zenodo.24909213)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-CP4KGE--models-yellow)](https://huggingface.co/Yuqicheng/CP4KGE-models)
[![Demo](https://img.shields.io/badge/demo-live-brightgreen)](https://zhuyuqicheng.github.io/CP4KGE/)

![CP4KGE: a knowledge graph with a missing link, the ranking of a KGE model cut where the prediction set ends, and the prediction set with its true answer](https://raw.githubusercontent.com/ZhuYuqicheng/CP4KGE/main/docs/cp4kge_cover.png)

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

**Demo:** <https://zhuyuqicheng.github.io/CP4KGE/> explains, in the browser, how
conformal prediction turns the ranking of a trained model into a prediction set, step by
step on the outputs of a real model.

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

See [datasets and models](https://cp4kge.readthedocs.io/en/latest/guide/datasets-and-models.html).

## Documentation

The documentation is at <https://cp4kge.readthedocs.io>:

- [Installation](https://cp4kge.readthedocs.io/en/latest/installation.html) and [Quickstart](https://cp4kge.readthedocs.io/en/latest/quickstart.html)
- User guide: [datasets and models](https://cp4kge.readthedocs.io/en/latest/guide/datasets-and-models.html),
  [trained models](https://cp4kge.readthedocs.io/en/latest/guide/models.html),
  [nonconformity scores](https://cp4kge.readthedocs.io/en/latest/guide/scores.html),
  [prediction sets](https://cp4kge.readthedocs.io/en/latest/guide/prediction-sets.html),
  [groups](https://cp4kge.readthedocs.io/en/latest/guide/groups.html),
  [evaluation](https://cp4kge.readthedocs.io/en/latest/guide/evaluation.html),
  [large knowledge graphs](https://cp4kge.readthedocs.io/en/latest/guide/large-graphs.html),
  [random splits](https://cp4kge.readthedocs.io/en/latest/guide/random-splits.html),
  [prediction intervals](https://cp4kge.readthedocs.io/en/latest/guide/intervals.html)
- [API reference](https://cp4kge.readthedocs.io/en/latest/api.html), [papers](https://cp4kge.readthedocs.io/en/latest/papers.html) and
  [changes](https://cp4kge.readthedocs.io/en/latest/changes.html)

The site is built by Read the Docs from the Markdown files of `docs/` at every change of
`main`; [Installation](https://cp4kge.readthedocs.io/en/latest/installation.html#build-this-documentation)
says how to build it from a clone.

## Citing

If you use CP4KGE, cite it together with the paper of the method you use: see
[papers](https://cp4kge.readthedocs.io/en/latest/papers.html), which has the BibTeX entries, or
[CITATION.cff](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/CITATION.cff).
Every release is archived on Zenodo; the DOI
[10.5281/zenodo.24909213](https://doi.org/10.5281/zenodo.24909213) names all of them.

## Development

See [CONTRIBUTING.md](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/CONTRIBUTING.md).

## License

MIT ([LICENSE](https://github.com/ZhuYuqicheng/CP4KGE/blob/main/LICENSE)). Datasets and downloaded models are not covered
by it: they come from their sources, under their terms, which
[datasets and models](https://cp4kge.readthedocs.io/en/latest/guide/datasets-and-models.html) lists.
