# Installation

## Requirements

- Python 3.10 or newer.
- [PyTorch](https://pytorch.org/get-started/locally/) 2.0 or newer. CP4KGE needs no other
  package.

The tests pass with Python 3.10 and PyTorch 2.0, and with current versions of both.

CP4KGE computes on the device of the logits you give it. A loaded model computes on the
device that you name in `cp4kge.load`, the CPU by default:

| Device | Status |
|---|---|
| CPU | Tested. |
| NVIDIA GPU (CUDA) | Tested. |
| Apple GPU (MPS) | Not tested yet. An Apple GPU has no double precision, so the scores made of probabilities (`Softmax`, `APS`, `RAPS`) are computed on the CPU. |

## Install

```bash
pip install cp4kge
```

This installs PyTorch if it is missing. To use a GPU, install the PyTorch build for your
hardware first, as its [installation page](https://pytorch.org/get-started/locally/)
describes.

It also installs the command `cp4kge`, which downloads datasets and trained models (see
[](guide/datasets-and-models.md)):

```bash
cp4kge download nations-complex-seed1
```

PyTorch may print `Failed to initialize NumPy` when it is imported without NumPy. CP4KGE
does not use NumPy, and the warning is harmless; `pip install numpy` silences it.

## Install from a clone

To change CP4KGE, or to run its tests, install it from a clone of the repository:

```bash
git clone https://github.com/ZhuYuqicheng/CP4KGE.git
cd CP4KGE
pip install -e . --group dev
```

`--group dev` installs pytest, ruff and mypy; it needs pip 25.1 or newer. From a clone,
downloads are stored in `data/` of the clone.

## Run the tests

```bash
pytest
```

The tests take a few seconds. Tests that need a GPU are skipped on a machine without one,
and the test that builds this documentation is skipped if Sphinx is not installed.

Tests of downloaded models, and of the examples of the pages that load one, are skipped
until the models are downloaded. The small ones and one model of an uncertain knowledge
graph are enough for the examples of all pages, on a CPU (42 MB):

```bash
cp4kge download ppi5k-ukge_logi-seed0 --dataset nations umls kinship
```

The models of the large benchmarks are checked on a GPU only, and each model of an
uncertain knowledge graph once it is downloaded.

## Build this documentation

The site is at <https://cp4kge.readthedocs.io>, which Read the Docs builds at every change
of `main`. The pages are Markdown files in `docs/` of the repository. To build the site
from a clone, install Sphinx with the theme and the Markdown parser, and run it:

```bash
pip install --group docs
sphinx-build -W docs docs/_build/html
```

Sphinx 9 needs Python 3.11 or newer.

`-W` makes a warning, such as a broken link, fail the build.
