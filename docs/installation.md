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

CP4KGE is not on PyPI yet. Install it from a clone of the repository, which also holds
the scripts that download datasets and models. With `-e`, CP4KGE finds the downloads in
`data/` of the clone:

```bash
git clone https://github.com/ZhuYuqicheng/CP4KGE.git
cd CP4KGE
pip install -e .
```

This installs PyTorch if it is missing. To use a GPU, install the PyTorch build for your
hardware first, as its [installation page](https://pytorch.org/get-started/locally/)
describes.

## Check the installation

```bash
pip install pytest
pytest
```

The tests take a few seconds. Tests that need a GPU are skipped on a machine without one,
and the test that builds this documentation is skipped if Sphinx is not installed.

Tests of downloaded models, and of the examples of the pages that load one, are skipped
until the models are downloaded. The small ones are enough for all of them on a CPU:

```bash
python scripts/download_models.py --dataset nations umls kinship
```

The models of the large benchmarks are checked on a GPU only.

## Build this documentation

The pages are Markdown files in `docs/`. To build the site, install Sphinx with the theme
and the Markdown parser, and run it:

```bash
pip install "sphinx>=9" furo "myst-parser>=5"
sphinx-build -W docs docs/_build/html
```

`-W` makes a warning, such as a broken link, fail the build.
