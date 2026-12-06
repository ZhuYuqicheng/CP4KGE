# Contributing

Questions, bug reports and suggestions are welcome as
[issues](https://github.com/ZhuYuqicheng/CP4KGE/issues). For a bug, please give the
version (`cp4kge.__version__`), the versions of Python and PyTorch, and code that shows
it.

## Set up

```bash
git clone https://github.com/ZhuYuqicheng/CP4KGE.git
cd CP4KGE
pip install -e . --group dev --group docs
```

`--group` needs pip 25.1 or newer; the groups are listed in `pyproject.toml`. The
documentation needs Python 3.11 or newer (Sphinx 9): with Python 3.10, leave out
`--group docs`.

## Checks

A change is ready when these pass:

```bash
ruff check && ruff format --check    # style
mypy                                 # types
pytest                               # the tests, and the examples of the documentation
sphinx-build -W docs docs/_build/html   # the documentation, without a warning
```

Tests of downloaded models are skipped until the models are there:
`cp4kge download ppi5k-ukge_logi-seed0 --dataset nations umls kinship` gets the small
ones and one model of an uncertain knowledge graph (33 MB), which are enough for the
examples of all pages on a CPU.

## Conventions

- The package needs only PyTorch. A model is scored with PyTorch alone: no training
  framework is a dependency.
- Every public name has a docstring, from which the API reference is made, and is listed
  in `docs/api.md`.
- The documentation is for users of the library. An example in a page is run by the
  tests, and prints what the page shows.
- A change that users notice gets a line in `CHANGELOG.md`.
