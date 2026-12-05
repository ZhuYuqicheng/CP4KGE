"""The catalogs of the download scripts: what they list. Nothing is downloaded."""

import re
from collections import Counter

from download_datasets import DATASETS, Archive
from download_models import MODELS, Model, select

SMALL = ("nations", "umls", "kinship")
UNCERTAIN = ("cn15k", "nl27k", "ppi5k")


def family(model: Model) -> str:
    if model.dataset in SMALL:
        return "small"
    return "uncertain" if model.dataset in UNCERTAIN else "libkge"


def files():
    """(url, size, SHA-256) of every file that the scripts download."""
    for dataset in DATASETS.values():
        parts = [dataset] if isinstance(dataset, Archive) else dataset.files
        yield from ((part.url, part.size, part.sha256) for part in parts)
    yield from ((model.url, model.size, model.sha256) for model in MODELS.values())


def test_what_the_catalogs_list():
    assert list(DATASETS) == ["fb15k-237", "wnrr", "fb15k", "wn18", *SMALL, *UNCERTAIN]
    for catalog in (DATASETS, MODELS):
        assert all(name == entry.name for name, entry in catalog.items())
    # a name that is listed twice would be lost: the numbers of models would not add up
    models = Counter(family(model) for model in MODELS.values())
    assert models == {"libkge": 24, "small": 45, "uncertain": 60}
    assert {model.dataset for model in MODELS.values()} == set(DATASETS)


def test_seeds():
    seeds: dict[str, set] = {"libkge": set(), "small": set(), "uncertain": set()}
    for model in MODELS.values():
        seeds[family(model)].add(model.seed)
    assert seeds == {"libkge": {None}, "small": {1, 2, 3, 4, 5}, "uncertain": {0, 1, 2, 3, 4}}


def test_files_are_distinct_and_checked():
    urls, sizes, checksums = zip(*files(), strict=True)
    assert len(set(urls)) == len(urls)
    assert all(url.startswith("https://") for url in urls)
    assert all(size > 0 for size in sizes)
    assert all(re.fullmatch("[0-9a-f]{64}", checksum) for checksum in checksums)
    assert len(set(checksums)) == len(checksums)  # a checksum copied from another line


def names(models=(), datasets=(), kinds=(), seeds=(), every=False) -> list[str]:
    return [model.name for model in select(models, datasets, kinds, seeds, every)]


def test_select():
    assert names(["wnrr-complex"]) == ["wnrr-complex"]
    assert names(datasets=["nations"], kinds=["rescal"], seeds=[1, 2]) == [
        "nations-rescal-seed1",
        "nations-rescal-seed2",
    ]
    assert len(names(datasets=SMALL)) == 45
    assert len(names(seeds=[5])) == 9  # only the small benchmarks have a seed 5
    assert len(names(seeds=[0])) == 12  # only the uncertain graphs have a seed 0
    assert len(names(kinds=["complex"])) == 4 + 15
    assert names(["wnrr-complex"], ["nations"], ["rescal"], [1]) == [
        "wnrr-complex",
        "nations-rescal-seed1",
    ]
    assert len(names(every=True)) == 129
    assert names(datasets=["wnrr"], seeds=[0]) == []
