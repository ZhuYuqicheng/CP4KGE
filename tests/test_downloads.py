"""The catalogs of what is downloaded, and the command line. Nothing is downloaded from
the network."""

import errno
import io
import re
import ssl
from collections import Counter
from http.client import IncompleteRead
from pathlib import Path

import pytest

import cp4kge
from cp4kge import hub
from cp4kge.cli import main
from cp4kge.hub import DATASETS, MODELS, Archive, Checkpoint, select

SMALL = ("nations", "umls", "kinship")
UNCERTAIN = ("cn15k", "nl27k", "ppi5k")


def family(model: Checkpoint) -> str:
    if model.dataset in SMALL:
        return "small"
    return "uncertain" if model.dataset in UNCERTAIN else "libkge"


def files():
    """(url, size, SHA-256) of every file that is downloaded."""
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


def test_where_downloads_are_stored(tmp_path, monkeypatch):
    monkeypatch.delenv("CP4KGE_HOME", raising=False)
    assert cp4kge.data_folder(tmp_path) == tmp_path
    assert cp4kge.data_folder("~/kge") == Path.home() / "kge"
    assert cp4kge.data_folder() == hub.ROOT / "data"  # the tests run from the repository
    monkeypatch.setattr(hub, "ROOT", tmp_path)  # installed: no repository around the package
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert cp4kge.data_folder() == tmp_path / "cache" / "cp4kge"
    monkeypatch.setenv("CP4KGE_HOME", str(tmp_path / "home"))
    assert cp4kge.data_folder() == tmp_path / "home"


def test_downloads_are_checked_and_leave_nothing_behind(tmp_path, monkeypatch, capsys):
    """A download from a file as the server: the checksum decides, and a failed download
    leaves no part of a file or of a dataset."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"0\tr\t1\n")
    sha256 = "c5c0d0bcfa8b6f9b4fb0bd6a8cf17fa7e6bd3b55d4b3f2ad3a9fb2b4de3dd0f6"  # not its checksum
    file = hub.File(source.as_uri(), source.stat().st_size, sha256, "train.txt")
    dataset = hub.Files("toy", source.as_uri(), (file,))
    monkeypatch.setitem(DATASETS, "toy", dataset)
    with pytest.raises(OSError, match="its SHA-256 is"):
        cp4kge.download("toy", data=tmp_path)
    missing = hub.File((tmp_path / "nothing").as_uri(), 1, sha256, "train.txt")
    monkeypatch.setitem(DATASETS, "toy", hub.Files("toy", "", (missing,)))
    with pytest.raises(ConnectionError, match="could not download"):
        cp4kge.download("toy", data=tmp_path)
    with pytest.raises(SystemExit, match="could not download"):  # one line, no traceback
        main(["download", "toy", "--dir", str(tmp_path)])
    assert not (tmp_path / "datasets").exists() or not list((tmp_path / "datasets").iterdir())
    with pytest.raises(KeyError, match="no model and no dataset"):
        cp4kge.download("nothing", data=tmp_path)

    # what is there is complete, and is not downloaded again
    (tmp_path / "datasets" / "nations").mkdir(parents=True)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "nations-complex-seed1.pt").touch()
    assert (
        cp4kge.download("nations-complex-seed1", data=tmp_path).name == "nations-complex-seed1.pt"
    )
    main(["download", "nations-complex-seed1", "--dir", str(tmp_path)])
    main(["list", "datasets", "--dir", str(tmp_path)])
    printed = capsys.readouterr().out
    assert "model nations-complex-seed1: already in" in printed
    assert "nations" in printed and "downloaded" in printed and "datasets, stored in" in printed
    with pytest.raises(SystemExit):
        main(["download", "--dir", str(tmp_path)])  # nothing named


class _CutOff:
    """A response whose connection is cut off after the first chunk."""

    def __init__(self, error: BaseException):
        self.error, self.calls = error, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size: int) -> bytes:
        self.calls += 1
        if self.calls > 1:
            raise self.error
        return b"0"


@pytest.mark.parametrize(
    "error", [ssl.SSLEOFError("EOF occurred in violation of protocol"), IncompleteRead(b"0", 9)]
)
def test_connection_cut_off(tmp_path, monkeypatch, error):
    """A download cut off on the way fails as one without the network, not as a file that
    cannot be written, and leaves no part of the file."""
    monkeypatch.setattr(hub.urllib.request, "urlopen", lambda url, timeout: _CutOff(error))
    with pytest.raises(ConnectionError, match="could not download"):
        hub.fetch("https://example.org/m.pt", tmp_path / "m.pt", "0" * 64, 10)
    assert list(tmp_path.iterdir()) == []


def test_cannot_write(tmp_path, monkeypatch):
    """A file that cannot be written, such as on a full disk, fails as such, and not as a
    download without the network."""

    class Full(io.BytesIO):
        def write(self, data) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(hub.urllib.request, "urlopen", lambda url, timeout: _CutOff(EOFError()))
    monkeypatch.setattr(hub, "open", lambda file, mode: Full(), raising=False)
    with pytest.raises(OSError, match=r"could not write .*No space left") as error:
        hub.fetch("https://example.org/m.pt", tmp_path / "m.pt", "0" * 64, 10)
    assert not isinstance(error.value, ConnectionError)
