"""The datasets and the trained models that CP4KGE downloads: their catalogs, and checked
downloads.

Two families of datasets, as they were published:

- FB15k-237, WN18RR, FB15k and WN18, and the small benchmarks Nations, UMLS and Kinship,
  from the dataset server of LibKGE (https://github.com/uma-pi1/kge).
- The uncertain knowledge graphs CN15k, NL27k and PPI5k, whose triples have a confidence in
  [0, 1], from the repository of UKGE (https://github.com/stasl0217/UKGE); and the names
  of the entities and relations of CN15k and NL27k from the repository of BEUrRE
  (https://github.com/stasl0217/beurre).

Three families of models:

- The 24 checkpoints that LibKGE's authors published from the study of Ruffinelli,
  Broscheit and Gemulla, "You CAN Teach an Old Dog New Tricks! On Training Knowledge Graph
  Embeddings" (ICLR 2020): RESCAL, TransE, DistMult, ComplEx, ConvE and RotatE on
  FB15k-237, WN18RR, FB15k and WN18, from LibKGE's server. Named <dataset>-<model>.
- The 45 models that were tuned and trained for CP4KGE: DistMult, ComplEx and RESCAL on
  the small benchmarks Nations, UMLS and Kinship, seeds 1 to 5 each, as LibKGE
  checkpoints, from Hugging Face (Yuqicheng/CP4KGE-models). Named
  <dataset>-<model>-seed<N>.
- The 60 models of uncertain knowledge graphs of UnKGCP (Zhu, Wu et al., EMNLP 2025): UKGE
  with logistic and with rectifier output (ukge_logi, ukge_rect), PASSLEAF and BEUrRE on
  CN15k, NL27k and PPI5k, seeds 0 to 4 each, as LibKGE checkpoints, from the same
  repository. Named <dataset>-<model>-seed<N>.

In the folder of the downloads (`data_folder`), a dataset is the folder
datasets/<dataset>/, and a model the file models/<name>.pt:

    train.txt, valid.txt, test.txt   a triple per line, separated by tabs: head, relation,
                                     tail; and its confidence, in an uncertain graph
    and the other files of the source of a dataset (names of the entities, readme, ...)

Every download is checked against its SHA-256, and gets its name once it is complete: a
dataset or a model that is there is complete, and is not downloaded again. This module
needs only Python: `cp4kge download` (see `cp4kge.cli`) is its command line.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "valid", "test")
SERVER = "https://web.informatik.uni-mannheim.de/pi1"  # of LibKGE's authors
# the repositories of UKGE and BEUrRE, at the commits whose files the checksums below are of
UKGE = (
    "https://raw.githubusercontent.com/stasl0217/UKGE/5049b84501657abc44c36dd7d2db5f8519e5ee8f/data"
)
BEURRE = "https://raw.githubusercontent.com/stasl0217/beurre/374b724008d1a215a0c07006528697bc7f6dcad4/data"
# the models on Hugging Face, at the commit whose files the checksums below are of
HUGGING_FACE = (
    "https://huggingface.co/Yuqicheng/CP4KGE-models/resolve/"
    "55abafde08816e4fa8cb72be295d14f74b4e93bc"
)


def data_folder(data: str | os.PathLike | None = None) -> Path:
    """The folder of the downloads, with the datasets in `datasets/` and the models in
    `models/`: `data` if it is given; else the folder that the environment variable
    CP4KGE_HOME names; else `data/` of the repository, if cp4kge runs from a clone of it
    (`pip install -e .`); else `~/.cache/cp4kge` (under XDG_CACHE_HOME, if that is
    set)."""
    home = data or os.environ.get("CP4KGE_HOME")
    if home:
        return Path(home).expanduser()
    try:  # the source folder of cp4kge, not an installed copy
        clone = 'name = "cp4kge"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        clone = False
    if clone:
        return ROOT / "data"
    cache = os.environ.get("XDG_CACHE_HOME")
    return (Path(cache).expanduser() if cache else Path.home() / ".cache") / "cp4kge"


def megabytes(size: int) -> str:
    digits = 2 if size < 1e6 else 1 if size < 1e7 else 0
    return f"{size / 1e6:.{digits}f} MB"


def fetch(url: str, target: Path, sha256: str, size: int) -> None:
    """Downloads `url` to `target`, which gets its name once its SHA-256 is checked: a
    file that is there is complete. What a download that fails leaves is removed."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # a name of its own: two processes that download the same file do not share it
    part = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    digest, done = hashlib.sha256(), 0
    progress = sys.stderr.isatty()  # a line that is rewritten: not in the log of a batch job
    writing = True  # whether an error now is one of the file, not of the network
    try:
        with open(part, "xb") as file:
            writing = False
            with urllib.request.urlopen(url, timeout=60) as response:
                while chunk := response.read(1 << 20):
                    writing = True
                    file.write(chunk)
                    writing = False
                    digest.update(chunk)
                    done += len(chunk)
                    if progress:
                        print(
                            f"\r  {done / size:4.0%} of {megabytes(size)}", end="", file=sys.stderr
                        )
            writing = True  # closing the file writes what is left
    except urllib.error.HTTPError as error:  # the server answers, without the file
        part.unlink(missing_ok=True)
        raise OSError(f"could not download {url}: HTTP {error.code} {error.reason}") from error
    except (OSError, http.client.HTTPException) as error:
        part.unlink(missing_ok=True)
        if writing:  # a full disk, no permission
            raise OSError(f"could not write {part}: {error}") from error
        # no network, a server that does not answer, or a connection cut off on the way
        reason = getattr(error, "reason", None) or error
        raise ConnectionError(
            f"could not download {url}: {reason}. Downloads need the network; on a machine "
            "without it, copy the folder of the downloads from one that has it"
        ) from error
    except BaseException:  # interrupted
        part.unlink(missing_ok=True)
        raise
    finally:
        if progress:
            print("\r" + " " * 30 + "\r", end="", file=sys.stderr)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise OSError(
            f"{url}: its SHA-256 is {digest.hexdigest()}, not {sha256}: the download was "
            "damaged, or the file at its source has changed"
        )
    part.replace(target)


@dataclass(frozen=True)
class Dataset:
    """A dataset: a folder with the files of its splits. A subclass fills the folder from
    its source."""

    name: str
    kind: ClassVar[str] = "dataset"  # in messages

    if TYPE_CHECKING:  # of every subclass, as a field or as a property

        @property
        def size(self) -> int: ...  # the bytes that are downloaded

        @property
        def url(self) -> str: ...  # where the dataset comes from

    def path(self, home: Path) -> Path:
        return home / "datasets" / self.name

    def fill(self, folder: Path) -> None:
        """Downloads the files of the dataset into the folder."""
        raise NotImplementedError

    def download(self, home: Path) -> None:
        """Downloads the dataset into a folder that gets its name once it is complete."""
        folder = self.path(home)
        incomplete = folder.with_name(f"{self.name}.{uuid.uuid4().hex}.part")  # of its own
        incomplete.mkdir(parents=True)
        try:
            self.fill(incomplete)
            missing = [split for split in SPLITS if not (incomplete / f"{split}.txt").is_file()]
            if missing:
                raise OSError(f"dataset {self.name}: no file of the split(s) {', '.join(missing)}")
        except BaseException:
            shutil.rmtree(incomplete, ignore_errors=True)
            raise
        try:
            incomplete.rename(folder)
        except OSError:  # another process has downloaded it in the meantime
            shutil.rmtree(incomplete, ignore_errors=True)
            if not folder.is_dir():
                raise


@dataclass(frozen=True)
class Archive(Dataset):
    """A dataset of LibKGE's server: an archive of its files."""

    size: int  # bytes of the archive
    sha256: str  # of the archive
    split_file: str = "{split}.txt"  # the name of a split's file in the archive

    @property
    def url(self) -> str:
        return f"{SERVER}/kge-datasets/{self.name}.tar.gz"

    def fill(self, folder: Path) -> None:
        archive = folder / f"{self.name}.tar.gz"
        fetch(self.url, archive, self.sha256, self.size)
        split_names = {self.split_file.format(split=split): f"{split}.txt" for split in SPLITS}
        with tarfile.open(archive) as tar:
            for member in tar:
                if member.isfile():  # by its base name: nothing is written outside the folder
                    name = Path(member.name).name
                    target = folder / split_names.get(name, name)
                    source = tar.extractfile(member)
                    assert source is not None  # a file has contents
                    with source, open(target, "wb") as file:
                        shutil.copyfileobj(source, file)
        archive.unlink()


@dataclass(frozen=True)
class File:
    """A file of a dataset at its source, and its name in the dataset's folder."""

    url: str
    size: int  # bytes
    sha256: str
    name: str


@dataclass(frozen=True)
class Files(Dataset):
    """A dataset that is published as single files."""

    url: str  # where its split files are
    files: tuple[File, ...]

    @property
    def size(self) -> int:
        return sum(file.size for file in self.files)

    def fill(self, folder: Path) -> None:
        for file in self.files:
            fetch(file.url, folder / file.name, file.sha256, file.size)


def uncertain(name: str, *files: tuple[str, str, int, str]) -> Files:
    """An uncertain knowledge graph, from its files (repository, name, bytes, SHA-256) in
    the repositories of UKGE and BEUrRE."""
    split_names = {"train.tsv": "train.txt", "val.tsv": "valid.txt", "test.tsv": "test.txt"}
    return Files(
        name,
        f"{UKGE}/{name}",
        tuple(
            File(f"{repository}/{name}/{source}", size, sha256, split_names.get(source, source))
            for repository, source, size, sha256 in files
        ),
    )


# fmt: off
DATASETS: dict[str, Dataset] = {dataset.name: dataset for dataset in [
    Archive("fb15k-237", 3899580, "eb851e61cac226db18ab251f0e52df43dfa8701c1d5f16eb34fb28de968e474c"),
    Archive("wnrr", 1297906, "db1f5ce41e3d753c902f52af4e6e75dfe1890eb67ecacec8eea346013c596aa8"),
    Archive("fb15k", 7865140, "c126562c687fbfbbfb96689a216c820499c05362cbed49ff757ac7a6f8dca583",
            split_file="freebase_mtr100_mte100-{split}.txt"),
    Archive("wn18", 1865923, "4902f98f0cc31bd36b75e724592178b18bec207170bdd42684cbd1777267d024",
            split_file="wordnet-mlj12-{split}.txt"),
    Archive("nations", 8044, "ea8212191bc1054e4d9eacc2dea61b77f2052f9495a8093d90679c9252f37b20"),
    Archive("umls", 35710, "906a215d282d2bb3d363b5a381938770a1b9c908021c7356af68cccbe8ac09ad"),
    Archive("kinship", 42816, "148e727ac2c01bcb08c232fe4271fc82bbc047bb3a531774e30672d9e7f5b81e"),
    uncertain(
        "cn15k",
        (UKGE, "train.tsv", 6222387, "7a25302bb228405cbfccfdc7d2d7d67a4221cd330d15fdaf35e34e52ca235839"),
        (UKGE, "val.tsv", 512465, "a2852dea79f1c6272bc728cb45ba0166e0454e1f45b51c6cc41a5effb7b81fcd"),
        (UKGE, "test.tsv", 585058, "a8c5e6e757b442b4f60ffee590a952ec3596c68663280971276ed0098a430aa3"),
        (UKGE, "test_with_neg.tsv", 733456, "f0e3c1e91b5a3afee9721b78a601f0b58bd1deb2340525d43b713b209637b7ed"),
        (UKGE, "softlogic.tsv", 210798, "a8d4b72c936afee4a43afbb8f10c46a93b314482811d311128e080040e81a8b6"),
        (BEURRE, "concept_id.csv", 230743, "a4cfae9cd858283530a24738f825f0f012b257ecf508455d638fed2e4daa477f"),
        (BEURRE, "relation_id.csv", 542, "dd3a45bb8f3bce506fbc9075bf3af9ec865139078ec410825737987c4ece6da6"),
    ),
    uncertain(
        "nl27k",
        (UKGE, "train.tsv", 15395722, "9d272dd09f2cbb5bd4246b8ad8cce46e904fee8719ebbac9e2c8cba662a10772"),
        (UKGE, "val.tsv", 1264203, "82524b5c7eb8db5eebb8320e9d5888bccdd9b3057459a2c731be00837bd0b401"),
        (UKGE, "test.tsv", 1447979, "7758db4df5df9e474cc4856a5e29333cfa9a3612cc75faf4993c1bfd3a53a330"),
        (UKGE, "test_with_neg.tsv", 577489, "a1dac48d30eddfa9cbf576f47c7ef3eea6fcc57eccdfd91da48669f2a3bf4fb9"),
        (UKGE, "softlogic.tsv", 2887254, "6c82113f75fcdda52a2431a8e0bfbabb9e9e966b66c8c5c36fb5f398033e9136"),
        (BEURRE, "entity_id.csv", 1003485, "02bb4edcfc0d4da95c8436af2e36959e851ae6ce50f65e116da8e71a3d337b74"),
        (BEURRE, "relation_id.csv", 15103, "583536dd0c7f0569ce099158cdb5739c011d6565d2ce0e919455f3eb61f55b7c"),
    ),
    uncertain(
        "ppi5k",
        (UKGE, "train.tsv", 4043868, "2f02711d7a2ef900dfb44a256db44946ae568bcfc80112f37d52fdbf8e3e95ae"),
        (UKGE, "val.tsv", 332880, "44040d00594c019445aec5dc5a13692c376a99dc2f47ab93520a28136aba37ab"),
        (UKGE, "test.tsv", 380422, "a7928741f82e994a1ff28c2bea4621636780b5310399254a2c64477204e1117a"),
        (UKGE, "test_with_neg.tsv", 760668, "8d38420a5c7c34f0648e2942f038fc244bcc1a61682243ad2794382cb89e040c"),
        (UKGE, "softlogic.tsv", 1526026, "8af33eaebfbcf026a1d64fee3ea46f954e866d1f0a895be1b16325c09280f1f5"),
    ),
]}
# fmt: on


@dataclass(frozen=True)
class Checkpoint:
    """A model trained on a dataset: a checkpoint file on a server."""

    dataset: str
    model: str
    url: str
    size: int  # bytes
    sha256: str
    seed: int | None = None  # of a model that was trained with several seeds
    kind: ClassVar[str] = "model"  # in messages

    @property
    def name(self) -> str:
        return f"{self.dataset}-{self.model}" + ("" if self.seed is None else f"-seed{self.seed}")

    def path(self, home: Path) -> Path:
        return home / "models" / f"{self.name}.pt"

    def download(self, home: Path) -> None:
        fetch(self.url, self.path(home), self.sha256, self.size)


def libkge(dataset: str, model: str, folder: str, size: int, sha256: str) -> Checkpoint:
    """A checkpoint that LibKGE's authors published, in a folder of their server."""
    return Checkpoint(dataset, model, f"{SERVER}/{folder}/{dataset}-{model}.pt", size, sha256)


def tuned(dataset: str, model: str, seed: int, size: int, sha256: str) -> Checkpoint:
    """A model that was tuned and trained for CP4KGE on a small benchmark, on Hugging Face."""
    url = f"{HUGGING_FACE}/models/{dataset}-{model}/seed{seed}.pt"
    return Checkpoint(dataset, model, url, size, sha256, seed)


def unkgcp(dataset: str, model: str, seed: int, size: int, sha256: str) -> Checkpoint:
    """A model of an uncertain knowledge graph (UnKGCP), on Hugging Face."""
    url = f"{HUGGING_FACE}/models/unkgcp/{dataset}-{model}/seed{seed}.pt"
    return Checkpoint(dataset, model, url, size, sha256, seed)


# fmt: off
MODELS: dict[str, Checkpoint] = {model.name: model for model in [
    libkge("fb15k-237", "rescal", "iclr2020-models", 69521016, "7e59d6e13934e795bf4c7004f721cb617a11a2754e0e7b48c6d827c0bd35319a"),
    libkge("fb15k-237", "transe", "iclr2020-models", 23200095, "d928cec88be0d09f20c11e7b45d072ccd9a5983eb3ae58597f79058d863f8665"),
    libkge("fb15k-237", "distmult", "iclr2020-models", 31325696, "4342e4957944f22702d20094e37eb10d1de650903f49b190c5768a6adc2d0812"),
    libkge("fb15k-237", "complex", "iclr2020-models", 31302188, "a3c26e5efef69a672470d2bdc48cd4e83473367c888d0bc1adc00229bcb5d0de"),
    libkge("fb15k-237", "conve", "iclr2020-models", 71032849, "ed5a10c682bfe5f4737baccf8b6813b6736966ea2dbeb8ad17edaac5fa865842"),
    libkge("fb15k-237", "rotate", "libkge-models", 30831571, "e923218e9427611b2d08c158b38df7244487c45e04961ad1bf5a94be3493ef8d"),
    libkge("wnrr", "rescal", "iclr2020-models", 67851860, "66dfe450d0a10238071c184e7b826ed0f65528c22fb905f5687f85aa29802d2d"),
    libkge("wnrr", "transe", "iclr2020-models", 168352492, "feee46e991bfa66ea7964f2cf3c93705c66b8f6fa606409502beb2826e8dac5b"),
    libkge("wnrr", "distmult", "iclr2020-models", 168062035, "992cdf30ff063ac52118ac7c7a699d3f41beb25780c74abd0eebce058b4e1c7a"),
    libkge("wnrr", "complex", "iclr2020-models", 42393364, "c53aa7503b0d5c68f3f4ea3f705b5e21c209c1f7e1fe9fbd47fccf23cdb0e68f"),
    libkge("wnrr", "conve", "iclr2020-models", 429721542, "a5b005a3e2e798f5140a26d362343bb139abb09cff5cb8f51b357999865364a6"),
    libkge("wnrr", "rotate", "libkge-models", 84432275, "28203a168e7072555e1b49bb7003d314f583ba500706f40b12b19868abdef636"),
    libkge("fb15k", "rescal", "libkge-models", 736375059, "a916111c5e23211f7ec7150dd838df505189952f07d995e4ea09dea19f154322"),
    libkge("fb15k", "transe", "libkge-models", 72885907, "a77e315bb7703a44550ab763db2268bab727bd44113df27727d91daabd1f6464"),
    libkge("fb15k", "distmult", "libkge-models", 108500963, "33657b8a9344a3207fe9a0be7993f9aa968c9cbb04a4eb3ff8eb55f68de7b2d2"),
    libkge("fb15k", "complex", "libkge-models", 33472183, "3334a0aad7b279bd93090cb39bd7d52b61aabbc55ebcc96ff219cea1abc0e840"),
    libkge("fb15k", "conve", "libkge-models", 191018612, "429239e735380f88f3aa5877789e4ee9c2c627f858cc2b8e8d959d34f14a587e"),
    libkge("fb15k", "rotate", "libkge-models", 34010259, "fbad69445a1bbed963b8031a4d0feaf9f587122fae8d20538e5fa683493044e2"),
    libkge("wn18", "rescal", "libkge-models", 103251428, "c60c421d223e8363d600c7a50d9cb4a297067b33cead287312d030bf6ad87637"),
    libkge("wn18", "transe", "libkge-models", 63560741, "cd0e0b08bac74ac1557e5497d531389b468511adfb1c2479b5a8c863cd5a6e6d"),
    libkge("wn18", "distmult", "libkge-models", 168027213, "6775ae075d0a75aa8e701872575bf8f90ac8da96b479b7381fd118d89fc7f234"),
    libkge("wn18", "complex", "libkge-models", 168129230, "63acd1833782ae3883a95be86a4c6dd66fb9d8df1e37c8327a2002209edabce8"),
    libkge("wn18", "conve", "libkge-models", 73485140, "3557c01780194a6dabe3c064dff5f39f91a98d8c32a9a1616bf6d6a734583fc7"),
    libkge("wn18", "rotate", "libkge-models", 84469779, "b766c834992e5ad83c6fd45290ab77b18c5680ec076f226e8c6f07deeb1c6605"),
    tuned("nations", "distmult", 1, 146325, "1633208786d1f54bcd8e4c89c19175bba0213718b3fe1f43d1cb9280d525dfa9"),
    tuned("nations", "distmult", 2, 154581, "e45acb2ec547eb31c5f10dd3ab00ab05e7bee43bf05b7367977c39171b280266"),
    tuned("nations", "distmult", 3, 148501, "2f85b9ed25a38be1b16b4b9e69365cffffcbfdafb4962ecc33b6342b86d20d1b"),
    tuned("nations", "distmult", 4, 141909, "44e8d5f46e941b01b725bd4c5a48cb194b29a32e8dd55707aa2374242b3575d1"),
    tuned("nations", "distmult", 5, 141909, "3aab72ac59ed32225670695012bf1e4ba64a7f751f3e9d7bad7b96711301a880"),
    tuned("nations", "complex", 1, 269845, "eda810e52fe4570cb65a2777067f65adb4f73ac15f9ac5da0ec1e28b68f85640"),
    tuned("nations", "complex", 2, 272917, "fb919edf6d047c62798b848ef1016a4d222a678fe290abd4df8edd8b78dee5da"),
    tuned("nations", "complex", 3, 276885, "9c609ed6b13703747936497d6a67b41d32e2bff96c5424b6bdae2efaedce96b1"),
    tuned("nations", "complex", 4, 269845, "f2eeff7532abcba7067af6da2d37a9ece5b5a269966455d59dd3e28b74912551"),
    tuned("nations", "complex", 5, 272917, "bb5ff67fb81cb8bfedb1c84a27c8a980509c45f24f47adffdc42e185979cc2d5"),
    tuned("nations", "rescal", 1, 472213, "0e5ffbed1bb753cb96da1ec1aa435e185186d9b917f92e5cacf3e1b9bf4d4e4f"),
    tuned("nations", "rescal", 2, 470869, "d620ead1a96947181350aa4a4f0f485345117ee82548ac38afb2bc8603d06866"),
    tuned("nations", "rescal", 3, 471317, "d2e4a16a25560d83da0a2dd41e75751be3f45267401078da23e1e9727cdc8bb4"),
    tuned("nations", "rescal", 4, 474453, "8c93147c836d9f2b4064f618e1b7e0a310d06238085d37a22c4cd792dcfbfdd9"),
    tuned("nations", "rescal", 5, 473557, "5720ff50bf923ea72368af0ac86839371657854cf1d0aeb64ca5a691bc9aba04"),
    tuned("umls", "distmult", 1, 161429, "265dae590f21045317896153183719ff1172a79994ccca5536037d5e7a001ad7"),
    tuned("umls", "distmult", 2, 172757, "7fdf7d8ee85e667bbb574a76a8de9ab95fc643eb1b6b159fc5ab2597e44964ac"),
    tuned("umls", "distmult", 3, 164245, "2b9c6f5ca1f741b7a9f669bd90d8f96f48bb24b8c8204a8ebf8ff8f6b4cdb9b4"),
    tuned("umls", "distmult", 4, 148885, "c98819568d33d8acb9502eb604e8e412457e19c2c73e82de8e3e2cadd04c8b23"),
    tuned("umls", "distmult", 5, 159701, "6db4dbefc4762386f443ba65c5502c3d03f915b1577c60bca285dd19df42b956"),
    tuned("umls", "complex", 1, 222549, "91da20d42345843e966e1807f4d080621b1bcdc042a28f08f1408a405f039513"),
    tuned("umls", "complex", 2, 223701, "d430bcc3b2b2ac406ccd40981b134a0cd62ca1a8b9f592eac95cb61a66462eaf"),
    tuned("umls", "complex", 3, 210069, "7c6df2161bc3ebfdaecdcc1acb75ef9a021599705aa6da373922a282a8d38d7e"),
    tuned("umls", "complex", 4, 239061, "2ff27f17bee667621618485582e8dd1121317ae36cdb5e5dd8fabe8f30615a6a"),
    tuned("umls", "complex", 5, 205397, "11063700796de0c8481f883f0e6be438df51e39ce9f2ca07eaf6ee9cfeb1207b"),
    tuned("umls", "rescal", 1, 3104341, "7659d6a5fd2fa0b6ad550ddade7bf767482c47c6fc32d3c194fbac6403284497"),
    tuned("umls", "rescal", 2, 3102613, "92bb4559a7f9233ee351852f057d2a216060cb99b29f62b7355b2b8ed9bdba30"),
    tuned("umls", "rescal", 3, 3102613, "f761b081736aa1c37849d7aae2a493fab393f63825ce106c383cb764af9b2f23"),
    tuned("umls", "rescal", 4, 3102613, "a4e64dfa53b1a2caed8ee988b94d6ef4d2ac0b3fbc0f5a5d410b83a4e9899638"),
    tuned("umls", "rescal", 5, 3105493, "0698725a33ec4592b7a39532c5bbbefeb364cc72d75baecfc1b5e85a6d94e803"),
    tuned("kinship", "distmult", 1, 79573, "11499027a0a42abb2850466c73ede1f840c63b3af0a178f1981ec821a79aab79"),
    tuned("kinship", "distmult", 2, 63061, "3b0f441924c02d5901a84dba4a858f2367e1257ff44cf351874bb68bd199578c"),
    tuned("kinship", "distmult", 3, 66453, "065c31c6171d19cead32dd999cca3226c609315908fcabc7597c18670c1a3f4a"),
    tuned("kinship", "distmult", 4, 52821, "24c1ad0f837698b8b5d2ed2ed9f84c1d18d7acc04ffe16d448ee7de5148fda51"),
    tuned("kinship", "distmult", 5, 80661, "ba353b6b0c54a5e23033c02eaea25cbdc1f2806795b3bc423895822dcd7b3d7a"),
    tuned("kinship", "complex", 1, 300181, "664f1366952b288413785a05db9b57427a091d36b728a98c3983d9981cd4be3b"),
    tuned("kinship", "complex", 2, 294485, "36ef015af3dab85206c95e3ae1687072e50e8a2b83fd18daf9c5d54773854c88"),
    tuned("kinship", "complex", 3, 292181, "acf9a48655cae5153cca49e6ca460a9cd8bb057d56614b2287f0208b014713a2"),
    tuned("kinship", "complex", 4, 291669, "b1e80d8a8ec5f2b3c20da2dee3091acecf1939debf8bff41b8292026543bfc4e"),
    tuned("kinship", "complex", 5, 293909, "cf734b15a928634b6e0975def77a2e913ca98b6a7b53c0a97a37acdd7f78f616"),
    tuned("kinship", "rescal", 1, 1725333, "cde7a281ef21d24359bc94274973211e3a671bfc7ad279abf6273c81d65cfd2c"),
    tuned("kinship", "rescal", 2, 1731029, "535fca294a6bf4c175c38cfc4cff06a2eb155307c1f303f8802c6945099b0bfe"),
    tuned("kinship", "rescal", 3, 1725909, "80bf615e9784daec643d34c7e91428077fd4ed4668d6108f1b4473b2afa97c21"),
    tuned("kinship", "rescal", 4, 1728725, "1137931d8ae6007ba4ee90a86dd874b4b1222b09414efe065f039a36d8e7dcea"),
    tuned("kinship", "rescal", 5, 1731029, "787e556e1a39d3e26a49c57dc1c588b29d008c1702c008842ef3460284afd2f2"),
    unkgcp("cn15k", "ukge_logi", 0, 7923401, "51d845b2912efd32d235d5be7aecb5c1a1f88d9c9c45b581db970156f79030dc"),
    unkgcp("cn15k", "ukge_logi", 1, 7923401, "31d22c3a9da0cc5fe8e9ead8039d1d4976e45db7beb164174fd5d1664ee9ce5b"),
    unkgcp("cn15k", "ukge_logi", 2, 7923401, "af0aa79bf93def21bee8f58e88e193d0d5f6d5f07d438fbe8655b21560733877"),
    unkgcp("cn15k", "ukge_logi", 3, 7923401, "05b172ac956fcd4270470628108c5622949748453550c541b282cb9eeea26f4c"),
    unkgcp("cn15k", "ukge_logi", 4, 7923401, "5c35ae55439eadfb757ce11f319f1a1b3eec9349c96578c548311b7950c94f3b"),
    unkgcp("cn15k", "ukge_rect", 0, 7923401, "a663b711ac0b3994a12f6d87dd97c47ecae9c71d0611f7ce703949e4ff3d7b67"),
    unkgcp("cn15k", "ukge_rect", 1, 7923401, "46752a5cad7bf6c5d309b1e80c0e3d9ee1628e7fd07be054bdd5dc09a1f0025b"),
    unkgcp("cn15k", "ukge_rect", 2, 7923401, "690b4741de9c5d90859a9e597b1262db9827c22cabf82f57f3e91685235d45a8"),
    unkgcp("cn15k", "ukge_rect", 3, 7923401, "04f19c119ff94e0cc9eb43b564ab78dfffcbe6a7f049f21c80ab20074001cf2e"),
    unkgcp("cn15k", "ukge_rect", 4, 7923401, "f165709a83fffb7407fffbdfaca349ebcb6a8847dd73769067093df365ab069e"),
    unkgcp("cn15k", "passleaf", 0, 31018697, "09a976f7ce1de6b70cf4ed536c7e3bc8865c3edf49c012024a18edebb84addb2"),
    unkgcp("cn15k", "passleaf", 1, 31018697, "c251bb67e383fb9cae04f0632f45b12e93eef4a77843d5e6a8b90ffba08d0a37"),
    unkgcp("cn15k", "passleaf", 2, 31018697, "8f93bd1c6a678c12e329af0baf10f159a2a03fb58f52df8df91d56dc1c5db26d"),
    unkgcp("cn15k", "passleaf", 3, 31018697, "6b96adafb3b1cb8c0127e5b2e712e3a5a6a8f735fbdd807d95bd909538e9bf8c"),
    unkgcp("cn15k", "passleaf", 4, 31018697, "dd530471239d4ae30c06f4efe93830dc499a7360db85b8c0e0822f03030c4e16"),
    unkgcp("cn15k", "beurre", 0, 7941013, "8d100c940e6c6535b9c6f8947548c6a8b5dbd16d820c40456c1e627401607082"),
    unkgcp("cn15k", "beurre", 1, 7941013, "3689bf7b64010ff2324a9f3ef1ac313f8a43df4c15a46ad7a3c7e750736af4ea"),
    unkgcp("cn15k", "beurre", 2, 7941013, "05f0f101d230003ef6bc4e4b680c1b00eaa78ba40b6f05c73fd923f973393400"),
    unkgcp("cn15k", "beurre", 3, 7941013, "e108d1267b9d3155eb16ba9e967a72b2c678005064bfbde672bb309a6545e6a8"),
    unkgcp("cn15k", "beurre", 4, 7941013, "1a40c6c28571ad8de6f8e3d9941521b3e4f87ea16d48429a1625b9aa647978c1"),
    unkgcp("nl27k", "ukge_logi", 0, 15247305, "0381fbe22e432288db6f276435f56e93d91df3dffe4344c776f06dcf661882d3"),
    unkgcp("nl27k", "ukge_logi", 1, 15247305, "122a6602c696967f5ff68a04c332ba2a031e65a0f637e3ee350c6775af7bd165"),
    unkgcp("nl27k", "ukge_logi", 2, 15247305, "d604028c530b1c5f3df442c71972cfc2546397fac3bf541f846406e528b7373b"),
    unkgcp("nl27k", "ukge_logi", 3, 15247305, "164db6eeb79ca1b5760303fa5ba4d31d4742f04414feb6126810b2aba2b09164"),
    unkgcp("nl27k", "ukge_logi", 4, 15247305, "81e7b5a8913db91335764008c68071e8231daaeabd3b1655641f5ef1d9c0a423"),
    unkgcp("nl27k", "ukge_rect", 0, 15247305, "c8e2d90b6cbdf4f71647b3a6240027dc717fd0400a4480afc7c46dd8b3ddf43c"),
    unkgcp("nl27k", "ukge_rect", 1, 15247305, "1e06a07e587fbf196156b4fb8daaa119dbdd86dd25c439480120a8ab97840c71"),
    unkgcp("nl27k", "ukge_rect", 2, 15247305, "5562bb6295ba034c651beccae374da822bccf77c3a8ef798ac38575714b0bb0b"),
    unkgcp("nl27k", "ukge_rect", 3, 15247305, "d0aae6c3874fc5c0a44ed03b34059093bcc1dc2db408d89835b204e668800193"),
    unkgcp("nl27k", "ukge_rect", 4, 15247305, "d8cd411e22e7def6000c6a4c4154d2f07d0a1c55e738a7ed84e6fe58d6deef51"),
    unkgcp("nl27k", "passleaf", 0, 57699273, "ddab44c91e6ba59beed4213f2b49c02307813a0293cfc855baad3fc1419ad600"),
    unkgcp("nl27k", "passleaf", 1, 57699273, "0403f806ef61adace32b0a2d587e9a3c194c8ef68171908d3429e74676e744a3"),
    unkgcp("nl27k", "passleaf", 2, 57699273, "6baf67820ebe0878994d28b4c96b3987b3d182519d211be6d658170a70946210"),
    unkgcp("nl27k", "passleaf", 3, 57699273, "4b94ab551ea8528ed6305755b125a43d266c17720ce15d5eaf5435eefb504681"),
    unkgcp("nl27k", "passleaf", 4, 57699273, "8606a005a500f45aa901332af30216293c1d7392ae3897d881f939979a28339d"),
    unkgcp("nl27k", "beurre", 0, 15459989, "444d0b7be646ed2dd29401f4d480e3e1b1701c18a4ed43337a9b8793ebd8a3c9"),
    unkgcp("nl27k", "beurre", 1, 15459989, "5a467f286a1364548fb6d353224dea58ae2ac22297f07397e7fc3bfea7689a31"),
    unkgcp("nl27k", "beurre", 2, 15459989, "9bd28f8b093f74452f502b5e8ae86a254ca8c73cef9a26ab2f565829d12d77ac"),
    unkgcp("nl27k", "beurre", 3, 15459989, "99413059811ff843d6b98f261ab00712df077fba73bc7721b07a67ee7e686845"),
    unkgcp("nl27k", "beurre", 4, 15459989, "f951f6aacb6368867bd35a5a70cbf15ec110c7e33edaf90076ca3563a01511d9"),
    unkgcp("ppi5k", "ukge_logi", 0, 2642633, "3e9de749b7ae940ca8d571df6e5e7b5b89524eb0616be8ae618ba62d8821d9ad"),
    unkgcp("ppi5k", "ukge_logi", 1, 2642633, "55e6e3ebe3f6b7fd392031b30a0361bf209a6a94bec4eaf24cabab2315e82be2"),
    unkgcp("ppi5k", "ukge_logi", 2, 2642633, "f71556a70c29059273417579e5f535f88efd6685cb708c2c2e3df7417ce02fbd"),
    unkgcp("ppi5k", "ukge_logi", 3, 2642633, "e065700b8caa9e30f92690384bf8967b33bbe48d47f24b0097431292f1fbc9e7"),
    unkgcp("ppi5k", "ukge_logi", 4, 2642633, "d59f9fc986c116b4bfe6da10568ca6b7fc45ff32ed86ecd894565b17e28200a1"),
    unkgcp("ppi5k", "ukge_rect", 0, 2642633, "6d688889d9dd9a45507046bcc151ffe6a225b9e0bf5cfdbdcaeb3fc7da3d7fd9"),
    unkgcp("ppi5k", "ukge_rect", 1, 2642633, "b4ed1d7345aa4f5940d6cf85ba854ee30209ffe07579b40d1cc215c620cec063"),
    unkgcp("ppi5k", "ukge_rect", 2, 2642633, "ac1713f5320095b8a38b3cd2492f0058d0375e18e4a762eacc8e6db7e5c78a67"),
    unkgcp("ppi5k", "ukge_rect", 3, 2642633, "81ce11e3e65e63551774df2dcf02171473b6ac4476de7d6b40698d8732171e10"),
    unkgcp("ppi5k", "ukge_rect", 4, 2642633, "41253465131689f940b103dc5bd418e474e9efe1d0fdba647cae6a8f0dc8b365"),
    unkgcp("ppi5k", "passleaf", 0, 10331849, "76560a8ff8b6350a599703f8f2b7ee3960fe268306a83542571084aece0a7306"),
    unkgcp("ppi5k", "passleaf", 1, 10331849, "e3fd3d4093c6b10aa349380a1f53d6a0a73d9a7d8b795ee3eeef8a2ffdfd3dbb"),
    unkgcp("ppi5k", "passleaf", 2, 10331849, "280f4af257cad343182a2b06867b2fc9d4e1a1431a9f69692d701f3141e67072"),
    unkgcp("ppi5k", "passleaf", 3, 10331849, "91f8b9bdba61e079f592f8e59f15ac82b474a87338bcb6d5f0189e319f674120"),
    unkgcp("ppi5k", "passleaf", 4, 10331849, "ce94cf3d8360a287c44cab207bbe2d3fc78bc23fa2dc5bfcc03b684fad9abdb2"),
    unkgcp("ppi5k", "beurre", 0, 2645397, "23a90324f79df11fb4b68fa721f06e7338c60ba5f508ee251a03541c3273c83d"),
    unkgcp("ppi5k", "beurre", 1, 2645397, "bc81fdc0a3108b4587bfd86fcdea174ccbea69b4e8c3fc33a52763c4d3474b3a"),
    unkgcp("ppi5k", "beurre", 2, 2645397, "15a07dcec17a12143962d1a81ce234397ff80f941b983b7ddbb5dbe83e15502a"),
    unkgcp("ppi5k", "beurre", 3, 2645397, "349cb803ad17ac7410c7dc237848cb8a4bfde5176a1a6db56cc508bfdf83d0c9"),
    unkgcp("ppi5k", "beurre", 4, 2645397, "f8ac2b4c80317a8dbd79ef184b844cb1d5b215296686b9fe5d4b75e1100cf672"),
]}
# fmt: on


def values(field: str) -> list:
    """The values that a field takes among the models, in the order of the list above."""
    found = dict.fromkeys(getattr(model, field) for model in MODELS.values())
    return [value for value in found if value is not None]


def select(
    names: list[str], datasets: list[str], kinds: list[str], seeds: list[int], every: bool
) -> list[Checkpoint]:
    """The named models, and those that the options select together: of these datasets, of
    these kinds, with these seeds (an option that is not given leaves all). In the order
    of the list above."""
    selected = set(MODELS) if every else set(names)
    if datasets or kinds or seeds:
        selected |= {
            model.name
            for model in MODELS.values()
            if (not datasets or model.dataset in datasets)
            and (not kinds or model.model in kinds)
            and (not seeds or model.seed in seeds)
        }
    return [model for name, model in MODELS.items() if name in selected]


def download(name: str, *, data: str | os.PathLike | None = None) -> Path:
    """Downloads a model with its dataset, or a dataset, unless it is there, and returns
    where it is: the file of the model, or the folder of the dataset.

    `name` is that of a downloadable model, such as "wnrr-complex", or of a dataset, such
    as "wnrr": `cp4kge list` on the command line shows them. `data` is the folder of the
    downloads, by default that of `data_folder`. A line is printed for what is downloaded.
    For example::

        cp4kge.download("nations-complex-seed1")
        model = cp4kge.load("nations-complex-seed1")

    On the command line, `cp4kge download nations-complex-seed1` does the same.
    """
    home = data_folder(data)
    if name in MODELS:
        model = MODELS[name]
        _download(DATASETS[model.dataset], home)
        return _download(model, home)
    if name in DATASETS:
        return _download(DATASETS[name], home)
    raise KeyError(
        f"no model and no dataset {name!r} to download: `cp4kge list` on the command line "
        "shows what there is"
    )


def _download(entry: Dataset | Checkpoint, home: Path, said: bool = False) -> Path:
    """Downloads a dataset or a model into `home`, unless it is there; `said`: says so if
    it is there."""
    path = entry.path(home)
    if path.exists():
        if said:
            print(f"{entry.kind} {entry.name}: already in {path}")
        return path
    print(f"{entry.kind} {entry.name}: downloading {megabytes(entry.size)} from {entry.url}")
    entry.download(home)
    print(f"{entry.kind} {entry.name}: in {path}")
    return path
