"""Download knowledge graph datasets.

    python scripts/download_datasets.py                  # the datasets, and which are downloaded
    python scripts/download_datasets.py wnrr             # one dataset
    python scripts/download_datasets.py wnrr cn15k       # several
    python scripts/download_datasets.py --all

Two families of datasets, as they were published:

- FB15k-237, WN18RR, FB15k and WN18, and the small benchmarks Nations, UMLS and Kinship,
  from the dataset server of LibKGE (https://github.com/uma-pi1/kge).
- The uncertain knowledge graphs CN15k, NL27k and PPI5k, whose triples have a confidence in
  [0, 1], from the repository of UKGE (https://github.com/stasl0217/UKGE); and the names
  of the entities and relations of CN15k and NL27k from the repository of BEUrRE
  (https://github.com/stasl0217/beurre).

A dataset is stored in data/datasets/<dataset>/ (or under --dir, or $CP4KGE_HOME):

    train.txt, valid.txt, test.txt   a triple per line, separated by tabs: head, relation,
                                     tail; and its confidence, in an uncertain graph
    and the other files of its source (names of the entities, readme, license, ...)

Every download is checked against its SHA-256. A dataset that is there is complete, and is
skipped. Needs only Python.
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path

from _fetch import SERVER, data_dir, download, fetch, megabytes

SPLITS = ("train", "valid", "test")
# the repositories of UKGE and BEUrRE, at the commits whose files the checksums below are of
UKGE = (
    "https://raw.githubusercontent.com/stasl0217/UKGE/5049b84501657abc44c36dd7d2db5f8519e5ee8f/data"
)
BEURRE = "https://raw.githubusercontent.com/stasl0217/beurre/374b724008d1a215a0c07006528697bc7f6dcad4/data"


@dataclass(frozen=True)
class Dataset:
    """A dataset: a folder with the files of its splits. A subclass fills the folder from
    its source."""

    name: str
    kind = "dataset"  # in messages

    def path(self, home: Path) -> Path:
        return home / "datasets" / self.name

    def download(self, home: Path) -> None:
        """Downloads the dataset into a folder that gets its name once it is complete."""
        folder = self.path(home)
        incomplete = folder.with_name(f"{self.name}.part")
        shutil.rmtree(incomplete, ignore_errors=True)
        incomplete.mkdir(parents=True)
        self.fill(incomplete)
        missing = [split for split in SPLITS if not (incomplete / f"{split}.txt").is_file()]
        if missing:
            raise SystemExit(f"dataset {self.name}: no file of the split(s) {', '.join(missing)}")
        incomplete.rename(folder)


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
                    with tar.extractfile(member) as source, open(target, "wb") as file:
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
DATASETS = {dataset.name: dataset for dataset in [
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("datasets", nargs="*", help=f"of: {', '.join(DATASETS)}")
    parser.add_argument("--all", action="store_true", help="every dataset")
    parser.add_argument("--dir", type=Path, help="where downloads are stored (default: data/)")
    args = parser.parse_args()
    home = data_dir(args.dir)
    unknown = [name for name in args.datasets if name not in DATASETS]
    if unknown:
        parser.error(f"no dataset {', '.join(unknown)}: there are {', '.join(DATASETS)}")

    selected = list(DATASETS) if args.all else args.datasets
    if not selected:  # nothing asked for: show what there is
        for dataset in DATASETS.values():
            here = "downloaded" if dataset.path(home).exists() else ""
            print(f"{dataset.name:12} {megabytes(dataset.size):>8}  {here}")
        print(f"\nstored in {home / 'datasets'}")
    for name in dict.fromkeys(selected):
        download(DATASETS[name], home)


if __name__ == "__main__":
    main()
