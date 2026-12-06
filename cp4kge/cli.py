"""The command line of CP4KGE: what there is to download, and downloading it.

    cp4kge list                                  # the models and datasets, and which are downloaded
    cp4kge list models                           # only the models
    cp4kge download wnrr-complex                 # a model, with its dataset
    cp4kge download wnrr-complex cn15k-beurre-seed0
    cp4kge download wnrr                         # a dataset alone
    cp4kge download --dataset wnrr               # every model of a dataset
    cp4kge download --model complex rotate       # these models on every dataset
    cp4kge download --dataset wnrr fb15k --model complex
    cp4kge download --dataset ppi5k --seed 0     # one seed of each model of PPI5k
    cp4kge download --all                        # every model and dataset

`python -m cp4kge` is the same command. Names come before the options. Names, --dataset,
--model and --seed add up: the options together select the models of these datasets, kinds
and seeds (--seed alone: these seeds of every model that has seeds), and what is named is
downloaded as well. The dataset of a model is downloaded with it.

Downloads are stored in the folder of `cp4kge.data_folder`: --dir, else the environment
variable CP4KGE_HOME, else `data/` of a clone of the repository, else `~/.cache/cp4kge`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from cp4kge.hub import DATASETS, MODELS, _download, data_folder, megabytes, select, values


def main(arguments: Sequence[str] | None = None) -> None:
    """Runs the command line, with the arguments of the process or with those given."""
    parser = argparse.ArgumentParser(
        prog="cp4kge",
        description="Datasets and trained models for conformal prediction with CP4KGE.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="{list,download}")
    where = argparse.ArgumentParser(add_help=False)
    where.add_argument("--dir", type=Path, help="the folder of the downloads")

    listing = commands.add_parser(
        "list", parents=[where], help="the models and datasets, and which are downloaded"
    )
    listing.add_argument("what", nargs="?", choices=["models", "datasets"], help="only these")

    download = commands.add_parser(
        "download",
        parents=[where],
        help="download models, with their datasets, or datasets",
        usage="cp4kge download [NAME ...] [--dataset DATASET ...] [--model MODEL ...] "
        "[--seed SEED ...] [--all] [--dir DIR]",
        epilog="Example: cp4kge download wnrr-complex. Names come before the options. "
        "`cp4kge list` shows the names.",
    )
    download.add_argument("names", nargs="*", metavar="NAME", help="a model or a dataset")
    download.add_argument(
        "--dataset",
        nargs="+",
        default=[],
        choices=values("dataset"),
        help="models of these datasets",
    )
    download.add_argument(
        "--model", nargs="+", default=[], choices=values("model"), help="models of these kinds"
    )
    download.add_argument(
        "--seed",
        nargs="+",
        default=[],
        type=int,
        choices=sorted(values("seed")),
        help="models with these seeds",
    )
    download.add_argument("--all", action="store_true", help="every model and dataset")

    args = parser.parse_args(arguments)
    home = data_folder(args.dir)
    if args.command == "list":
        for kind, catalog in (("models", MODELS), ("datasets", DATASETS)):
            if args.what in (None, kind):
                for entry in catalog.values():
                    here = "downloaded" if entry.path(home).exists() else ""
                    print(f"{entry.name:24} {megabytes(entry.size):>8}  {here}".rstrip())
                print(f"{len(catalog)} {kind}, stored in {home / kind}\n")
        return

    unknown = [name for name in args.names if name not in MODELS and name not in DATASETS]
    if unknown:
        download.error(f"no model or dataset {', '.join(unknown)}: `cp4kge list` shows the names")
    named = [name for name in args.names if name in MODELS]
    models = select(named, args.dataset, args.model, args.seed, args.all)
    datasets = [name for name in args.names if name in DATASETS]
    datasets += [model.dataset for model in models]
    if args.all:
        datasets += list(DATASETS)
    if not datasets:
        if args.dataset or args.model or args.seed:
            download.error("no model is of these datasets, kinds and seeds")
        download.error(
            "name a model or a dataset, or select models with --dataset, --model, --seed or --all"
        )
    try:
        for name in dict.fromkeys(datasets):
            _download(DATASETS[name], home, said=True)
        for model in models:
            _download(model, home, said=True)
    except OSError as error:  # no network, a damaged file
        sys.exit(f"cp4kge: {error}")
    except KeyboardInterrupt:
        sys.exit("cp4kge: interrupted; what was complete is kept")


if __name__ == "__main__":
    main()
