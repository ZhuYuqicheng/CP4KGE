"""Trained models: loading a checkpoint, and the logits of link prediction queries.

A `Model` is a trained knowledge graph embedding model with the triples of its dataset. It
gives the logits of every entity as the answer of queries, which is what `Conformal.score`
takes: all queries at once (`Model.batch`) or a batch at a time (`Model.batches`), with
the answers that are already known left out of the candidates.

The models are checkpoints of LibKGE (https://github.com/uma-pi1/kge), which this module
reads and scores with PyTorch alone: LibKGE is not needed. Reading a checkpoint runs no
code of the file.
"""

from __future__ import annotations

import math
import os
import pickle
import zipfile
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import torch
from torch import Tensor

from cp4kge.hub import DATASETS, MODELS, data_folder
from cp4kge.scorers import SCORERS
from cp4kge.scores import HEAD, TAIL

if TYPE_CHECKING:
    from cp4kge.uncertain import UncertainModel

SPLITS = ("train", "valid", "test")
CONFIDENCE_KINDS = ("ukge", "beurre")  # they predict the confidence of a triple: uncertain.py
CHUNK = 1 << 24  # the logits that are computed at a time, in numbers


@dataclass(frozen=True, eq=False)
class Queries:
    """Link prediction queries. A tail query (head, relation, ?) asks for the tail of a
    triple, and a head query (?, relation, tail) for its head. Entities and relations are
    the ids of a model: see `Model.entity_ids` and `Model.relation_ids`."""

    anchors: Tensor
    """[n] the entity that each query gives: the head of a tail query, the tail of a head
    query."""
    relations: Tensor
    """[n] the relation of each query."""
    directions: Tensor
    """[n] the direction of each query, `TAIL` or `HEAD`."""
    answers: Tensor | None = None
    """[n] the entity that answers each query; None if the answers are not known."""

    def __post_init__(self) -> None:
        parts = [self.anchors, self.relations, self.directions]
        parts += [] if self.answers is None else [self.answers]
        if any(not isinstance(part, Tensor) or part.dim() != 1 for part in parts):
            raise ValueError(
                "anchors, relations, directions and answers are tensors of one dimension: "
                "an entry per query"
            )
        if len({len(part) for part in parts}) != 1:
            raise ValueError("anchors, relations, directions and answers differ in length")
        if any(part.is_floating_point() or part.dtype == torch.bool for part in parts):
            raise ValueError("anchors, relations, directions and answers are integers: ids")

    def __len__(self) -> int:
        """The number of queries."""
        return len(self.anchors)

    def __getitem__(self, index) -> Queries:
        """Some of the queries: a slice, a mask or the indices of queries; or one query,
        by its position."""
        if isinstance(index, int):
            position = range(len(self))[index]  # IndexError beyond the last query
            index = slice(position, position + 1)
        answers = None if self.answers is None else self.answers[index]
        return Queries(self.anchors[index], self.relations[index], self.directions[index], answers)

    @classmethod
    def from_triples(cls, triples: Tensor) -> Queries:
        """The tail query of every triple, then the head query of every triple, with their
        answers: 2m queries of the triples [m, 3] (head, relation, tail)."""
        heads, relations, tails = triples.long().T
        return cls(
            anchors=torch.cat([heads, tails]),
            relations=torch.cat([relations, relations]),
            directions=torch.cat([torch.full_like(heads, TAIL), torch.full_like(heads, HEAD)]),
            answers=torch.cat([tails, heads]),
        )

    def to(self, device: torch.device | str) -> Queries:
        """The queries on a device, their ids as 64-bit integers."""
        kind = torch.long  # narrower integers overflow where queries and answers are numbered
        answers = None if self.answers is None else self.answers.to(device, kind)
        return Queries(
            self.anchors.to(device, kind),
            self.relations.to(device, kind),
            self.directions.to(device, kind),
            answers,
        )


class Model:
    """A trained model, and the triples of its dataset. `load` makes it from the name of a
    downloaded model.

    `file` is a checkpoint of LibKGE of one of the kinds DistMult, ComplEx, RESCAL,
    TransE, RotatE and ConvE. `dataset_folder` is the folder with train.txt, valid.txt
    and test.txt of its dataset: by default `datasets/<name of the dataset>` next to the
    folder of the file, which is where `cp4kge download` stores it. The model computes
    on `device`.

    `name` is the name of the model; `kind` its kind, such as "complex"; `reciprocal`
    whether it has a second embedding of every relation to answer head queries; `dataset`
    the name of its dataset. `entities` and `relations` are the names of the entities and
    of the relations, in the order of their ids. `triples` holds the triples [m, 3] (head,
    relation, tail) of "train", "valid" and "test", as ids.
    """

    def __init__(
        self,
        file: str | os.PathLike,
        *,
        dataset_folder: str | os.PathLike | None = None,
        device: torch.device | str = "cpu",
    ):
        file = Path(file).absolute()  # not resolved: a link stays where it is
        self._init(file, _read(file), dataset_folder, device)

    @classmethod
    def _of(
        cls,
        file: Path,
        checkpoint: dict,
        dataset_folder: str | os.PathLike | None,
        device: torch.device | str,
    ) -> Model:
        """The model of a file whose checkpoint is already read, as `load` has read it."""
        model = cls.__new__(cls)
        model._init(file.absolute(), checkpoint, dataset_folder, device)
        return model

    def _init(
        self,
        file: Path,
        checkpoint: dict,
        dataset_folder: str | os.PathLike | None,
        device: torch.device | str,
    ) -> None:
        options = checkpoint["config"].options
        kind, reciprocal, wrapped = options["model"], False, {}
        if kind == "reciprocal_relations_model":
            wrapped = options[kind]["base_model"]
            kind, reciprocal = wrapped["type"], True
        if kind in CONFIDENCE_KINDS:
            raise ValueError(
                f"{file.stem} is a model of an uncertain knowledge graph ({kind}): it predicts "
                "the confidence of triples, and is a cp4kge.UncertainModel"
            )
        if kind not in SCORERS:
            raise ValueError(
                f"{file.stem} is a model of the kind {kind}, which cp4kge does not score: "
                f"it scores {', '.join(SCORERS)}"
            )
        if not reciprocal and not SCORERS[kind].scores_heads:
            raise ValueError(
                f"{file.stem}: a {kind} model answers head queries only with reciprocal relations"
            )
        weights = checkpoint["model"][0]
        if reciprocal:  # the weights of the model that the reciprocal relations wrap
            prefix = "_base_model."
            weights = {n[len(prefix) :]: w for n, w in weights.items() if n.startswith(prefix)}
        weights = {name: tensor.to(device) for name, tensor in weights.items()}
        self.name, self.kind, self.reciprocal = file.stem, kind, reciprocal
        self.dataset: str = options["dataset"]["name"]
        self._entity_embeddings = _embeddings(weights, "_entity_embedder")
        self._relation_embeddings = _embeddings(weights, "_relation_embedder")
        # an option that is given for the wrapped model comes before that of its kind
        settings = {**(options.get(kind) or {}), **wrapped}
        self._scorer = SCORERS[kind](self._entity_embeddings, weights, settings)

        folder = Path(dataset_folder or file.parent.parent / "datasets" / self.dataset)
        meta = (checkpoint.get("dataset") or {}).get("meta") or {}
        ids = meta.get("entity_ids"), meta.get("relation_ids")
        self.entities, self.relations, triples, _ = _dataset(folder, *ids)
        self.triples = {split: rows.to(device) for split, rows in triples.items()}
        expected = (self.num_entities, self.num_relations * (2 if reciprocal else 1))
        if (len(self._entity_embeddings), len(self._relation_embeddings)) != expected:
            raise ValueError(
                f"the dataset in {folder} has {self.num_entities} entities and "
                f"{self.num_relations} relations, which are not those of {file.stem}"
            )
        if 2 * self.num_relations * self.num_entities**2 >= 2**63:
            raise ValueError("too many entities and relations to number their triples")
        self._entity_ids = {name: i for i, name in enumerate(self.entities)}
        self._relation_ids = {name: i for i, name in enumerate(self.relations)}
        self._known: dict[tuple[str, ...], Tensor] = {}  # splits -> numbers of their answers

    def __repr__(self) -> str:
        return (
            f"Model({self.name}: {self.kind}, {self.num_entities} entities, "
            f"{self.num_relations} relations, on {self.device})"
        )

    @property
    def num_entities(self) -> int:
        """The number of entities: of candidate answers of a query."""
        return len(self.entities)

    @property
    def num_relations(self) -> int:
        """The number of relations."""
        return len(self.relations)

    @property
    def device(self) -> torch.device:
        """The device that the model computes on."""
        return self._entity_embeddings.device

    def relation_embeddings(self) -> Tensor:
        """[R, d] the embedding of every relation as the model stores it: such as the real
        and the imaginary parts of ComplEx, or the matrix of RESCAL as one row. With
        reciprocal relations, the embeddings of a relation for tail and for head queries,
        one after the other. A copy, on the device of the model. They tell which relations
        are similar: see `MergedRelations`."""
        embeddings = self._relation_embeddings.detach()
        if self.reciprocal:
            return torch.cat(embeddings.split(self.num_relations), dim=1)
        return embeddings.clone()

    def entity_ids(self, names: Iterable[str]) -> Tensor:
        """[n] the ids of entities, from their names in the files of the dataset."""
        return self._ids(names, self._entity_ids, "entity")

    def relation_ids(self, names: Iterable[str]) -> Tensor:
        """[n] the ids of relations, from their names in the files of the dataset."""
        return self._ids(names, self._relation_ids, "relation")

    def _ids(self, names: Iterable[str], ids: Mapping[str, int], what: str) -> Tensor:
        if isinstance(names, str):
            names = [names]
        try:
            return torch.tensor([ids[name] for name in names], dtype=torch.long, device=self.device)
        except KeyError as error:
            raise KeyError(f"{self.name} has no {what} {error.args[0]!r}") from None

    def queries(self, split: str) -> Queries:
        """The queries of a split, "train", "valid" or "test": the tail query of every
        triple, then the head query of every triple, with their answers."""
        if split not in self.triples:
            raise ValueError(f"no split {split!r}: there are {', '.join(self.triples)}")
        return Queries.from_triples(self.triples[split])

    @torch.no_grad()
    def logits(self, queries: Queries | str, *, known: Sequence[str]) -> Tensor:
        """[n, E] the logits of every entity as the answer of each query: higher = more
        plausible. `queries` are queries, or the name of a split for all its queries.

        `known` names the splits whose triples are known when the queries are asked, such
        as ["train"]: the answers of a query in these triples are not candidates, and get
        the logit -inf. The answer of the query itself, if it is given, stays a candidate.
        With an empty `known`, every entity is a candidate.

        Score the calibration queries and the queries to predict for with the same
        `known`: the guarantee of conformal prediction needs them to be alike.
        """
        queries = self._on_device(queries)
        splits = self._splits(known)
        out = torch.empty(
            len(queries),
            self.num_entities,
            dtype=self._entity_embeddings.dtype,
            device=self.device,
        )
        # bounds the memory that scoring takes: the logits and the working of a chunk
        step = max(1, CHUNK // max(self.num_entities, self._scorer.working))
        for start in range(0, len(queries), step):
            out[start : start + step] = self._score(queries[start : start + step])
        if splits:
            self._exclude(out, queries, self._answers_in(splits))
        return out

    def batch(
        self, queries: Queries | str, *, known: Sequence[str]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """The queries as the arguments of `Conformal.score`: their logits (see `logits`),
        relations, directions and answers, on the device of the model. For example::

            cp.calibrate(cp.score(*model.batch("valid", known=["train"])))
        """
        queries = self._on_device(queries)
        logits = self.logits(queries, known=known)
        return logits, queries.relations, queries.directions, queries.answers

    def batches(
        self, queries: Queries | str, *, known: Sequence[str], batch_size: int = 1024
    ) -> Sequence[tuple[Tensor, Tensor, Tensor, Tensor | None]]:
        """The queries a batch at a time, each as `batch` gives it: a sequence of batches
        of `batch_size` queries, whose logits are computed when a batch is asked for, and
        not kept. It can be read any number of times, and is what `evaluate_splits`
        takes."""
        if batch_size < 1:
            raise ValueError(f"batch_size is {batch_size}")
        return _Batches(self, self._on_device(queries), self._splits(known), batch_size)

    def _on_device(self, queries: Queries | str) -> Queries:
        if isinstance(queries, str):
            queries = self.queries(queries)
        queries = queries.to(self.device)
        limits = (
            ("anchors", queries.anchors, self.num_entities),
            ("relations", queries.relations, self.num_relations),
            ("directions", queries.directions, 2),
            ("answers", queries.answers, self.num_entities),
        )
        for what, ids, limit in limits:
            if ids is not None and len(ids) and not (ids.min() >= 0 and ids.max() < limit):
                raise ValueError(f"the {what} of the queries are not all in 0 ... {limit - 1}")
        return queries

    def _splits(self, known: Sequence[str]) -> tuple[str, ...]:
        splits = (known,) if isinstance(known, str) else tuple(known)
        unknown = [split for split in splits if split not in self.triples]
        if unknown:
            raise ValueError(f"no split {unknown[0]!r}: there are {', '.join(self.triples)}")
        return tuple(sorted(set(splits)))

    def _score(self, queries: Queries) -> Tensor:
        """[n, E] the logits of every entity for the queries, known or not."""
        entities, relations = self._entity_embeddings, self._relation_embeddings
        out = torch.empty(len(queries), self.num_entities, dtype=entities.dtype, device=self.device)
        tail = queries.directions == TAIL
        if tail.any():
            anchors, asked = entities[queries.anchors[tail]], queries.relations[tail]
            out[tail] = self._scorer.tails(anchors, relations[asked])
        if not tail.all():
            anchors, asked = entities[queries.anchors[~tail]], queries.relations[~tail]
            if self.reciprocal:  # the head of a triple is the tail of its reciprocal relation
                out[~tail] = self._scorer.tails(anchors, relations[asked + self.num_relations])
            else:
                out[~tail] = self._scorer.heads(relations[asked], anchors)
        return out

    def _first_code(self, queries: Queries) -> Tensor:
        """[n] the number of each query with entity 0 as its answer: a query and an answer
        have the number _first_code + answer."""
        query = queries.directions * self.num_relations + queries.relations
        return (query * self.num_entities + queries.anchors) * self.num_entities

    def _answers_in(self, splits: tuple[str, ...]) -> Tensor:
        """The numbers of all queries and answers in the triples of these splits, sorted."""
        if splits not in self._known:
            codes = []
            for split in splits:
                heads, _, tails = self.triples[split].T
                queries = Queries.from_triples(self.triples[split])
                codes.append(self._first_code(queries) + torch.cat([tails, heads]))
            self._known[splits] = torch.cat(codes).unique()
        return self._known[splits]

    def _exclude(self, logits: Tensor, queries: Queries, codes: Tensor) -> None:
        """Sets the logits of the known answers of the queries to -inf, in place, but not
        the logit of the answer of a query."""
        first = self._first_code(queries)
        start = torch.searchsorted(codes, first)
        counts = torch.searchsorted(codes, first + self.num_entities) - start
        rows = torch.repeat_interleave(torch.arange(len(queries), device=self.device), counts)
        nth = torch.arange(len(rows), device=self.device) - (counts.cumsum(0) - counts)[rows]
        columns = codes[start[rows] + nth] - first[rows]
        if queries.answers is None:
            logits[rows, columns] = -torch.inf
        else:
            index = queries.answers[:, None]
            own = logits.gather(1, index)
            logits[rows, columns] = -torch.inf
            logits.scatter_(1, index, own)


class _Batches(Sequence):
    """The queries of a model in batches: a sequence whose batches are made when they are
    asked for."""

    def __init__(self, model: Model, queries: Queries, known: tuple[str, ...], batch_size: int):
        self.model, self.queries, self.known, self.batch_size = model, queries, known, batch_size

    def __len__(self) -> int:
        return math.ceil(len(self.queries) / self.batch_size)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(len(self))[index]]
        start = range(len(self))[index] * self.batch_size  # IndexError beyond the last batch
        return self.model.batch(self.queries[start : start + self.batch_size], known=self.known)


@overload
def load(
    model: str | os.PathLike,
    *,
    kind: type[Model],
    device: torch.device | str = "cpu",
    data: str | os.PathLike | None = None,
    dataset_folder: str | os.PathLike | None = None,
) -> Model: ...
@overload
def load(
    model: str | os.PathLike,
    *,
    kind: type[UncertainModel],
    device: torch.device | str = "cpu",
    data: str | os.PathLike | None = None,
    dataset_folder: str | os.PathLike | None = None,
) -> UncertainModel: ...
@overload
def load(
    model: str | os.PathLike,
    *,
    kind: None = None,
    device: torch.device | str = "cpu",
    data: str | os.PathLike | None = None,
    dataset_folder: str | os.PathLike | None = None,
) -> Model | UncertainModel: ...
def load(
    model: str | os.PathLike,
    *,
    kind: type[Model] | type[UncertainModel] | None = None,
    device: torch.device | str = "cpu",
    data: str | os.PathLike | None = None,
    dataset_folder: str | os.PathLike | None = None,
) -> Model | UncertainModel:
    """A downloaded model, with the triples of its dataset.

    `model` is the name of a downloaded model (`cp4kge download wnrr-complex` on the
    command line, or `cp4kge.download`), such as "wnrr-complex", or the path of a
    checkpoint file. `data` is the folder of the downloads, in which a name is looked for:
    by default that of `data_folder`. `dataset_folder` is the folder of the dataset of the
    model, if it is not where the downloads store it (see `Model`).

    The models are checkpoints of LibKGE. Those of link prediction, of the kinds DistMult,
    ComplEx, RESCAL, TransE, RotatE and ConvE, load as a `Model`; those of uncertain
    knowledge graphs, UKGE, PASSLEAF and BEUrRE, as an `UncertainModel`. For example::

        model = cp4kge.load("wnrr-complex", device="cuda")

    `kind` is optional: the class that the model is to be, `Model` or `UncertainModel`. A
    model of the other class is then refused. It also tells a type checker the class of
    the result, which it cannot read off a name::

        model = cp4kge.load("cn15k-ukge_logi-seed0", kind=cp4kge.UncertainModel)
    """
    from cp4kge.uncertain import UncertainModel  # it imports this module

    if kind not in (None, Model, UncertainModel):
        raise TypeError(f"kind is {kind!r}, not cp4kge.Model or cp4kge.UncertainModel")
    file = Path(model)
    if not file.is_file():
        if file.suffix == ".pt" or len(file.parts) != 1:
            raise FileNotFoundError(f"no checkpoint file {file}")
        folder = data_folder(data) / "models"
        file = folder / f"{model}.pt"
        if not file.is_file():
            if str(model) not in MODELS:
                what = (
                    "a dataset, not a model" if str(model) in DATASETS else "no model to download"
                )
                raise FileNotFoundError(
                    f"no model {model} in {folder}, and {model} is {what}: `cp4kge list models` "
                    "shows the models"
                )
            there = "" if data is None else f" --dir {data}"
            raise FileNotFoundError(
                f"no model {model} in {folder}: download it with `cp4kge download {model}{there}` "
                "(in Python, cp4kge.download), or name the folder of your downloads with "
                "`data` or the environment variable CP4KGE_HOME"
            )
    checkpoint = _read(file)
    uncertain = checkpoint["config"].options["model"] in CONFIDENCE_KINDS
    # a model of the other class than `kind`: its class says so
    made: type[Model] | type[UncertainModel] = kind or (UncertainModel if uncertain else Model)
    return made._of(file, checkpoint, dataset_folder, device)


def _embeddings(weights: Mapping[str, Tensor], embedder: str) -> Tensor:
    """The embeddings of an embedder, whose name has changed between versions of LibKGE."""
    for name in (f"{embedder}._embeddings.weight", f"{embedder}.embeddings.weight"):
        if name in weights:
            return weights[name]
    raise ValueError(f"the checkpoint has no embeddings {embedder}")


def _dataset(
    folder: Path, entity_names: Sequence[str] | None, relation_names: Sequence[str] | None
) -> tuple[list[str], list[str], dict[str, Tensor], dict[str, Tensor]]:
    """The names of the entities and of the relations, in the order of their ids, the
    triples of the splits as ids, and the confidences of the triples of the splits whose
    files have them, in a fourth column (uncertain knowledge graphs).

    A checkpoint that holds the names gives the ids. Without them, entities and relations
    are numbered as LibKGE numbers them when it prepares a dataset: by first appearance in
    train.txt, valid.txt, test.txt; in a line, the head before the tail.
    """
    entities = {name: i for i, name in enumerate(entity_names or ())}
    relations = {name: i for i, name in enumerate(relation_names or ())}

    def id_of(name: str, ids: dict[str, int], given: Sequence[str] | None) -> int:
        return ids.setdefault(name, len(ids)) if given is None else ids[name]

    triples, confidences = {}, {}
    for split in SPLITS:
        file = folder / f"{split}.txt"
        if not file.is_file():
            # the command stores a dataset in <dir>/datasets/<name>: only for such a folder
            command = f"`cp4kge download {folder.name} --dir {folder.parent.parent}`"
            downloaded_here = folder.name in DATASETS and folder.parent.name == "datasets"
            download = f"download the dataset with {command}, or " if downloaded_here else ""
            raise FileNotFoundError(
                f"no file {file}: {download}name the folder of the dataset with `dataset_folder`"
            )
        rows, fourth = [], []
        with open(file, encoding="utf-8") as lines:  # text mode: \r\n is read as \n
            for line in lines:
                if not line.strip():
                    continue
                columns = line.rstrip("\n").split("\t")
                head, relation, tail = columns[:3]
                fourth.extend(columns[3:4])
                try:
                    row = (
                        id_of(head, entities, entity_names),
                        id_of(relation, relations, relation_names),
                        id_of(tail, entities, entity_names),
                    )
                except KeyError as error:
                    raise ValueError(
                        f"{file} has {error.args[0]!r}, which the model does not know: "
                        "is this the dataset of the model?"
                    ) from None
                rows.append(row)
        triples[split] = torch.tensor(rows, dtype=torch.long).reshape(-1, 3)
        if rows and len(fourth) == len(rows):
            try:
                values = [float(confidence) for confidence in fourth]
            except ValueError:
                continue  # a fourth column that holds something else
            confidences[split] = torch.tensor(values, dtype=torch.float64)
    return list(entities), list(relations), triples, confidences


class _Config:
    """Stands in for the class of LibKGE that holds the configuration of a checkpoint:
    reading a checkpoint needs a class of that name, and of it only `options`."""

    options: dict[str, Any]


_Config.__module__, _Config.__name__, _Config.__qualname__ = "kge.config", "Config", "Config"

# what the checkpoints are made of, besides tensors and plain Python containers
_ALLOWED = {
    ("kge.config", "Config"): _Config,
    ("collections", "OrderedDict"): OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    **{("torch", f"{kind}Storage"): getattr(torch, f"{kind}Storage") for kind in ("Float", "Long")},
}


class _Unpickler(pickle.Unpickler):
    """Reads a checkpoint without running code of the file: it makes only objects of the
    classes in _ALLOWED."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"the file asks for {module}.{name}: not a checkpoint")
        return _ALLOWED[module, name]


class _Pickle:
    """What `torch.load` needs of the module `pickle`, with the unpickler above."""

    __name__ = "pickle"
    Unpickler = _Unpickler

    @staticmethod
    def load(file, **options: Any) -> Any:
        return _Unpickler(file, **options).load()


def _read(file: Path) -> dict[str, Any]:
    """The contents of a checkpoint file, on the CPU. No code of the file is run: PyTorch
    2.5 and later read it as weights only, with the class of the configuration allowed;
    before that, the unpickler above does the same."""
    try:
        if zipfile.is_zipfile(file):
            with zipfile.ZipFile(file) as archive:  # PyTorch would load it as a program
                if any(Path(name).name == "constants.pkl" for name in archive.namelist()):
                    raise pickle.UnpicklingError("a TorchScript archive")
        if hasattr(torch.serialization, "safe_globals"):
            with torch.serialization.safe_globals([_Config]):
                checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        else:
            checkpoint = _read_restricted(file)
    except (FileNotFoundError, IsADirectoryError, PermissionError):  # it cannot be opened
        raise
    except Exception as error:  # whatever PyTorch makes of a file that is not a checkpoint
        reason = str(error) or type(error).__name__
        raise ValueError(f"{file} is not a checkpoint that cp4kge can read: {reason}") from error
    made = False
    if isinstance(checkpoint, dict):
        try:
            config, weights = checkpoint["config"], checkpoint["model"][0]
            made = isinstance(config.options, dict) and isinstance(weights, dict)
        except (AttributeError, IndexError, KeyError, TypeError):
            pass
    if not made:
        raise ValueError(f"{file} is not a checkpoint of LibKGE")
    return checkpoint


def _read_restricted(file: Path) -> Any:
    """The contents of a file, made of the classes in _ALLOWED only."""
    return torch.load(file, map_location="cpu", pickle_module=_Pickle, weights_only=False)
