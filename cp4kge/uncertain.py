"""Trained models of uncertain knowledge graphs: the confidence that a model predicts of
triples.

In an uncertain knowledge graph, every triple has a confidence in [0, 1]. An
`UncertainModel` is a trained model with the triples of its dataset and their
confidences. It predicts the confidence of triples, which is what `UnKGCP.score` takes.

The models are checkpoints in the format of LibKGE of two kinds: UKGE (Chen et al., 2019),
which PASSLEAF (Chen et al., 2021) trains differently, and BEUrRE (Chen et al., 2021).
They are read and scored with PyTorch alone, as the models of link prediction are.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from cp4kge.models import CONFIDENCE_KINDS, SPLITS, _dataset, _embeddings, _read

EULER_GAMMA = 0.57721566490153286060


class UncertainModel:
    """A trained model of an uncertain knowledge graph, and the triples of its dataset
    with their confidences. `load` makes it from the name of a downloaded model.

    `file` is a checkpoint of the kind UKGE or BEUrRE, in the format of LibKGE.
    `dataset_folder` is the folder with train.txt, valid.txt and test.txt of its dataset,
    whose lines hold a triple and its confidence: by default `datasets/<name of the
    dataset>` next to the folder of the file, which is where `cp4kge download` stores
    it. The model computes on `device`.

    `name` is the name of the model; `kind` its kind, "ukge" or "beurre"; `output` how a
    UKGE model maps its score to a confidence, "logi" (the logistic function) or "rect"
    (cut to [0, 1]), and None for BEUrRE; `dataset` the name of its dataset. `entities`
    and `relations` are the names of the entities and of the relations, in the order of
    their ids. `triples` holds the triples [m, 3] (head, relation, tail) of "train",
    "valid" and "test", as ids, and `confidences` their confidences [m], in double precision
    (on the CPU, if the model is on an Apple GPU).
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
    ) -> UncertainModel:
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
        kind = options["model"]
        if kind not in CONFIDENCE_KINDS:
            raise ValueError(
                f"{file.stem} is a model of the kind {kind}, not of an uncertain knowledge "
                f"graph ({', '.join(CONFIDENCE_KINDS)}): it is a cp4kge.Model"
            )
        settings: Mapping[str, Any] = options.get(kind) or {}
        weights = {name: tensor.to(device) for name, tensor in checkpoint["model"][0].items()}
        self.name, self.kind = file.stem, kind
        self.dataset: str = options["dataset"]["name"]
        self.output: str | None = None
        self._entity_embeddings = _embeddings(weights, "_entity_embedder")
        self._relation_embeddings = _embeddings(weights, "_relation_embedder")
        entity_size = self._entity_embeddings.shape[1]
        relation_size = self._relation_embeddings.shape[1]
        if kind == "ukge":
            self.output = settings.get("output", "logi")
            if self.output not in ("logi", "rect"):
                raise ValueError(
                    f"{file.stem}: the output of UKGE is logi or rect, not {self.output}"
                )
            if entity_size != relation_size:
                raise ValueError(
                    f"{file.stem}: entity embeddings of size {entity_size} and relation "
                    f"embeddings of size {relation_size}"
                )
            self._weight, self._bias = weights["_scorer.weight"], weights["_scorer.bias"]
        else:
            self._beta = float(settings.get("gumbel_beta", 0.01))
            if entity_size % 2 or relation_size != 2 * entity_size:
                raise ValueError(
                    f"{file.stem}: BEUrRE needs entity embeddings of size 2d and relation "
                    f"embeddings of size 4d, not {entity_size} and {relation_size}"
                )

        folder = Path(dataset_folder or file.parent.parent / "datasets" / self.dataset)
        meta = (checkpoint.get("dataset") or {}).get("meta") or {}
        ids = meta.get("entity_ids"), meta.get("relation_ids")
        self.entities, self.relations, triples, confidences = _dataset(folder, *ids)
        missing = [split for split in SPLITS if split not in confidences and len(triples[split])]
        if missing:
            raise ValueError(
                f"{folder / (missing[0] + '.txt')} has no confidences: an uncertain knowledge "
                "graph has the confidence of each triple in a fourth column"
            )
        self.triples = {split: rows.to(device) for split, rows in triples.items()}
        for split in SPLITS:  # a split without triples
            confidences.setdefault(split, torch.empty(0, dtype=torch.float64))
        # in double precision, which an Apple GPU does not have: they stay on the CPU there
        on_mps = torch.device(device).type == "mps"
        self.confidences = {
            split: values if on_mps else values.to(device) for split, values in confidences.items()
        }
        expected = (len(self.entities), len(self.relations))
        if (len(self._entity_embeddings), len(self._relation_embeddings)) != expected:
            raise ValueError(
                f"the dataset in {folder} has {expected[0]} entities and {expected[1]} "
                f"relations, which are not those of {file.stem}"
            )
        self._entity_ids = {name: i for i, name in enumerate(self.entities)}
        self._relation_ids = {name: i for i, name in enumerate(self.relations)}

    def __repr__(self) -> str:
        return (
            f"UncertainModel({self.name}: {self.kind}, {self.num_entities} entities, "
            f"{self.num_relations} relations, on {self.device})"
        )

    @property
    def num_entities(self) -> int:
        """The number of entities."""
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
        """[R, d] the embedding of every relation as the model stores it: for BEUrRE, the
        translation and the scale of the box of the head, then those of the tail. A copy,
        on the device of the model. They tell which relations are similar: see
        `MergedRelations`."""
        return self._relation_embeddings.detach().clone()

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

    @torch.no_grad()
    def confidence(self, triples: Tensor | str, batch_size: int = 1 << 16) -> Tensor:
        """[m] the confidence in [0, 1] that the model predicts of triples: of the triples
        [m, 3] (head, relation, tail) given as ids, or of those of a split, "train",
        "valid" or "test". They are computed `batch_size` triples at a time."""
        triples = self._triples(triples)
        if triples.dim() != 2 or triples.shape[1] != 3:
            raise ValueError(f"triples of the shape {tuple(triples.shape)}, not [m, 3]")
        triples = triples.to(self.device)
        for column, size, what in (
            (0, self.num_entities, "head"),
            (1, self.num_relations, "relation"),
            (2, self.num_entities, "tail"),
        ):
            ids = triples[:, column]
            if len(ids) and not 0 <= int(ids.min()) <= int(ids.max()) < size:
                raise ValueError(f"a {what} of the triples is not one of the {size} of the model")
        entities, relations = self._entity_embeddings, self._relation_embeddings
        parts = []
        for start in range(0, len(triples), batch_size):
            heads, asked, tails = triples[start : start + batch_size].T
            parts.append(self._confidence(entities[heads], relations[asked], entities[tails]))
        return torch.cat(parts) if parts else entities.new_empty(0)

    def batch(self, triples: Tensor | str) -> tuple[Tensor, Tensor, Tensor | None]:
        """The triples of a split, or triples [m, 3] given as ids, as the arguments of
        `UnKGCP.score`: (predicted confidences, relations, true confidences). The true
        confidences are those of the split; None for triples given as ids."""
        rows = self._triples(triples).to(self.device)
        confidences = self.confidences[triples] if isinstance(triples, str) else None
        return self.confidence(rows), rows[:, 1], confidences

    def _triples(self, triples: Tensor | str) -> Tensor:
        if isinstance(triples, str):
            if triples not in self.triples:
                raise ValueError(f"no split {triples!r}: there are {', '.join(self.triples)}")
            return self.triples[triples]
        return triples

    def _confidence(self, heads: Tensor, relations: Tensor, tails: Tensor) -> Tensor:
        """[n] the confidences of triples, from the embeddings of their heads [n, d],
        relations and tails."""
        if self.kind == "ukge":
            # UKGE: the score of DistMult, mapped affinely, then to [0, 1]
            score = self._weight * (heads * relations * tails).sum(-1) + self._bias
            return score.sigmoid() if self.output == "logi" else score.clamp(0, 1)
        # BEUrRE: P(box of the head | box of the tail), the volume of their intersection
        # over that of the box of the tail; Gumbel boxes (Dasgupta et al., 2020). The
        # operations are in the order of the code of BEUrRE, whose models these are.
        head_translation, head_scale, tail_translation, tail_scale = relations.chunk(4, dim=-1)
        low1, high1, _ = _box(heads, head_translation, head_scale)
        low2, high2, width2 = _box(tails, tail_translation, tail_scale)
        beta = self._beta
        low = beta * _logsumexp(low1 / beta, low2 / beta)
        low = torch.max(low, torch.max(low1, low2))
        high = -beta * _logsumexp(-high1 / beta, -high2 / beta)
        high = torch.min(high, torch.min(high1, high2))
        log_confidence = self._log_volume(high - low) - self._log_volume(width2)
        return log_confidence.exp().clamp(max=1)  # in single precision it can exceed 1 by 1e-6

    def _log_volume(self, width: Tensor) -> Tensor:
        """[n] the log of the expected volume of Gumbel boxes with the sides `width` [n, d]."""
        side = F.softplus(width - 2 * EULER_GAMMA * self._beta)
        return side.clamp_min(torch.finfo(width.dtype).tiny).log().sum(-1)


def _logsumexp(x: Tensor, y: Tensor) -> Tensor:
    """log(exp(x) + exp(y)), computed as BEUrRE does: torch.logaddexp differs in the last
    bits."""
    return torch.logsumexp(torch.stack(torch.broadcast_tensors(x, y)), 0)


def _box(entity: Tensor, translation: Tensor, scale: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The lower corner, the upper corner and the width of the box of entities, mapped by a
    relation: an entity embedding holds the lower corner and the log of the width of its
    box."""
    low, log_width = entity.chunk(2, dim=-1)
    width = (low + log_width.exp()) - low  # as BEUrRE, which stores the upper corner
    low = low + translation
    width = width * scale.relu()
    return low, low + width, width
