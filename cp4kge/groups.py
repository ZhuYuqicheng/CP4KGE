"""Groups of queries, for a threshold per group: the scores of queries -> [n] the group of
each query. A grouping can also be learned from the calibration queries (`LearnedGrouping`),
as the groups of relations of `MergedRelations` are."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import Tensor

from cp4kge.scores import Scores

#: A grouping: any function of the scores of queries that returns the group of each
#: query, as integers [n].
Grouping = Callable[[Scores], Tensor]


class WithRelations(Protocol):
    """What a grouping by relation needs of queries: their relations. The scores of
    queries have them (`Scores`), and so have the residuals of the triples of an
    uncertain knowledge graph (`Residuals`), which these groupings therefore group too."""

    @property
    def relations(self) -> Tensor:
        """[n] the relation of each query."""
        ...


def marginal(queries: WithRelations) -> Tensor:
    """One group: all queries share a threshold."""
    return torch.zeros_like(queries.relations)


def by_relation(queries: WithRelations) -> Tensor:
    """One group per relation: the queries of a relation share a threshold."""
    return queries.relations


def by_direction(queries: Scores) -> Tensor:
    """One group per direction: the tail queries share a threshold, and the head queries
    another. Needs the directions of the queries."""
    if queries.directions is None:
        raise ValueError("the directions of these queries are not known")
    return queries.directions


class LearnedGrouping(Protocol):
    """A grouping that is learned from the calibration queries: `fit` returns the
    grouping, which `Conformal.calibrate` then uses for the calibration queries and
    keeps for the new ones."""

    def fit(self, calibration: Scores) -> Grouping:
        """The grouping, learned from the scores of the calibration queries."""
        ...


def fitted(groups: Any, calibration: Any) -> Any:
    """The grouping of a predictor for these calibration queries: `groups` itself, or what
    it learns from the queries if it is a `LearnedGrouping`."""
    fit = getattr(groups, "fit", None)
    return groups if fit is None else fit(calibration)


@dataclass(frozen=True, eq=False)
class RelationGroups:
    """Groups of relations: the queries of relation r are in group `table[r]`."""

    table: Tensor
    """[R] the group of each relation."""

    def __call__(self, queries: WithRelations) -> Tensor:
        """[n] the group of each query: that of its relation."""
        relations = queries.relations.long()
        if len(relations) and not 0 <= int(relations.min()) <= int(relations.max()) < len(
            self.table
        ):
            raise ValueError(f"a query has a relation that is not one of the {len(self.table)}")
        return self.table.to(relations.device)[relations]


class MergedRelations:
    """One group per relation that has at least `min_size` calibration queries; every
    other relation joins the most similar of those relations (Algorithm 1 of CondKGCP;
    Zhu et al., 2025). A relation with few calibration queries then shares the threshold
    of a group that is large enough, instead of getting sets of all candidates.

    The most similar relation is the one whose embedding is nearest in L1 distance.
    `embeddings` [R, d] are those of the relations, such as
    `Model.relation_embeddings`. A group is named by its relation that has enough
    queries. A relation without calibration queries is merged too. If no relation has
    `min_size` calibration queries, all relations form one group, named by the relation
    with the most calibration queries. For example::

        groups = MergedRelations(model.relation_embeddings(), min_size=100)
        cp = Conformal(Softmax(), alpha=0.1, groups=groups)
    """

    def __init__(self, embeddings: Tensor, min_size: int):
        if embeddings.dim() != 2 or len(embeddings) == 0:
            raise ValueError(
                f"the embeddings have the shape {tuple(embeddings.shape)}, not [relations, d]"
            )
        if min_size < 1:
            raise ValueError(f"min_size is {min_size}, not at least 1")
        self.min_size = min_size
        embeddings = embeddings.detach().float()
        self._distances = torch.cdist(embeddings, embeddings, p=1)  # [R, R], once per model

    def __repr__(self) -> str:
        return f"MergedRelations({len(self._distances)} relations, min_size={self.min_size})"

    def fit(self, calibration: WithRelations) -> RelationGroups:
        """The groups of relations, from the number of calibration queries of each
        relation."""
        num_relations, device = len(self._distances), self._distances.device
        relations = calibration.relations.to(device).long()
        negative = len(relations) > 0 and int(relations.min()) < 0
        counts = torch.bincount(relations.clamp(min=0), minlength=num_relations)
        if negative or len(counts) > num_relations:
            raise ValueError(
                f"a calibration query has a relation that is not one of the {num_relations} "
                "of the embeddings"
            )
        large = counts >= self.min_size
        if not large.any():
            return RelationGroups(torch.full_like(counts, int(counts.argmax())))
        nearest = large.nonzero().squeeze(1)[self._distances[:, large].argmin(1)]
        own = torch.arange(num_relations, device=device)
        return RelationGroups(torch.where(large, own, nearest))
