"""Groups of queries, for a threshold per group: the scores of queries -> [n] the group of
each query."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from cp4kge.scores import Scores

#: A grouping: any function of the scores of queries that returns the group of each
#: query, as integers [n].
Grouping = Callable[[Scores], Tensor]


def marginal(queries: Scores) -> Tensor:
    """One group: all queries share a threshold."""
    return torch.zeros_like(queries.relations)


def by_relation(queries: Scores) -> Tensor:
    """One group per relation: the queries of a relation share a threshold."""
    return queries.relations


def by_direction(queries: Scores) -> Tensor:
    """One group per direction: the tail queries share a threshold, and the head queries
    another. Needs the directions of the queries."""
    if queries.directions is None:
        raise ValueError("the directions of these queries are not known")
    return queries.directions
