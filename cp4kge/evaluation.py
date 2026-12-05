"""Coverage and size of prediction sets.

The metrics are those of two numbers per query: whether its set contains its answer, and
how many entities its set holds. They do not depend on how the sets were made.
"""

from __future__ import annotations

from torch import Tensor

from cp4kge.scores import HEAD, TAIL


def metrics(
    covered: Tensor,
    size: Tensor,
    relations: Tensor,
    alpha: float,
    directions: Tensor | None = None,
    min_queries: int = 10,
    queries: Tensor | None = None,
) -> dict[str, float]:
    """Coverage and size of prediction sets: overall, per relation, and per direction if
    the `directions` [n] of the queries are given.

    `covered` [n]: the set of the query contains its answer; `size` [n]: the number of
    entities in it; `relations` [n]: the relation of the query. The metrics per relation
    are over the relations with at least `min_queries` queries (their number: relations).
    If a query has several rows, such as one per random split, `queries` [n] names the
    query of each row: the rows are pooled, so the coverage of a relation is its average
    over the splits, and a relation needs `min_queries` distinct queries.

    - covgap: the mean absolute difference between their coverage and 1 - alpha
    - ucr: the fraction of relations whose coverage is below 1 - alpha
    - ucg: the mean shortfall of these relations (0 if there are none)
    - cond_size: the mean over the relations of their mean set size
    """
    # first to the CPU: an Apple GPU has no double precision
    covered, size, relations = covered.cpu().double(), size.cpu().double(), relations.cpu()
    out = {
        "coverage": covered.mean(),
        "size": size.mean(),
        "empty": (size == 0).double().mean(),
        "singleton": (size == 1).double().mean(),
    }
    if directions is not None:
        directions = directions.cpu()
        for name, direction in (("tail", TAIL), ("head", HEAD)):
            out[f"coverage_{name}"] = covered[directions == direction].mean()
            out[f"size_{name}"] = size[directions == direction].mean()

    _, relation = relations.unique(return_inverse=True)  # 0, 1, ... per relation
    rows = relation.bincount().double()
    distinct = rows
    if queries is not None:
        queries = queries.cpu()
        stride = queries.max() + 1
        pairs = (relation * stride + queries).unique()  # (relation, query), once each
        distinct = pairs.div(stride, rounding_mode="floor").bincount()
    keep = distinct >= min_queries
    coverage = (relation.bincount(weights=covered) / rows)[keep]
    gaps = (1 - alpha) - coverage
    under = gaps > 1e-12  # tolerance: coverage may equal 1 - alpha up to rounding
    out |= {
        "covgap": gaps.abs().mean(),
        "ucr": under.double().mean(),
        "ucg": gaps[under].mean() if under.any() else gaps.new_zeros(()),
        "cond_size": (relation.bincount(weights=size) / rows)[keep].mean(),
        "relations": keep.sum(),
    }
    return {name: value.item() for name, value in out.items()}
