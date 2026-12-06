"""Coverage and size of prediction sets, and coverage and width of prediction intervals.

The metrics are those of two numbers per query: whether its set contains its answer, and
how many entities its set holds; or, of a triple of an uncertain knowledge graph, whether
its interval contains its confidence, and how wide the interval is. They do not depend on
how the sets or the intervals were made.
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

    out |= _per_relation(covered, size, relations, alpha, min_queries, queries, "cond_size")
    return {name: value.item() for name, value in out.items()}


def interval_metrics(
    covered: Tensor,
    width: Tensor,
    relations: Tensor,
    alpha: float,
    min_triples: int = 10,
    triples: Tensor | None = None,
) -> dict[str, float]:
    """Coverage and width of prediction intervals: overall and per relation.

    `covered` [n]: the interval of the triple contains its confidence; `width` [n]: the
    width of the interval; `relations` [n]: the relation of the triple. The metrics per
    relation are over the relations with at least `min_triples` triples (their number:
    relations). If a triple has several rows, such as one per random split, `triples` [n]
    names the triple of each row, and the rows are pooled as in `metrics`.

    - full: the fraction of intervals that are all of [0, 1]
    - covgap, ucr, ucg: as in `metrics`
    - cond_width: the mean over the relations of their mean width
    """
    covered, width, relations = covered.cpu().double(), width.cpu().double(), relations.cpu()
    out = {
        "coverage": covered.mean(),
        "width": width.mean(),
        "full": (width >= 1).double().mean(),
    }
    out |= _per_relation(covered, width, relations, alpha, min_triples, triples, "cond_width")
    return {name: value.item() for name, value in out.items()}


def _per_relation(
    covered: Tensor,
    size: Tensor,
    relations: Tensor,
    alpha: float,
    min_queries: int,
    queries: Tensor | None,
    name: str,
) -> dict[str, Tensor]:
    """The metrics per relation, over the relations with at least `min_queries` distinct
    queries; `name` is that of the mean over the relations of their mean `size`."""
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
    return {
        "covgap": gaps.abs().mean(),
        "ucr": under.double().mean(),
        "ucg": gaps[under].mean() if under.any() else gaps.new_zeros(()),
        name: (relation.bincount(weights=size) / rows)[keep].mean(),
        "relations": keep.sum(),
    }
