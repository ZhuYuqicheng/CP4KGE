"""Evaluation over random splits of queries, without keeping the scores of all candidates.

The usual protocol to measure a conformal predictor splits queries whose answers are known
at random into a calibration part and an evaluation part, many times: one split is noisy.
Keeping the scores of all candidates of all queries to split them again and again takes
`queries x entities` numbers. Here the queries are scored twice instead, a batch at a
time: first for the score of the answer of each query, which gives the thresholds of every
split; then for the sizes of the sets, which are counted and not kept.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator

import torch
from torch import Tensor

from cp4kge.conformal import (
    Conformal,
    _answer_scores,
    _group_quantiles,
    _in_set,
    _sizes,
    _values,
)
from cp4kge.evaluation import metrics
from cp4kge.groups import fitted
from cp4kge.scores import Scores, random_part

# logits, relations, directions, answers: the arguments of Conformal.score
Batch = tuple[Tensor, Tensor, Tensor | None, Tensor | None]


def evaluate_splits(
    cp: Conformal,
    batches: Iterable[Batch] | Callable[[], Iterable[Batch]],
    splits: int = 100,
    fraction: float = 0.5,
    seed: int = 0,
    min_queries: int = 10,
) -> dict[str, float]:
    """The metrics of the predictor over random splits of queries whose answers are known
    (see `metrics`): it is calibrated on a random `fraction` of the queries and evaluated
    on the others, `splits` times, and the evaluations are pooled.

    `batches` gives the queries a batch at a time, each as the arguments of
    `Conformal.score`: (logits, relations, directions, answers), where directions may be
    None. It is read twice, and must give the same batches both times: the batches of a
    model (`Model.batches`), a list of batches, or a function that returns the batches
    when it is called, such as a generator function. The predictor is left as it is: it
    need not be calibrated, and its thresholds are not changed. A grouping that is learned
    (`MergedRelations`) is learned anew from the calibration queries of every split.

    The same `seed` gives the same splits, and the same random numbers of a randomized
    score. Split i is that of `Scores.split` with the generator seed `seed * splits + i`.
    """
    hooks = ("_learn", "_set_thresholds", "covers")  # else evaluated as `Conformal`
    if any(getattr(type(cp), hook) is not getattr(Conformal, hook) for hook in hooks):
        raise NotImplementedError(
            f"evaluate_splits does not evaluate {type(cp).__name__} yet: calibrate and "
            "evaluate it split by split (Scores.split)"
        )
    if splits < 1:
        raise ValueError(f"{splits} splits")
    if not 0 < fraction < 1:
        raise ValueError(f"fraction is {fraction}, not in (0, 1)")

    if isinstance(batches, tuple) and batches and isinstance(batches[0], Tensor):
        raise ValueError(
            "this is one batch: give the batches of a model (Model.batches) or a list of "
            "batches, such as [batch]"
        )
    if not callable(batches) and iter(batches) is batches:
        raise ValueError(
            "the batches can be read only once (a generator?): give a list of batches, or "
            "a function that returns them"
        )

    def scored(answers_only: bool) -> Iterator[Scores]:
        # its own seed, after those of the splits: the same random numbers in both passes
        generator = torch.Generator().manual_seed((seed + 1) * splits)
        for batch in batches() if callable(batches) else batches:
            yield cp.score(*batch, generator, answers_only=answers_only)

    # first pass: the score of the answer of each query, and so the thresholds of each split
    parts = list(scored(answers_only=True))
    if not parts:
        raise ValueError("the batches hold no queries")
    queries = Scores.concat(parts)
    answer_scores = _answer_scores(queries)
    n, device = len(queries), answer_scores.device
    tested = torch.empty(splits, n, dtype=torch.bool, device=device)
    thresholds = answer_scores.new_empty(splits, n)  # of each query, in each split
    for i in range(splits):
        calibration = random_part(n, fraction, torch.Generator().manual_seed(seed * splits + i))
        calibration = calibration.to(device)
        part = queries[calibration]
        grouping = fitted(cp.groups, part)
        learned = _group_quantiles(_answer_scores(part), grouping(part), cp.alpha)
        keys, group = grouping(queries).unique(return_inverse=True)
        of_groups = [learned.get(key, math.inf) for key in keys.tolist()]
        thresholds[i] = thresholds.new_tensor(of_groups)[group]
        tested[i] = ~calibration

    # second pass: coverage and set size of each query, for the thresholds of all splits
    covered = torch.empty(splits, n, dtype=torch.bool, device=device)
    size = torch.empty(splits, n, dtype=torch.long, device=device)
    start = 0
    for k, batch in enumerate(scored(answers_only=False)):
        if k >= len(parts) or not torch.equal(batch.relations, parts[k].relations):
            raise ValueError("the batches were not the same the second time they were read")
        rows = slice(start, start + len(batch))
        of_batch = thresholds[:, rows].T  # [queries of the batch, splits]
        covered[:, rows] = _in_set(_answer_scores(batch)[:, None], of_batch).T
        size[:, rows] = _sizes(_values(batch), of_batch).T
        start += len(batch)
    if start != n:
        raise ValueError(
            f"the batches held {n} queries the first time they were read and {start} the "
            "second: a generator, which can be read only once?"
        )

    # the evaluations of all splits, pooled: each query counts in the splits that test it
    def pooled(of_queries: Tensor) -> Tensor:
        return of_queries.expand(splits, n)[tested]

    return metrics(
        covered[tested],
        size[tested],
        pooled(queries.relations),
        cp.alpha,
        None if queries.directions is None else pooled(queries.directions),
        min_queries,
        queries=pooled(torch.arange(n, device=device)),
    )
