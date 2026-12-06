"""Evaluation over random splits of queries, without keeping the scores of all candidates.

The usual protocol to measure a conformal predictor splits queries whose answers are known
at random into a calibration part and an evaluation part, many times: one split is noisy.
Keeping the scores of all candidates of all queries to split them again and again takes
`queries x entities` numbers. Here the queries are scored twice instead, a batch at a
time: first for the score and the rank of the answer of each query, which give what every
split learns; then for the sizes of the sets, which are counted and not kept.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator

import torch
from torch import Tensor

from cp4kge.conformal import Conformal, _answer_scores, _sizes, _values
from cp4kge.evaluation import metrics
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
    when it is called, such as a generator function. The predictor, which may be a
    `CondKGCP`, is left as it is: it need not be calibrated, and what it has learned is
    not changed. A grouping that is learned (`MergedRelations`) is learned anew from the
    calibration queries of every split.

    The same `seed` gives the same splits, and the same random numbers of a randomized
    score. Split i is that of `Scores.split` with the generator seed `seed * splits + i`.
    """
    if not isinstance(cp, Conformal):
        raise TypeError(
            f"this is a {type(cp).__name__}, not a predictor of sets: an UnKGCP evaluates "
            "its intervals over random splits itself, with cp.evaluate_splits(residuals)"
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

    # first pass: the score and the rank of the answer of each query, and so what each
    # split learns, and its coverage
    parts = list(scored(answers_only=True))
    if not parts:
        raise ValueError("the batches hold no queries")
    queries = Scores.concat(parts)
    answer_scores = _answer_scores(queries)
    n, device = len(queries), answer_scores.device
    tested = torch.empty(splits, n, dtype=torch.bool, device=device)
    covered = torch.empty(splits, n, dtype=torch.bool, device=device)
    thresholds = answer_scores.new_empty(splits, n)  # of each query, in each split
    top_k: Tensor | None = None  # [splits, n] of each query, if the sets are cut by rank
    for i in range(splits):
        calibration = random_part(n, fraction, torch.Generator().manual_seed(seed * splits + i))
        calibration = calibration.to(device)
        calibrated = copy.copy(cp).calibrate(queries[calibration])  # `cp` is left as it is
        tested[i] = ~calibration
        covered[i] = calibrated.covers(queries)
        thresholds[i] = calibrated._thresholds(queries, answer_scores)
        of_split = calibrated._top_k(queries)
        if of_split is not None:
            if top_k is None:
                top_k = torch.empty(splits, n, dtype=torch.long, device=device)
            top_k[i] = of_split.to(device)

    if not tested.any():
        raise ValueError(
            f"no query is left to evaluate: the fraction {fraction} of {n} queries is all of them"
        )

    # second pass: the set size of each query, for the thresholds of all splits
    size = torch.empty(splits, n, dtype=torch.long, device=device)
    start = 0
    for k, batch in enumerate(scored(answers_only=False)):
        if k >= len(parts) or not torch.equal(batch.relations, parts[k].relations):
            raise ValueError("the batches were not the same the second time they were read")
        rows = slice(start, start + len(batch))
        values = _values(batch)
        of_batch = thresholds[:, rows].T.to(values.device)  # [queries of the batch, splits]
        ranks = None if top_k is None else top_k[:, rows].T.to(values.device)
        size[:, rows] = _sizes(values, of_batch, ranks).T.to(device)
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
