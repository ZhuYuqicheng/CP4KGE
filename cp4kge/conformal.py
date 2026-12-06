"""Split conformal prediction for link prediction queries.

A predictor has three separate steps. It scores the candidates of queries (`score`), it
learns thresholds from queries whose answers are known (`calibrate`), and it predicts the
sets of any queries (`predict`), whose answers it does not need. Coverage and set size
(`covers`, `size`, `evaluate`) are read off the scores without making the sets.

The scores of all candidates of many queries are large (queries x entities). Calibration
and coverage need only the score of the answer of each query, which `score` keeps alone
with `answers_only`; set sizes and sets can be made batch by batch of queries.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor

from cp4kge.evaluation import metrics
from cp4kge.groups import Grouping, LearnedGrouping, fitted, marginal
from cp4kge.scores import ScoreFunction, Scores


def conformal_quantile(scores: Tensor, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest of n scores; +inf if that exceeds n.

    A new exchangeable score is at most this value with probability >= 1 - alpha.
    """
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)  # tolerance: (n + 1)(1 - alpha) may be integral
    return scores.sort().values[k - 1].item() if k <= n else math.inf


class Conformal:
    """Split conformal prediction: the prediction set of a query holds the candidates
    whose nonconformity score is at most a threshold, the conformal quantile of the scores
    of the answers of calibration queries. It contains the answer of a new query with
    probability >= 1 - alpha, if that query and the calibration queries are exchangeable.

    With `groups`, every group of queries has its own threshold, and the guarantee holds
    within every group (Mondrian conformal prediction; Vovk et al., 2005): with
    `by_relation`, for the queries of every relation. `groups` may also be learned from
    the calibration queries, as `MergedRelations` is: `calibrate` fits it, and `grouping`
    is then the fitted grouping, by which new queries get their thresholds. For example::

        cp = Conformal(Softmax(), alpha=0.1)
        cp.calibrate(cp.score(logits, relations, answers=answers))
        sets = cp.predict(cp.score(new_logits, new_relations))  # [queries, entities] bool
    """

    def __init__(
        self,
        nonconformity: ScoreFunction,
        alpha: float,
        groups: Grouping | LearnedGrouping = marginal,
    ):
        if not 0 < alpha < 1:
            raise ValueError(f"alpha is {alpha}, not in (0, 1)")
        self.nonconformity = nonconformity
        self.alpha = alpha
        self.groups = groups
        self.grouping: Grouping | None = None  # `groups`, fitted if learned; once calibrated
        self.thresholds: dict[int, float] | None = None  # group -> threshold, once calibrated

    def __repr__(self) -> str:
        return _repr(self, self.nonconformity, alpha=self.alpha, groups=self.groups)

    @torch.no_grad()
    def score(
        self,
        logits: Tensor,
        relations: Tensor,
        directions: Tensor | None = None,
        answers: Tensor | None = None,
        generator: torch.Generator | None = None,
        answers_only: bool = False,
    ) -> Scores:
        """The nonconformity scores of all candidates of queries.

        `logits` [n, E] are those of a model for every entity as the answer of each query
        (higher = more plausible). An entity whose logit is -inf is not a candidate, such
        as an answer that is already known: it enters no prediction set. `relations` [n],
        `directions` [n] (TAIL or HEAD) and `answers` [n] (entities) are those of the
        queries; the answers are needed to calibrate and to evaluate. The scores are on
        the device of the logits (but see `Softmax`, `APS` on an Apple GPU), in the
        precision of the score function.

        With `answers_only`, only the score of the answer of each query is kept, and its
        rank among the candidates (`Scores.answer_ranks`): [n] numbers instead of [n, E].
        They are enough to calibrate and for `covers`; `size` and `predict` need the
        scores of all candidates.
        """
        if not len(logits) == len(relations):
            raise ValueError(f"{len(logits)} rows of logits for {len(relations)} relations")
        if answers_only and answers is None:
            raise ValueError("answers_only needs the answers of the queries")
        values, of_answers, ranks = None, [], []
        for rows in _chunks(logits):  # bounds the memory that scoring the candidates takes
            excluded = logits[rows].isneginf()
            if excluded.all(1).any():
                raise ValueError("a query has no candidate: all its logits are -inf")
            chunk = self.nonconformity(logits[rows], generator)
            candidates = ~excluded.to(chunk.device)
            if (chunk.isnan() & candidates).any():
                raise ValueError("scores are NaN")
            if answers is not None:
                index = answers[rows, None].to(logits.device)
                if excluded.gather(1, index).any():
                    raise ValueError("the answer of a query is not a candidate: its logit is -inf")
                of_answer = chunk.gather(1, index.to(chunk.device))
                of_answers.append(of_answer.squeeze(1))
                # the candidates that score at most what the answer scores, itself included
                within = (chunk <= of_answer) & candidates
                ranks.append(within.sum(1))
            if not answers_only:
                if values is None:
                    values = chunk.new_empty(logits.shape)
                values[rows] = chunk
                values[rows].masked_fill_(excluded.to(values.device), torch.inf)
        if values is None and not answers_only:  # no queries
            values = torch.empty_like(logits)
        answer_scores = answer_ranks = None
        if answers is not None:
            answer_scores = torch.cat(of_answers) if of_answers else logits.new_empty(0)
            answer_ranks = torch.cat(ranks) if ranks else answers.new_empty(0, dtype=torch.long)
        kept = [part for part in (values, answer_scores) if part is not None]
        device = kept[0].device
        return Scores(
            values,
            relations.to(device),
            None if directions is None else directions.to(device),
            None if answers is None else answers.to(device),
            answer_scores,
            None if answer_ranks is None else answer_ranks.to(device),
        )

    def calibrate(self, scores: Scores) -> Conformal:
        """Learns the threshold of every group from queries whose answers are known; and
        first the groups themselves, if the grouping is learned."""
        _answer_scores(scores)
        grouping = fitted(self.groups, scores)
        self._learn(scores, grouping(scores))
        self.grouping = grouping
        return self

    def covers(self, scores: Scores) -> Tensor:
        """[n] bool: the prediction set of the query contains its answer."""
        answer_scores = _answer_scores(scores)
        covered = _in_set(answer_scores, self._thresholds(scores, answer_scores))
        top_k = self._top_k(scores)
        if top_k is not None:  # the answer ranks within the k of its query, too
            ranks = _answer_ranks(scores)
            covered &= (ranks <= top_k.to(ranks.device)).to(covered.device)
        return covered

    def size(self, scores: Scores) -> Tensor:
        """[n] the number of entities in the prediction set of each query."""
        values = _values(scores)
        thresholds = self._set_thresholds(scores, values)[:, None]
        sizes = torch.empty(len(scores), dtype=torch.long, device=values.device)
        for rows in _chunks(values):
            sizes[rows] = _in_set(values[rows], thresholds[rows]).sum(1)
        return sizes

    def predict(self, scores: Scores) -> Tensor:
        """[n, E] bool: the prediction sets, entity e is in the set of query i."""
        values = _values(scores)
        return _in_set(values, self._set_thresholds(scores, values)[:, None])

    def evaluate(self, scores: Scores, min_queries: int = 10) -> dict[str, float]:
        """Coverage and size of the prediction sets of queries whose answers are known
        (see `cp4kge.metrics`). The sets are not made."""
        return metrics(
            self.covers(scores),
            self.size(scores),
            scores.relations,
            self.alpha,
            scores.directions,
            min_queries,
        )

    def _learn(self, scores: Scores, groups: Tensor) -> None:
        """Learns what the predictor keeps of every group, from the calibration queries and
        the group [n] of each: here the threshold, the conformal quantile of the scores of
        the answers. A method that learns something else of a group overrides this."""
        self.thresholds = _group_quantiles(_answer_scores(scores), groups, self.alpha)

    def _top_k(self, scores: Scores) -> Tensor | None:
        """[n] the k of each query, if the sets are cut to the candidates that rank within
        k: more than the number of entities for a query whose set is not cut. None, as
        here, if no set is cut. A method that cuts the sets by rank overrides this.

        The sets of a predictor are those of the threshold (`_thresholds`) and of the k of
        each query: `covers`, `size`, `predict` and `evaluate_splits` are made of the two."""
        return None

    def _set_thresholds(self, scores: Scores, values: Tensor) -> Tensor:
        """[n] the threshold of the set of each query: the candidates that score at most it
        are the set (`_in_set`). That of the group of the query, or one that is lower and
        keeps only the candidates ranked within the k of the query."""
        thresholds = self._thresholds(scores, values)
        top_k = self._top_k(scores)
        if top_k is None:
            return thresholds
        top_k = top_k.to(values.device).clamp(max=values.shape[1])
        lowest = min(int(top_k.max()) + 1, values.shape[1]) if len(top_k) else 0
        for rows in _chunks(values):  # bounds the memory that finding the lowest scores takes
            ordered = values[rows].topk(lowest, dim=1, largest=False).values
            thresholds[rows] = _cut(ordered, thresholds[rows, None], top_k[rows, None]).squeeze(1)
        return thresholds

    def _thresholds(self, scores: Scores, like: Tensor) -> Tensor:
        """[n] the threshold of each query, that of its group, in the precision and on the
        device of the scores `like`; +inf, which gives all candidates, for a group without
        calibration queries."""
        return self._of_groups(self.thresholds, scores, math.inf, like.dtype, like.device)

    def _of_groups(
        self,
        learned: dict | None,
        scores: Scores,
        default: float,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        """[n] what was learned of the group of each query; `default` for a group without
        calibration queries."""
        if learned is None or self.grouping is None:
            raise RuntimeError("the predictor is not calibrated: call calibrate first")
        return _of_groups(learned, self.grouping(scores), default, dtype, device)


class CondKGCP(Conformal):
    """Predicate-conditional conformal prediction (CondKGCP; Zhu et al., 2025): one
    threshold per group of relations, as `Conformal` with `groups=MergedRelations(...)`,
    and rank calibration (Shi et al., 2024), which makes the sets smaller for a small
    `gamma`.

    Of every group g, calibration learns k(g): the smallest k such that the answer ranks
    beyond k in fewer than a fraction alpha of the calibration queries of the group, a
    fraction eps(g). The set of a query holds the candidates that rank within k(g) and
    score at most the conformal quantile at level alpha - gamma * eps(g). The rank of a
    candidate is the number of candidates that score at most what it scores: ties count
    against it. For example::

        groups = MergedRelations(model.relation_embeddings(), min_size=100)
        cp = CondKGCP(Softmax(), alpha=0.1, groups=groups)

    If eps(g) were the share of all queries of the group whose answer ranks beyond k(g),
    the sets would contain the answer with probability >= 1 - alpha - (1 - gamma) *
    eps(g) within the group: >= 1 - alpha for gamma = 1, and a smaller `gamma` gives
    smaller sets. Learned from few calibration queries, eps(g) is too low, and the
    coverage can fall short even for gamma = 1: merging relations keeps the groups large.

    Once calibrated, `top_k` holds k(g) and `top_k_miscoverage` eps(g) of every group,
    next to `thresholds`.
    """

    def __init__(
        self,
        nonconformity: ScoreFunction,
        alpha: float,
        groups: Grouping | LearnedGrouping,
        gamma: float = 0.01,
    ):
        super().__init__(nonconformity, alpha, groups)
        if not 0 <= gamma <= 1:
            raise ValueError(f"gamma is {gamma}, not in [0, 1]")
        self.gamma = gamma
        self.top_k: dict[int, int] | None = None  # group -> k(g), once calibrated
        self.top_k_miscoverage: dict[int, float] | None = None  # group -> eps(g)

    def __repr__(self) -> str:
        options = {"alpha": self.alpha, "groups": self.groups, "gamma": self.gamma}
        return _repr(self, self.nonconformity, **options)

    def _learn(self, scores: Scores, groups: Tensor) -> None:
        answer_scores, ranks = _answer_scores(scores), _answer_ranks(scores)
        groups = groups.to(answer_scores.device)
        thresholds: dict[int, float] = {}
        top_k: dict[int, int] = {}
        miscoverages: dict[int, float] = {}
        for group, of_answers, rank in _by_group(groups, answer_scores, ranks.to(groups.device)):
            n = len(rank)
            # the answer within k in more than n (1 - alpha) queries: the smallest such k
            # is the (floor(n (1 - alpha)) + 1)-th smallest rank
            k = int(rank.kthvalue(min(math.floor(n * (1 - self.alpha) + 1e-9) + 1, n)).values)
            miscoverage = int((rank > k).sum()) / n
            top_k[group], miscoverages[group] = k, miscoverage
            level = self.alpha - self.gamma * miscoverage
            thresholds[group] = conformal_quantile(of_answers, level)
        self.thresholds, self.top_k, self.top_k_miscoverage = thresholds, top_k, miscoverages

    def _top_k(self, scores: Scores) -> Tensor:
        """[n] k(g) of the group of each query; all candidates for a group without
        calibration queries."""
        everything = torch.iinfo(torch.long).max
        device = scores.relations.device
        return self._of_groups(self.top_k, scores, everything, torch.long, device)


def _repr(predictor: Any, score: Any, **options: Any) -> str:
    """A predictor as it is made, and whether it is calibrated: a grouping that is a
    function by its name."""
    shown = [repr(score)]
    for name, value in options.items():
        shown.append(f"{name}={getattr(value, '__name__', None) or repr(value)}")
    learned = predictor.thresholds
    groups = "" if learned is None else f"{len(learned)} group{'s' if len(learned) != 1 else ''}"
    state = "not calibrated" if learned is None else f"calibrated: {groups}"
    return f"{type(predictor).__name__}({', '.join(shown)}; {state})"


def _of_groups(
    learned: dict, groups: Tensor, default: float, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """[n] what was learned of the group of each query, by the groups [n] of the queries;
    `default` for a group that is not among the learned ones."""
    keys, group = groups.unique(return_inverse=True)
    of_groups = [learned.get(key, default) for key in keys.tolist()]
    return torch.tensor(of_groups, dtype=dtype, device=device)[group.to(device)]


def _group_quantiles(scores: Tensor, groups: Tensor, alpha: float) -> dict[int, float]:
    """The conformal quantile of the scores [n] of each group, by the groups [n] of the
    scores."""
    return {group: conformal_quantile(part, alpha) for group, part in _by_group(groups, scores)}


def _by_group(groups: Tensor, *values: Tensor) -> Iterator[tuple]:
    """(group, its part of each of the values [n], ...) of every group, by the groups [n]."""
    groups, order = groups.sort(stable=True)
    keys, counts = groups.unique_consecutive(return_counts=True)
    parts = [of_queries[order].split(counts.tolist()) for of_queries in values]
    return zip(keys.tolist(), *parts, strict=True)


def _answer_scores(scores: Scores) -> Tensor:
    if scores.answer_scores is None:
        raise ValueError("the answers of these queries are not known")
    return scores.answer_scores


def _answer_ranks(scores: Scores) -> Tensor:
    if scores.answer_ranks is None:
        raise ValueError(
            "the ranks of the answers of these queries are not known: Conformal.score gives "
            "them with the answers"
        )
    return scores.answer_ranks


def _values(scores: Scores) -> Tensor:
    if scores.values is None:
        raise ValueError(
            "only the scores of the answers of these queries were kept (answers_only): "
            "set sizes and sets need the scores of all candidates"
        )
    return scores.values


def _chunks(matrix: Tensor, elements: int = 1 << 24) -> list[slice]:
    """Slices of the rows of a matrix [n, E], of about `elements` elements each: 128 MB in
    double precision. Smaller chunks take less memory while scoring, and no more time."""
    step = max(1, elements // max(1, matrix.shape[1]))
    return [slice(start, start + step) for start in range(0, len(matrix), step)]


def _in_set(scores: Tensor, thresholds: Tensor) -> Tensor:
    """The rule of the sets: a candidate is in the set of its query if its score is at
    most the threshold of the query. An entity that is not a candidate scores +inf: it is
    in no set, also not in that of the threshold +inf."""
    return scores <= thresholds.clamp(max=torch.finfo(scores.dtype).max)


def _cut(ordered: Tensor, thresholds: Tensor, top_k: Tensor) -> Tensor:
    """[n, t] the thresholds [n, t] of queries, lowered to keep only the candidates that
    rank within the `top_k` [n, t] of the query: for a top k, those that score below its
    (k + 1)-th smallest score, as the rank of a candidate counts the candidates that score
    at most what it scores. `ordered` [n, m] holds the m smallest scores of each query in
    increasing order; a k of m or more does not lower the threshold."""
    m = ordered.shape[1]
    if m == 0:
        return thresholds
    beyond = ordered.gather(1, top_k.clamp(max=m - 1))  # the first score that is not within
    within = torch.nextafter(beyond, torch.full_like(beyond, -torch.inf))
    return torch.where(top_k < m, thresholds.minimum(within), thresholds)


def _sizes(scores: Tensor, thresholds: Tensor, top_k: Tensor | None = None) -> Tensor:
    """[n, t] the sizes of the sets of each query for t thresholds: of the scores [n, E],
    how many are in the set (`_in_set`) of each of the thresholds [n, t] of their query,
    and rank within the `top_k` [n, t] that goes with it, if given. Sorts the scores once,
    instead of comparing them with every threshold."""
    sizes = torch.empty(thresholds.shape, dtype=torch.long, device=scores.device)
    for rows in _chunks(scores):  # bounds the memory that sorting takes
        ordered = scores[rows].sort(1).values
        limits = thresholds[rows]
        if top_k is not None:
            limits = _cut(ordered, limits, top_k[rows])
        limits = limits.clamp(max=torch.finfo(scores.dtype).max)
        sizes[rows] = torch.searchsorted(ordered, limits.contiguous(), right=True)
    return sizes
