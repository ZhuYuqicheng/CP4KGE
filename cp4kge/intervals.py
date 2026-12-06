"""Prediction intervals for the confidence of triples of uncertain knowledge graphs
(UnKGCP; Zhu, Wu et al., 2025).

In an uncertain knowledge graph every triple has a confidence c in [0, 1], and a model
predicts it: M. The nonconformity of c is the residual |c - M|, divided by a scale
s(M) > 0 that the residual score gives. With the threshold t that calibration learns, the
interval of a triple is M ± t s(M), within [0, 1]: the confidences whose nonconformity is
at most t.

A triple is to these intervals what a query is to prediction sets, and its confidence
what the answer is. The predictor has the same separate steps as `Conformal`: `score`,
`calibrate`, `predict`; and the same groups, by the relation of the triple.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from cp4kge.conformal import _group_quantiles, _of_groups, _repr
from cp4kge.evaluation import interval_metrics
from cp4kge.groups import LearnedGrouping, fitted, marginal
from cp4kge.scores import random_part


class ResidualScore(Protocol):
    """A residual score: the scale of the residuals, from the predicted confidences."""

    def scale(self, predicted: Tensor) -> Tensor:
        """[n] the scale s(M) > 0 of the residuals, for the predicted confidences M [n]."""
        ...


@dataclass(frozen=True)
class AbsoluteResidual:
    """The absolute residual `|c - M|`: all intervals have the same width, M ± t. The
    usual conformal prediction for regression."""

    def scale(self, predicted: Tensor) -> Tensor:
        """[n] ones."""
        return torch.ones_like(predicted)


@dataclass(frozen=True)
class EntropyResidual:
    """The residual over the entropy, `|c - M| / H(M)`, with H the binary entropy of the
    predicted confidence: the intervals M ± t H(M) are wider where the model is less
    certain (UnKGCP; Zhu, Wu et al., 2025).

    For the entropy, M is kept within [eps, 1 - eps], so that H(M) > 0. The base of the
    logarithm does not matter: the threshold scales inversely.
    """

    eps: float = 1e-6

    def __post_init__(self) -> None:
        if not 0 < self.eps < 0.5:
            raise ValueError(f"eps is {self.eps}, not in (0, 0.5)")

    def scale(self, predicted: Tensor) -> Tensor:
        """[n] the binary entropy of the predicted confidences."""
        p = predicted.clamp(self.eps, 1 - self.eps)
        return -p * p.log() - (1 - p) * (1 - p).log()


@dataclass(frozen=True, eq=False)
class Residuals:
    """The predicted confidences of triples, the scale of their residuals, and what is
    known of the triples. `UnKGCP.score` makes it."""

    predicted: Tensor
    """[n] the confidence that the model predicts of each triple, in double precision."""
    scale: Tensor
    """[n] the scale s(M) > 0 of the residual of each triple."""
    relations: Tensor
    """[n] the relation of each triple."""
    confidences: Tensor | None = None
    """[n] the true confidence of each triple; None if it is not known."""

    @property
    def residuals(self) -> Tensor:
        """[n] the nonconformity of the true confidence of each triple: `|c - M| / s(M)`.
        Needs the true confidences."""
        if self.confidences is None:
            raise ValueError("the confidences of these triples are not known")
        return (self.confidences - self.predicted).abs() / self.scale

    def __len__(self) -> int:
        """The number of triples."""
        return len(self.relations)

    def __getitem__(self, index) -> Residuals:
        """The residuals of some of the triples: of a slice, a mask or the indices of
        triples."""
        confidences = None if self.confidences is None else self.confidences[index]
        return Residuals(
            self.predicted[index], self.scale[index], self.relations[index], confidences
        )

    @classmethod
    def concat(cls, parts: Sequence[Residuals]) -> Residuals:
        """The residuals of the triples of several sets, in their order: such as of the
        batches in which a model predicted the confidences."""
        if not parts:
            raise ValueError("no residuals to concatenate")
        known = [part.confidences is not None for part in parts]
        if any(known) and not all(known):
            raise ValueError("only some of the parts have confidences")
        return cls(
            torch.cat([part.predicted for part in parts]),
            torch.cat([part.scale for part in parts]),
            torch.cat([part.relations for part in parts]),
            torch.cat([part.confidences for part in parts]) if all(known) else None,  # type: ignore[misc]
        )

    def split(
        self, fraction: float = 0.5, generator: torch.Generator | None = None
    ) -> tuple[Residuals, Residuals]:
        """A random split of the triples, `fraction` of them in the first part."""
        first = random_part(len(self), fraction, generator).to(self.relations.device)
        return self[first], self[~first]


class UnKGCP:
    """Conformal prediction intervals for the confidence of triples of an uncertain
    knowledge graph (UnKGCP; Zhu, Wu et al., 2025): the interval of a triple is
    M ± t s(M) within [0, 1], for the confidence M that a model predicts, the scale s of
    the residual score, and the threshold t, the conformal quantile of the residuals of
    calibration triples. It contains the confidence of a new triple with probability
    >= 1 - alpha, if that triple and the calibration triples are exchangeable.

    With `groups`, every group of triples has its own threshold, and the guarantee holds
    within every group. A grouping is any function of the residuals of triples that
    returns the group of each triple, as integers [n]: `by_relation` gives the guarantee
    for the triples of every relation, and `MergedRelations` groups triples as it groups
    queries. For example::

        cp = UnKGCP(EntropyResidual(), alpha=0.1)
        cp.calibrate(cp.score(predicted, relations, confidences))
        lower, upper = cp.predict(cp.score(new_predicted, new_relations))
    """

    def __init__(
        self,
        residual: ResidualScore,
        alpha: float,
        groups: Callable[[Residuals], Tensor] | LearnedGrouping = marginal,
    ):
        if not 0 < alpha < 1:
            raise ValueError(f"alpha is {alpha}, not in (0, 1)")
        self.residual = residual
        self.alpha = alpha
        self.groups = groups
        self.grouping: Callable[[Residuals], Tensor] | None = None  # fitted if learned
        self.thresholds: dict[int, float] | None = None  # group -> threshold, once calibrated

    def __repr__(self) -> str:
        return _repr(self, self.residual, alpha=self.alpha, groups=self.groups)

    def score(
        self, predicted: Tensor, relations: Tensor, confidences: Tensor | None = None
    ) -> Residuals:
        """The residuals of triples.

        `predicted` [n] are the confidences that a model predicts of the triples, in
        [0, 1]; `relations` [n] the relations of the triples; `confidences` [n] their true
        confidences, in [0, 1], which are needed to calibrate and to evaluate. The residuals are in
        double precision, on the device of `predicted` (on the CPU from an Apple GPU,
        which has no double precision).
        """
        if predicted.dim() != 1 or len(predicted) != len(relations):
            raise ValueError(
                f"{tuple(predicted.shape)} predicted confidences for {len(relations)} relations: "
                "one confidence per triple is needed"
            )
        if confidences is not None and confidences.shape != predicted.shape:
            raise ValueError(f"{len(confidences)} confidences for {len(predicted)} triples")
        if predicted.device.type == "mps":
            predicted = predicted.cpu()
        predicted = predicted.detach().double()
        if predicted.isnan().any() or (predicted < 0).any() or (predicted > 1).any():
            raise ValueError("the predicted confidences are not all in [0, 1]")
        device = predicted.device
        if confidences is not None:
            confidences = confidences.to(device).double()
            if confidences.isnan().any():
                raise ValueError("confidences are NaN")
        scale = self.residual.scale(predicted)
        if not (scale > 0).all():
            raise ValueError("the scale of a residual is not positive")
        return Residuals(predicted, scale, relations.to(device), confidences)

    def calibrate(self, residuals: Residuals) -> UnKGCP:
        """Learns the threshold of every group from triples whose confidences are known;
        and first the groups themselves, if the grouping is learned."""
        of_triples = residuals.residuals
        grouping = fitted(self.groups, residuals)
        groups = grouping(residuals).to(of_triples.device)
        self.thresholds = _group_quantiles(of_triples, groups, self.alpha)
        self.grouping = grouping
        return self

    def predict(self, residuals: Residuals) -> tuple[Tensor, Tensor]:
        """([n], [n]) the lower and the upper end of the interval of each triple."""
        reach = self._thresholds(residuals) * residuals.scale
        lower = (residuals.predicted - reach).clamp(0, 1)
        upper = (residuals.predicted + reach).clamp(0, 1)
        return lower, upper

    def width(self, residuals: Residuals) -> Tensor:
        """[n] the width of the interval of each triple."""
        lower, upper = self.predict(residuals)
        return upper - lower

    def covers(self, residuals: Residuals) -> Tensor:
        """[n] bool: the interval of the triple contains its confidence: its residual is
        at most the threshold. Up to rounding, lower <= confidence <= upper."""
        return residuals.residuals <= self._thresholds(residuals)

    def evaluate(self, residuals: Residuals, min_triples: int = 10) -> dict[str, float]:
        """Coverage and width of the intervals of triples whose confidences are known
        (see `cp4kge.interval_metrics`)."""
        return interval_metrics(
            self.covers(residuals),
            self.width(residuals),
            residuals.relations,
            self.alpha,
            min_triples,
        )

    def evaluate_splits(
        self,
        residuals: Residuals,
        splits: int = 100,
        fraction: float = 0.5,
        seed: int = 0,
        min_triples: int = 10,
    ) -> dict[str, float]:
        """The metrics of the predictor over random splits of triples whose confidences
        are known (see `cp4kge.interval_metrics`): it is calibrated on a random `fraction`
        of the triples and evaluated on the others, `splits` times, and the evaluations
        are pooled. The predictor is left as it is.

        The same `seed` gives the same splits: split i is that of `Residuals.split` with
        the generator seed `seed * splits + i`.
        """
        if splits < 1:
            raise ValueError(f"{splits} splits")
        if not 0 < fraction < 1:
            raise ValueError(f"fraction is {fraction}, not in (0, 1)")
        n, device = len(residuals), residuals.relations.device
        covered, width, tested = [], [], []
        for i in range(splits):
            generator = torch.Generator().manual_seed(seed * splits + i)
            calibration = random_part(n, fraction, generator).to(device)
            calibrated = copy.copy(self).calibrate(residuals[calibration])
            test = residuals[~calibration]
            covered.append(calibrated.covers(test))
            width.append(calibrated.width(test))
            tested.append((~calibration).nonzero().squeeze(1))
        triples = torch.cat(tested)
        if not len(triples):
            raise ValueError(
                f"no triple is left to evaluate: the fraction {fraction} of {n} triples is "
                "all of them"
            )
        return interval_metrics(
            torch.cat(covered),
            torch.cat(width),
            residuals.relations[triples],
            self.alpha,
            min_triples,
            triples=triples,
        )

    def _thresholds(self, residuals: Residuals) -> Tensor:
        """[n] the threshold of each triple, that of its group; +inf, which gives the
        interval [0, 1], for a group without calibration triples."""
        if self.thresholds is None or self.grouping is None:
            raise RuntimeError("the predictor is not calibrated: call calibrate first")
        like = residuals.predicted
        groups = self.grouping(residuals)
        return _of_groups(self.thresholds, groups, math.inf, like.dtype, like.device)
