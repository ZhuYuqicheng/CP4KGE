"""Nonconformity scores of the candidate answers of link prediction queries.

A score function turns the logits of a model, [queries, entities] (higher = more
plausible; -inf for an entity that is not a candidate), into nonconformity scores of the
same shape (lower = more plausible). The scores that are made of probabilities are in
double precision, whatever the logits are in: float32 cannot tell 1 - p from 1 for a
probability p below 3e-8. Randomized scores draw from the given generator. `Scores` holds
the scores of a set of queries, with what is known of the queries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

#: The direction of a query that asks for the tail of a triple: (head, relation, ?).
TAIL = 0
#: The direction of a query that asks for the head of a triple: (?, relation, tail).
HEAD = 1


class ScoreFunction(Protocol):
    """A nonconformity score: any callable that turns logits into scores like this."""

    def __call__(self, logits: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """[n, E] the nonconformity scores of the logits [n, E]: lower for a more
        plausible candidate. A randomized score draws from the generator."""
        ...


def _double(logits: Tensor) -> Tensor:
    """The logits in double precision; on the CPU if they are on an Apple GPU, which has
    no double precision."""
    if logits.device.type == "mps":  # first to the CPU: moving and converting in one call
        logits = logits.cpu()  # gave zeros on PyTorch 2.14
    return logits.double()


@dataclass(frozen=True)
class Neg:
    """The negative logit."""

    def __call__(self, logits: Tensor, generator: torch.Generator | None = None) -> Tensor:
        return -logits


@dataclass(frozen=True)
class MinMax:
    """One minus the logit, min-max normalized over the candidates of its query."""

    def __call__(self, logits: Tensor, generator: torch.Generator | None = None) -> Tensor:
        low = logits.masked_fill(logits.isneginf(), torch.inf).amin(1, keepdim=True)
        high = logits.amax(1, keepdim=True)
        return (high - logits) / (high - low).clamp_min(1e-12)


@dataclass(frozen=True)
class Softmax:
    """One minus the softmax probability (LAC; Sadinle et al., 2019), in double precision."""

    def __call__(self, logits: Tensor, generator: torch.Generator | None = None) -> Tensor:
        return 1 - _double(logits).softmax(1)


@dataclass(frozen=True)
class APS:
    """Adaptive prediction sets (Romano et al., 2020): the softmax probability of the
    candidates that rank above, plus u times the candidate's own, with u ~ U(0, 1) per
    query; u = 1 if not `randomized`. In double precision."""

    randomized: bool = True

    def __call__(self, logits: Tensor, generator: torch.Generator | None = None) -> Tensor:
        probs, order = _double(logits).softmax(1).sort(dim=1, descending=True, stable=True)
        u: Tensor | float = 1.0
        if self.randomized:  # drawn on the CPU: the same on every device
            u = torch.rand(len(probs), 1, generator=generator).to(probs)
        ranked = probs.cumsum(1) - (1 - u) * probs + self._penalty(probs)
        return torch.empty_like(ranked).scatter_(1, order, ranked)

    def _penalty(self, probs: Tensor) -> Tensor | float:
        return 0.0


@dataclass(frozen=True)
class RAPS(APS):
    """APS plus `lam` per rank beyond `k_reg` (Angelopoulos et al., 2021)."""

    lam: float = 0.01
    k_reg: int = 5

    def _penalty(self, probs: Tensor) -> Tensor:
        ranks = torch.arange(1, probs.shape[1] + 1, device=probs.device)
        return self.lam * (ranks - self.k_reg).clamp_min(0)


@dataclass(frozen=True)
class Rank:
    """The rank among the candidates of the query, 1 for the highest logit: conformal
    top-k sets. Equal logits rank in the order of the entities. The ranks are in single
    precision, whatever the logits are in: exact up to 2^24 candidates, which half
    precision is not (bfloat16 holds integers exactly only up to 256)."""

    def __call__(self, logits: Tensor, generator: torch.Generator | None = None) -> Tensor:
        if logits.shape[1] > 1 << 24:
            raise ValueError(
                f"{logits.shape[1]} candidates: Rank is exact only up to 2^24 candidates"
            )
        order = logits.argsort(dim=1, descending=True, stable=True)
        ranks = torch.arange(1, logits.shape[1] + 1, dtype=torch.float32, device=logits.device)
        out = torch.empty_like(logits, dtype=torch.float32)
        return out.scatter_(1, order, ranks.expand_as(out))


@dataclass(frozen=True, eq=False)
class Scores:
    """The nonconformity scores of a set of queries, and what is known of the queries.

    `values` holds the score of every entity for each query: the prediction sets and their
    sizes are made of them. `answer_scores` holds the score of the answer of each query,
    and `answer_ranks` its rank among the candidates: calibration and coverage need no
    more. `values` can be missing, or the two of the answers: the answers of new queries
    are not known; and `values`, which takes nearly all the memory, is not kept by
    `Conformal.score(..., answers_only=True)`.
    """

    values: Tensor | None
    """[n, E] the score of every entity for each query; +inf for an entity that is not a
    candidate. None if only the scores of the answers were kept."""
    relations: Tensor
    """[n] the relation of each query."""
    directions: Tensor | None = None
    """[n] the direction of each query, `TAIL` or `HEAD`; None if not given."""
    answers: Tensor | None = None
    """[n] the entity that answers each query; None if the answers are not known."""
    answer_scores: Tensor | None = None
    """[n] the score of the answer of each query; None if the answers are not known."""
    answer_ranks: Tensor | None = None
    """[n] the rank of the answer among the candidates of its query: the number of
    candidates that score at most what the answer scores, so that ties count against the
    answer. 1 if the answer alone scores lowest. None if the answers are not known."""

    def __len__(self) -> int:
        """The number of queries."""
        return len(self.relations)

    def __getitem__(self, index) -> Scores:
        """The scores of some of the queries: of a slice, a mask or the indices of queries.
        A copy, unless `index` is a slice."""

        def of(part: Tensor | None) -> Tensor | None:
            return None if part is None else part[index]

        return Scores(
            of(self.values),
            self.relations[index],
            of(self.directions),
            of(self.answers),
            of(self.answer_scores),
            of(self.answer_ranks),
        )

    @classmethod
    def concat(cls, parts: Sequence[Scores]) -> Scores:
        """The scores of the queries of several sets, in their order: such as of the
        batches in which a model scored the calibration queries."""

        def joined(name: str) -> Tensor | None:
            column = [getattr(part, name) for part in parts]
            missing = [tensor is None for tensor in column]
            if any(missing) and not all(missing):
                raise ValueError(f"only some of the parts have {name}")
            return None if all(missing) else torch.cat(column)

        if not parts:
            raise ValueError("no scores to concatenate")
        return cls(
            joined("values"),
            torch.cat([part.relations for part in parts]),
            joined("directions"),
            joined("answers"),
            joined("answer_scores"),
            joined("answer_ranks"),
        )

    def split(
        self, fraction: float = 0.5, generator: torch.Generator | None = None
    ) -> tuple[Scores, Scores]:
        """A random split of the queries, `fraction` of them in the first part.

        Each query is assigned on its own, which keeps the queries exchangeable: the head
        and the tail query of a triple may end up in different parts.
        """
        first = random_part(len(self), fraction, generator)
        return self[first], self[~first]


def random_part(n: int, fraction: float, generator: torch.Generator | None = None) -> Tensor:
    """[n] bool: a random `fraction` of n queries."""
    part = torch.zeros(n, dtype=torch.bool)
    part[torch.randperm(n, generator=generator)[: round(fraction * n)]] = True
    return part
