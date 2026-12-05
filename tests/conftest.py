"""A toy model for the tests: random logits in which the answer of a query stands out, more
for some relations than for others."""

from dataclasses import dataclass

import pytest
import torch
from torch import Tensor

import cp4kge

SCORES = {
    "neg": cp4kge.Neg(),
    "minmax": cp4kge.MinMax(),
    "softmax": cp4kge.Softmax(),
    "aps": cp4kge.APS(),
    "raps": cp4kge.RAPS(),
    "rank": cp4kge.Rank(),
}
NUM_ENTITIES = 40


def available(device: str) -> bool:
    """Whether this machine has the device: "cuda" or "mps" (an Apple GPU)."""
    return torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()


RARE = 4  # a relation with 6 queries; the relations 0 to 3 have about 750 each


@dataclass
class Toy:
    logits: Tensor  # [n, E] float; -inf for the entities that are not candidates
    relations: Tensor  # [n]
    directions: Tensor  # [n]
    answers: Tensor  # [n]

    def scores(self, cp: cp4kge.Conformal, seed: int = 0, answers_only=False) -> cp4kge.Scores:
        generator = torch.Generator().manual_seed(seed)
        return cp.score(
            self.logits, self.relations, self.directions, self.answers, generator, answers_only
        )


@pytest.fixture(scope="session")
def toy() -> Toy:
    generator = torch.Generator().manual_seed(0)
    n = 3006
    relations = torch.randint(4, (n,), generator=generator)
    relations[-6:] = RARE
    directions = torch.randint(2, (n,), generator=generator)
    answers = torch.randint(NUM_ENTITIES, (n,), generator=generator)
    rows = torch.arange(n)
    logits = torch.randn(n, NUM_ENTITIES, generator=generator)
    logits[rows, answers] += torch.tensor([3.0, 2.5, 2.0, 1.5, 2.0])[relations]  # 3 is hardest
    known = torch.rand(n, NUM_ENTITIES, generator=generator) < 0.1  # not candidates
    known[rows, answers] = False
    return Toy(logits.masked_fill(known, -torch.inf), relations, directions, answers)
