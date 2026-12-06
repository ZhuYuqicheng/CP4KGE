"""The score functions, and the scores of a set of queries."""

import pytest
import torch

import cp4kge
from conftest import SCORES


@pytest.mark.parametrize("name", SCORES)
def test_scores_have_the_shape_of_the_logits(toy, name):
    for dtype in (torch.float32, torch.float64):
        logits = toy.logits[:50].to(dtype)
        scores = SCORES[name](logits, torch.Generator().manual_seed(0))
        assert scores.shape == logits.shape
        assert not scores[logits.isfinite()].isnan().any()
        # the scores made of probabilities are in double precision and the ranks in
        # single precision, whatever the logits
        of_probabilities = name in ("softmax", "aps", "raps")
        expected = torch.float64 if of_probabilities else dtype
        assert scores.dtype == (torch.float32 if name == "rank" else expected)


@pytest.mark.parametrize("name", ["neg", "minmax", "softmax", "rank"])
def test_scores_order_the_candidates_of_a_query_as_the_logits_do(name):
    logits = torch.randn(50, 40, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert torch.equal(SCORES[name](logits).argsort(1), (-logits).argsort(1))


def test_softmax_is_one_minus_the_probability_in_double_precision():
    logits = torch.randn(50, 40, generator=torch.Generator().manual_seed(0))
    assert torch.equal(cp4kge.Softmax()(logits), 1 - logits.double().softmax(1))
    # float32 cannot tell 1 - p from 1 for small p
    logits = torch.tensor([[0.0, -20.0, -30.0]])
    assert (1 - logits.softmax(1))[0, 1:].tolist() == [1.0, 1.0]
    scores = cp4kge.Softmax()(logits)[0]
    assert scores[0] < scores[1] < scores[2] < 1
    assert (1 - scores).tolist() == pytest.approx(logits[0].double().softmax(0).tolist())


def test_minmax_is_0_for_the_best_and_1_for_the_worst_candidate(toy):
    logits = toy.logits[:50]
    scores = cp4kge.MinMax()(logits)
    candidates = scores.masked_fill(logits.isneginf(), 0.5)
    assert torch.equal(candidates.amin(1), torch.zeros(50))
    assert torch.equal(candidates.amax(1), torch.ones(50))


def test_aps():
    logits = torch.tensor([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]]).log()
    # not randomized: the probability of the candidate and of those that rank above
    expected = torch.tensor([[1.0, 0.5, 0.8], [0.6, 1.0, 0.9]], dtype=torch.float64)
    assert torch.allclose(cp4kge.APS(randomized=False)(logits), expected)
    # randomized: u times the candidate's own probability, with one u per query
    scores = cp4kge.APS()(logits, torch.Generator().manual_seed(0))
    u = torch.rand(2, 1, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(scores, expected - (1 - u) * logits.double().exp())


def test_raps_adds_a_penalty_per_rank_beyond_k_reg(toy):
    logits = toy.logits[:50]
    aps = cp4kge.APS(randomized=False)(logits)
    assert torch.equal(cp4kge.RAPS(randomized=False, lam=0.0)(logits), aps)
    raps = cp4kge.RAPS(randomized=False, lam=0.5, k_reg=2)(logits)
    ranks = cp4kge.Rank()(logits)
    assert torch.allclose(raps, aps + 0.5 * (ranks - 2).clamp_min(0))


def test_rank():
    logits = torch.tensor([[0.1, 2.0, -1.0, 2.0], [3.0, -torch.inf, 0.0, 1.0]])
    # equal logits rank in the order of the entities
    assert cp4kge.Rank()(logits).tolist() == [[3.0, 1.0, 4.0, 2.0], [1.0, 4.0, 3.0, 2.0]]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_rank_is_exact_in_any_precision_of_the_logits(dtype):
    # more entities than float16 (2,048) and bfloat16 (256) hold as exact integers
    logits = torch.randn(3, 5000, generator=torch.Generator().manual_seed(0)).to(dtype)
    ranks = cp4kge.Rank()(logits)
    assert ranks.dtype == torch.float32
    assert torch.equal(ranks, cp4kge.Rank()(logits.float()))
    assert torch.equal(ranks.sort(1).values, torch.arange(1.0, 5001.0).expand(3, -1))


def test_scores_of_some_queries(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)
    scores = toy.scores(cp)
    part = scores[10:20]
    assert len(part) == 10 and torch.equal(part.values, scores.values[10:20])
    assert torch.equal(part.answers, scores.answers[10:20])
    mask = scores.relations == 1
    assert torch.equal(scores[mask].directions, scores.directions[mask])
    rows = torch.arange(len(scores))
    assert torch.equal(scores.answer_scores, scores.values[rows, scores.answers])


def test_split(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)
    scores = toy.scores(cp)
    first, second = scores.split(0.25, torch.Generator().manual_seed(0))
    assert len(first) == round(0.25 * len(scores)) and len(first) + len(second) == len(scores)
    together = torch.cat([first.values, second.values]).sum(1).sort().values
    assert torch.equal(together, scores.values.sum(1).sort().values)  # each query in one part
    again, _ = scores.split(0.25, torch.Generator().manual_seed(0))
    other, _ = scores.split(0.25, torch.Generator().manual_seed(1))
    assert torch.equal(first.values, again.values) and not torch.equal(first.values, other.values)


def test_scores_of_the_answers_only(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)
    scores, light = toy.scores(cp), toy.scores(cp, answers_only=True)
    assert light.values is None and len(light) == len(scores)
    assert torch.equal(light.answer_scores, scores.answer_scores)
    assert torch.equal(light[10:20].answer_scores, scores.answer_scores[10:20])
    first, second = light.split(0.25, torch.Generator().manual_seed(0))
    same, _ = scores.split(0.25, torch.Generator().manual_seed(0))  # the same queries
    assert torch.equal(first.answer_scores, same.answer_scores)
    assert len(first) + len(second) == len(scores) and second.values is None
    # the rank of the answer among the candidates is kept too
    ranks = (scores.values <= scores.answer_scores[:, None]).sum(1)
    assert torch.equal(light.answer_ranks, ranks) and torch.equal(scores.answer_ranks, ranks)
    assert torch.equal(first.answer_ranks, same.answer_ranks)


def test_rank_of_the_answer_counts_ties_against_it():
    logits = torch.tensor([[1.0, 1.0, 0.0, -torch.inf], [0.0, 2.0, 2.0, 2.0], [5.0, 0.0, 0.0, 0.0]])
    cp = cp4kge.Conformal(cp4kge.Neg(), alpha=0.1)
    scores = cp.score(logits, torch.zeros(3, dtype=torch.long), answers=torch.tensor([0, 0, 0]))
    assert scores.answer_ranks.tolist() == [2, 4, 1]  # an entity that is no candidate: not counted


def test_concat(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1)
    for answers_only in (False, True):
        scores = toy.scores(cp, answers_only=answers_only)
        joined = cp4kge.Scores.concat([scores[:100], scores[100:250], scores[250:]])
        for name in (
            "values",
            "relations",
            "directions",
            "answers",
            "answer_scores",
            "answer_ranks",
        ):
            whole, part = getattr(scores, name), getattr(joined, name)
            assert (whole is None and part is None) or torch.equal(whole, part)
    with pytest.raises(ValueError, match="values"):
        cp4kge.Scores.concat([toy.scores(cp)[:10], toy.scores(cp, answers_only=True)[:10]])
