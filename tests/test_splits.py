"""Evaluation over random splits, a batch of queries at a time."""

import copy

import pytest
import torch

import cp4kge
from conftest import SCORES, available

ALPHA = 0.1
GROUPINGS = [cp4kge.marginal, cp4kge.by_relation, cp4kge.by_direction]


def batches_of(toy, device="cpu", size=128):
    """A function that gives the queries of the toy model, a batch at a time."""

    def batches():
        for i in range(0, len(toy.logits), size):
            rows = slice(i, i + size)
            queries = (toy.relations[rows], toy.directions[rows], toy.answers[rows])
            yield toy.logits[rows].to(device), *queries

    return batches


def all_scores_kept(cp, batches, splits, fraction, seed):
    """What `evaluate_splits` computes, with the scores of all candidates of all queries
    kept and split. Every relation counts (min_queries=1)."""
    generator = torch.Generator().manual_seed((seed + 1) * splits)
    scores = cp4kge.Scores.concat([cp.score(*batch, generator) for batch in batches()])
    cp = copy.copy(cp)
    covered, size, relations, directions = [], [], [], []
    for i in range(splits):
        generator = torch.Generator().manual_seed(seed * splits + i)
        calibration, test = scores.split(fraction, generator)
        covered.append(cp.calibrate(calibration).covers(test))
        size.append(cp.size(test))
        relations.append(test.relations)
        directions.append(test.directions)
    covered, size = torch.cat(covered), torch.cat(size)
    return cp4kge.metrics(covered, size, torch.cat(relations), ALPHA, torch.cat(directions), 1)


@pytest.mark.parametrize("name", SCORES)
@pytest.mark.parametrize("groups", GROUPINGS)
def test_the_metrics_are_those_of_all_scores_kept(toy, name, groups):
    cp = cp4kge.Conformal(SCORES[name], ALPHA, groups)
    batches = batches_of(toy)
    metrics = cp4kge.evaluate_splits(cp, batches, splits=5, fraction=0.4, seed=3, min_queries=1)
    assert metrics == all_scores_kept(cp, batches, splits=5, fraction=0.4, seed=3)
    assert cp.thresholds is None  # the predictor is left as it is


def test_a_learned_grouping_is_learned_in_every_split(toy):
    embeddings = torch.tensor([[0.0], [1.0], [5.0], [9.0], [6.5]])
    cp = cp4kge.Conformal(SCORES["softmax"], ALPHA, cp4kge.MergedRelations(embeddings, 300))
    batches = batches_of(toy)
    metrics = cp4kge.evaluate_splits(cp, batches, splits=5, fraction=0.4, seed=3, min_queries=1)
    assert metrics == all_scores_kept(cp, batches, splits=5, fraction=0.4, seed=3)
    assert cp.thresholds is None and cp.grouping is None


@pytest.mark.parametrize("name", ["softmax", "rank"])  # rank: many candidates score the same
def test_condkgcp_over_splits(toy, name):
    embeddings = torch.tensor([[0.0], [1.0], [5.0], [9.0], [6.5]])
    groups = cp4kge.MergedRelations(embeddings, 300)
    cp = cp4kge.CondKGCP(SCORES[name], ALPHA, groups, gamma=0.5)
    batches = batches_of(toy)
    metrics = cp4kge.evaluate_splits(cp, batches, splits=5, fraction=0.4, seed=3, min_queries=1)
    assert metrics == all_scores_kept(cp, batches, splits=5, fraction=0.4, seed=3)
    assert cp.thresholds is None and cp.top_k is None


@pytest.mark.parametrize("name", SCORES)
def test_coverage_over_splits(toy, name):
    cp = cp4kge.Conformal(SCORES[name], ALPHA, groups=cp4kge.by_relation)
    metrics = cp4kge.evaluate_splits(cp, batches_of(toy), splits=20)
    assert 1 - ALPHA - 0.005 < metrics["coverage"] < 1 - ALPHA + 0.03
    # a relation needs 10 distinct queries: the rare one has 6, in about 3 rows per split
    assert metrics["relations"] == 4
    every = cp4kge.evaluate_splits(cp, batches_of(toy), splits=20, min_queries=1)
    assert every["relations"] == 5 and every["coverage"] == metrics["coverage"]
    assert every["cond_size"] > metrics["cond_size"]  # the rare relation gets all candidates


def test_the_seed_gives_the_splits_and_the_random_numbers(toy):
    cp = cp4kge.Conformal(cp4kge.APS(), ALPHA)
    batches = batches_of(toy)
    metrics = cp4kge.evaluate_splits(cp, batches, splits=3, seed=1)
    assert metrics == cp4kge.evaluate_splits(cp, batches, splits=3, seed=1)
    assert metrics != cp4kge.evaluate_splits(cp, batches, splits=3, seed=2)
    # the batches may be others: of a score that is not randomized, the metrics are the same
    cp = cp4kge.Conformal(cp4kge.Softmax(), ALPHA, groups=cp4kge.by_relation)
    metrics = cp4kge.evaluate_splits(cp, batches, splits=3)
    assert metrics == cp4kge.evaluate_splits(cp, batches_of(toy, size=1000), splits=3)


def test_a_calibrated_predictor_keeps_its_thresholds(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), ALPHA)
    thresholds = dict(cp.calibrate(toy.scores(cp, answers_only=True)[:500]).thresholds)
    cp4kge.evaluate_splits(cp, batches_of(toy), splits=2)
    assert cp.thresholds == thresholds


def test_what_is_refused(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), ALPHA)
    once = batches_of(toy)()  # a generator: it gives its batches only once
    with pytest.raises(ValueError, match="generator"):
        cp4kge.evaluate_splits(cp, lambda: once, splits=2)
    calls = []

    def changing():  # the same queries in other batches: other random numbers, if any
        calls.append(None)
        return batches_of(toy, size=128 if len(calls) == 1 else 100)()

    with pytest.raises(ValueError, match="not the same the second time"):
        cp4kge.evaluate_splits(cp, changing, splits=2)

    def reversed_then():  # as many batches, of other queries
        calls.append(None)
        parts = list(batches_of(toy)())
        return parts if len(calls) % 2 else parts[::-1]

    calls.clear()
    with pytest.raises(ValueError, match="not the same the second time"):
        cp4kge.evaluate_splits(cp, reversed_then, splits=2)
    with pytest.raises(ValueError, match="no queries"):
        cp4kge.evaluate_splits(cp, list, splits=2)
    with pytest.raises(ValueError, match="splits"):
        cp4kge.evaluate_splits(cp, batches_of(toy), splits=0)
    with pytest.raises(ValueError, match="fraction"):
        cp4kge.evaluate_splits(cp, batches_of(toy), fraction=1.0)


@pytest.mark.parametrize("device", ["cuda", "mps"])
@pytest.mark.parametrize("name", SCORES)
def test_devices(toy, name, device):
    if not available(device):
        pytest.skip(f"no {device}")
    cp = cp4kge.Conformal(SCORES[name], ALPHA, groups=cp4kge.by_relation)
    batches = batches_of(toy, device)
    metrics = cp4kge.evaluate_splits(cp, batches, splits=5, min_queries=1)
    assert metrics == all_scores_kept(cp, batches, splits=5, fraction=0.5, seed=0)
    assert 1 - ALPHA - 0.02 < metrics["coverage"] < 1 - ALPHA + 0.04
