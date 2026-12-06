"""Calibration, coverage, set size and prediction sets."""

import math

import pytest
import torch

import cp4kge
from conftest import NUM_ENTITIES, RARE, SCORES, available

ALPHA = 0.1
GROUPINGS = [cp4kge.marginal, cp4kge.by_relation, cp4kge.by_direction]


def test_conformal_quantile():
    scores = torch.arange(1.0, 11.0)[torch.randperm(10)]
    assert cp4kge.conformal_quantile(scores, 0.2) == 9  # ceil(11 * 0.8) = 9
    assert cp4kge.conformal_quantile(scores, 0.1) == 10  # ceil(11 * 0.9) = 10
    assert cp4kge.conformal_quantile(scores, 0.05) == math.inf  # ceil(11 * 0.95) = 11 > 10
    assert cp4kge.conformal_quantile(scores[:9], 0.5) == scores[:9].median()  # 10 * 0.5 = 5
    assert cp4kge.conformal_quantile(scores[:0], 0.5) == math.inf


def coverage(cp, scores, splits=100):
    """[queries] how often each query was covered over random splits, calibrated on half
    of the queries; nan if it never was in the other half."""
    covered, tested = torch.zeros(len(scores)), torch.zeros(len(scores))
    for seed in range(splits):
        first = torch.zeros(len(scores), dtype=torch.bool)
        generator = torch.Generator().manual_seed(seed)
        first[torch.randperm(len(scores), generator=generator)[::2]] = True
        cp.calibrate(scores[first])
        covered[~first] += cp.covers(scores[~first])
        tested[~first] += 1
    return covered / tested


@pytest.mark.parametrize("name", SCORES)
def test_marginal_coverage(toy, name):
    cp = cp4kge.Conformal(SCORES[name], ALPHA)
    scores = toy.scores(cp)
    covered = coverage(cp, scores).nanmean().item()
    n = len(scores) // 2
    expected = math.ceil((n + 1) * (1 - ALPHA)) / (n + 1)  # of scores without ties
    assert covered > expected - 0.01
    if name != "rank":  # ranks tie: the sets of the top k cover more
        assert covered < expected + 0.01


@pytest.mark.parametrize("name", SCORES)
def test_coverage_per_relation(toy, name):
    cp = cp4kge.Conformal(SCORES[name], ALPHA)
    scores = toy.scores(cp)
    hardest = scores.relations == 3
    assert coverage(cp, scores)[hardest].nanmean() < 1 - ALPHA - 0.03  # one threshold for all

    cp = cp4kge.Conformal(SCORES[name], ALPHA, groups=cp4kge.by_relation)
    covered = coverage(cp, scores)
    for relation in range(4):
        assert covered[scores.relations == relation].nanmean() > 1 - ALPHA - 0.015
    assert covered[scores.relations == RARE].nanmean() == 1  # too few to calibrate: all candidates


@pytest.mark.parametrize("name", SCORES)
@pytest.mark.parametrize("groups", GROUPINGS)
def test_coverage_and_size_are_those_of_the_sets(toy, name, groups):
    cp = cp4kge.Conformal(SCORES[name], ALPHA, groups)
    calibration, test = toy.scores(cp).split(0.5, torch.Generator().manual_seed(0))
    sets = cp.calibrate(calibration).predict(test)
    assert sets.shape == (len(test), NUM_ENTITIES) and sets.dtype == torch.bool
    assert torch.equal(cp.covers(test), sets[torch.arange(len(test)), test.answers])
    assert torch.equal(cp.size(test), sets.sum(1))
    assert not sets[test.values.isinf()].any()  # entities that are not candidates


def test_sets_are_the_candidates_within_the_threshold(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), ALPHA)
    calibration, test = toy.scores(cp).split(0.5, torch.Generator().manual_seed(0))
    cp.calibrate(calibration)
    assert list(cp.thresholds) == [0]  # one group
    threshold = cp.thresholds[0]
    k = math.ceil((len(calibration) + 1) * (1 - ALPHA))
    assert threshold == calibration.answer_scores.sort().values[k - 1]
    assert torch.equal(cp.predict(test), test.values <= threshold)


def test_groups_have_their_own_thresholds(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), ALPHA, groups=cp4kge.by_relation)
    calibration, test = toy.scores(cp).split(0.5, torch.Generator().manual_seed(0))
    cp.calibrate(calibration)
    assert sorted(cp.thresholds) == [0, 1, 2, 3, RARE]
    assert cp.thresholds[0] < cp.thresholds[1] < cp.thresholds[2] < cp.thresholds[3]
    for relation in range(4):
        part = calibration[calibration.relations == relation]
        assert cp.thresholds[relation] == cp4kge.conformal_quantile(part.answer_scores, ALPHA)
    # fewer than 1 / alpha - 1 calibration queries: the set is all candidates
    assert cp.thresholds[RARE] == math.inf
    rare = test[test.relations == RARE]
    assert len(rare) > 0 and torch.equal(cp.size(rare), rare.values.isfinite().sum(1))
    assert cp.size(rare).max() < NUM_ENTITIES  # without the entities that are not candidates


def test_group_without_calibration_queries_gets_all_candidates(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), ALPHA, groups=cp4kge.by_relation)
    scores = toy.scores(cp)
    cp.calibrate(scores[scores.relations < 2])
    new = scores[scores.relations == 2]
    assert torch.equal(cp.predict(new), new.values.isfinite()) and cp.covers(new).all()


def test_merged_relations(toy):
    """A relation with few calibration queries joins the nearest relation that has enough."""
    embeddings = torch.tensor([[0.0], [1.0], [5.0], [9.0], [6.5]])  # RARE is nearest to 2
    cp = cp4kge.Conformal(
        cp4kge.Softmax(), ALPHA, groups=cp4kge.MergedRelations(embeddings, min_size=20)
    )
    calibration, test = toy.scores(cp).split(0.5, torch.Generator().manual_seed(0))
    cp.calibrate(calibration)
    assert cp.grouping.table.tolist() == [0, 1, 2, 3, 2]
    assert sorted(cp.thresholds) == [0, 1, 2, 3]
    merged = calibration[(calibration.relations == 2) | (calibration.relations == RARE)]
    assert cp.thresholds[2] == cp4kge.conformal_quantile(merged.answer_scores, ALPHA)
    rare = test[test.relations == RARE]  # no longer all candidates
    assert torch.equal(cp.predict(rare), rare.values <= cp.thresholds[2])

    # no relation has enough queries: one group; a relation without queries is merged too
    few = calibration[calibration.relations != 3]
    assert len(set(cp4kge.MergedRelations(embeddings, 10**6).fit(few).table.tolist())) == 1
    assert cp4kge.MergedRelations(embeddings, 20).fit(few).table.tolist() == [0, 1, 2, 2, 2]
    with pytest.raises(ValueError, match="not one of the 4"):
        cp4kge.MergedRelations(embeddings[:4], 20).fit(calibration)


def test_condkgcp(toy):
    """The sets are the candidates ranked within k(g) that score within the threshold."""
    cp = cp4kge.CondKGCP(cp4kge.APS(), ALPHA, groups=cp4kge.by_relation, gamma=0.5)
    calibration, test = toy.scores(cp).split(0.5, torch.Generator().manual_seed(0))
    cp.calibrate(calibration)
    # what is learned of a group, from the definition
    part = calibration[calibration.relations == 3]
    n, ranks = len(part), part.answer_ranks
    k = min(k for k in range(1, NUM_ENTITIES + 1) if (ranks > k).sum() < ALPHA * n)
    eps = (ranks > k).double().mean().item()
    assert 1 < k < NUM_ENTITIES and 0 < eps < ALPHA
    assert (cp.top_k[3], cp.top_k_miscoverage[3]) == (k, eps)
    assert cp.thresholds[3] == cp4kge.conformal_quantile(part.answer_scores, ALPHA - 0.5 * eps)
    # the sets, from the definition: the rank of a candidate counts ties against it
    rank = (test.values[:, None, :] <= test.values[:, :, None]).sum(2)
    groups = test.relations.tolist()
    top_k = torch.tensor([cp.top_k[g] for g in groups])[:, None]
    threshold = torch.tensor([cp.thresholds[g] for g in groups], dtype=torch.float64)[:, None]
    sets = (rank <= top_k) & (test.values <= threshold)
    assert torch.equal(cp.predict(test), sets) and torch.equal(cp.size(test), sets.sum(1))
    covered = sets[torch.arange(len(test)), test.answers]
    assert torch.equal(cp.covers(test), covered)
    assert (sets.sum(1) < (test.values <= threshold).sum(1)).any()  # the ranks cut some sets
    assert 1 - ALPHA - 0.03 < covered.float().mean() < 1 - ALPHA + 0.03

    # gamma = 0: the thresholds of Mondrian conformal prediction, and so subsets of its sets
    plain = cp4kge.Conformal(cp4kge.APS(), ALPHA, groups=cp4kge.by_relation).calibrate(calibration)
    cp = cp4kge.CondKGCP(cp4kge.APS(), ALPHA, groups=cp4kge.by_relation, gamma=0)
    assert cp.calibrate(calibration).thresholds == plain.thresholds
    assert not (cp.predict(test) & ~plain.predict(test)).any()
    # a group without calibration queries gets all candidates
    cp.calibrate(calibration[calibration.relations < 2])
    new = test[test.relations == 2]
    assert torch.equal(cp.predict(new), new.values.isfinite()) and cp.covers(new).all()

    with pytest.raises(ValueError, match="gamma"):
        cp4kge.CondKGCP(cp4kge.APS(), ALPHA, groups=cp4kge.by_relation, gamma=2)


def test_predictors_print_what_they_are(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), 0.1, groups=cp4kge.by_relation)
    assert repr(cp) == "Conformal(Softmax(), alpha=0.1, groups=by_relation; not calibrated)"
    cp.calibrate(toy.scores(cp))
    assert repr(cp) == "Conformal(Softmax(), alpha=0.1, groups=by_relation; calibrated: 5 groups)"
    merged = cp4kge.MergedRelations(torch.zeros(5, 2), min_size=3)
    assert repr(merged) == "MergedRelations(5 relations, min_size=3)"
    assert repr(cp4kge.UnKGCP(cp4kge.AbsoluteResidual(), 0.1, merged)) == (
        "UnKGCP(AbsoluteResidual(), alpha=0.1, groups=MergedRelations(5 relations, min_size=3); "
        "not calibrated)"
    )


def test_prediction_needs_no_answers(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), ALPHA, groups=cp4kge.by_direction)
    known = toy.scores(cp)
    cp.calibrate(known[:2000])
    new = cp.score(toy.logits[2000:], toy.relations[2000:], toy.directions[2000:])
    assert new.answers is None
    assert torch.equal(cp.predict(new), cp.predict(known[2000:]))
    assert torch.equal(cp.size(new), cp.size(known[2000:]))
    for needs_answers in (cp.calibrate, cp.covers, cp.evaluate):
        with pytest.raises(ValueError, match="answers"):
            needs_answers(new)


@pytest.mark.parametrize("name", SCORES)
@pytest.mark.parametrize("groups", GROUPINGS)
def test_answers_only_is_enough_to_calibrate_and_for_coverage(toy, name, groups):
    cp = cp4kge.Conformal(SCORES[name], ALPHA, groups)
    scores, light = toy.scores(cp), toy.scores(cp, answers_only=True)
    assert light.values is None
    assert torch.equal(light.answer_scores, scores.answer_scores)
    thresholds = dict(cp.calibrate(scores[:1500]).thresholds)
    assert cp.calibrate(light[:1500]).thresholds == thresholds
    assert torch.equal(cp.covers(light[1500:]), cp.covers(scores[1500:]))
    for needs_candidates in (cp.size, cp.predict, cp.evaluate):
        with pytest.raises(ValueError, match="answers_only"):
            needs_candidates(light[1500:])


# randomized scores draw other numbers for other batches of queries
DETERMINISTIC = {**SCORES, "aps": cp4kge.APS(False), "raps": cp4kge.RAPS(False)}


@pytest.mark.parametrize("name", DETERMINISTIC)
@pytest.mark.parametrize("groups", GROUPINGS)
def test_evaluation_batch_by_batch(toy, name, groups):
    """As a model gives its logits: no scores of all candidates of all queries are kept."""
    cp = cp4kge.Conformal(DETERMINISTIC[name], ALPHA, groups)
    whole = toy.scores(cp)
    expected = cp.calibrate(whole[:1500]).evaluate(whole[1500:])
    thresholds = dict(cp.thresholds)

    def batches(start, stop, answers_only=False):
        for i in range(start, stop, 128):
            rows = slice(i, min(i + 128, stop))
            queries = (toy.logits[rows], toy.relations[rows], toy.directions[rows])
            yield cp.score(*queries, toy.answers[rows], answers_only=answers_only)

    cp.calibrate(cp4kge.Scores.concat(list(batches(0, 1500, answers_only=True))))
    assert cp.thresholds == thresholds
    covered, size = [], []
    for batch in batches(1500, len(whole)):  # a batch is dropped once it is counted
        covered.append(cp.covers(batch))
        size.append(cp.size(batch))
    covered, size = torch.cat(covered), torch.cat(size)
    relations, directions = toy.relations[1500:], toy.directions[1500:]
    assert cp4kge.metrics(covered, size, relations, ALPHA, directions) == expected


def test_sizes_for_several_thresholds_are_those_of_the_rule():
    from cp4kge.conformal import _in_set, _sizes

    generator = torch.Generator().manual_seed(0)
    for dtype in (torch.float32, torch.float64):
        scores = torch.randn(50, 40, dtype=dtype, generator=generator)
        scores[torch.rand(50, 40, generator=generator) < 0.1] = torch.inf  # not candidates
        thresholds = torch.randn(50, 7, dtype=dtype, generator=generator)
        thresholds[:, 0] = torch.inf  # all candidates
        thresholds[:, 1] = -torch.inf  # none
        thresholds[:, 2] = scores[:, 3]  # a score itself: it is in the set
        expected = _in_set(scores[:, None, :], thresholds[:, :, None]).sum(2)
        assert torch.equal(_sizes(scores, thresholds), expected)
        assert torch.equal(expected[:, 0], scores.isfinite().sum(1)) and not expected[:, 1].any()


def test_what_is_refused(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), ALPHA)
    scores = toy.scores(cp)
    for method in (cp.covers, cp.size, cp.predict, cp.evaluate):
        with pytest.raises(RuntimeError, match="not calibrated"):
            method(scores)
    with pytest.raises(ValueError, match="alpha"):
        cp4kge.Conformal(cp4kge.Softmax(), alpha=1.0)
    logits = toy.logits[:10].clone()
    with pytest.raises(ValueError, match="relations"):
        cp.score(logits, toy.relations[:9])
    logits[3, toy.answers[3]] = -torch.inf
    with pytest.raises(ValueError, match="not a candidate"):
        cp.score(logits, toy.relations[:10], answers=toy.answers[:10])
    logits[5] = -torch.inf
    with pytest.raises(ValueError, match="no candidate"):
        cp.score(logits, toy.relations[:10])
    with pytest.raises(ValueError, match="directions"):
        by_direction = cp4kge.Conformal(cp4kge.Softmax(), ALPHA, groups=cp4kge.by_direction)
        by_direction.calibrate(cp.score(toy.logits, toy.relations, answers=toy.answers))
    with pytest.raises(ValueError, match="answers_only needs the answers"):
        cp.score(toy.logits, toy.relations, answers_only=True)
    logits = toy.logits[:10].clone()
    logits[3, toy.answers[3]] = -torch.inf
    with pytest.raises(ValueError, match="not a candidate"):
        cp.score(logits, toy.relations[:10], answers=toy.answers[:10], answers_only=True)


def test_randomized_scores_are_those_of_their_generator(toy):
    cp = cp4kge.Conformal(cp4kge.APS(), ALPHA)
    assert torch.equal(toy.scores(cp, seed=1).values, toy.scores(cp, seed=1).values)
    assert not torch.equal(toy.scores(cp, seed=1).values, toy.scores(cp, seed=2).values)


@pytest.mark.parametrize("name", SCORES)
def test_logits_in_double_precision(toy, name):
    cp = cp4kge.Conformal(SCORES[name], ALPHA, groups=cp4kge.by_relation)
    generator = torch.Generator().manual_seed(0)
    scores = cp.score(toy.logits.double(), toy.relations, answers=toy.answers, generator=generator)
    assert scores.values.dtype == (torch.float32 if name == "rank" else torch.float64)
    if name in ("softmax", "aps", "raps"):  # the same scores as of logits in float32
        assert torch.allclose(scores.values, toy.scores(cp).values, rtol=1e-5, atol=1e-6)
    calibration, test = scores.split(0.5, torch.Generator().manual_seed(0))
    sets = cp.calibrate(calibration).predict(test)
    assert torch.equal(cp.size(test), sets.sum(1))


@pytest.mark.parametrize("device", ["cuda", "mps"])
@pytest.mark.parametrize("name", SCORES)
def test_devices(toy, name, device):
    if not available(device):
        pytest.skip(f"no {device}")
    cp = cp4kge.Conformal(SCORES[name], ALPHA, groups=cp4kge.by_relation)
    on_cpu = toy.scores(cp)
    generator = torch.Generator().manual_seed(0)
    scores = cp.score(toy.logits.to(device), toy.relations, toy.directions, toy.answers, generator)
    double = scores.values.dtype == torch.float64  # which an Apple GPU does not have
    assert scores.values.device.type == ("cpu" if device == "mps" and double else device)
    assert torch.allclose(scores.values.cpu(), on_cpu.values, rtol=1e-4, atol=1e-5)
    cp.calibrate(scores[:1500])
    sets = cp.predict(scores[1500:])
    assert torch.equal(cp.size(scores[1500:]), sets.sum(1))
    assert cp.evaluate(scores[1500:])["coverage"] > 1 - ALPHA - 0.05
    generator = torch.Generator().manual_seed(0)
    queries = (toy.logits.to(device), toy.relations, toy.directions, toy.answers)
    light = cp.score(*queries, generator, answers_only=True)
    assert light.values is None and light.answer_scores.device == scores.values.device
    assert torch.equal(light.answer_scores, scores.answer_scores)
    thresholds = dict(cp.thresholds)
    assert cp.calibrate(light[:1500]).thresholds == thresholds
    assert torch.equal(cp.covers(light[1500:]), cp.covers(scores[1500:]))
