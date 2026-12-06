"""Prediction intervals for the confidences of triples."""

import math

import pytest
import torch

import cp4kge

ALPHA = 0.1


@pytest.fixture(scope="module")
def triples():
    """(predicted, relations, confidences): the model errs more for relation 2, and for
    predictions near 0.5; relation 3 has 5 triples."""
    generator = torch.Generator().manual_seed(0)
    n = 6005
    relations = torch.randint(3, (n,), generator=generator)
    relations[-5:] = 3
    predicted = torch.rand(n, generator=generator)
    noise = torch.tensor([0.03, 0.06, 0.2, 0.06])[relations] * (0.2 + predicted * (1 - predicted))
    confidences = (predicted + noise * torch.randn(n, generator=generator)).clamp(0, 1)
    return predicted, relations, confidences.double()


@pytest.mark.parametrize("residual", [cp4kge.AbsoluteResidual(), cp4kge.EntropyResidual()])
def test_intervals_are_the_confidences_within_the_threshold(triples, residual):
    cp = cp4kge.UnKGCP(residual, ALPHA)
    calibration, test = cp.score(*triples).split(0.5, torch.Generator().manual_seed(0))
    cp.calibrate(calibration)
    k = math.ceil((len(calibration) + 1) * (1 - ALPHA))
    threshold = calibration.residuals.sort().values[k - 1].item()
    assert cp.thresholds == {0: threshold}
    lower, upper = cp.predict(test)
    reach = threshold * residual.scale(test.predicted)
    assert torch.equal(lower, (test.predicted - reach).clamp(0, 1))
    assert torch.equal(upper, (test.predicted + reach).clamp(0, 1))
    assert torch.equal(cp.width(test), upper - lower)
    covered = cp.covers(test)
    inside = (lower - 1e-12 <= test.confidences) & (test.confidences <= upper + 1e-12)
    assert torch.equal(covered, inside)
    assert 1 - ALPHA - 0.02 < covered.float().mean() < 1 - ALPHA + 0.02
    # prediction needs no confidences
    new = cp.score(triples[0], triples[1])
    assert new.confidences is None and len(cp.predict(new)[0]) == len(new)
    with pytest.raises(ValueError, match="not known"):
        cp.covers(new)


def test_entropy_gives_wider_intervals_where_the_model_is_less_certain():
    predicted = torch.tensor([0.5, 0.1, 0.9, 0.0, 1.0], dtype=torch.float64)
    scale = cp4kge.EntropyResidual().scale(predicted).tolist()
    assert scale[0] == pytest.approx(math.log(2))
    assert scale[1] == pytest.approx(scale[2]) and scale[0] > scale[1] > scale[3] > 0
    assert scale[3] == pytest.approx(scale[4])


def test_groups_of_triples(triples):
    cp = cp4kge.UnKGCP(cp4kge.AbsoluteResidual(), ALPHA, groups=cp4kge.by_relation)
    calibration, test = cp.score(*triples).split(0.5, torch.Generator().manual_seed(0))
    cp.calibrate(calibration)
    part = calibration[calibration.relations == 2]
    assert cp.thresholds[2] == cp4kge.conformal_quantile(part.residuals, ALPHA)
    assert cp.thresholds[0] < cp.thresholds[1] < cp.thresholds[2]
    for relation in range(3):
        covered = cp.covers(test[test.relations == relation]).float().mean()
        assert 1 - ALPHA - 0.04 < covered < 1 - ALPHA + 0.04
    # too few calibration triples: the interval is all of [0, 1]
    rare = test[test.relations == 3]
    assert cp.thresholds[3] == math.inf and len(rare) > 0
    assert cp.width(rare).tolist() == [1.0] * len(rare)
    # merged, the rare relation shares the threshold of the nearest one
    embeddings = torch.tensor([[0.0], [1.0], [5.0], [1.2]])
    cp = cp4kge.UnKGCP(cp4kge.AbsoluteResidual(), ALPHA, cp4kge.MergedRelations(embeddings, 50))
    cp.calibrate(calibration)
    assert cp.grouping.table.tolist() == [0, 1, 2, 1] and sorted(cp.thresholds) == [0, 1, 2]
    assert cp.width(rare).max() < 1


def test_evaluation_over_splits(triples):
    cp = cp4kge.UnKGCP(cp4kge.EntropyResidual(), ALPHA, groups=cp4kge.by_relation)
    residuals = cp.score(*triples)
    metrics = cp.evaluate_splits(residuals, splits=5, fraction=0.4, seed=3, min_triples=1)
    assert cp.thresholds is None  # the predictor is left as it is
    covered, width, relations = [], [], []
    for i in range(5):
        calibration, test = residuals.split(0.4, torch.Generator().manual_seed(3 * 5 + i))
        cp.calibrate(calibration)
        covered.append(cp.covers(test))
        width.append(cp.width(test))
        relations.append(test.relations)
    expected = cp4kge.interval_metrics(
        torch.cat(covered), torch.cat(width), torch.cat(relations), ALPHA, 1
    )
    assert metrics == expected
    assert set(metrics) == {
        "coverage", "width", "full", "covgap", "ucr", "ucg", "cond_width", "relations"
    }  # fmt: skip
    assert cp.evaluate(test, min_triples=1)["relations"] == 4


def test_what_is_refused(triples):
    predicted, relations, _ = triples
    cp = cp4kge.UnKGCP(cp4kge.AbsoluteResidual(), ALPHA)
    with pytest.raises(RuntimeError, match="not calibrated"):
        cp.predict(cp.score(predicted, relations))
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        cp.score(predicted + 1, relations)
    with pytest.raises(ValueError, match="one confidence per triple"):
        cp.score(predicted[:, None].expand(-1, 3), relations)
    with pytest.raises(ValueError, match="alpha"):
        cp4kge.UnKGCP(cp4kge.AbsoluteResidual(), 1.5)
