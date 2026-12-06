"""The metrics of prediction sets."""

import math

import pytest
import torch

import cp4kge
from cp4kge import HEAD, TAIL


def test_metrics():
    # relation 0: 4 queries, 3 covered; relation 1: 4 queries, 4 covered; relation 2: 1 query
    relations = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2])
    covered = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1, 0], dtype=torch.bool)
    size = torch.tensor([1, 2, 3, 0, 4, 4, 4, 4, 1])
    directions = torch.tensor([TAIL, HEAD, TAIL, HEAD, TAIL, HEAD, TAIL, HEAD, TAIL])
    m = cp4kge.metrics(covered, size, relations, alpha=0.2, directions=directions, min_queries=4)
    assert m["coverage"] == pytest.approx(7 / 9) and m["size"] == pytest.approx(23 / 9)
    assert m["empty"] == pytest.approx(1 / 9) and m["singleton"] == pytest.approx(2 / 9)
    assert m["coverage_tail"] == pytest.approx(4 / 5) and m["size_tail"] == pytest.approx(13 / 5)
    assert m["coverage_head"] == pytest.approx(3 / 4) and m["size_head"] == pytest.approx(10 / 4)
    # the relations with at least 4 queries cover 0.75 and 1.0; the target is 0.8
    assert m["relations"] == 2
    assert m["covgap"] == pytest.approx((0.05 + 0.2) / 2)
    assert m["ucr"] == pytest.approx(1 / 2) and m["ucg"] == pytest.approx(0.05)
    assert m["cond_size"] == pytest.approx((6 / 4 + 4) / 2)

    m = cp4kge.metrics(covered, size, relations, alpha=0.2, min_queries=1)
    assert "coverage_tail" not in m and m["relations"] == 3
    assert m["covgap"] == pytest.approx((0.05 + 0.2 + 0.8) / 3) and m["ucr"] == pytest.approx(2 / 3)
    m = cp4kge.metrics(covered, size, relations, alpha=0.2, min_queries=5)  # no such relation
    assert m["relations"] == 0 and math.isnan(m["covgap"]) and m["ucg"] == 0


def test_metrics_of_rows_that_repeat_queries():
    # two splits: relation 0 has the queries 0, 1, 2, relation 1 the query 3, in both splits
    queries = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    relations = torch.tensor([0, 0, 0, 1, 0, 0, 0, 1])
    covered = torch.tensor([1, 1, 0, 1, 1, 1, 1, 0], dtype=torch.bool)
    size = torch.tensor([2, 2, 2, 5, 4, 4, 4, 7])
    m = cp4kge.metrics(covered, size, relations, alpha=0.2, min_queries=2, queries=queries)
    assert m["coverage"] == pytest.approx(6 / 8) and m["size"] == pytest.approx(30 / 8)
    # relation 1 has 2 rows, of 1 query: it does not count
    assert m["relations"] == 1
    assert m["covgap"] == pytest.approx(5 / 6 - 0.8) and m["cond_size"] == pytest.approx(3)
    # without the queries, a row is a query: both relations count
    m = cp4kge.metrics(covered, size, relations, alpha=0.2, min_queries=2)
    assert m["relations"] == 2 and m["cond_size"] == pytest.approx((3 + 6) / 2)
    m = cp4kge.metrics(covered, size, relations, alpha=0.2, min_queries=1, queries=queries)
    assert m["relations"] == 2 and m["covgap"] == pytest.approx((5 / 6 - 0.8 + 0.3) / 2)


def test_evaluate_gives_the_metrics_of_the_sets(toy):
    cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.1, groups=cp4kge.by_relation)
    calibration, test = toy.scores(cp).split(0.5, torch.Generator().manual_seed(0))
    sets = cp.calibrate(calibration).predict(test)
    covered = sets[torch.arange(len(test)), test.answers]
    expected = cp4kge.metrics(covered, sets.sum(1), test.relations, 0.1, test.directions)
    assert cp.evaluate(test) == expected
    assert 0.85 < expected["coverage"] < 0.95 and 1 < expected["size"] < 40
