"""Conformal prediction for knowledge graph embeddings: prediction sets for link prediction
queries, from a trained model or from its logits, and prediction intervals for the
confidence of triples of uncertain knowledge graphs."""

__version__ = "0.2.0"

from cp4kge.conformal import CondKGCP, Conformal, conformal_quantile
from cp4kge.evaluation import interval_metrics, metrics
from cp4kge.groups import (
    Grouping,
    LearnedGrouping,
    MergedRelations,
    RelationGroups,
    WithRelations,
    by_direction,
    by_relation,
    marginal,
)
from cp4kge.hub import data_folder, download
from cp4kge.intervals import AbsoluteResidual, EntropyResidual, Residuals, ResidualScore, UnKGCP
from cp4kge.models import Model, Queries, load
from cp4kge.scores import (
    APS,
    HEAD,
    RAPS,
    TAIL,
    MinMax,
    Neg,
    Rank,
    ScoreFunction,
    Scores,
    Softmax,
)
from cp4kge.splits import evaluate_splits
from cp4kge.uncertain import UncertainModel

__all__ = [
    "APS",
    "HEAD",
    "RAPS",
    "TAIL",
    "AbsoluteResidual",
    "CondKGCP",
    "Conformal",
    "EntropyResidual",
    "Grouping",
    "LearnedGrouping",
    "MergedRelations",
    "MinMax",
    "Model",
    "Neg",
    "Queries",
    "Rank",
    "RelationGroups",
    "ResidualScore",
    "Residuals",
    "ScoreFunction",
    "Scores",
    "Softmax",
    "UnKGCP",
    "UncertainModel",
    "WithRelations",
    "__version__",
    "by_direction",
    "by_relation",
    "conformal_quantile",
    "data_folder",
    "download",
    "evaluate_splits",
    "interval_metrics",
    "load",
    "marginal",
    "metrics",
]
