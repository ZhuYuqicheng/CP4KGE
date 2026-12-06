"""The models of the download scripts that are downloaded: each one, loaded and scored by
cp4kge, gives the filtered validation MRR that its checkpoint recorded when LibKGE trained
it; a model of an uncertain knowledge graph gives the errors of its paper.
Models that are not downloaded are skipped; those of the large benchmarks run on a GPU
only."""

import pytest
import torch

import cp4kge
from cp4kge.models import _read, data_folder
from cp4kge.scorers import SCORERS
from download_models import MODELS

SMALL = ("nations", "umls", "kinship")
SCORED = [name for name, model in MODELS.items() if model.model in SCORERS]


def file_of(name: str):
    file = data_folder() / "models" / f"{name}.pt"
    if not file.is_file():
        pytest.skip(f"not downloaded: python scripts/download_models.py {name}")
    return file


def test_which_models_are_scored():
    assert len(SCORED) == 69
    # the others are models of uncertain knowledge graphs: they predict confidences
    assert {MODELS[name].model for name in set(MODELS) - set(SCORED)} == {
        "ukge_logi",
        "ukge_rect",
        "passleaf",
        "beurre",
    }


@pytest.mark.parametrize("name", SCORED)
def test_recorded_validation_mrr(name):
    file = file_of(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and MODELS[name].dataset not in SMALL:
        pytest.skip("a model of a large benchmark: checked on a GPU")
    checkpoint = _read(file)
    recorded = [
        entry for entry in checkpoint["valid_trace"] if entry["epoch"] == checkpoint["epoch"]
    ]
    # LibKGE counts scores within a tolerance as ties since 2020; before, only equal scores
    options = checkpoint["config"].options
    handling = (options.get("entity_ranking") or options.get("eval") or {}).get("tie_handling")
    tolerant = isinstance(handling, dict)

    model = cp4kge.load(name, device=device)
    assert (model.name, model.dataset) == (name, MODELS[name].dataset)
    assert (model.kind, model.device.type) == (MODELS[name].model, device)
    reciprocal_ranks, queries = 0.0, 0
    batch_size = max(1, min(1024, (1 << 27) // model.num_entities))
    for logits, _, _, answers in model.batches(
        "valid", known=["train", "valid"], batch_size=batch_size
    ):
        true = logits.gather(1, answers[:, None])
        ties = torch.isclose(logits, true, rtol=1e-4, atol=1e-5) if tolerant else logits == true
        ranks = ((logits > true) & ~ties).sum(1) + ties.sum(1) // 2 + 1  # ties share the mean rank
        reciprocal_ranks += (1 / ranks.double()).sum().item()
        queries += len(ranks)
    assert queries == 2 * len(model.triples["valid"])
    assert reciprocal_ranks / queries == pytest.approx(
        recorded[-1]["mean_reciprocal_rank_filtered"], abs=1e-5
    )


# Table 2 of UnKGCP (Zhu, Wu et al., 2025): the mean squared and the mean absolute error of
# the predicted confidences of the test triples, to two digits
PAPER = {
    ("cn15k", "ukge_logi"): (0.24, 0.41),
    ("nl27k", "ukge_logi"): (0.05, 0.11),
    ("ppi5k", "ukge_logi"): (0.01, 0.04),
    ("cn15k", "passleaf"): (0.24, 0.41),
    ("nl27k", "passleaf"): (0.06, 0.11),
    ("ppi5k", "passleaf"): (0.01, 0.03),
    ("cn15k", "beurre"): (0.12, 0.28),
    ("nl27k", "beurre"): (0.03, 0.12),
    ("ppi5k", "beurre"): (0.01, 0.06),
}


@pytest.mark.parametrize(("dataset", "kind"), PAPER)
def test_errors_of_the_models_of_uncertain_graphs(dataset, kind):
    name = f"{dataset}-{kind}-seed0"
    file_of(name)
    model = cp4kge.load(name)
    assert isinstance(model, cp4kge.UncertainModel) and model.dataset == dataset
    assert model.kind == ("beurre" if kind == "beurre" else "ukge")
    predicted, _, confidences = model.batch("test")
    assert predicted.min() >= 0 and predicted.max() <= 1
    errors = predicted.double() - confidences
    mse, mae = PAPER[dataset, kind]
    assert errors.square().mean().item() == pytest.approx(mse, abs=0.0075)
    assert errors.abs().mean().item() == pytest.approx(mae, abs=0.0075)
