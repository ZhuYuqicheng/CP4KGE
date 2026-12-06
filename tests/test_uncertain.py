"""Models of uncertain knowledge graphs: loading a checkpoint, and the confidences of
triples."""

import math
import sys
import types

import pytest
import torch

import cp4kge
from cp4kge.models import _Config

E, R, D = 9, 3, 4
BETA = 0.3


@pytest.fixture(autouse=True)
def libkge(monkeypatch):
    """A checkpoint names the class kge.config.Config: saving one needs a module of that
    name, as LibKGE has it."""
    package, module = types.ModuleType("kge"), types.ModuleType("kge.config")
    module.Config = _Config
    monkeypatch.setitem(sys.modules, "kge", package)
    monkeypatch.setitem(sys.modules, "kge.config", module)


def write(home, kind, output="logi", seed=0):
    """Writes a dataset with confidences and a checkpoint as the downloaded ones are;
    returns the name of the model and its weights."""
    generator = torch.Generator().manual_seed(seed)
    folder = home / "datasets" / "toy"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [(h, r, t) for h in range(E) for r in range(R) for t in range(E) if (h + r + t) % 4 == 0]
    for split, part in (("train", rows[::2]), ("valid", rows[1::4]), ("test", rows[3::4])):
        lines = [f"e{h}\tr{r}\te{t}\t{(h + 2 * t) % 10 / 10}" for h, r, t in part]
        (folder / f"{split}.txt").write_text("\n".join(lines) + "\n")
    entities = torch.randn(E, D if kind == "ukge" else 2 * D, generator=generator)
    relations = torch.randn(R, D if kind == "ukge" else 4 * D, generator=generator)
    state = {
        "_entity_embedder._embeddings.weight": entities,
        "_relation_embedder._embeddings.weight": relations,
    }
    options = {"gumbel_beta": BETA}
    if kind == "ukge":
        state |= {"_scorer.weight": torch.tensor(0.7), "_scorer.bias": torch.tensor(-0.2)}
        options = {"output": output}
    config = _Config()
    config.options = {"model": kind, "dataset": {"name": "toy"}, kind: options}
    meta = {"entity_ids": [f"e{i}" for i in range(E)], "relation_ids": [f"r{i}" for i in range(R)]}
    checkpoint = {"type": "package", "config": config, "model": [state, {}]}
    checkpoint["dataset"] = {"meta": meta}
    name = f"toy-{kind}-{output}"
    (home / "models").mkdir(exist_ok=True)
    torch.save(checkpoint, home / "models" / f"{name}.pt")
    return name, entities.double(), relations.double()


def beurre(head, relation, tail):
    """The confidence of one triple, from the definition: P(head box | tail box) of
    Gumbel boxes, a dimension at a time."""
    log_confidence = 0.0
    for i in range(D):
        boxes = []
        for entity, offset in ((head, 0), (tail, 2 * D)):
            low, width = entity[i].item(), math.exp(entity[D + i].item())
            low += relation[offset + i].item()
            width *= max(relation[offset + D + i].item(), 0.0)
            boxes.append((low, low + width))
        (low1, high1), (low2, high2) = boxes
        low = max(BETA * math.log(math.exp(low1 / BETA) + math.exp(low2 / BETA)), low1, low2)
        high = -BETA * math.log(math.exp(-high1 / BETA) + math.exp(-high2 / BETA))
        high = min(high, high1, high2)
        side = lambda width: math.log1p(math.exp(width - 2 * 0.5772156649015329 * BETA))  # noqa: E731
        log_confidence += math.log(side(high - low)) - math.log(side(high2 - low2))
    return min(math.exp(log_confidence), 1.0)


@pytest.mark.parametrize(("kind", "output"), [("ukge", "logi"), ("ukge", "rect"), ("beurre", "-")])
def test_confidences_are_those_of_the_definition(tmp_path, kind, output):
    name, entities, relations = write(tmp_path, kind, output)
    model = cp4kge.load(name, data=tmp_path)
    assert isinstance(model, cp4kge.UncertainModel)
    assert (model.kind, model.output) == (kind, output if kind == "ukge" else None)
    assert (model.num_entities, model.num_relations, model.dataset) == (E, R, "toy")
    predicted, asked, confidences = model.batch("test")
    triples = model.triples["test"]
    assert len(triples) > 5 and torch.equal(asked, triples[:, 1])
    expected_confidences = [(h + 2 * t) % 10 / 10 for h, _, t in triples.tolist()]
    assert confidences.tolist() == expected_confidences
    for confidence, (h, r, t) in zip(predicted.tolist(), triples.tolist(), strict=True):
        if kind == "beurre":
            expected = beurre(entities[h], relations[r], entities[t])
        else:
            score = 0.7 * (entities[h] * relations[r] * entities[t]).sum().item() - 0.2
            expected = 1 / (1 + math.exp(-score)) if output == "logi" else min(max(score, 0), 1)
        assert confidence == pytest.approx(expected, rel=1e-4, abs=1e-5)
    assert torch.allclose(model.confidence(triples, batch_size=2), predicted, rtol=1e-5)
    assert model.relation_embeddings().shape == relations.shape
    assert model.relation_ids(["r2"]).tolist() == [2] and model.entity_ids("e5").tolist() == [5]

    # from a model to intervals
    cp = cp4kge.UnKGCP(cp4kge.EntropyResidual(), alpha=0.2)
    cp.calibrate(cp.score(*model.batch("valid")))
    lower, upper = cp.predict(cp.score(predicted, asked))
    assert ((lower <= predicted) & (predicted <= upper)).all()


def test_what_is_refused(tmp_path):
    name, _, _ = write(tmp_path, "ukge")
    file = tmp_path / "models" / f"{name}.pt"
    with pytest.raises(ValueError, match=r"cp4kge\.UncertainModel"):
        cp4kge.Model(file)
    # `kind` says which class the model is to be
    assert isinstance(cp4kge.load(file, kind=cp4kge.UncertainModel), cp4kge.UncertainModel)
    with pytest.raises(ValueError, match=r"cp4kge\.UncertainModel"):
        cp4kge.load(file, kind=cp4kge.Model)
    with pytest.raises(TypeError, match="kind"):
        cp4kge.load(file, kind=str)
    model = cp4kge.UncertainModel(file)
    with pytest.raises(ValueError, match="not one of the 9"):
        model.confidence(torch.tensor([[0, 0, E]]))
    with pytest.raises(ValueError, match="no split"):
        model.confidence("other")
    folder = tmp_path / "datasets" / "toy"
    (folder / "valid.txt").write_text("e0\tr0\te1\n")  # no confidence
    with pytest.raises(ValueError, match="has no confidences"):
        cp4kge.UncertainModel(file)
