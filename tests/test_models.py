"""Loading models and scoring queries, on small checkpoints that the tests write in the
format of LibKGE. The logits are compared with the score of one triple at a time, written
out from the definition of each kind of model."""

import math
import os
import pickle
import sys
import types
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import torch

import cp4kge
from conftest import SCORES, available
from cp4kge import HEAD, TAIL, models
from cp4kge.models import _Config, _dataset, _read, _read_restricted

E, R = 12, 3  # entities, relations
KINDS = ("distmult", "complex", "rescal", "transe", "rotate", "conve")


@pytest.fixture(autouse=True)
def libkge(monkeypatch):
    """A checkpoint names the class kge.config.Config: saving one needs a module of that
    name, as LibKGE has it."""
    package, module = types.ModuleType("kge"), types.ModuleType("kge.config")
    module.Config = _Config
    monkeypatch.setitem(sys.modules, "kge", package)
    monkeypatch.setitem(sys.modules, "kge.config", module)


def write_dataset(folder: Path, seed: int = 0) -> dict[str, list[tuple[str, str, str]]]:
    """A dataset of 12 entities and 3 relations, in which queries have several answers;
    with the line endings of Windows, a fourth column and an empty line."""
    generator = torch.Generator().manual_seed(seed)
    heads, tails = torch.randint(E, (2, 90), generator=generator).tolist()
    relations = torch.randint(R, (90,), generator=generator).tolist()
    rows = [(f"e{h}", f"r{r}", f"e{t}") for h, r, t in zip(heads, relations, tails, strict=True)]
    rows = list(dict.fromkeys(rows))  # every triple once
    splits = {"train": rows[:50], "valid": rows[50:65], "test": rows[65:]}
    folder.mkdir(parents=True)
    for split, triples in splits.items():
        lines = [f"{h}\t{r}\t{t}\t0.5\r\n" for h, r, t in triples]
        (folder / f"{split}.txt").write_bytes("".join([*lines, "\r\n"]).encode())
    return splits


def weights_of(kind: str, reciprocal: bool, seed: int = 0) -> tuple[dict, dict]:
    """Random weights of a model of this kind, and its options."""
    generator = torch.Generator().manual_seed(seed)
    relations = 2 * R if reciprocal else R

    def random(*shape):
        return torch.randn(*shape, generator=generator)

    options: dict = {}
    scorer = {}
    if kind == "rescal":
        entities, relation = random(E, 4), random(relations, 16)
    elif kind == "rotate":
        entities, relation = random(E, 8), random(relations, 4)
    elif kind == "conve":  # 8 dimensions as an image of 2 x 4, and a bias
        entities, relation = random(E, 9), random(relations, 9)
        options = {"2D_aspect_ratio": 2, "stride": 1, "padding": 0, "convolution_bias": True}
        scorer = {
            "convolution.weight": random(32, 1, 3, 3),
            "convolution.bias": random(32),
            "bn1.running_mean": random(32),
            "bn1.running_var": random(32).abs() + 0.5,
            "bn1.num_batches_tracked": torch.tensor(7),
            "bn2.running_mean": random(8),
            "bn2.running_var": random(8).abs() + 0.5,
            "bn2.num_batches_tracked": torch.tensor(7),
            "projection.weight": random(8, 32 * 2 * 2),
            "projection.bias": random(8),
        }
    else:
        entities, relation = random(E, 8), random(relations, 8)
    return {"entities": entities, "relations": relation, "scorer": scorer}, options


def write_model(
    home: Path,
    kind: str,
    reciprocal: bool = False,
    with_ids: bool = True,
    name: str | None = None,
    l_norm: float = 2.0,
    seed: int = 0,
) -> tuple[str, dict]:
    """Writes a checkpoint as LibKGE does, and its dataset if it is not there. With
    `with_ids`, as a package that holds the names of entities and relations, in an order
    of its own; without, as the checkpoints of 2019, which hold none."""
    if not (home / "datasets" / "toy").exists():
        write_dataset(home / "datasets" / "toy")
    weights, options = weights_of(kind, reciprocal, seed)
    if kind in ("transe", "rotate"):
        options["l_norm"] = l_norm
    embeddings = "_embeddings" if with_ids else "embeddings"  # LibKGE renamed them
    state = {
        f"_entity_embedder.{embeddings}.weight": weights["entities"],
        f"_relation_embedder.{embeddings}.weight": weights["relations"],
        **{f"_scorer.{key}": value for key, value in weights["scorer"].items()},
    }
    config = _Config()
    config.options = {"model": kind, "dataset": {"name": "toy"}, kind: options}
    if reciprocal:
        state |= {f"_base_model.{key}": value for key, value in state.items()}
        config.options["model"] = "reciprocal_relations_model"
        config.options["reciprocal_relations_model"] = {"base_model": {"type": kind}}
    checkpoint = {"type": "train", "config": config, "model": [state, {}], "epoch": 3}
    if with_ids:
        entity_ids = [f"e{i}" for i in reversed(range(E))]
        relation_ids = [f"r{i}" for i in reversed(range(R))]
        checkpoint |= {"type": "package", "dataset": {"meta": {}}}
        checkpoint["dataset"]["meta"] = {"entity_ids": entity_ids, "relation_ids": relation_ids}
    name = name or f"toy-{kind}"
    (home / "models").mkdir(exist_ok=True)
    torch.save(checkpoint, home / "models" / f"{name}.pt")
    return name, weights


def triple_score(kind: str, w: dict, h: int, r: int, t: int, l_norm: float = 2.0) -> float:
    """The score of one triple, from the definition of the model."""
    entities, relations = w["entities"].double(), w["relations"].double()
    head, relation, tail = entities[h], relations[r], entities[t]
    if kind == "distmult":
        return (head * relation * tail).sum().item()
    if kind == "complex":
        to_complex = lambda x: torch.complex(*x.chunk(2))  # noqa: E731
        return (to_complex(head) * to_complex(relation) * to_complex(tail).conj()).sum().real.item()
    if kind == "rescal":
        return (head @ relation.view(4, 4) @ tail).item()
    if kind == "transe":
        return -torch.linalg.vector_norm(head + relation - tail, ord=l_norm).item()
    if kind == "rotate":
        rotated = torch.complex(*head.chunk(2)) * torch.polar(torch.ones_like(relation), relation)
        return -torch.linalg.vector_norm(
            (rotated - torch.complex(*tail.chunk(2))).abs(), ord=l_norm
        ).item()
    scorer = {key: value.double() for key, value in w["scorer"].items()}  # conve
    convolution = torch.nn.Conv2d(1, 32, 3).double()
    convolution.load_state_dict(
        {"weight": scorer["convolution.weight"], "bias": scorer["convolution.bias"]}
    )
    image = torch.cat((head[1:].view(1, 1, 2, 4), relation[1:].view(1, 1, 2, 4)), dim=2)
    out = convolution(image)
    mean, variance = scorer["bn1.running_mean"], scorer["bn1.running_var"]
    out = (out - mean[None, :, None, None]) / torch.sqrt(variance[None, :, None, None] + 1e-5)
    out = torch.relu(out).view(1, -1) @ scorer["projection.weight"].T + scorer["projection.bias"]
    out = (out - scorer["bn2.running_mean"]) / torch.sqrt(scorer["bn2.running_var"] + 1e-5)
    return ((torch.relu(out)[0] * tail[1:]).sum() + tail[0]).item()


def all_queries() -> cp4kge.Queries:
    """Every tail query and every head query of the toy graph, with entity 0 as answer."""
    anchors, relations = torch.cartesian_prod(torch.arange(E), torch.arange(R)).T
    one = cp4kge.Queries(anchors, relations, torch.zeros_like(anchors), torch.zeros_like(anchors))
    other = cp4kge.Queries(anchors, relations, torch.ones_like(anchors), torch.zeros_like(anchors))
    return cp4kge.Queries(
        *(torch.cat(pair) for pair in zip(_parts(one), _parts(other), strict=True))
    )


def _parts(queries):
    return queries.anchors, queries.relations, queries.directions, queries.answers


MODELS = [  # kind, reciprocal, norm of the distance (for the kinds that have one)
    *((kind, reciprocal, 2.0) for kind in KINDS[:3] for reciprocal in (False, True)),
    *(
        (kind, reciprocal, norm)
        for kind in KINDS[3:5]
        for reciprocal in (False, True)
        for norm in (1.0, 2.0)
    ),
    *((kind, False, norm) for kind in KINDS[3:5] for norm in (3.0, math.inf)),
    ("conve", True, 2.0),  # it answers head queries only with reciprocal relations
]


@pytest.mark.parametrize(("kind", "reciprocal", "l_norm"), MODELS)
def test_logits_are_the_triple_scores(tmp_path, kind, reciprocal, l_norm):
    name, weights = write_model(tmp_path, kind, reciprocal, with_ids=False, l_norm=l_norm)
    model = cp4kge.load(name, data=tmp_path)
    assert (model.kind, model.reciprocal) == (kind, reciprocal)
    queries = all_queries()
    logits = model.logits(queries, known=[])
    assert logits.shape == (len(queries), E) and logits.dtype == torch.float32
    for i in range(0, len(queries), 7):
        anchor, asked = queries.anchors[i].item(), queries.relations[i].item()
        for other in (0, 5, E - 1):
            if queries.directions[i] == TAIL:
                expected = triple_score(kind, weights, anchor, asked, other, l_norm)
            elif reciprocal:  # the tail of the reciprocal relation, which has its own embedding
                expected = triple_score(kind, weights, anchor, asked + R, other, l_norm)
            else:
                expected = triple_score(kind, weights, other, asked, anchor, l_norm)
            assert logits[i, other].item() == pytest.approx(expected, rel=1e-4, abs=1e-4)


@pytest.mark.parametrize("reciprocal", [False, True])
def test_relation_embeddings(tmp_path, reciprocal):
    name, weights = write_model(tmp_path, "distmult", reciprocal, with_ids=False)
    embeddings = cp4kge.load(name, data=tmp_path).relation_embeddings()
    stored = weights["relations"]
    expected = torch.cat([stored[:R], stored[R:]], 1) if reciprocal else stored
    assert torch.equal(embeddings, expected) and len(embeddings) == R


def test_options_of_the_wrapped_model_come_first(tmp_path):
    """LibKGE reads an option of a model that reciprocal relations wrap from the options
    of the wrapped model, and only then from those of its kind."""
    name, weights = write_model(tmp_path, "transe", reciprocal=True, l_norm=2.0)
    file = tmp_path / "models" / f"{name}.pt"
    checkpoint = torch.load(file, weights_only=False)
    checkpoint["config"].options["reciprocal_relations_model"]["base_model"]["l_norm"] = 1.0
    torch.save(checkpoint, file)
    logits = cp4kge.load(name, data=tmp_path).logits(all_queries()[:1], known=[])
    expected = triple_score("transe", weights, 0, 0, 5, l_norm=1.0)
    assert logits[0, 5].item() == pytest.approx(expected, rel=1e-4)


CHUNKED = [("rotate", 1.0), ("rotate", 2.0), ("conve", 2.0), ("rescal", 2.0)]


@pytest.mark.parametrize(("kind", "l_norm"), CHUNKED)
def test_scoring_in_chunks(tmp_path, monkeypatch, kind, l_norm):
    """Queries are scored a few at a time to bound memory: the logits do not depend on
    where the chunks end."""
    name, _ = write_model(tmp_path, kind, reciprocal=True, l_norm=l_norm)
    model = cp4kge.load(name, data=tmp_path)
    queries = all_queries()
    at_once = model.logits(queries, known=["train"])
    # the chunks hold 640 numbers: 5 queries of ConvE (128 numbers of its feature maps
    # each), 53 of the others (12 logits each)
    monkeypatch.setattr("cp4kge.models.CHUNK", 640)
    monkeypatch.setattr("cp4kge.scorers.CHUNK", 3 * E * 4)  # 3 queries: 4 complex dimensions
    assert torch.allclose(model.logits(queries, known=["train"]), at_once, rtol=1e-4, atol=1e-4)
    one_by_one = torch.cat([model.logits(queries[i : i + 1], known=["train"]) for i in range(9)])
    assert torch.allclose(one_by_one, at_once[:9], rtol=1e-4, atol=1e-4)


def test_ids_of_a_checkpoint_and_of_a_dataset(tmp_path):
    """A package names its entities and relations; without names, they are numbered by
    first appearance in train, valid, test, the head of a line before its tail."""
    package, _ = write_model(tmp_path, "distmult", name="package")
    plain, _ = write_model(tmp_path, "distmult", with_ids=False, name="plain")
    with_names, numbered = cp4kge.load(package, data=tmp_path), cp4kge.load(plain, data=tmp_path)
    assert with_names.entities == [f"e{i}" for i in reversed(range(E))]
    assert with_names.relations == ["r2", "r1", "r0"]

    seen_entities, seen_relations = [], []
    for split in ("train", "valid", "test"):
        for line in (tmp_path / "datasets" / "toy" / f"{split}.txt").read_text().split("\n"):
            if line.strip():
                head, relation, tail = line.split("\t")[:3]
                seen_entities += [head, tail]
                seen_relations.append(relation)
    assert numbered.entities == list(dict.fromkeys(seen_entities))
    assert numbered.relations == list(dict.fromkeys(seen_relations))

    def lines_of(split: str) -> list[str]:
        text = (tmp_path / "datasets" / "toy" / f"{split}.txt").read_text()
        return [line for line in text.split("\n") if line.strip()]

    for model in (with_names, numbered):  # the same triples, whatever their ids
        assert {split: len(triples) for split, triples in model.triples.items()} == {
            "train": 50,
            "valid": 15,
            "test": len(lines_of("test")),
        }
        head, relation, tail = model.triples["valid"][3].tolist()
        named = (model.entities[head], model.relations[relation], model.entities[tail])
        line = (tmp_path / "datasets" / "toy" / "valid.txt").read_text().split("\n")[3]
        assert named == tuple(line.split("\t")[:3])
        assert model.entity_ids(["e3", "e0"]).tolist() == [
            model.entities.index(n) for n in ("e3", "e0")
        ]
        assert model.relation_ids("r1").tolist() == [model.relations.index("r1")]
    with pytest.raises(KeyError, match="no entity 'nobody'"):
        with_names.entity_ids(["e1", "nobody"])


def test_queries_of_a_split(tmp_path):
    name, _ = write_model(tmp_path, "complex")
    model = cp4kge.load(name, data=tmp_path)
    queries = model.queries("test")
    heads, relations, tails = model.triples["test"].T
    m = len(heads)
    assert len(queries) == 2 * m
    assert torch.equal(queries.anchors, torch.cat([heads, tails]))
    assert torch.equal(queries.answers, torch.cat([tails, heads]))
    assert torch.equal(queries.relations, torch.cat([relations, relations]))
    assert queries.directions.tolist() == [TAIL] * m + [HEAD] * m
    assert len(queries[:5]) == 5 and torch.equal(queries[m:].answers, heads)
    last = queries[-1]  # one query, by its position
    assert (len(last), last.anchors.tolist(), last.answers.tolist()) == (
        1,
        [tails[-1]],
        [heads[-1]],
    )
    assert len(list(queries)) == 2 * m and all(len(query) == 1 for query in queries)
    with pytest.raises(IndexError):
        queries[2 * m]
    with pytest.raises(ValueError, match="no split 'dev'"):
        model.queries("dev")
    one, two, three = (torch.zeros(n, dtype=torch.long) for n in (1, 2, 3))
    with pytest.raises(ValueError, match="differ in length"):
        cp4kge.Queries(two, three, two)
    with pytest.raises(ValueError, match="tensors of one dimension"):
        cp4kge.Queries(torch.tensor(1), torch.tensor(1), torch.tensor(0))  # not [1], [1], [0]
    with pytest.raises(ValueError, match="tensors of one dimension"):
        cp4kge.Queries([1], one, one)
    with pytest.raises(ValueError, match="integers"):
        cp4kge.Queries(one.float(), one, one)
    with pytest.raises(ValueError, match="integers"):
        cp4kge.Queries(one, one, one, answers=one.bool())


def known_answers(model, splits) -> dict[tuple[int, int, int], set[int]]:
    """(direction, relation, anchor) -> answers in the triples of the splits."""
    known: dict[tuple[int, int, int], set[int]] = {}
    for split in splits:
        for head, relation, tail in model.triples[split].tolist():
            known.setdefault((TAIL, relation, head), set()).add(tail)
            known.setdefault((HEAD, relation, tail), set()).add(head)
    return known


@pytest.mark.parametrize("known", [[], ["train"], ["train", "valid"], ["valid", "test", "train"]])
def test_known_answers_are_not_candidates(tmp_path, known):
    name, _ = write_model(tmp_path, "distmult")
    model = cp4kge.load(name, data=tmp_path)
    queries = model.queries("test")
    everything = model.logits(queries, known=[])
    logits = model.logits(queries, known=known)
    answers = known_answers(model, known)
    excluded = 0
    for i in range(len(queries)):
        key = (queries.directions[i].item(), queries.relations[i].item(), queries.anchors[i].item())
        out = answers.get(key, set()) - {queries.answers[i].item()}
        excluded += len(out)
        for entity in range(E):
            if entity in out:
                assert logits[i, entity] == -math.inf
            else:  # also the answer of the query, which is known if its split is
                assert logits[i, entity] == everything[i, entity]
    assert excluded > 0 or not known

    # queries without answers: every known answer is out
    asked = cp4kge.Queries(queries.anchors, queries.relations, queries.directions)
    logits = model.logits(asked, known=known)
    for i in range(len(asked)):
        key = (asked.directions[i].item(), asked.relations[i].item(), asked.anchors[i].item())
        assert set(logits[i].isneginf().nonzero().flatten().tolist()) == answers.get(key, set())
    assert torch.equal(model.logits(queries, known="train"), model.logits(queries, known=["train"]))
    with pytest.raises(ValueError, match="no split 'dev'"):
        model.logits(queries, known=["train", "dev"])


def test_batches(tmp_path):
    name, _ = write_model(tmp_path, "rescal", reciprocal=True)
    model = cp4kge.load(name, data=tmp_path)
    logits, relations, directions, answers = model.batch("test", known=["train", "valid"])
    queries = model.queries("test")
    assert torch.equal(logits, model.logits(queries, known=["train", "valid"]))
    assert torch.equal(relations, queries.relations) and torch.equal(answers, queries.answers)
    assert torch.equal(directions, queries.directions)

    batches = model.batches("test", known=["train", "valid"], batch_size=7)
    assert len(batches) == math.ceil(len(queries) / 7)
    # logits of another batch size differ by rounding, of single precision at the size of
    # the largest logits: the same known answers, close logits
    assert torch.equal(batches[1][0].isneginf(), logits[7:14].isneginf())
    assert torch.allclose(batches[1][0], logits[7:14], atol=1e-5)
    assert torch.equal(batches[-1][3], answers[-1:])
    assert [len(batch[0]) for batch in batches[1:3]] == [7, 7]
    with pytest.raises(IndexError):
        batches[len(batches)]
    for _ in range(2):  # it can be read again
        parts = list(batches)
        assert [len(part[0]) for part in parts[:-1]] == [7] * (len(parts) - 1)
        assert torch.allclose(torch.cat([part[0] for part in parts]), logits, atol=1e-5)
        assert torch.equal(torch.cat([part[3] for part in parts]), answers)
    assert model.batch(queries[:0], known=[])[0].shape == (0, E)
    assert model.batch(cp4kge.Queries(*_parts(queries)[:3]), known=[])[3] is None
    with pytest.raises(ValueError, match="batch_size"):
        model.batches("test", known=[], batch_size=0)
    with pytest.raises(ValueError, match=r"not all in 0 \.\.\. 11"):
        model.logits(
            cp4kge.Queries(torch.tensor([E]), torch.tensor([0]), torch.tensor([0])), known=[]
        )
    with pytest.raises(ValueError, match="directions"):
        model.logits(
            cp4kge.Queries(torch.tensor([0]), torch.tensor([0]), torch.tensor([2])), known=[]
        )
    assert repr(model) == "Model(toy-rescal: rescal, 12 entities, 3 relations, on cpu)"


@pytest.mark.parametrize("score", ["softmax", "aps", "rank"])
def test_conformal_prediction_with_a_model(tmp_path, score):
    """From a model to sets, and the two ways to evaluate over random splits agree."""
    name, _ = write_model(tmp_path, "complex")
    model = cp4kge.load(name, data=tmp_path)
    cp = cp4kge.Conformal(SCORES[score], alpha=0.2)
    cp.calibrate(cp.score(*model.batch("valid", known=["train"])))
    test = cp.score(*model.batch("test", known=["train", "valid"]))
    sets = cp.predict(test)
    assert sets.shape == (len(test), E) and torch.equal(sets.sum(1), cp.size(test))
    known = model.logits("test", known=["train", "valid"]).isneginf()
    assert not (sets & known).any()  # a known answer is in no set

    batches = model.batches("test", known=["train", "valid"], batch_size=8)
    by_batches = cp4kge.evaluate_splits(cp, batches, splits=20, seed=1)
    as_function = cp4kge.evaluate_splits(cp, lambda: iter(batches), splits=20, seed=1)
    as_list = cp4kge.evaluate_splits(cp, list(batches), splits=20, seed=1)
    assert by_batches == as_function == as_list
    assert 0 < by_batches["size"] <= E
    with pytest.raises(ValueError, match="only once"):
        cp4kge.evaluate_splits(cp, iter(batches), splits=20)
    with pytest.raises(ValueError, match="this is one batch"):  # batch, not batches
        cp4kge.evaluate_splits(cp, model.batch("test", known=["train", "valid"]), splits=20)


def test_where_models_are_found(tmp_path, monkeypatch):
    name, _ = write_model(tmp_path / "home", "distmult")
    file = tmp_path / "home" / "models" / f"{name}.pt"
    by_folder = cp4kge.load(name, data=tmp_path / "home")
    monkeypatch.setenv("CP4KGE_HOME", str(tmp_path / "home"))
    by_variable = cp4kge.load(name)
    by_file = cp4kge.load(file)
    elsewhere = tmp_path / "copy.pt"
    elsewhere.write_bytes(file.read_bytes())
    by_dataset = cp4kge.load(elsewhere, dataset_folder=tmp_path / "home" / "datasets" / "toy")
    for model in (by_variable, by_file, by_dataset):
        assert torch.equal(model.logits("test", known=[]), by_folder.logits("test", known=[]))
    assert (by_folder.name, by_folder.dataset, by_dataset.name) == (name, "toy", "copy")

    with pytest.raises(
        FileNotFoundError, match=r"no model wnrr-complex in .*cp4kge download wnrr-complex"
    ):
        cp4kge.load("wnrr-complex")
    with pytest.raises(FileNotFoundError, match=r"cp4kge download wnrr-complex --dir .*home"):
        cp4kge.load("wnrr-complex", data=tmp_path / "home")
    with pytest.raises(FileNotFoundError, match="wnrr is a dataset, not a model"):
        cp4kge.load("wnrr")
    with pytest.raises(FileNotFoundError, match="no checkpoint file"):
        cp4kge.load(tmp_path / "nothing.pt")
    # a file that is not where downloads are stored needs the folder of its dataset
    with pytest.raises(
        FileNotFoundError, match=r"no file .*train.txt: name the folder of the dataset"
    ):
        cp4kge.load(elsewhere)
    assert cp4kge.Model(file).name == name  # the class itself takes a file

    link = tmp_path / "linked" / "models" / "link.pt"  # a link to a file that is elsewhere:
    link.parent.mkdir(parents=True)  # the dataset is looked for next to the link
    link.symlink_to(elsewhere)
    (tmp_path / "linked" / "datasets").symlink_to(tmp_path / "home" / "datasets")
    assert cp4kge.load("link", data=tmp_path / "linked").name == "link"


def test_missing_dataset(tmp_path):
    """The command to download a missing dataset is given only for a folder where that
    command stores it: <dir>/datasets/<name>."""
    with pytest.raises(
        FileNotFoundError, match=r"cp4kge download nations --dir .*elsewhere`, or name"
    ):
        _dataset(tmp_path / "elsewhere" / "datasets" / "nations", None, None)
    for folder in (tmp_path / "kg" / "nations", Path("nations")):
        with pytest.raises(FileNotFoundError, match=r"train.txt: name the folder") as error:
            _dataset(folder, None, None)
        assert "cp4kge download" not in str(error.value)


def test_what_is_refused(tmp_path):
    home = tmp_path
    name, _ = write_model(home, "distmult")
    with pytest.raises(ValueError, match="answers head queries only with reciprocal"):
        cp4kge.load(write_model(home, "conve")[0], data=home)

    config = _Config()
    config.options = {"model": "transh", "dataset": {"name": "toy"}, "transh": {}}
    torch.save({"config": config, "model": [{}, {}]}, home / "models" / "other.pt")
    with pytest.raises(ValueError, match="of the kind transh, which cp4kge does not score"):
        cp4kge.load("other", data=home)

    other = home / "datasets" / "other"  # a dataset with one more entity
    other.mkdir()
    for split in ("train", "valid", "test"):
        text = (home / "datasets" / "toy" / f"{split}.txt").read_text()
        (other / f"{split}.txt").write_text(text + "e0\tr0\tnew\n")
    with pytest.raises(ValueError, match="'new', which the model does not know"):
        cp4kge.load(name, data=home, dataset_folder=other)
    plain, _ = write_model(home, "distmult", with_ids=False, name="plain")
    with pytest.raises(ValueError, match="13 entities and 3 relations, which are not those"):
        cp4kge.load(plain, data=home, dataset_folder=other)

    config.options = {"model": "distmult", "dataset": {"name": "toy"}, "distmult": {}}
    torch.save({"config": config, "model": [{}, {}]}, home / "models" / "empty.pt")
    with pytest.raises(ValueError, match="has no embeddings _entity_embedder"):
        cp4kge.load("empty", data=home)

    others = [  # checkpoints of other tools
        {"weights": torch.zeros(3)},
        {"config": {"model": "complex"}, "model": [{}]},
        {"config": config, "model": torch.zeros(3)},
    ]
    for other_checkpoint in others:
        torch.save(other_checkpoint, home / "models" / "tensors.pt")
        with pytest.raises(ValueError, match="not a checkpoint of LibKGE"):
            cp4kge.load("tensors", data=home)


@pytest.mark.parametrize("content", ["text", "empty", "archive", "truncated", "script", "tensor"])
def test_files_that_are_not_checkpoints(tmp_path, content):
    file = tmp_path / "file.pt"
    message = "not a checkpoint that cp4kge can read"
    if content == "archive":
        with zipfile.ZipFile(file, "w") as archive:
            archive.writestr("notes.txt", "not a model")
    elif content == "truncated":  # a download that stopped
        name, _ = write_model(tmp_path, "rescal")
        file.write_bytes((tmp_path / "models" / f"{name}.pt").read_bytes()[:900])
    elif content == "script":  # as a model that PyTorch compiled, which it would load
        with zipfile.ZipFile(file, "w") as archive:
            for member in ("constants.pkl", "data.pkl", "version"):
                archive.writestr(f"model/{member}", b"")
        message = "TorchScript"  # refused before PyTorch reads it
    elif content == "tensor":
        torch.save(torch.zeros(3), file)
        message = "not a checkpoint of LibKGE"
    else:
        file.write_bytes(b"a triple per line\n" if content == "text" else b"")
    with pytest.raises(ValueError, match=message):
        cp4kge.load(file)


def test_ids_of_any_integer_type(tmp_path):
    """Queries and their answers are numbered with 64-bit integers, whatever the type of
    the ids that are given: 2 x 12 relations x 20000 x 20000 entities is beyond 32 bits."""
    entities, relations = [f"e{i}" for i in range(20000)], [f"r{i}" for i in range(12)]
    folder = tmp_path / "datasets" / "wide"
    folder.mkdir(parents=True)
    rows = [(19000 + i % 7, 11 - i % 3, 19990 - i) for i in range(40)]
    for split, part in (("train", rows[:30]), ("valid", rows[30:35]), ("test", rows[35:])):
        lines = [f"e{h}\tr{r}\te{t}\n" for h, r, t in part]
        (folder / f"{split}.txt").write_text("".join(lines))
    generator = torch.Generator().manual_seed(0)
    state = {
        "_entity_embedder._embeddings.weight": torch.randn(20000, 4, generator=generator),
        "_relation_embedder._embeddings.weight": torch.randn(12, 4, generator=generator),
    }
    config = _Config()
    config.options = {"model": "distmult", "dataset": {"name": "wide"}, "distmult": {}}
    meta = {"entity_ids": entities, "relation_ids": relations}
    (tmp_path / "models").mkdir()
    checkpoint = {"config": config, "model": [state, {}], "dataset": {"meta": meta}}
    torch.save(checkpoint, tmp_path / "models" / "wide.pt")
    model = cp4kge.load("wide", data=tmp_path)

    queries = model.queries("train")
    expected = model.logits(queries, known=["train"])
    assert expected.isneginf().sum() > 0
    for kind in (torch.int32, torch.int16, torch.uint8):
        narrow = cp4kge.Queries(
            queries.anchors.to(torch.int32),
            queries.relations.to(kind),
            queries.directions.to(kind),
            queries.answers.to(torch.int32),
        )
        assert torch.equal(model.logits(narrow, known=["train"]), expected)


def test_a_checkpoint_with_the_names_of_entities_only(tmp_path):
    """The names that a checkpoint holds give the ids; what it does not name is numbered
    by the dataset."""
    name, _ = write_model(tmp_path, "distmult")
    file = tmp_path / "models" / f"{name}.pt"
    checkpoint = torch.load(file, weights_only=False)
    del checkpoint["dataset"]["meta"]["relation_ids"]
    torch.save(checkpoint, file)
    model = cp4kge.load(name, data=tmp_path)
    plain, _ = write_model(tmp_path, "distmult", with_ids=False, name="plain")
    assert model.entities == [f"e{i}" for i in reversed(range(E))]
    assert model.relations == cp4kge.load(plain, data=tmp_path).relations != ["r2", "r1", "r0"]


class Harmful:
    def __reduce__(self):
        return os.system, ("echo run > harm.txt",)


@pytest.mark.parametrize("read", [_read, _read_restricted])
@pytest.mark.parametrize("zipped", [True, False])
def test_reading_runs_no_code_of_the_file(tmp_path, monkeypatch, read, zipped):
    """Both ways to read a checkpoint (PyTorch's weights only, and the unpickler for
    PyTorch before 2.5) read both formats of files, and refuse a file that would run
    code."""
    monkeypatch.chdir(tmp_path)
    name, _ = write_model(tmp_path, "distmult")
    file = tmp_path / "models" / f"{name}.pt"
    checkpoint = torch.load(file, weights_only=False)
    torch.save(checkpoint, file, _use_new_zipfile_serialization=zipped)
    assert torch.equal(
        read(file)["model"][0]["_entity_embedder._embeddings.weight"],
        checkpoint["model"][0]["_entity_embedder._embeddings.weight"],
    )
    assert read(file)["config"].options["model"] == "distmult"

    checkpoint["harm"] = Harmful()
    torch.save(checkpoint, file, _use_new_zipfile_serialization=zipped)
    with pytest.raises((ValueError, pickle.UnpicklingError)):
        read(file)
    with pytest.raises(ValueError, match="not a checkpoint that cp4kge can read"):
        cp4kge.load(name, data=tmp_path)
    assert not (tmp_path / "harm.txt").exists()


def test_each_known_has_its_own_answers(tmp_path):
    """One model, asked with one `known` after another: each gives what a new model gives."""
    name, _ = write_model(tmp_path, "distmult")
    model = cp4kge.load(name, data=tmp_path)
    for known in (["train"], ["train", "valid"], ["valid"], ["train"], ["train", "valid", "test"]):
        fresh = cp4kge.load(name, data=tmp_path).logits("test", known=known)
        assert torch.equal(model.logits("test", known=known), fresh), known


def test_ids_out_of_range_are_refused(tmp_path):
    name, _ = write_model(tmp_path, "distmult", reciprocal=True)
    model = cp4kge.load(name, data=tmp_path)
    zero = torch.tensor([0])
    cases = {
        "relations": cp4kge.Queries(zero, torch.tensor([R]), zero),  # of the reciprocal half
        "relations ": cp4kge.Queries(zero, torch.tensor([-1]), zero),
        "anchors": cp4kge.Queries(torch.tensor([-1]), zero, zero),
        "answers": cp4kge.Queries(zero, zero, zero, torch.tensor([E])),
        "answers ": cp4kge.Queries(zero, zero, zero, torch.tensor([-1])),
        "directions": cp4kge.Queries(zero, zero, torch.tensor([-1])),
    }
    for what, queries in cases.items():
        with pytest.raises(ValueError, match=f"the {what.strip()} of the queries"):
            model.logits(queries, known=["train"])


class Reduce:
    """An object that asks whoever reads it to call a function."""

    def __init__(self, function, *arguments):
        self.reduced = (function, arguments)

    def __reduce__(self):
        return self.reduced


PAYLOADS = {
    "builtins.eval": lambda: Reduce(eval, "open('harm.txt', 'w').write('run')"),
    "builtins.getattr": lambda: Reduce(getattr, "", "join"),
    "torch.manual_seed": lambda: Reduce(torch.manual_seed, 0),
    "collections.Counter": lambda: Counter("a harmless class that a checkpoint does not need"),
}


@pytest.mark.parametrize("read", [_read, _read_restricted])
@pytest.mark.parametrize("payload", PAYLOADS)
def test_only_the_allowed_classes_are_made(tmp_path, monkeypatch, read, payload):
    monkeypatch.chdir(tmp_path)
    name, _ = write_model(tmp_path, "distmult")
    file = tmp_path / "models" / f"{name}.pt"
    checkpoint = torch.load(file, weights_only=False)
    checkpoint["harm"] = PAYLOADS[payload]()
    torch.save(checkpoint, file)
    if payload == "collections.Counter" and read is _read and _reads_weights_only():
        pytest.skip("PyTorch's own reader allows a Counter")
    with pytest.raises((ValueError, pickle.UnpicklingError)):
        read(file)
    assert not (tmp_path / "harm.txt").exists()


def _reads_weights_only() -> bool:
    return hasattr(torch.serialization, "safe_globals")


def test_what_the_unpickler_allows():
    assert set(models._ALLOWED) == {
        ("kge.config", "Config"),
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch", "FloatStorage"),
        ("torch", "LongStorage"),
    }


@pytest.mark.parametrize(("padding", "stride", "bias"), [(1, 1, True), (0, 2, True), (1, 2, False)])
def test_conve_with_other_options(tmp_path, padding, stride, bias):
    """ConvE as PyTorch's own layers compute it, for other paddings and strides than those
    of the downloaded models, and without a bias of the convolution."""
    write_dataset(tmp_path / "datasets" / "toy")
    generator = torch.Generator().manual_seed(1)
    convolution = torch.nn.Conv2d(1, 32, 3, stride=stride, padding=padding, bias=bias)
    side = (4 - 3 + 2 * padding) // stride + 1
    projection = torch.nn.Linear(32 * side * side, 8)
    bn1, bn2 = torch.nn.BatchNorm2d(32, affine=False), torch.nn.BatchNorm1d(8, affine=False)
    for bn in (bn1, bn2):
        bn.running_mean.copy_(torch.randn(bn.running_mean.shape, generator=generator))
        bn.running_var.copy_(torch.rand(bn.running_var.shape, generator=generator) + 0.5)
        bn.eval()
    entities = torch.randn(E, 9, generator=generator)
    relations = torch.randn(2 * R, 9, generator=generator)
    state = {
        "_entity_embedder._embeddings.weight": entities,
        "_relation_embedder._embeddings.weight": relations,
        **{f"_scorer.convolution.{k}": v for k, v in convolution.state_dict().items()},
        **{f"_scorer.bn1.{k}": v for k, v in bn1.state_dict().items()},
        **{f"_scorer.bn2.{k}": v for k, v in bn2.state_dict().items()},
        **{f"_scorer.projection.{k}": v for k, v in projection.state_dict().items()},
    }
    state |= {f"_base_model.{k}": v for k, v in state.items()}
    config = _Config()
    config.options = {
        "model": "reciprocal_relations_model",
        "dataset": {"name": "toy"},
        "reciprocal_relations_model": {"base_model": {"type": "conve"}},
        "conve": {"2D_aspect_ratio": 2, "stride": stride, "padding": padding},
    }
    (tmp_path / "models").mkdir()
    torch.save({"config": config, "model": [state, {}]}, tmp_path / "models" / "c.pt")
    queries = all_queries()
    logits = cp4kge.load("c", data=tmp_path).logits(queries, known=[])
    with torch.no_grad():
        relation = queries.relations + R * queries.directions
        head = entities[queries.anchors][:, 1:].view(-1, 1, 2, 4)
        image = torch.cat((head, relations[relation][:, 1:].view(-1, 1, 2, 4)), 2)
        out = torch.relu(bn2(projection(torch.relu(bn1(convolution(image))).flatten(1))))
        expected = out @ entities[:, 1:].T + entities[:, 0]
    assert torch.allclose(logits, expected, rtol=1e-5, atol=1e-5)


def plain_model(home: Path, dataset: str, entities: int, relations: int) -> None:
    """A DistMult checkpoint without names, for a dataset of so many entities and relations."""
    config = _Config()
    config.options = {"model": "distmult", "dataset": {"name": dataset}, "distmult": {}}
    state = {
        "_entity_embedder.embeddings.weight": torch.randn(entities, 4),
        "_relation_embedder.embeddings.weight": torch.randn(relations, 4),
    }
    (home / "models").mkdir(exist_ok=True)
    torch.save({"config": config, "model": [state, {}]}, home / "models" / f"{dataset}.pt")


def test_files_of_a_dataset(tmp_path):
    """Three columns with the line endings of Windows; names with spaces; an entity and a
    relation first seen in valid, others in test; and a split without triples."""
    files = {
        "train": [("b", "r1", "a"), ("a", "r1", "c c")],
        "valid": [("d", "r 2", "a"), (" e", "r1", "b")],
        "test": [("a", "r3", "f "), ("g", "r1", "d")],
    }
    folder = tmp_path / "datasets" / "odd"
    folder.mkdir(parents=True)
    for split, rows in files.items():
        text = "".join(f"{h}\t{r}\t{t}\r\n" for h, r, t in rows)
        (folder / f"{split}.txt").write_bytes(text.encode())
    plain_model(tmp_path, "odd", 7, 3)
    model = cp4kge.load("odd", data=tmp_path)
    assert model.entities == ["b", "a", "c c", "d", " e", "f ", "g"]
    assert model.relations == ["r1", "r 2", "r3"]

    (folder / "valid.txt").write_text("")
    plain_model(tmp_path, "odd", 6, 2)
    model = cp4kge.load("odd", data=tmp_path)
    assert model.triples["valid"].shape == (0, 3)
    assert model.logits("valid", known=["train", "valid"]).shape == (0, 6)
    assert model.logits("test", known=["train", "valid"]).shape == (4, 6)


def test_weights_of_64_bits(tmp_path):
    name, _ = write_model(tmp_path, "complex", with_ids=False)
    file = tmp_path / "models" / f"{name}.pt"
    checkpoint = torch.load(file, weights_only=False)
    state = checkpoint["model"][0]
    for key in state:
        state[key] = torch.randn(state[key].shape, dtype=torch.float64)
    torch.save(checkpoint, file)
    weights = {
        "entities": state["_entity_embedder.embeddings.weight"],
        "relations": state["_relation_embedder.embeddings.weight"],
    }
    queries = all_queries()
    logits = cp4kge.load(name, data=tmp_path).logits(queries, known=[])
    assert logits.dtype == torch.float64
    anchor, relation = queries.anchors[3].item(), queries.relations[3].item()
    expected = triple_score("complex", weights, anchor, relation, 5)
    assert logits[3, 5].item() == pytest.approx(expected, rel=1e-12)


def test_an_iterator_is_refused_before_it_is_read(tmp_path):
    name, _ = write_model(tmp_path, "complex")
    model = cp4kge.load(name, data=tmp_path)
    cp = cp4kge.Conformal(cp4kge.Softmax(), alpha=0.2)
    read = []

    def once():
        for batch in model.batches("test", known=["train"], batch_size=8):
            read.append(None)
            yield batch

    with pytest.raises(ValueError, match="only once"):
        cp4kge.evaluate_splits(cp, once(), splits=2)
    assert not read


def test_where_a_file_is_looked_for(tmp_path, monkeypatch):
    name, _ = write_model(tmp_path, "distmult")
    monkeypatch.chdir(tmp_path / "models")
    assert cp4kge.load(f"{name}.pt").name == name  # a relative path
    with pytest.raises(FileNotFoundError, match=r"no checkpoint file nothing\.pt"):
        cp4kge.load("nothing.pt")
    with pytest.raises(FileNotFoundError):
        cp4kge.Model(tmp_path / "models" / "nothing.pt")


def test_relations_that_are_not_those_of_the_model(tmp_path):
    name, _ = write_model(tmp_path, "distmult", with_ids=False)
    other = tmp_path / "datasets" / "other"
    other.mkdir()
    for split in ("train", "valid", "test"):
        text = (tmp_path / "datasets" / "toy" / f"{split}.txt").read_text()
        (other / f"{split}.txt").write_text(text + "e0\tnew\te1\n")
    with pytest.raises(ValueError, match="12 entities and 4 relations, which are not those"):
        cp4kge.load(name, data=tmp_path, dataset_folder=other)


@pytest.mark.parametrize("kind", ["transe", "rotate"])
def test_euclidean_distances_among_many_entities(tmp_path, monkeypatch, kind):
    """With more than 25 entities PyTorch computes Euclidean distances by matrix products
    unless it is told not to, which is off by 1e-3 for points that are close."""
    monkeypatch.setattr(sys.modules[__name__], "E", 40)
    name, _ = write_model(tmp_path, kind, with_ids=False, l_norm=2.0)
    file = tmp_path / "models" / f"{name}.pt"
    checkpoint = torch.load(file, weights_only=False)
    entities = checkpoint["model"][0]["_entity_embedder.embeddings.weight"]
    relations = checkpoint["model"][0]["_relation_embedder.embeddings.weight"]
    if kind == "transe":
        entities[7] = entities[3] + relations[1]  # (3, 1, 7) holds exactly
    else:
        relations[1] = 0.0  # no rotation
        entities[7] = entities[3]
    torch.save(checkpoint, file)
    model = cp4kge.load(name, data=tmp_path)
    queries = cp4kge.Queries(torch.tensor([3]), torch.tensor([1]), torch.tensor([cp4kge.TAIL]))
    assert model.logits(queries, known=[])[0, 7].item() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("device", ["cuda", "mps"])
@pytest.mark.parametrize("kind", KINDS)
def test_devices(tmp_path, device, kind):
    if not available(device):
        pytest.skip(f"no {device} here")
    name, _ = write_model(tmp_path, kind, reciprocal=True)
    on_cpu, on_device = (
        cp4kge.load(name, data=tmp_path),
        cp4kge.load(name, device=device, data=tmp_path),
    )
    assert on_device.device.type == device
    logits = on_device.logits("test", known=["train", "valid"])
    assert logits.device.type == device
    expected = on_cpu.logits("test", known=["train", "valid"])
    assert torch.allclose(logits.cpu(), expected, rtol=1e-4, atol=1e-4)
    batch = on_device.batch(on_cpu.queries("test"), known=["train"])  # queries from the CPU
    assert all(part.device.type == device for part in batch)
    cp = cp4kge.Conformal(SCORES["softmax"], alpha=0.2)
    found = cp4kge.evaluate_splits(cp, on_device.batches("test", known=["train"]), splits=5)
    assert 0 <= found["coverage"] <= 1
