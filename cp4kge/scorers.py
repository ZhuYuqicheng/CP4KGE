"""How each kind of model scores triples: the logits of every entity as the tail, or as the
head, of the triples of n queries.

The formulas are those of LibKGE (https://github.com/uma-pi1/kge), whose checkpoints they
score, in the same order of operations: a model then gives the logits that it was
validated with. A scorer is made of the embeddings of all entities [E, d], the other
weights of the model and its configuration; it is called with the embeddings of the
entities and relations that the queries give.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

CHUNK = 1 << 26  # the numbers of an intermediate result that scoring makes at a time


class Scorer:
    """The triple scores of a kind of model."""

    scores_heads = True  # False: only `tails`, so the model needs reciprocal relations

    def __init__(self, entities: Tensor, weights: Mapping[str, Tensor], options: Mapping[str, Any]):
        self.entities = entities
        self.working = entities.shape[1]  # the numbers that scoring a query makes on the way

    def tails(self, heads: Tensor, relations: Tensor) -> Tensor:
        """[n, E] the logits of every entity as the tail of (head, relation, ?), for the
        embeddings of the heads [n, d] and of the relations [n, ...] of n queries."""
        raise NotImplementedError

    def heads(self, relations: Tensor, tails: Tensor) -> Tensor:
        """[n, E] the logits of every entity as the head of (?, relation, tail). A model
        with reciprocal relations does not need it."""
        raise NotImplementedError


class DistMult(Scorer):
    """<head, relation, tail>: the sum over the dimensions of the product of the three
    (Yang et al., 2015)."""

    def tails(self, heads: Tensor, relations: Tensor) -> Tensor:
        return (heads * relations) @ self.entities.T

    def heads(self, relations: Tensor, tails: Tensor) -> Tensor:
        return (tails * relations) @ self.entities.T


class ComplEx(Scorer):
    """Re <head, relation, conj(tail)> of complex embeddings, whose real parts are the
    first half of the dimensions and whose imaginary parts the second (Trouillon et al.,
    2016)."""

    def tails(self, heads: Tensor, relations: Tensor) -> Tensor:
        r_re, r_im = relations.chunk(2, dim=1)
        e_re, e_im = self.entities.chunk(2, dim=1)
        left = torch.cat((heads, heads), dim=1) * torch.cat((r_re, relations, -r_im), dim=1)
        return left @ torch.cat((self.entities, e_im, e_re), dim=1).T

    def heads(self, relations: Tensor, tails: Tensor) -> Tensor:
        r_re, r_im = relations.chunk(2, dim=1)
        t_re, t_im = tails.chunk(2, dim=1)
        right = torch.cat((r_re, relations, -r_im), dim=1) * torch.cat((tails, t_im, t_re), dim=1)
        return right @ torch.cat((self.entities, self.entities), dim=1).T


class Rescal(Scorer):
    """head^T R tail, with a matrix R [d, d] per relation (Nickel et al., 2011)."""

    def __init__(self, entities: Tensor, weights: Mapping[str, Tensor], options: Mapping[str, Any]):
        super().__init__(entities, weights, options)
        self.working = entities.shape[1] ** 2  # the matrix of the relation of a query

    def tails(self, heads: Tensor, relations: Tensor) -> Tensor:
        d = heads.shape[1]
        mixed = torch.bmm(heads[:, None, :], relations.view(-1, d, d)).squeeze(1)
        return mixed @ self.entities.T

    def heads(self, relations: Tensor, tails: Tensor) -> Tensor:
        d = tails.shape[1]
        mixed = torch.bmm(relations.view(-1, d, d), tails[:, :, None]).squeeze(2)
        return mixed @ self.entities.T


class TransE(Scorer):
    """-||head + relation - tail||, in the norm `l_norm` of the configuration, such as 1
    or 2 (Bordes et al., 2013)."""

    def __init__(self, entities: Tensor, weights: Mapping[str, Tensor], options: Mapping[str, Any]):
        super().__init__(entities, weights, options)
        self.norm = float(options["l_norm"])

    def tails(self, heads: Tensor, relations: Tensor) -> Tensor:
        return -_distances(heads + relations, self.entities, self.norm)

    def heads(self, relations: Tensor, tails: Tensor) -> Tensor:
        return -_distances(tails - relations, self.entities, self.norm)


class RotatE(Scorer):
    """-||head * relation - tail||: a relation rotates every complex dimension of the head
    by a phase. The norm is `l_norm` of the moduli of the complex differences (Sun et al.,
    2019)."""

    def __init__(self, entities: Tensor, weights: Mapping[str, Tensor], options: Mapping[str, Any]):
        super().__init__(entities, weights, options)
        self.norm = float(options["l_norm"])

    def tails(self, heads: Tensor, relations: Tensor) -> Tensor:
        return self._to_all(heads, torch.cos(relations), torch.sin(relations))

    def heads(self, relations: Tensor, tails: Tensor) -> Tensor:
        # ||h * r - t|| = ||h - conj(r) * t||: the tail is rotated backwards
        return self._to_all(tails, torch.cos(relations), -torch.sin(relations))

    def _to_all(self, anchors: Tensor, r_re: Tensor, r_im: Tensor) -> Tensor:
        """[n, E] minus the distance of the rotated anchors to every entity."""
        a_re, a_im = anchors.chunk(2, dim=1)
        re, im = a_re * r_re - a_im * r_im, a_re * r_im + a_im * r_re
        if self.norm == 2:  # the Euclidean distance of the real and imaginary parts together
            return -_distances(torch.cat((re, im), dim=1), self.entities, 2.0)
        e_re, e_im = self.entities.chunk(2, dim=1)
        out = torch.empty(len(anchors), len(self.entities), dtype=re.dtype, device=re.device)
        # the differences to all entities are [rows, E, d / 2] numbers: a few rows at a time
        step = max(1, CHUNK // e_re.numel())
        for start in range(0, len(anchors), step):
            rows = slice(start, start + step)
            d_re = re[rows, None, :] - e_re[None, :, :]
            d_im = im[rows, None, :] - e_im[None, :, :]
            moduli = torch.sqrt(d_re**2 + d_im**2)
            if self.norm == 1:  # as LibKGE: the sum
                out[rows] = -moduli.sum(-1)
            else:
                out[rows] = -torch.linalg.vector_norm(moduli, ord=self.norm, dim=-1)
        return out


class ConvE(Scorer):
    """A convolution over the embeddings of the head and of the relation, laid out as an
    image; then the product with the embedding of the tail, plus a bias of the tail
    (Dettmers et al., 2018). It scores tails only: it needs reciprocal relations."""

    scores_heads = False

    def __init__(self, entities: Tensor, weights: Mapping[str, Tensor], options: Mapping[str, Any]):
        super().__init__(entities, weights, options)
        self.weights = weights
        self.stride, self.padding = int(options["stride"]), int(options["padding"])
        dim = entities.shape[1] - 1  # the first column of an embedding is the bias
        self.height = round(math.sqrt(dim / options["2D_aspect_ratio"]))
        self.width = dim // self.height
        if self.height * self.width != dim:
            raise ValueError(f"embeddings of {dim} dimensions are not a {self.height} x ? image")
        self.working = weights["_scorer.projection.weight"].shape[1]  # the feature maps

    def tails(self, heads: Tensor, relations: Tensor) -> Tensor:
        w = self.weights
        image = torch.cat(
            (
                heads[:, 1:].reshape(-1, 1, self.height, self.width),
                relations[:, 1:].reshape(-1, 1, self.height, self.width),
            ),
            dim=2,
        )
        out = F.conv2d(
            image,
            w["_scorer.convolution.weight"],
            w.get("_scorer.convolution.bias"),
            stride=self.stride,
            padding=self.padding,
        )
        out = F.batch_norm(out, w["_scorer.bn1.running_mean"], w["_scorer.bn1.running_var"])
        out = F.relu(out).flatten(1)
        out = F.linear(out, w["_scorer.projection.weight"], w["_scorer.projection.bias"])
        out = F.batch_norm(out, w["_scorer.bn2.running_mean"], w["_scorer.bn2.running_var"])
        out = F.relu(out) @ self.entities[:, 1:].T
        return out + self.entities[:, 0]


def _distances(points: Tensor, entities: Tensor, norm: float) -> Tensor:
    """[n, E] the distance of every point to every entity."""
    return torch.cdist(points, entities, p=norm, compute_mode="donot_use_mm_for_euclid_dist")


#: The kinds of models that are scored, by their names in LibKGE.
SCORERS: dict[str, type[Scorer]] = {
    "distmult": DistMult,
    "complex": ComplEx,
    "rescal": Rescal,
    "transe": TransE,
    "rotate": RotatE,
    "conve": ConvE,
}
