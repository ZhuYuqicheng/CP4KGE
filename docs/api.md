# API reference

Everything below is imported from `cp4kge`.

Tensors are described by their shape: `[n]` is one value per query, and `[n, E]` one
value per query and entity.

## Downloads

See [](guide/datasets-and-models.md). On the command line, `cp4kge list` and
`cp4kge download` do the same.

```{eval-rst}
.. currentmodule:: cp4kge

.. autofunction:: download

.. autofunction:: data_folder
```

## Models

See [](guide/models.md).

```{eval-rst}
.. currentmodule:: cp4kge

.. autofunction:: load

.. autoclass:: Model
   :members:

.. autoclass:: Queries
   :members:
   :special-members: __len__, __getitem__

.. autoclass:: UncertainModel
   :members:
```

## Conformal predictor

```{eval-rst}
.. currentmodule:: cp4kge

.. autoclass:: Conformal
   :members:

.. autoclass:: CondKGCP
   :members:

.. autofunction:: conformal_quantile
```

## Nonconformity scores

A score function is called with the logits `[n, E]` of queries and an optional
`torch.Generator`, and returns their scores `[n, E]`. See [](guide/scores.md) for the
definitions, and for writing your own.

```{eval-rst}
.. autoclass:: ScoreFunction
   :special-members: __call__

.. autoclass:: Neg

.. autoclass:: MinMax

.. autoclass:: Softmax

.. autoclass:: APS

.. autoclass:: RAPS

.. autoclass:: Rank
```

## Scored queries

```{eval-rst}
.. autoclass:: Scores
   :members:
   :special-members: __len__, __getitem__

.. autodata:: TAIL
   :no-value:

.. autodata:: HEAD
   :no-value:
```

## Groups

A grouping is called with a {py:class}`cp4kge.Scores` object, and returns the group of
each query as integers `[n]`. The groupings by relation also group the triples of an
uncertain knowledge graph ({py:class}`cp4kge.Residuals`). See [](guide/groups.md).

```{eval-rst}
.. autodata:: Grouping
   :no-value:

.. autofunction:: marginal

.. autofunction:: by_relation

.. autofunction:: by_direction

.. autoclass:: MergedRelations
   :members:

.. autoclass:: RelationGroups
   :members:
   :special-members: __call__

.. autoclass:: LearnedGrouping
   :members:

.. autoclass:: WithRelations
   :members:
```

## Evaluation

```{eval-rst}
.. autofunction:: metrics

.. autofunction:: evaluate_splits

.. autofunction:: interval_metrics
```

## Prediction intervals

For the confidences of triples of uncertain knowledge graphs. See [](guide/intervals.md).

```{eval-rst}
.. autoclass:: UnKGCP
   :members:

.. autoclass:: ResidualScore
   :members:

.. autoclass:: AbsoluteResidual

.. autoclass:: EntropyResidual

.. autoclass:: Residuals
   :members:
   :special-members: __len__, __getitem__
```
