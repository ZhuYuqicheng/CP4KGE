# Benchmarks

Conformal prediction with CP4KGE on all 129 models that `cp4kge download` offers: the
69 link prediction models get prediction sets, and the 60 models of uncertain knowledge
graphs get prediction intervals. The tables below are at `alpha = 0.1`. The results for
every level `alpha` are files in the
[`benchmarks/`](https://github.com/ZhuYuqicheng/CP4KGE/tree/main/benchmarks) folder of the
repository, together with the scripts that made them.

## Setting

### Software and hardware

| | |
|---|---|
| CP4KGE | 0.1.1, installed from PyPI |
| PyTorch | 2.15.0, built for CUDA 13.2 |
| Python | 3.11.3 |
| GPUs | NVIDIA GeForce RTX 3090, A40 and A100 80GB PCIe (driver 595.91.07), one GPU per model |
| Date | 7 December 2026, on the Fox cluster of the University of Oslo |

### Models

All downloadable models, as listed in [](guide/datasets-and-models.md):

- **Link prediction, 24 models:** DistMult, ComplEx, RESCAL, TransE, RotatE and ConvE on
  FB15k-237, WN18RR, FB15k and WN18, as trained by the authors of LibKGE, one model each.
- **Link prediction, 45 models:** DistMult, ComplEx and RESCAL on Nations, UMLS and
  Kinship, trained with seeds 1 to 5.
- **Uncertain knowledge graphs, 60 models:** UKGE (logistic and rectifier), PASSLEAF and
  BEUrRE on CN15k, NL27k and PPI5k, trained with seeds 0 to 4.

A model trained with several seeds is one row in the tables: the mean over its seeds.

### Prediction sets

Every test triple gives two queries, a head and a tail query (see
[](guide/models.md#queries)). The known answers of the training and validation triples
are not candidates. In code, for each model:

```
batches = model.batches("test", known=["train", "valid"], batch_size=1024)
cp4kge.evaluate_splits(cp, batches, splits=100, seed=seed)
```

- **Random splits:** the test queries are split at random into a calibration half and an
  evaluation half 100 times. Each time, the predictor is calibrated on one half and
  evaluated on the other, and the evaluations are pooled (see
  [](guide/random-splits.md)). Split `i` uses the random seed `100 * seed + i`, where
  `seed` is the seed of the model, or 0 for the models of LibKGE.
- **Score functions:** `Neg`, `MinMax`, `Softmax` (`1 - p`), `APS`, `RAPS` (`lam=0.01`,
  `k_reg=5`) and `Rank`, with their default settings; APS and RAPS are randomized (see
  [](guide/scores.md)).
- **Methods:**
  - **Marginal:** `Conformal(score, alpha)`.
  - **Per relation:** `Conformal(score, alpha, groups=cp4kge.by_relation)`.
  - **Per direction:** `Conformal(score, alpha, groups=cp4kge.by_direction)`.
  - **CondKGCP:** `CondKGCP(score, alpha, groups=MergedRelations(model.relation_embeddings(), min_size=100))`,
    with the default `gamma=0.01` (see [](guide/groups.md)).
- **Levels:** `alpha` 0.05, 0.1 and 0.2.

```{note}
CondKGCP runs with one fixed setting, `min_size=100` and `gamma=0.01`, here: we did not
search its settings on the validation queries, as its paper does. With a small `gamma`, a
group may be covered less than `1 - alpha`, by at most its top-k miscoverage (see
[](guide/groups.md)), and so CondKGCP covers less than 0.9 in the tables. A later release
will add the search.
```

### Prediction intervals

`UnKGCP` with `AbsoluteResidual` and `EntropyResidual`, marginal and per relation
(`groups=cp4kge.by_relation`), on the test triples and their true confidences, over 100
random splits as above (see [](guide/intervals.md)):

```
predicted, relations, confidences = model.batch("test")
cp.evaluate_splits(cp.score(predicted, relations, confidences), splits=100, seed=seed)
```

### Metrics

Coverage is the share of queries (or triples) whose answer is in the set (or whose true
confidence is in the interval); size is the mean number of candidates in a set, and width
the mean width of an interval. CovGap is the mean, over the relations with at least 10
queries in the evaluation halves, of the distance between the coverage of the relation
and `1 - alpha`: the smaller, the closer each relation is to its target. All metrics are
defined in [](guide/evaluation.md); the result files have all of them.

## Results

<!-- tables: start -->

### Prediction sets

Coverage, mean set size and CovGap at alpha 0.1, for each score function. The target coverage is 0.9.

#### Neg

| Model | Marginal: coverage | size | CovGap | Per relation: coverage | size | CovGap | Per direction: coverage | size | CovGap | CondKGCP: coverage | size | CovGap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FB15k-237 DistMult | 0.900 | 374 | 0.090 | 0.905 | 596 | 0.021 | 0.900 | 378 | 0.095 | 0.879 | 327 | 0.085 |
| FB15k-237 ComplEx | 0.901 | 351 | 0.093 | 0.905 | 599 | 0.021 | 0.900 | 356 | 0.093 | 0.876 | 292 | 0.089 |
| FB15k-237 RESCAL | 0.900 | 590 | 0.117 | 0.905 | 938 | 0.023 | 0.900 | 589 | 0.117 | 0.840 | 262 | 0.122 |
| FB15k-237 TransE | 0.900 | 1,366 | 0.128 | 0.905 | 1,055 | 0.022 | 0.900 | 1,441 | 0.126 | 0.827 | 329 | 0.135 |
| FB15k-237 RotatE | 0.900 | 403 | 0.106 | 0.905 | 637 | 0.021 | 0.901 | 283 | 0.099 | 0.862 | 276 | 0.099 |
| FB15k-237 ConvE | 0.900 | 760 | 0.141 | 0.904 | 678 | 0.021 | 0.900 | 654 | 0.142 | 0.859 | 259 | 0.112 |
| WN18RR DistMult | 0.901 | 23,103 | 0.071 | 0.903 | 14,940 | 0.007 | 0.901 | 23,160 | 0.072 | 0.886 | 11,959 | 0.156 |
| WN18RR ComplEx | 0.901 | 19,723 | 0.067 | 0.903 | 11,573 | 0.009 | 0.901 | 19,720 | 0.067 | 0.881 | 10,495 | 0.059 |
| WN18RR RESCAL | 0.900 | 20,635 | 0.056 | 0.902 | 16,835 | 0.005 | 0.900 | 20,685 | 0.056 | 0.881 | 15,276 | 0.042 |
| WN18RR TransE | 0.900 | 9,531 | 0.217 | 0.902 | 8,552 | 0.006 | 0.900 | 9,514 | 0.219 | 0.858 | 4,326 | 0.173 |
| WN18RR RotatE | 0.901 | 10,253 | 0.094 | 0.902 | 10,572 | 0.006 | 0.900 | 7,804 | 0.101 | 0.865 | 6,577 | 0.069 |
| WN18RR ConvE | 0.900 | 20,886 | 0.049 | 0.902 | 15,719 | 0.008 | 0.900 | 18,405 | 0.071 | 0.883 | 12,888 | 0.120 |
| FB15k DistMult | 0.900 | 155 | 0.107 | 0.906 | 485 | 0.029 | 0.900 | 173 | 0.105 | 0.876 | 47.7 | 0.081 |
| FB15k ComplEx | 0.900 | 111 | 0.124 | 0.907 | 578 | 0.034 | 0.900 | 111 | 0.123 | 0.859 | 56.5 | 0.098 |
| FB15k RESCAL | 0.900 | 167 | 0.139 | 0.906 | 688 | 0.030 | 0.900 | 167 | 0.139 | 0.851 | 45.7 | 0.120 |
| FB15k TransE | 0.900 | 43.6 | 0.092 | 0.906 | 472 | 0.029 | 0.900 | 42.3 | 0.092 | 0.879 | 47.5 | 0.078 |
| FB15k RotatE | 0.900 | 50.5 | 0.112 | 0.906 | 529 | 0.029 | 0.900 | 51.1 | 0.112 | 0.865 | 53.0 | 0.105 |
| FB15k ConvE | 0.900 | 42.1 | 0.101 | 0.906 | 525 | 0.029 | 0.900 | 43.2 | 0.100 | 0.867 | 45.7 | 0.083 |
| WN18 DistMult | 0.900 | 2,202 | 0.064 | 0.902 | 2,963 | 0.008 | 0.900 | 2,204 | 0.064 | 0.861 | 4.3 | 0.061 |
| WN18 ComplEx | 0.899 | 1.5 | 0.073 | 0.902 | 447 | 0.007 | 0.900 | 1.5 | 0.073 | 0.864 | 1.1 | 0.080 |
| WN18 RESCAL | 0.901 | 37.4 | 0.144 | 0.902 | 132 | 0.008 | 0.901 | 37.6 | 0.144 | 0.891 | 1.9 | 0.118 |
| WN18 TransE | 0.901 | 22.7 | 0.101 | 0.902 | 202 | 0.008 | 0.902 | 9.3 | 0.093 | 0.873 | 7.0 | 0.077 |
| WN18 RotatE | 0.901 | 1.3 | 0.147 | 0.901 | 434 | 0.008 | 0.901 | 1.3 | 0.146 | 0.879 | 1.2 | 0.083 |
| WN18 ConvE | 0.901 | 1.4 | 0.049 | 0.902 | 156 | 0.007 | 0.901 | 1.4 | 0.049 | 0.877 | 3.0 | 0.069 |
| Nations DistMult (5 seeds) | 0.901 | 5.9 | 0.106 | 0.964 | 7.5 | 0.060 | 0.904 | 6.0 | 0.102 | 0.848 | 3.6 | 0.132 |
| Nations ComplEx (5 seeds) | 0.899 | 4.8 | 0.079 | 0.962 | 7.5 | 0.058 | 0.902 | 4.2 | 0.087 | 0.854 | 3.6 | 0.098 |
| Nations RESCAL (5 seeds) | 0.899 | 5.2 | 0.086 | 0.962 | 7.5 | 0.057 | 0.902 | 5.3 | 0.084 | 0.876 | 4.5 | 0.102 |
| UMLS DistMult (5 seeds) | 0.901 | 17.2 | 0.105 | 0.922 | 29.9 | 0.043 | 0.902 | 20.3 | 0.108 | 0.854 | 3.9 | 0.100 |
| UMLS ComplEx (5 seeds) | 0.901 | 3.6 | 0.105 | 0.926 | 18.1 | 0.046 | 0.901 | 3.7 | 0.103 | 0.848 | 2.8 | 0.110 |
| UMLS RESCAL (5 seeds) | 0.901 | 3.5 | 0.094 | 0.925 | 17.2 | 0.046 | 0.902 | 3.5 | 0.094 | 0.853 | 2.8 | 0.102 |
| Kinship DistMult (5 seeds) | 0.900 | 12.5 | 0.097 | 0.909 | 10.6 | 0.014 | 0.900 | 12.4 | 0.096 | 0.857 | 6.3 | 0.095 |
| Kinship ComplEx (5 seeds) | 0.900 | 2.8 | 0.054 | 0.911 | 3.8 | 0.015 | 0.901 | 2.8 | 0.054 | 0.881 | 2.5 | 0.056 |
| Kinship RESCAL (5 seeds) | 0.901 | 3.6 | 0.050 | 0.911 | 5.0 | 0.015 | 0.901 | 3.6 | 0.050 | 0.875 | 2.9 | 0.051 |

#### MinMax

| Model | Marginal: coverage | size | CovGap | Per relation: coverage | size | CovGap | Per direction: coverage | size | CovGap | CondKGCP: coverage | size | CovGap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FB15k-237 DistMult | 0.900 | 283 | 0.101 | 0.905 | 587 | 0.022 | 0.900 | 293 | 0.101 | 0.869 | 279 | 0.091 |
| FB15k-237 ComplEx | 0.900 | 307 | 0.104 | 0.905 | 583 | 0.022 | 0.901 | 329 | 0.105 | 0.868 | 263 | 0.097 |
| FB15k-237 RESCAL | 0.900 | 310 | 0.118 | 0.905 | 597 | 0.021 | 0.900 | 321 | 0.118 | 0.866 | 265 | 0.097 |
| FB15k-237 TransE | 0.901 | 527 | 0.128 | 0.906 | 725 | 0.023 | 0.901 | 612 | 0.128 | 0.862 | 368 | 0.098 |
| FB15k-237 RotatE | 0.900 | 304 | 0.094 | 0.904 | 584 | 0.021 | 0.900 | 300 | 0.093 | 0.861 | 265 | 0.093 |
| FB15k-237 ConvE | 0.900 | 244 | 0.087 | 0.904 | 545 | 0.021 | 0.900 | 252 | 0.088 | 0.871 | 252 | 0.083 |
| WN18RR DistMult | 0.900 | 17,183 | 0.082 | 0.909 | 14,807 | 0.016 | 0.900 | 17,050 | 0.081 | 0.873 | 11,101 | 0.141 |
| WN18RR ComplEx | 0.901 | 10,656 | 0.056 | 0.910 | 11,560 | 0.016 | 0.901 | 10,512 | 0.051 | 0.885 | 9,970 | 0.065 |
| WN18RR RESCAL | 0.900 | 15,736 | 0.065 | 0.910 | 15,900 | 0.014 | 0.900 | 15,974 | 0.063 | 0.885 | 13,306 | 0.050 |
| WN18RR TransE | 0.901 | 4,641 | 0.065 | 0.902 | 6,914 | 0.007 | 0.901 | 5,423 | 0.052 | 0.869 | 4,400 | 0.058 |
| WN18RR RotatE | 0.901 | 7,699 | 0.054 | 0.908 | 10,353 | 0.007 | 0.901 | 7,397 | 0.061 | 0.875 | 5,906 | 0.045 |
| WN18RR ConvE | 0.900 | 14,643 | 0.064 | 0.909 | 13,989 | 0.013 | 0.901 | 14,635 | 0.063 | 0.877 | 10,861 | 0.123 |
| FB15k DistMult | 0.900 | 23.9 | 0.083 | 0.906 | 460 | 0.030 | 0.900 | 24.6 | 0.083 | 0.871 | 33.8 | 0.073 |
| FB15k ComplEx | 0.900 | 45.8 | 0.087 | 0.906 | 508 | 0.030 | 0.900 | 47.0 | 0.086 | 0.870 | 50.3 | 0.078 |
| FB15k RESCAL | 0.900 | 41.1 | 0.123 | 0.906 | 506 | 0.029 | 0.900 | 41.8 | 0.123 | 0.877 | 46.8 | 0.098 |
| FB15k TransE | 0.900 | 342 | 0.129 | 0.906 | 459 | 0.029 | 0.900 | 344 | 0.130 | 0.870 | 41.9 | 0.072 |
| FB15k RotatE | 0.900 | 29.3 | 0.096 | 0.906 | 479 | 0.030 | 0.900 | 30.1 | 0.095 | 0.875 | 48.8 | 0.082 |
| FB15k ConvE | 0.900 | 36.6 | 0.082 | 0.906 | 506 | 0.030 | 0.900 | 38.0 | 0.082 | 0.870 | 43.7 | 0.074 |
| WN18 DistMult | 0.901 | 1.3 | 0.069 | 0.907 | 82.9 | 0.012 | 0.901 | 1.3 | 0.070 | 0.891 | 2.7 | 0.046 |
| WN18 ComplEx | 0.900 | 1.2 | 0.065 | 0.908 | 194 | 0.013 | 0.901 | 1.2 | 0.068 | 0.894 | 1.2 | 0.066 |
| WN18 RESCAL | 0.901 | 1.2 | 0.096 | 0.908 | 87.2 | 0.013 | 0.901 | 1.2 | 0.096 | 0.892 | 1.2 | 0.091 |
| WN18 TransE | 0.901 | 172 | 0.093 | 0.903 | 149 | 0.009 | 0.901 | 117 | 0.103 | 0.873 | 5.4 | 0.057 |
| WN18 RotatE | 0.900 | 1.3 | 0.085 | 0.906 | 165 | 0.013 | 0.900 | 1.3 | 0.085 | 0.893 | 1.2 | 0.065 |
| WN18 ConvE | 0.901 | 1.2 | 0.081 | 0.907 | 133 | 0.013 | 0.901 | 1.2 | 0.081 | 0.895 | 1.8 | 0.066 |
| Nations DistMult (5 seeds) | 0.903 | 3.5 | 0.081 | 0.963 | 7.3 | 0.059 | 0.905 | 3.5 | 0.078 | 0.867 | 2.9 | 0.104 |
| Nations ComplEx (5 seeds) | 0.900 | 4.0 | 0.065 | 0.963 | 7.3 | 0.059 | 0.902 | 4.1 | 0.065 | 0.859 | 3.4 | 0.094 |
| Nations RESCAL (5 seeds) | 0.901 | 6.0 | 0.079 | 0.973 | 7.9 | 0.067 | 0.906 | 6.2 | 0.081 | 0.853 | 4.8 | 0.109 |
| UMLS DistMult (5 seeds) | 0.900 | 3.2 | 0.076 | 0.922 | 18.7 | 0.043 | 0.901 | 3.3 | 0.078 | 0.872 | 2.9 | 0.079 |
| UMLS ComplEx (5 seeds) | 0.900 | 2.9 | 0.078 | 0.922 | 17.9 | 0.043 | 0.901 | 3.0 | 0.077 | 0.870 | 2.6 | 0.083 |
| UMLS RESCAL (5 seeds) | 0.899 | 2.9 | 0.070 | 0.922 | 17.2 | 0.042 | 0.900 | 2.9 | 0.069 | 0.855 | 2.5 | 0.076 |
| Kinship DistMult (5 seeds) | 0.900 | 5.4 | 0.057 | 0.910 | 6.6 | 0.013 | 0.900 | 5.4 | 0.056 | 0.870 | 4.7 | 0.068 |
| Kinship ComplEx (5 seeds) | 0.900 | 2.6 | 0.035 | 0.909 | 3.5 | 0.013 | 0.901 | 2.6 | 0.034 | 0.884 | 2.4 | 0.042 |
| Kinship RESCAL (5 seeds) | 0.900 | 3.1 | 0.036 | 0.909 | 4.4 | 0.013 | 0.900 | 3.2 | 0.035 | 0.876 | 2.7 | 0.045 |

#### Softmax

| Model | Marginal: coverage | size | CovGap | Per relation: coverage | size | CovGap | Per direction: coverage | size | CovGap | CondKGCP: coverage | size | CovGap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FB15k-237 DistMult | 0.900 | 258 | 0.101 | 0.905 | 561 | 0.021 | 0.900 | 267 | 0.103 | 0.881 | 284 | 0.090 |
| FB15k-237 ComplEx | 0.900 | 245 | 0.098 | 0.905 | 534 | 0.021 | 0.900 | 257 | 0.101 | 0.883 | 263 | 0.092 |
| FB15k-237 RESCAL | 0.900 | 240 | 0.100 | 0.904 | 556 | 0.021 | 0.900 | 253 | 0.103 | 0.883 | 276 | 0.086 |
| FB15k-237 TransE | 0.901 | 306 | 0.095 | 0.905 | 620 | 0.022 | 0.901 | 323 | 0.102 | 0.886 | 367 | 0.084 |
| FB15k-237 RotatE | 0.901 | 266 | 0.095 | 0.905 | 536 | 0.021 | 0.900 | 275 | 0.098 | 0.887 | 316 | 0.086 |
| FB15k-237 ConvE | 0.900 | 252 | 0.090 | 0.905 | 529 | 0.021 | 0.900 | 258 | 0.092 | 0.889 | 284 | 0.080 |
| WN18RR DistMult | 0.900 | 21,111 | 0.067 | 0.902 | 15,705 | 0.009 | 0.900 | 19,199 | 0.072 | 0.883 | 12,281 | 0.153 |
| WN18RR ComplEx | 0.901 | 10,911 | 0.065 | 0.902 | 12,114 | 0.007 | 0.901 | 10,048 | 0.065 | 0.880 | 10,300 | 0.072 |
| WN18RR RESCAL | 0.900 | 21,769 | 0.081 | 0.902 | 16,652 | 0.007 | 0.900 | 21,072 | 0.086 | 0.875 | 14,699 | 0.059 |
| WN18RR TransE | 0.901 | 3,928 | 0.062 | 0.903 | 7,249 | 0.007 | 0.901 | 3,993 | 0.076 | 0.877 | 4,874 | 0.056 |
| WN18RR RotatE | 0.900 | 7,694 | 0.062 | 0.902 | 9,002 | 0.005 | 0.900 | 7,729 | 0.062 | 0.887 | 8,387 | 0.019 |
| WN18RR ConvE | 0.900 | 14,307 | 0.057 | 0.902 | 14,630 | 0.006 | 0.900 | 14,549 | 0.057 | 0.871 | 10,529 | 0.129 |
| FB15k DistMult | 0.900 | 19.2 | 0.090 | 0.906 | 452 | 0.029 | 0.900 | 21.3 | 0.090 | 0.888 | 38.0 | 0.074 |
| FB15k ComplEx | 0.900 | 21.8 | 0.090 | 0.906 | 496 | 0.029 | 0.900 | 23.4 | 0.089 | 0.888 | 58.0 | 0.075 |
| FB15k RESCAL | 0.900 | 45.8 | 0.111 | 0.906 | 499 | 0.029 | 0.900 | 47.8 | 0.111 | 0.890 | 55.2 | 0.090 |
| FB15k TransE | 0.900 | 317 | 0.128 | 0.905 | 461 | 0.029 | 0.900 | 323 | 0.129 | 0.884 | 53.9 | 0.076 |
| FB15k RotatE | 0.900 | 29.7 | 0.093 | 0.906 | 498 | 0.029 | 0.900 | 32.2 | 0.095 | 0.888 | 72.5 | 0.084 |
| FB15k ConvE | 0.900 | 21.4 | 0.089 | 0.906 | 501 | 0.029 | 0.900 | 22.8 | 0.088 | 0.887 | 56.1 | 0.074 |
| WN18 DistMult | 0.901 | 1.1 | 0.104 | 0.902 | 79.8 | 0.007 | 0.901 | 1.1 | 0.102 | 0.896 | 2.6 | 0.033 |
| WN18 ComplEx | 0.900 | 1.2 | 0.106 | 0.902 | 447 | 0.008 | 0.900 | 1.2 | 0.107 | 0.883 | 1.1 | 0.074 |
| WN18 RESCAL | 0.901 | 1.2 | 0.127 | 0.902 | 85.3 | 0.008 | 0.901 | 1.2 | 0.126 | 0.894 | 1.2 | 0.111 |
| WN18 TransE | 0.901 | 258 | 0.098 | 0.903 | 131 | 0.008 | 0.901 | 152 | 0.110 | 0.879 | 5.5 | 0.053 |
| WN18 RotatE | 0.901 | 1.1 | 0.112 | 0.902 | 381 | 0.007 | 0.901 | 1.1 | 0.123 | 0.888 | 1.2 | 0.077 |
| WN18 ConvE | 0.901 | 1.1 | 0.094 | 0.902 | 121 | 0.007 | 0.901 | 1.1 | 0.092 | 0.896 | 2.1 | 0.066 |
| Nations DistMult (5 seeds) | 0.902 | 3.2 | 0.099 | 0.963 | 7.1 | 0.059 | 0.905 | 3.3 | 0.095 | 0.879 | 2.9 | 0.113 |
| Nations ComplEx (5 seeds) | 0.898 | 3.8 | 0.094 | 0.962 | 7.2 | 0.058 | 0.902 | 3.9 | 0.092 | 0.886 | 3.6 | 0.098 |
| Nations RESCAL (5 seeds) | 0.899 | 5.1 | 0.105 | 0.963 | 7.3 | 0.059 | 0.902 | 5.2 | 0.103 | 0.888 | 4.8 | 0.108 |
| UMLS DistMult (5 seeds) | 0.900 | 3.1 | 0.082 | 0.922 | 17.6 | 0.043 | 0.901 | 3.2 | 0.083 | 0.883 | 3.0 | 0.083 |
| UMLS ComplEx (5 seeds) | 0.901 | 3.1 | 0.097 | 0.923 | 17.5 | 0.044 | 0.902 | 3.1 | 0.096 | 0.859 | 2.7 | 0.100 |
| UMLS RESCAL (5 seeds) | 0.901 | 2.9 | 0.078 | 0.922 | 17.0 | 0.042 | 0.901 | 2.9 | 0.077 | 0.870 | 2.7 | 0.087 |
| Kinship DistMult (5 seeds) | 0.900 | 5.3 | 0.070 | 0.909 | 6.6 | 0.013 | 0.900 | 5.4 | 0.070 | 0.886 | 5.1 | 0.073 |
| Kinship ComplEx (5 seeds) | 0.901 | 2.6 | 0.062 | 0.909 | 3.6 | 0.013 | 0.901 | 2.7 | 0.062 | 0.886 | 2.5 | 0.060 |
| Kinship RESCAL (5 seeds) | 0.900 | 3.4 | 0.050 | 0.910 | 4.8 | 0.013 | 0.901 | 3.4 | 0.050 | 0.880 | 3.0 | 0.050 |

#### APS

| Model | Marginal: coverage | size | CovGap | Per relation: coverage | size | CovGap | Per direction: coverage | size | CovGap | CondKGCP: coverage | size | CovGap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FB15k-237 DistMult | 0.900 | 1,413 | 0.094 | 0.905 | 1,716 | 0.021 | 0.900 | 1,341 | 0.095 | 0.819 | 296 | 0.122 |
| FB15k-237 ComplEx | 0.900 | 1,173 | 0.087 | 0.905 | 1,519 | 0.021 | 0.900 | 1,095 | 0.088 | 0.821 | 270 | 0.119 |
| FB15k-237 RESCAL | 0.900 | 510 | 0.093 | 0.904 | 757 | 0.021 | 0.900 | 502 | 0.092 | 0.844 | 272 | 0.107 |
| FB15k-237 TransE | 0.901 | 573 | 0.129 | 0.905 | 741 | 0.021 | 0.900 | 597 | 0.127 | 0.855 | 373 | 0.097 |
| FB15k-237 RotatE | 0.900 | 751 | 0.072 | 0.905 | 935 | 0.021 | 0.900 | 708 | 0.070 | 0.869 | 399 | 0.085 |
| FB15k-237 ConvE | 0.900 | 747 | 0.074 | 0.904 | 906 | 0.021 | 0.900 | 602 | 0.081 | 0.845 | 283 | 0.092 |
| WN18RR DistMult | 0.900 | 20,810 | 0.067 | 0.901 | 16,312 | 0.008 | 0.900 | 20,240 | 0.073 | 0.870 | 13,108 | 0.141 |
| WN18RR ComplEx | 0.901 | 11,243 | 0.055 | 0.902 | 12,625 | 0.008 | 0.901 | 11,109 | 0.054 | 0.855 | 10,492 | 0.082 |
| WN18RR RESCAL | 0.900 | 22,888 | 0.087 | 0.901 | 16,901 | 0.004 | 0.900 | 22,290 | 0.091 | 0.875 | 15,092 | 0.059 |
| WN18RR TransE | 0.900 | 8,196 | 0.065 | 0.902 | 8,385 | 0.007 | 0.901 | 8,124 | 0.056 | 0.860 | 5,421 | 0.064 |
| WN18RR RotatE | 0.900 | 8,107 | 0.066 | 0.902 | 9,619 | 0.006 | 0.900 | 8,426 | 0.068 | 0.881 | 8,458 | 0.025 |
| WN18RR ConvE | 0.900 | 17,438 | 0.043 | 0.901 | 15,755 | 0.008 | 0.900 | 17,414 | 0.045 | 0.855 | 11,178 | 0.126 |
| FB15k DistMult | 0.900 | 140 | 0.060 | 0.906 | 576 | 0.029 | 0.900 | 139 | 0.061 | 0.843 | 40.2 | 0.077 |
| FB15k ComplEx | 0.900 | 131 | 0.057 | 0.906 | 586 | 0.029 | 0.900 | 131 | 0.057 | 0.850 | 60.4 | 0.073 |
| FB15k RESCAL | 0.900 | 227 | 0.103 | 0.906 | 723 | 0.029 | 0.900 | 225 | 0.104 | 0.839 | 51.0 | 0.097 |
| FB15k TransE | 0.900 | 2,825 | 0.155 | 0.906 | 534 | 0.029 | 0.900 | 2,912 | 0.155 | 0.841 | 50.7 | 0.093 |
| FB15k RotatE | 0.900 | 166 | 0.083 | 0.906 | 592 | 0.029 | 0.900 | 166 | 0.083 | 0.859 | 80.8 | 0.084 |
| FB15k ConvE | 0.900 | 436 | 0.072 | 0.906 | 847 | 0.029 | 0.900 | 439 | 0.072 | 0.858 | 72.3 | 0.086 |
| WN18 DistMult | 0.901 | 272 | 0.024 | 0.902 | 339 | 0.009 | 0.901 | 273 | 0.025 | 0.851 | 3.4 | 0.058 |
| WN18 ComplEx | 0.899 | 2,083 | 0.044 | 0.901 | 1,837 | 0.010 | 0.899 | 2,090 | 0.044 | 0.846 | 1.9 | 0.123 |
| WN18 RESCAL | 0.901 | 2,492 | 0.024 | 0.902 | 2,733 | 0.009 | 0.901 | 2,499 | 0.025 | 0.837 | 1.6 | 0.128 |
| WN18 TransE | 0.901 | 14,776 | 0.112 | 0.902 | 1,454 | 0.008 | 0.900 | 9,813 | 0.127 | 0.851 | 5.5 | 0.071 |
| WN18 RotatE | 0.900 | 1,362 | 0.047 | 0.902 | 1,587 | 0.007 | 0.901 | 1,325 | 0.047 | 0.849 | 2.3 | 0.081 |
| WN18 ConvE | 0.901 | 120 | 0.032 | 0.902 | 250 | 0.008 | 0.901 | 121 | 0.032 | 0.852 | 2.5 | 0.084 |
| Nations DistMult (5 seeds) | 0.901 | 3.6 | 0.089 | 0.964 | 7.2 | 0.059 | 0.904 | 3.7 | 0.084 | 0.871 | 3.1 | 0.105 |
| Nations ComplEx (5 seeds) | 0.898 | 4.1 | 0.079 | 0.962 | 7.3 | 0.057 | 0.902 | 4.2 | 0.078 | 0.879 | 3.8 | 0.083 |
| Nations RESCAL (5 seeds) | 0.900 | 5.4 | 0.082 | 0.961 | 7.5 | 0.056 | 0.904 | 5.5 | 0.080 | 0.876 | 4.8 | 0.100 |
| UMLS DistMult (5 seeds) | 0.900 | 6.3 | 0.061 | 0.923 | 20.5 | 0.044 | 0.902 | 6.3 | 0.060 | 0.851 | 3.3 | 0.075 |
| UMLS ComplEx (5 seeds) | 0.900 | 10.5 | 0.085 | 0.922 | 23.6 | 0.042 | 0.902 | 10.7 | 0.084 | 0.877 | 4.1 | 0.080 |
| UMLS RESCAL (5 seeds) | 0.901 | 7.3 | 0.063 | 0.922 | 22.4 | 0.042 | 0.902 | 7.4 | 0.062 | 0.865 | 3.6 | 0.068 |
| Kinship DistMult (5 seeds) | 0.901 | 6.6 | 0.042 | 0.910 | 8.2 | 0.014 | 0.901 | 6.6 | 0.041 | 0.870 | 5.3 | 0.052 |
| Kinship ComplEx (5 seeds) | 0.900 | 5.2 | 0.045 | 0.909 | 6.1 | 0.013 | 0.901 | 5.2 | 0.044 | 0.880 | 3.4 | 0.042 |
| Kinship RESCAL (5 seeds) | 0.900 | 5.8 | 0.032 | 0.909 | 7.1 | 0.013 | 0.900 | 5.7 | 0.032 | 0.876 | 3.7 | 0.037 |

#### RAPS

| Model | Marginal: coverage | size | CovGap | Per relation: coverage | size | CovGap | Per direction: coverage | size | CovGap | CondKGCP: coverage | size | CovGap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FB15k-237 DistMult | 0.900 | 405 | 0.094 | 0.905 | 707 | 0.021 | 0.900 | 405 | 0.096 | 0.897 | 485 | 0.080 |
| FB15k-237 ComplEx | 0.900 | 383 | 0.092 | 0.905 | 683 | 0.021 | 0.900 | 371 | 0.095 | 0.897 | 452 | 0.082 |
| FB15k-237 RESCAL | 0.900 | 402 | 0.094 | 0.904 | 735 | 0.021 | 0.900 | 392 | 0.096 | 0.896 | 489 | 0.075 |
| FB15k-237 TransE | 0.901 | 490 | 0.089 | 0.905 | 798 | 0.021 | 0.901 | 483 | 0.092 | 0.898 | 580 | 0.078 |
| FB15k-237 RotatE | 0.900 | 411 | 0.088 | 0.905 | 671 | 0.021 | 0.900 | 406 | 0.089 | 0.898 | 464 | 0.075 |
| FB15k-237 ConvE | 0.900 | 405 | 0.090 | 0.905 | 705 | 0.021 | 0.900 | 398 | 0.090 | 0.897 | 481 | 0.078 |
| WN18RR DistMult | 0.900 | 17,545 | 0.071 | 0.901 | 14,722 | 0.008 | 0.900 | 17,073 | 0.074 | 0.891 | 13,902 | 0.123 |
| WN18RR ComplEx | 0.901 | 19,492 | 0.062 | 0.901 | 12,429 | 0.008 | 0.901 | 18,649 | 0.063 | 0.883 | 11,945 | 0.051 |
| WN18RR RESCAL | 0.900 | 21,520 | 0.061 | 0.900 | 16,897 | 0.006 | 0.900 | 21,909 | 0.060 | 0.888 | 16,641 | 0.038 |
| WN18RR TransE | 0.901 | 3,674 | 0.076 | 0.902 | 6,713 | 0.007 | 0.901 | 3,766 | 0.076 | 0.890 | 6,491 | 0.049 |
| WN18RR RotatE | 0.900 | 8,318 | 0.066 | 0.903 | 9,349 | 0.007 | 0.900 | 8,452 | 0.067 | 0.891 | 8,950 | 0.016 |
| WN18RR ConvE | 0.900 | 18,389 | 0.049 | 0.901 | 14,396 | 0.006 | 0.900 | 17,964 | 0.045 | 0.893 | 13,820 | 0.096 |
| FB15k DistMult | 0.900 | 24.2 | 0.086 | 0.906 | 482 | 0.029 | 0.900 | 30.5 | 0.082 | 0.879 | 66.4 | 0.070 |
| FB15k ComplEx | 0.900 | 31.3 | 0.086 | 0.905 | 532 | 0.029 | 0.900 | 37.5 | 0.085 | 0.883 | 90.7 | 0.069 |
| FB15k RESCAL | 0.900 | 43.6 | 0.100 | 0.906 | 535 | 0.029 | 0.900 | 47.7 | 0.100 | 0.884 | 78.8 | 0.086 |
| FB15k TransE | 0.900 | 39.8 | 0.092 | 0.906 | 494 | 0.029 | 0.900 | 44.2 | 0.089 | 0.881 | 85.7 | 0.074 |
| FB15k RotatE | 0.900 | 43.2 | 0.086 | 0.906 | 527 | 0.029 | 0.900 | 49.7 | 0.079 | 0.883 | 101 | 0.075 |
| FB15k ConvE | 0.900 | 43.5 | 0.087 | 0.906 | 527 | 0.029 | 0.900 | 48.9 | 0.082 | 0.883 | 88.0 | 0.076 |
| WN18 DistMult | 0.901 | 5.1 | 0.030 | 0.902 | 110 | 0.008 | 0.902 | 5.1 | 0.031 | 0.861 | 5.6 | 0.054 |
| WN18 ComplEx | 0.900 | 16.7 | 0.045 | 0.901 | 457 | 0.008 | 0.900 | 16.7 | 0.045 | 0.864 | 2.0 | 0.101 |
| WN18 RESCAL | 0.901 | 19.7 | 0.034 | 0.902 | 146 | 0.009 | 0.901 | 19.6 | 0.035 | 0.856 | 1.7 | 0.109 |
| WN18 TransE | 0.901 | 13.0 | 0.080 | 0.903 | 168 | 0.007 | 0.901 | 12.9 | 0.089 | 0.876 | 5.7 | 0.060 |
| WN18 RotatE | 0.900 | 15.5 | 0.046 | 0.902 | 447 | 0.007 | 0.900 | 15.5 | 0.045 | 0.867 | 2.4 | 0.068 |
| WN18 ConvE | 0.901 | 5.4 | 0.029 | 0.902 | 186 | 0.008 | 0.901 | 5.4 | 0.030 | 0.860 | 3.8 | 0.078 |
| Nations DistMult (5 seeds) | 0.901 | 3.5 | 0.088 | 0.964 | 7.2 | 0.059 | 0.904 | 3.6 | 0.083 | 0.873 | 3.1 | 0.104 |
| Nations ComplEx (5 seeds) | 0.899 | 4.1 | 0.079 | 0.962 | 7.3 | 0.058 | 0.902 | 4.2 | 0.079 | 0.881 | 3.8 | 0.083 |
| Nations RESCAL (5 seeds) | 0.900 | 5.4 | 0.084 | 0.962 | 7.5 | 0.057 | 0.904 | 5.5 | 0.082 | 0.881 | 4.9 | 0.100 |
| UMLS DistMult (5 seeds) | 0.901 | 5.1 | 0.060 | 0.923 | 19.0 | 0.044 | 0.902 | 5.1 | 0.060 | 0.855 | 3.4 | 0.073 |
| UMLS ComplEx (5 seeds) | 0.900 | 7.6 | 0.083 | 0.922 | 21.0 | 0.042 | 0.902 | 7.8 | 0.083 | 0.880 | 4.1 | 0.080 |
| UMLS RESCAL (5 seeds) | 0.901 | 5.8 | 0.062 | 0.922 | 19.9 | 0.042 | 0.902 | 5.9 | 0.060 | 0.867 | 3.6 | 0.067 |
| Kinship DistMult (5 seeds) | 0.900 | 6.4 | 0.046 | 0.910 | 7.8 | 0.014 | 0.901 | 6.4 | 0.046 | 0.876 | 5.5 | 0.054 |
| Kinship ComplEx (5 seeds) | 0.900 | 4.7 | 0.045 | 0.909 | 5.6 | 0.013 | 0.901 | 4.8 | 0.044 | 0.882 | 3.4 | 0.043 |
| Kinship RESCAL (5 seeds) | 0.900 | 5.2 | 0.032 | 0.909 | 6.4 | 0.013 | 0.901 | 5.2 | 0.032 | 0.878 | 3.7 | 0.036 |

#### Rank

| Model | Marginal: coverage | size | CovGap | Per relation: coverage | size | CovGap | Per direction: coverage | size | CovGap | CondKGCP: coverage | size | CovGap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FB15k-237 DistMult | 0.900 | 426 | 0.094 | 0.906 | 724 | 0.023 | 0.900 | 426 | 0.097 | 0.900 | 501 | 0.080 |
| FB15k-237 ComplEx | 0.900 | 407 | 0.092 | 0.906 | 702 | 0.023 | 0.900 | 395 | 0.095 | 0.900 | 470 | 0.081 |
| FB15k-237 RESCAL | 0.900 | 422 | 0.094 | 0.905 | 748 | 0.023 | 0.900 | 410 | 0.096 | 0.899 | 500 | 0.074 |
| FB15k-237 TransE | 0.901 | 508 | 0.090 | 0.906 | 809 | 0.024 | 0.901 | 501 | 0.092 | 0.900 | 590 | 0.077 |
| FB15k-237 RotatE | 0.900 | 420 | 0.089 | 0.906 | 673 | 0.023 | 0.900 | 415 | 0.090 | 0.900 | 469 | 0.075 |
| FB15k-237 ConvE | 0.900 | 426 | 0.090 | 0.905 | 720 | 0.023 | 0.900 | 416 | 0.090 | 0.900 | 495 | 0.077 |
| WN18RR DistMult | 0.900 | 17,542 | 0.071 | 0.910 | 14,721 | 0.017 | 0.900 | 17,074 | 0.074 | 0.908 | 13,902 | 0.120 |
| WN18RR ComplEx | 0.901 | 19,498 | 0.062 | 0.910 | 12,433 | 0.015 | 0.901 | 18,660 | 0.063 | 0.903 | 11,946 | 0.053 |
| WN18RR RESCAL | 0.900 | 21,522 | 0.061 | 0.909 | 16,895 | 0.014 | 0.900 | 21,911 | 0.060 | 0.906 | 16,641 | 0.038 |
| WN18RR TransE | 0.901 | 3,683 | 0.076 | 0.906 | 6,712 | 0.009 | 0.901 | 3,777 | 0.076 | 0.906 | 6,491 | 0.050 |
| WN18RR RotatE | 0.900 | 8,320 | 0.066 | 0.909 | 9,348 | 0.015 | 0.900 | 8,454 | 0.066 | 0.906 | 8,950 | 0.015 |
| WN18RR ConvE | 0.900 | 18,392 | 0.049 | 0.909 | 14,395 | 0.014 | 0.900 | 17,966 | 0.045 | 0.907 | 13,820 | 0.102 |
| FB15k DistMult | 0.900 | 44.3 | 0.090 | 0.912 | 488 | 0.036 | 0.901 | 45.4 | 0.089 | 0.904 | 76.9 | 0.070 |
| FB15k ComplEx | 0.900 | 51.8 | 0.089 | 0.911 | 539 | 0.036 | 0.900 | 53.8 | 0.090 | 0.903 | 101 | 0.071 |
| FB15k RESCAL | 0.900 | 63.5 | 0.102 | 0.910 | 545 | 0.032 | 0.900 | 65.4 | 0.103 | 0.902 | 95.2 | 0.083 |
| FB15k TransE | 0.900 | 45.9 | 0.088 | 0.911 | 500 | 0.035 | 0.901 | 47.7 | 0.087 | 0.903 | 95.3 | 0.068 |
| FB15k RotatE | 0.900 | 53.3 | 0.090 | 0.911 | 529 | 0.035 | 0.901 | 56.2 | 0.090 | 0.903 | 106 | 0.074 |
| FB15k ConvE | 0.900 | 48.6 | 0.089 | 0.911 | 527 | 0.035 | 0.901 | 50.3 | 0.088 | 0.903 | 91.7 | 0.069 |
| WN18 DistMult | 0.908 | 2.3 | 0.075 | 0.915 | 107 | 0.019 | 0.910 | 2.4 | 0.073 | 0.913 | 6.7 | 0.038 |
| WN18 ComplEx | 0.907 | 2.0 | 0.083 | 0.916 | 447 | 0.020 | 0.908 | 2.1 | 0.082 | 0.910 | 2.4 | 0.060 |
| WN18 RESCAL | 0.907 | 2.1 | 0.087 | 0.915 | 130 | 0.018 | 0.908 | 2.2 | 0.084 | 0.913 | 2.5 | 0.072 |
| WN18 TransE | 0.905 | 8.9 | 0.058 | 0.910 | 168 | 0.013 | 0.907 | 9.0 | 0.057 | 0.907 | 8.7 | 0.042 |
| WN18 RotatE | 0.906 | 2.2 | 0.083 | 0.914 | 435 | 0.018 | 0.908 | 2.3 | 0.081 | 0.912 | 2.7 | 0.057 |
| WN18 ConvE | 0.908 | 2.3 | 0.079 | 0.915 | 183 | 0.019 | 0.909 | 2.4 | 0.077 | 0.911 | 5.0 | 0.059 |
| Nations DistMult (5 seeds) | 0.922 | 4.3 | 0.089 | 0.976 | 7.4 | 0.074 | 0.923 | 4.4 | 0.088 | 0.917 | 4.1 | 0.089 |
| Nations ComplEx (5 seeds) | 0.917 | 4.8 | 0.092 | 0.974 | 7.5 | 0.072 | 0.920 | 4.9 | 0.089 | 0.914 | 4.7 | 0.092 |
| Nations RESCAL (5 seeds) | 0.917 | 5.6 | 0.110 | 0.975 | 7.6 | 0.071 | 0.919 | 5.7 | 0.109 | 0.914 | 5.5 | 0.109 |
| UMLS DistMult (5 seeds) | 0.922 | 4.9 | 0.080 | 0.941 | 19.0 | 0.059 | 0.918 | 4.9 | 0.079 | 0.919 | 4.8 | 0.080 |
| UMLS ComplEx (5 seeds) | 0.918 | 4.6 | 0.077 | 0.944 | 19.0 | 0.060 | 0.918 | 4.5 | 0.077 | 0.916 | 4.5 | 0.077 |
| UMLS RESCAL (5 seeds) | 0.916 | 4.3 | 0.083 | 0.946 | 18.4 | 0.062 | 0.920 | 4.5 | 0.084 | 0.914 | 4.3 | 0.084 |
| Kinship DistMult (5 seeds) | 0.909 | 7.4 | 0.082 | 0.925 | 8.2 | 0.030 | 0.911 | 7.5 | 0.082 | 0.908 | 7.3 | 0.081 |
| Kinship ComplEx (5 seeds) | 0.931 | 3.9 | 0.051 | 0.930 | 4.7 | 0.033 | 0.922 | 3.7 | 0.047 | 0.930 | 3.9 | 0.050 |
| Kinship RESCAL (5 seeds) | 0.911 | 4.1 | 0.040 | 0.924 | 5.7 | 0.027 | 0.921 | 4.4 | 0.041 | 0.912 | 4.1 | 0.039 |

### Prediction intervals

UnKGCP on the models of uncertain knowledge graphs: coverage, mean width and CovGap of the intervals at alpha 0.1. The target coverage is 0.9.

| Model | AbsoluteResidual, marginal: coverage | width | CovGap | AbsoluteResidual, per relation: coverage | width | CovGap | EntropyResidual, marginal: coverage | width | CovGap | EntropyResidual, per relation: coverage | width | CovGap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CN15k UKGE (logistic) (5 seeds) | 0.900 | 0.845 | 0.134 | 0.902 | 0.859 | 0.019 | 0.900 | 0.917 | 0.081 | 0.902 | 0.912 | 0.018 |
| CN15k UKGE (rectifier) (5 seeds) | 0.900 | 0.879 | 0.086 | 0.902 | 0.856 | 0.022 | 0.900 | 0.898 | 0.053 | 0.903 | 0.882 | 0.026 |
| CN15k PASSLEAF (5 seeds) | 0.900 | 0.861 | 0.146 | 0.902 | 0.857 | 0.018 | 0.900 | 0.926 | 0.103 | 0.902 | 0.915 | 0.017 |
| CN15k BEUrRE (5 seeds) | 0.900 | 0.864 | 0.063 | 0.902 | 0.855 | 0.018 | 0.900 | 0.893 | 0.039 | 0.902 | 0.888 | 0.017 |
| NL27k UKGE (logistic) (5 seeds) | 0.900 | 0.452 | 0.059 | 0.913 | 0.488 | 0.041 | 0.900 | 0.370 | 0.059 | 0.913 | 0.419 | 0.041 |
| NL27k UKGE (rectifier) (5 seeds) | 0.900 | 0.275 | 0.054 | 0.913 | 0.361 | 0.041 | 0.900 | 0.421 | 0.060 | 0.913 | 0.511 | 0.041 |
| NL27k PASSLEAF (5 seeds) | 0.900 | 0.542 | 0.064 | 0.913 | 0.490 | 0.041 | 0.900 | 0.435 | 0.062 | 0.913 | 0.417 | 0.041 |
| NL27k BEUrRE (5 seeds) | 0.900 | 0.426 | 0.056 | 0.913 | 0.479 | 0.041 | 0.900 | 0.389 | 0.056 | 0.913 | 0.453 | 0.041 |
| PPI5k UKGE (logistic) (5 seeds) | 0.900 | 0.184 | 0.063 | 0.901 | 0.176 | 0.001 | 0.900 | 0.183 | 0.059 | 0.901 | 0.174 | 0.001 |
| PPI5k UKGE (rectifier) (5 seeds) | 0.900 | 0.155 | 0.073 | 0.901 | 0.154 | 0.001 | 0.900 | 0.160 | 0.064 | 0.901 | 0.156 | 0.001 |
| PPI5k PASSLEAF (5 seeds) | 0.900 | 0.202 | 0.063 | 0.901 | 0.178 | 0.001 | 0.900 | 0.198 | 0.057 | 0.901 | 0.179 | 0.001 |
| PPI5k BEUrRE (5 seeds) | 0.900 | 0.249 | 0.044 | 0.900 | 0.248 | 0.001 | 0.900 | 0.257 | 0.035 | 0.900 | 0.258 | 0.001 |

### Time and memory

The filtered test MRR of each link prediction model, the seconds the whole benchmark of the model took (all scores, methods and levels alpha, both protocols), and the peak GPU memory that PyTorch allocated. The time depends on the GPU; for a model with several seeds it is the mean over the seeds, and the memory the largest.

| Model | Test MRR | Seconds | Peak GPU memory (GB) | GPU |
| --- | ---: | ---: | ---: | ---: |
| FB15k-237 DistMult | 0.343 | 253 | 0.98 | A40 |
| FB15k-237 ComplEx | 0.348 | 196 | 0.98 | GeForce RTX 3090 |
| FB15k-237 RESCAL | 0.356 | 190 | 0.99 | GeForce RTX 3090 |
| FB15k-237 TransE | 0.313 | 506 | 0.98 | A100 80GB PCIe |
| FB15k-237 RotatE | 0.333 | 530 | 0.98 | A100 80GB PCIe |
| FB15k-237 ConvE | 0.339 | 206 | 1.00 | GeForce RTX 3090 |
| WN18RR DistMult | 0.452 | 74 | 1.80 | GeForce RTX 3090 |
| WN18RR ComplEx | 0.475 | 72 | 1.74 | GeForce RTX 3090 |
| WN18RR RESCAL | 0.467 | 72 | 1.74 | GeForce RTX 3090 |
| WN18RR TransE | 0.228 | 318 | 1.80 | GeForce RTX 3090 |
| WN18RR RotatE | 0.478 | 268 | 1.76 | GeForce RTX 3090 |
| WN18RR ConvE | 0.442 | 82 | 1.86 | GeForce RTX 3090 |
| FB15k DistMult | 0.841 | 533 | 1.24 | GeForce RTX 3090 |
| FB15k ComplEx | 0.835 | 544 | 1.22 | GeForce RTX 3090 |
| FB15k RESCAL | 0.644 | 607 | 1.55 | GeForce RTX 3090 |
| FB15k TransE | 0.682 | 2,023 | 1.24 | GeForce RTX 3090 |
| FB15k RotatE | 0.782 | 1,804 | 1.22 | GeForce RTX 3090 |
| FB15k ConvE | 0.820 | 652 | 1.29 | GeForce RTX 3090 |
| WN18 DistMult | 0.941 | 109 | 1.81 | GeForce RTX 3090 |
| WN18 ComplEx | 0.951 | 120 | 1.81 | GeForce RTX 3090 |
| WN18 RESCAL | 0.948 | 75 | 1.78 | A100 80GB PCIe |
| WN18 TransE | 0.553 | 390 | 1.76 | GeForce RTX 3090 |
| WN18 RotatE | 0.946 | 355 | 1.77 | A100 80GB PCIe |
| WN18 ConvE | 0.947 | 153 | 1.76 | A40 |
| Nations DistMult (5 seeds) | 0.813 | 12 | 0.38 | GeForce RTX 3090 |
| Nations ComplEx (5 seeds) | 0.780 | 12 | 0.13 | A100 80GB PCIe, GeForce RTX 3090 |
| Nations RESCAL (5 seeds) | 0.661 | 12 | 0.01 | A40, GeForce RTX 3090 |
| UMLS DistMult (5 seeds) | 0.896 | 15 | 0.02 | A40, GeForce RTX 3090 |
| UMLS ComplEx (5 seeds) | 0.925 | 14 | 0.02 | GeForce RTX 3090 |
| UMLS RESCAL (5 seeds) | 0.898 | 14 | 0.06 | A40, GeForce RTX 3090 |
| Kinship DistMult (5 seeds) | 0.704 | 16 | 0.02 | A40, GeForce RTX 3090 |
| Kinship ComplEx (5 seeds) | 0.882 | 16 | 0.04 | A40, GeForce RTX 3090 |
| Kinship RESCAL (5 seeds) | 0.847 | 16 | 0.08 | A40, GeForce RTX 3090 |
| CN15k UKGE (logistic) (5 seeds) |  | 6 | 0.06 | A40, GeForce RTX 3090 |
| CN15k UKGE (rectifier) (5 seeds) |  | 5 | 0.06 | A40, GeForce RTX 3090 |
| CN15k PASSLEAF (5 seeds) |  | 7 | 0.22 | GeForce RTX 3090 |
| CN15k BEUrRE (5 seeds) |  | 6 | 0.12 | A100 80GB PCIe, GeForce RTX 3090 |
| NL27k UKGE (logistic) (5 seeds) |  | 8 | 0.05 | A100 80GB PCIe, GeForce RTX 3090 |
| NL27k UKGE (rectifier) (5 seeds) |  | 8 | 0.05 | GeForce RTX 3090 |
| NL27k PASSLEAF (5 seeds) |  | 8 | 0.20 | A40, GeForce RTX 3090 |
| NL27k BEUrRE (5 seeds) |  | 8 | 0.10 | A40, GeForce RTX 3090 |
| PPI5k UKGE (logistic) (5 seeds) |  | 4 | 0.06 | A100 80GB PCIe, A40, GeForce RTX 3090 |
| PPI5k UKGE (rectifier) (5 seeds) |  | 4 | 0.06 | A100 80GB PCIe, GeForce RTX 3090 |
| PPI5k PASSLEAF (5 seeds) |  | 4 | 0.22 | A40, GeForce RTX 3090 |
| PPI5k BEUrRE (5 seeds) |  | 4 | 0.13 | A40, GeForce RTX 3090 |

<!-- tables: end -->

## Run it again

From the root of the repository, with CP4KGE installed:

```bash
cp4kge download --all  # every dataset and model, about 4 GB
python benchmarks/run.py benchmarks/results --device cuda
python benchmarks/summary.py
```

`run.py` takes `--models` to run some models only, and `--task` and `--tasks` to share
the models between jobs, as `benchmarks/slurm.sbatch` does on a Slurm cluster.
`summary.py` writes the tables of this page from the result files.
