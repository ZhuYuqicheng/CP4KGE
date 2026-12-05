# Papers

## Methods

The methods in this version of CP4KGE, and where they come from:

| Method | In CP4KGE | Paper |
|---|---|---|
| Conformal prediction sets for link prediction with KGE models | {py:class}`cp4kge.Conformal` | Zhu et al., [NAACL 2025](https://aclanthology.org/2025.naacl-long.32/) (KGCP) |
| One threshold per group of queries (Mondrian conformal prediction) | `groups=` of {py:class}`cp4kge.Conformal` | Vovk, Gammerman, Shafer. *Algorithmic Learning in a Random World*. Springer, 2005 |
| Merging relations with few calibration queries into groups | {py:class}`cp4kge.MergedRelations` | Zhu et al., [Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.215/) (CondKGCP) |
| `Softmax` score | {py:class}`cp4kge.Softmax` | Sadinle, Lei, Wasserman. *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels*. JASA, 2019 |
| `APS` score | {py:class}`cp4kge.APS` | Romano, Sesia, Candès. *Classification with Valid and Adaptive Coverage*. NeurIPS, 2020 |
| `RAPS` score | {py:class}`cp4kge.RAPS` | Angelopoulos, Bates, Malik, Jordan. *Uncertainty Sets for Image Classifiers using Conformal Prediction*. ICLR, 2021 |

Two methods of the authors of CP4KGE are not in this version yet:

- CondKGCP, of which only the merging of relations is here, not its rank calibration:
  Zhu, Hernández, He, Ding, Xiong, Kharlamov, Staab. *Predicate-Conditional Conformalized
  Answer Sets for Knowledge Graph Embeddings*.
  [Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.215/).
- UnKGCP, prediction intervals for the confidence of triples in uncertain knowledge
  graphs: Zhu, Wu et al. *Certainty in Uncertainty: Reasoning over Uncertain Knowledge
  Graphs with Statistical Guarantees*.
  [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.441/).

## Datasets and models

The downloadable datasets and models are the work of others; see
[](guide/datasets-and-models.md) for their sources. If you use them, cite those:

- Ruffinelli, Broscheit, Gemulla. *You CAN Teach an Old Dog New Tricks! On Training
  Knowledge Graph Embeddings*. ICLR, 2020 (the models of the standard benchmarks, and
  LibKGE).
- Chen, Chen, Shi, Sun, Zaniolo. *Embedding Uncertain Knowledge Graphs*. AAAI, 2019
  (UKGE, and the datasets CN15k, NL27k and PPI5k).
- Chen, Yeh, Kuo. *PASSLEAF: A Pool-Based Semi-Supervised Learning Framework for Uncertain
  Knowledge Graph Embedding*. AAAI, 2021.
- Chen, Boratko, Chen, Dasgupta, Li, McCallum. *Probabilistic Box Embeddings for
  Uncertain Knowledge Graph Reasoning*. NAACL, 2021 (BEUrRE).

## Citing CP4KGE

If you use CP4KGE, cite the paper of the method you use from the table above. For
conformal prediction sets of KGE models in general, that is the KGCP paper (Zhu et al.,
[NAACL 2025](https://aclanthology.org/2025.naacl-long.32/)).
