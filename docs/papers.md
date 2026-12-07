# Papers

## Methods

The methods in this version of CP4KGE, and where they come from:

| Method | In CP4KGE | Paper |
|---|---|---|
| Conformal prediction sets for link prediction with KGE models (KGCP) | {py:class}`cp4kge.Conformal` | Zhu et al. [*Conformalized Answer Set Prediction for Knowledge Graph Embedding*](https://doi.org/10.18653/v1/2025.naacl-long.32). NAACL 2025. |
| One threshold per group of queries (Mondrian conformal prediction) | `groups=` of {py:class}`cp4kge.Conformal` | Vovk, Gammerman, Shafer. [*Algorithmic Learning in a Random World*](https://doi.org/10.1007/b106715). Springer 2005. |
| Conformal prediction per group of merged relations (CondKGCP) | {py:class}`cp4kge.CondKGCP`, {py:class}`cp4kge.MergedRelations` | Zhu et al. [*Predicate-Conditional Conformalized Answer Sets for Knowledge Graph Embeddings*](https://doi.org/10.18653/v1/2025.findings-acl.215). Findings of ACL 2025. |
| Rank calibration, in CondKGCP | {py:class}`cp4kge.CondKGCP` | Shi et al. [*Conformal Prediction for Class-wise Coverage via Augmented Label Rank Calibration*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ee66188f019df7199c4c06320f698fa1-Abstract-Conference.html). NeurIPS 2024. |
| Prediction intervals for the confidence of triples of uncertain knowledge graphs (UnKGCP) | {py:class}`cp4kge.UnKGCP`, {py:class}`cp4kge.EntropyResidual` | Zhu, Wu et al. [*Certainty in Uncertainty: Reasoning over Uncertain Knowledge Graphs with Statistical Guarantees*](https://doi.org/10.18653/v1/2025.emnlp-main.441). EMNLP 2025. |
| `Softmax` score | {py:class}`cp4kge.Softmax` | Sadinle, Lei, Wasserman. [*Least Ambiguous Set-Valued Classifiers With Bounded Error Levels*](https://doi.org/10.1080/01621459.2017.1395341). JASA 2019. |
| `APS` score | {py:class}`cp4kge.APS` | Romano, Sesia, Candès. [*Classification with Valid and Adaptive Coverage*](https://proceedings.neurips.cc/paper/2020/hash/244edd7e85dc81602b7615cd705545f5-Abstract.html). NeurIPS 2020. |
| `RAPS` score | {py:class}`cp4kge.RAPS` | Angelopoulos, Bates et al. [*Uncertainty Sets for Image Classifiers using Conformal Prediction*](https://openreview.net/forum?id=eNdiU_DbM9). ICLR 2021. |

## Datasets and models

The downloadable datasets and models are the work of others; see
[](guide/datasets-and-models.md) for their sources. If you use them, cite those:

- Ruffinelli, Broscheit, Gemulla. [*You CAN Teach an Old Dog New Tricks! On Training Knowledge Graph Embeddings*](https://openreview.net/forum?id=BkxSmlBFvr). ICLR 2020. The models of the standard benchmarks, and LibKGE.
- Chen et al. [*Embedding Uncertain Knowledge Graphs*](https://doi.org/10.1609/aaai.v33i01.33013363). AAAI 2019. UKGE, and the datasets CN15k, NL27k and PPI5k.
- Chen, Yeh, Kuo. [*PASSLEAF: A Pool-bAsed Semi-Supervised LEArning Framework for Uncertain Knowledge Graph Embedding*](https://doi.org/10.1609/aaai.v35i5.16522). AAAI 2021.
- Chen, Boratko et al. [*Probabilistic Box Embeddings for Uncertain Knowledge Graph Reasoning*](https://doi.org/10.18653/v1/2021.naacl-main.68). NAACL 2021. BEUrRE.

## Citing CP4KGE

If you use CP4KGE, cite it together with the paper of the method you use.

CP4KGE itself, archived on Zenodo with the DOI
[10.5281/zenodo.24909213](https://doi.org/10.5281/zenodo.24909213) for all its versions:

```bibtex
@software{zhu-2026-cp4kge,
    title = "{CP4KGE}: Conformal Prediction for Knowledge Graph Embeddings",
    author = "Zhu, Yuqicheng",
    version = "0.1.1",
    doi = "10.5281/zenodo.24909213",
    url = "https://github.com/ZhuYuqicheng/CP4KGE",
    license = "MIT",
}
```

Prediction sets for link prediction ({py:class}`cp4kge.Conformal`, KGCP):

```bibtex
@inproceedings{zhu-etal-2025-conformalized,
    title = "Conformalized Answer Set Prediction for Knowledge Graph Embedding",
    author = "Zhu, Yuqicheng and Potyka, Nico and Pan, Jiarong and Xiong, Bo and
      He, Yunjie and Kharlamov, Evgeny and Staab, Steffen",
    booktitle = "Proceedings of the 2025 Conference of the Nations of the Americas Chapter
      of the Association for Computational Linguistics: Human Language Technologies
      (Volume 1: Long Papers)",
    year = "2025",
    address = "Albuquerque, New Mexico",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.naacl-long.32/",
    doi = "10.18653/v1/2025.naacl-long.32",
    pages = "731--750",
}
```

Sets per group of merged relations, with rank calibration ({py:class}`cp4kge.CondKGCP`):

```bibtex
@inproceedings{zhu-etal-2025-predicate,
    title = "Predicate-Conditional Conformalized Answer Sets for Knowledge Graph Embeddings",
    author = "Zhu, Yuqicheng and Hern{\'a}ndez, Daniel and He, Yuan and Ding, Zifeng and
      Xiong, Bo and Kharlamov, Evgeny and Staab, Steffen",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2025",
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-acl.215/",
    doi = "10.18653/v1/2025.findings-acl.215",
    pages = "4145--4167",
}
```

Prediction intervals for uncertain knowledge graphs ({py:class}`cp4kge.UnKGCP`):

```bibtex
@inproceedings{zhu-etal-2025-certainty,
    title = "Certainty in Uncertainty: Reasoning over Uncertain Knowledge Graphs with
      Statistical Guarantees",
    author = "Zhu, Yuqicheng and Wu, Jingcheng and Wang, Yizhen and Zhou, Hongkuan and
      Chen, Jiaoyan and Kharlamov, Evgeny and Staab, Steffen",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural
      Language Processing",
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-main.441/",
    doi = "10.18653/v1/2025.emnlp-main.441",
    pages = "8730--8752",
}
```

The entries are those of the ACL Anthology.
