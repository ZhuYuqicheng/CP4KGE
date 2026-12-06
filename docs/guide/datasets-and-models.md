# Datasets and models

Two scripts in the repository download knowledge graph datasets and trained KGE models.
They need only Python, and they check every file against its SHA-256 checksum.

To use a downloaded model, load it with {py:func}`cp4kge.load`: see [](models.md).

## Datasets

```bash
python scripts/download_datasets.py                  # the datasets, and which are downloaded
python scripts/download_datasets.py wnrr             # one dataset
python scripts/download_datasets.py wnrr cn15k       # several
python scripts/download_datasets.py --all            # all ten, 53 MB
```

Four datasets are standard link prediction benchmarks, from the dataset server of
[LibKGE](https://github.com/uma-pi1/kge):

| Name | Dataset | Entities | Relations | Training triples | Validation triples | Test triples |
|---|---|---:|---:|---:|---:|---:|
| `fb15k-237` | FB15k-237 | 14,541 | 237 | 272,115 | 17,535 | 20,466 |
| `wnrr` | WN18RR | 40,943 | 11 | 86,835 | 3,034 | 3,134 |
| `fb15k` | FB15k | 14,951 | 1,345 | 483,142 | 50,000 | 59,071 |
| `wn18` | WN18 | 40,943 | 18 | 141,442 | 5,000 | 5,000 |

Three are small benchmarks, from the same server. A model scores all their queries in
seconds, also without a GPU, which makes them a good place to start:

| Name | Dataset | Entities | Relations | Training triples | Validation triples | Test triples |
|---|---|---:|---:|---:|---:|---:|
| `nations` | Nations | 14 | 55 | 1,592 | 199 | 201 |
| `umls` | UMLS | 135 | 46 | 5,216 | 652 | 661 |
| `kinship` | Kinship | 104 | 25 | 8,544 | 1,068 | 1,074 |

Three are uncertain knowledge graphs: each triple has a confidence in [0, 1]. They come
from the repository of [UKGE](https://github.com/stasl0217/UKGE), and the names of the
entities and relations of CN15k and NL27k from the repository of
[BEUrRE](https://github.com/stasl0217/beurre):

| Name | Dataset | Entities | Relations | Training triples | Validation triples | Test triples |
|---|---|---:|---:|---:|---:|---:|
| `cn15k` | CN15k | 15,000 | 36 | 204,984 | 16,881 | 19,293 |
| `nl27k` | NL27k | 27,221 | 417 | 149,100 | 12,278 | 14,034 |
| `ppi5k` | PPI5k | 4,999 | 7 | 230,929 | 19,017 | 21,720 |

The numbers are counted in the downloaded files.

## Models

```bash
python scripts/download_models.py                                 # the models, and which are downloaded
python scripts/download_models.py wnrr-complex                    # one model
python scripts/download_models.py wnrr-complex fb15k-237-rotate   # several
python scripts/download_models.py --dataset wnrr                  # every model of a dataset
python scripts/download_models.py --model complex rotate          # these models on every dataset
python scripts/download_models.py --dataset wnrr fb15k --model complex
python scripts/download_models.py --dataset ppi5k --seed 0        # one seed of each model of PPI5k
python scripts/download_models.py --dataset nations --seed 1 2    # two seeds of each model of Nations
python scripts/download_models.py --all                           # all 129, 4.0 GB
```

Model names, `--dataset`, `--model` and `--seed` add up: the options together select the
models of these datasets, kinds and seeds, and models given by name are downloaded as
well. The dataset of a model is downloaded with it.

There are three families of models:

- **24 models of standard benchmarks** (3.1 GB), named `<dataset>-<model>`: RESCAL,
  TransE, DistMult, ComplEx, ConvE and RotatE (`rescal`, `transe`, `distmult`, `complex`,
  `conve`, `rotate`) on each of FB15k-237, WN18RR, FB15k and WN18. They are the
  checkpoints that the authors of LibKGE published from Ruffinelli, Broscheit and
  Gemulla, *You CAN Teach an Old Dog New Tricks! On Training Knowledge Graph Embeddings*
  (ICLR 2020), from LibKGE's server.
- **45 models of small benchmarks** (32 MB), named `<dataset>-<model>-seed<N>`:
  DistMult, ComplEx and RESCAL (`distmult`, `complex`, `rescal`) on each of Nations, UMLS
  and Kinship, with seeds 1 to 5. They were tuned and trained for CP4KGE with LibKGE, and
  are on [Hugging Face](https://huggingface.co/Yuqicheng/CP4KGE-models).
- **60 models of uncertain knowledge graphs** (0.9 GB), named
  `<dataset>-<model>-seed<N>`: UKGE with logistic and with rectifier output, PASSLEAF and
  BEUrRE (`ukge_logi`, `ukge_rect`, `passleaf`, `beurre`) on each of CN15k, NL27k and
  PPI5k, with seeds 0 to 4. They are the models of UnKGCP (Zhu, Wu et al.,
  [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.441/)), from the same repository
  on Hugging Face.

The seeds of a model are trainings that differ only in their random seed: the spread of a
result over them shows how much it depends on the training run.

{py:func}`cp4kge.load` reads them all. The 69 models of the first two families give the
logits of link prediction queries, for prediction sets ([](models.md)). The models of
uncertain knowledge graphs predict the confidence of a triple, for prediction intervals
([](intervals.md)).

## Where files go

Downloads are stored in `data/` of the repository. To store them elsewhere, give `--dir`
to a script, or set the environment variable `CP4KGE_HOME`:

```none
data/
├── datasets/
│   └── wnrr/
│       ├── train.txt
│       ├── valid.txt
│       ├── test.txt
│       └── ...           the other files of the source, such as the names of the entities
└── models/
    └── wnrr-complex.pt
```

A dataset or a model that is there is complete: a download is checked against its
checksum before it gets its name. Running a script again skips what is there.

## File formats

`train.txt`, `valid.txt` and `test.txt` hold one triple per line, separated by tabs:
head, relation, tail. In an uncertain knowledge graph, a fourth column holds the
confidence of the triple.

The files of FB15k-237 have Windows line endings. Python removes them when a file is
opened in text mode, which is the default of `open`.

A model is a PyTorch checkpoint in the format of LibKGE. {py:func}`cp4kge.load` reads
it without LibKGE.

## Licenses

The datasets and the models are not covered by the license of CP4KGE. They come from
their sources, under their terms.
