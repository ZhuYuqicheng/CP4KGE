# Datasets and models

CP4KGE downloads knowledge graph datasets and trained KGE models: ten datasets and 129
models. The command `cp4kge`, which is installed with the package, lists and downloads
them, and checks every file against its SHA-256 checksum.

```bash
cp4kge list                        # the models and datasets, and which are downloaded
cp4kge download wnrr-complex       # a model, with its dataset
cp4kge download wnrr               # a dataset alone
```

`python -m cp4kge` is the same command. In Python, {py:func}`cp4kge.download` downloads a
model or a dataset by its name:

```{code-block} python
cp4kge.download("wnrr-complex")
```

To use a downloaded model, load it with {py:func}`cp4kge.load`: see [](models.md).

## Datasets

```bash
cp4kge list datasets               # the datasets, and which are downloaded
cp4kge download wnrr               # one dataset
cp4kge download wnrr cn15k         # several
```

The ten datasets are a download of 53 MB, and take 115 MB on disk.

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
cp4kge list models                                 # the models, and which are downloaded
cp4kge download wnrr-complex                       # one model
cp4kge download wnrr-complex fb15k-237-rotate      # several
cp4kge download --dataset wnrr                     # every model of a dataset
cp4kge download --model complex rotate             # these models on every dataset
cp4kge download --dataset wnrr fb15k --model complex
cp4kge download --dataset ppi5k --seed 0           # one seed of each model of PPI5k
cp4kge download --dataset nations --seed 1 2       # two seeds of each model of Nations
cp4kge download --all                              # all 129 models and ten datasets, 4.0 GB
```

Names come before the options. Names, `--dataset`, `--model` and `--seed` add up: the options together select the models
of these datasets, kinds and seeds, and what is given by name is downloaded as well. The
dataset of a model is downloaded with it.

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

Downloads are stored in one folder, which {py:func}`cp4kge.data_folder` returns and
`cp4kge list` prints. It is, in this order:

1. the folder that you name: `--dir` of the command, or `data` of
   {py:func}`cp4kge.download` and {py:func}`cp4kge.load`;
2. the folder that the environment variable `CP4KGE_HOME` names;
3. `data/` of the repository, if CP4KGE runs from a clone of it (`pip install -e .`);
4. `~/.cache/cp4kge` (under `XDG_CACHE_HOME`, if that is set).

The folder holds the datasets and the models:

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
checksum before it gets its name, and a download that fails leaves nothing behind.
Downloading again skips what is there.

Downloading needs the network. For a machine without it, such as the compute node of a
cluster, download on a machine that has it and copy the folder, or point `CP4KGE_HOME` at
a folder that both machines see.

## File formats

`train.txt`, `valid.txt` and `test.txt` hold one triple per line, separated by tabs:
head, relation, tail. In an uncertain knowledge graph, a fourth column holds the
confidence of the triple.

The files of FB15k-237 have Windows line endings. Python removes them when a file is
opened in text mode, which is the default of `open`.

A model is a PyTorch checkpoint in the format of LibKGE. {py:func}`cp4kge.load` reads
it without LibKGE.

## Sources and terms

The datasets and the models are not covered by the license of CP4KGE, and CP4KGE does not
hold them: it downloads each file from its source. The tables say what the sources state
about the terms of use, as read in December 2026. Check them before you use a dataset or
a model, in particular outside research. Where a source states no licence, that is what
the table says: it does not mean that the files are free of rights.

| Dataset | From | Terms that the sources state |
|---|---|---|
| `fb15k` | Bordes et al. (2013), from Freebase | CC BY 2.5; the readme of the download says so |
| `fb15k-237` | Toutanova and Chen (2015), Microsoft Research, from FB15k | The Microsoft Research Data License Agreement, which is a file of the download: use and distribution "for non-commercial or research purposes only", and distribution under the same terms |
| `wn18` | Bordes et al. (2013), from WordNet 3.0 | The license of WordNet 3.0, which is a file of the download |
| `wnrr` | Dettmers et al. (2018), from WN18 | None stated for the dataset; WN18 is under the license of WordNet 3.0 |
| `nations` | Kemp et al. (2006), from the Dimensionality of Nations data of Rummel | None stated |
| `umls` | Kemp et al. (2006), from the UMLS Semantic Network of the US National Library of Medicine | None stated for the dataset; the Semantic Network has terms of the Library, which ask for attribution |
| `kinship` | Kemp et al. (2006), from the Alyawarra kinship data of Denham | None stated for the dataset; Denham publishes the Alyawarra data under CC BY-NC-ND 3.0 |
| `cn15k` | Chen et al. (2019), from ConceptNet | None stated for the dataset; the data of ConceptNet is CC BY-SA 4.0 |
| `nl27k` | Chen et al. (2019), from NELL | None stated, for the dataset or for NELL |
| `ppi5k` | Chen et al. (2019), from STRING | None stated for the dataset; the data of STRING is CC BY 4.0 |

The first seven are downloaded from the dataset server of
[LibKGE](https://github.com/uma-pi1/kge), which adds the names of the entities
(`entity_strings.del`) and states no terms of its own for the datasets; the last three
from the repositories of [UKGE](https://github.com/stasl0217/UKGE) and
[BEUrRE](https://github.com/stasl0217/beurre), which state no licence.

| Models | From | Terms that the sources state |
|---|---|---|
| The 24 of standard benchmarks | The authors of LibKGE, on their server | None stated for the files; LibKGE, the software, is MIT |
| The 45 of small benchmarks | [Hugging Face](https://huggingface.co/Yuqicheng/CP4KGE-models) | MIT; the names of entities and relations in the files stay under the terms of their datasets |
| The 60 of uncertain knowledge graphs | The same repository: the models of UnKGCP, converted | MIT; the names of entities and relations in the files stay under the terms of their datasets |

A model was trained on its dataset, and holds the names of the entities and relations of
that dataset. The MIT License of the models on Hugging Face covers their weights; the
names keep the terms of the dataset, such as CC BY-SA 4.0 for those of CN15k
(ConceptNet).

If you use or share these models, credit their sources as their terms ask: the datasets
above, and STRING with its version (10.5, as UKGE cites it) for the models of PPI5k. The
60 models of uncertain knowledge graphs were trained with the code of
[UKGE](https://github.com/stasl0217/UKGE),
[PASSLEAF](https://github.com/Franklyncc/PASSLEAF) and
[BEUrRE](https://github.com/stasl0217/beurre), which states no licence; cite those papers
and UnKGCP (see [](../papers.md)).
