# The demo page

A page that explains conformal prediction for knowledge graph embeddings step by step, on
the outputs of a real model (TransE on UMLS). It is live at
<https://zhuyuqicheng.github.io/CP4KGE/>. The reader scrolls through 19 screens:

| Screens | Content |
|---|---|
| 00 | the title, with a drawing of what the library does: from a knowledge graph over the ranking of a KGE model to a prediction set |
| 01 to 03 | a knowledge graph, its embedding, and link prediction as a ranking |
| 04, 05 | the problem: a ranking looks the same whether its first answer is right or wrong |
| 06 to 08 | probability calibration, and what it needs: an assumed form, i.i.d. data, infinitely many samples, and false triples that a knowledge graph does not have |
| 09 to 11 | conformal prediction: from a ranking to a prediction set, and its coverage guarantee |
| 12 | the size of a prediction set as the uncertainty of a query |
| 13 to 15 | the two steps: calibration finds a threshold, set construction applies it |
| 16 to 18 | the library: its components, the models it takes and its benchmark, and its use in code |

To run it locally, open `index.html` in a browser: the page needs no server, no build
step and no network.
It loads no fonts, scripts or styles from other sites.

## Files

| File | Content |
|---|---|
| `index.html` | the page: the text of the screens |
| `story.css` | its styles |
| `engine.js` | the conformal prediction of `cp4kge` in JavaScript: the six nonconformity scores, split conformal prediction, metrics |
| `story.js` | the numbers of the story, computed with the engine from the model file; the scroll driver |
| `scenes.js` | the figures and their animations, one module per part of the story |
| `data/sets-umls-transe.js` | what the model predicted, written by `export.py` |
| `data/benchmark.js` | the benchmark table of screen 17, written by the same script from the results of the benchmark |
| `export.py` | writes `data/` and stamps the page (not part of the published page) |
| `umls-transe.yaml` | the LibKGE configuration of the model of the story (not part of the published page) |

## What it computes

No model runs in the browser. The page loads the scores that the model gave every
candidate of the 1,322 test queries of UMLS, and computes its numbers from them when it
opens: the rankings, the prediction sets (with the Softmax score, at 90% unless the reader
moves the coverage level of screen 11), coverage and set size over 100 random calibration
splits, calibration on only 10 or 100 queries, and Platt scaling on randomly generated
negatives. Two things are not computed in the browser: the benchmark table, which comes
from the results of the benchmark, and the counts in the text of screens 16 to 18.

The benchmark was run with the code before the rewrite of version 0.1.0, which is no
longer in the repository: its last state, with the results in `results/conformal/`, is
commit [`ff29453`](https://github.com/ZhuYuqicheng/CP4KGE/tree/ff29453). To write the
table again, give the export these results, from a checkout of that commit:
`uv run demo/export.py --results <checkout>/results/conformal`. The
table of the page shows its link prediction part: the 45 tuned models of Nations, UMLS
and Kinship and the 24 models of LibKGE, 69 models on seven datasets. Run again with
`cp4kge` 0.1.0, the 45 tuned models give the same coverage and set sizes (Neg, MinMax,
Softmax and Rank to six digits; APS and RAPS, which draw random numbers, within 0.4 of an
entity), so the rows of these three datasets are unchanged; the models of LibKGE were
not run again.

## The model

`uv run demo/export.py` writes `data/` from `models/umls-transe/seed1.pt`: for every test
query, the logits of all candidates as 16-bit floats, with the known answers of train and
valid filtered out. It reads the model with `cp4kge.load` and UMLS from where
`cp4kge download umls` stores it (or `--dataset-folder`). The model is a TransE trained
with LibKGE and [umls-transe.yaml](umls-transe.yaml). It is not
one of the downloadable models, and its file is not in the repository: it uses the
Euclidean norm, so that the distances that the page draws are the distances of the model.
Training is not part of CP4KGE; the code before version 0.1.0 (commit `ff29453`) trained
it.

A retrained model is similar, not identical, so the numbers of the page change slightly.

## Checked against cp4kge

The model file holds 12 reference results: the metrics that `cp4kge` itself computed from
the exported numbers for a fixed calibration split (even rows calibrate, odd rows are
tested), for each of the six scores at the coverage levels 90% and 80%. The engine
recomputes them in the browser console:

```js
KGCP.verify(KGCP_DATA["sets-umls-transe"])
```

All 12 agree in every metric to nine digits.

`tests/test_demo.py` checks that `data/benchmark.js` is what the export script writes and
that the counts above the table agree with it, that the page loads every data file, and
that its addresses are stamped; and, where the model file and UMLS are downloaded, that
`data/sets-umls-transe.js` is what the export writes with the current `cp4kge`.

## Working on it

```bash
python3 -m http.server 8766 --directory demo
```

serves the page at `http://localhost:8766/`.

Browsers cache styles and scripts, and an old script under a new page stops the page. So
`index.html` addresses each of them with a hash of its content (`?v=...`): a changed file
has a new address. After changing a style, a script or a data file, stamp the page again
(`tests/test_demo.py` checks that it is current); the export does it too:

```bash
uv run demo/export.py --stamp
```

Until its scripts have run, the page shows nothing of the stage; if one of them fails, it
shows a note instead.

With `?still` in the address, every screen appears as it ends, without the steps in
between. Readers whose system asks for reduced motion get the page this way.

## Publishing it

The page is static: any web server can serve this folder. The live copy is the folder
`CP4KGE/` of the repository
[ZhuYuqicheng/ZhuYuqicheng.github.io](https://github.com/ZhuYuqicheng/ZhuYuqicheng.github.io),
a GitHub Pages site that is published from its branch `main`. To publish a change, copy
the files of the page into a clone of that repository (here next to this one), then commit
and push there:

```bash
rsync -a --delete --exclude README.md --exclude export.py --exclude __pycache__ --exclude .DS_Store demo/ ../ZhuYuqicheng.github.io/CP4KGE/
```

GitHub Pages stays off in this repository: its own site would take the address
`.../CP4KGE/` from that folder.

## Data

The page shows names of entities and relations, a few training triples and the test
queries of UMLS (Kok and Domingos, 2007). The last screen links the repository and the
trained models with the logos of GitHub and Hugging Face, which belong to them.
