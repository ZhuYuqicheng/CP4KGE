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
| 16 to 18 | the library: its components, backends and benchmark, and its use in code |

To run it locally, open `index.html` in a browser: the page needs no server, no build
step and no network.
It loads no fonts, scripts or styles from other sites.

## Files

| File | Content |
|---|---|
| `index.html` | the page: the text of the screens |
| `story.css` | its styles |
| `engine.js` | the conformal prediction of `src/kgcp` in JavaScript: the six nonconformity scores, split conformal prediction, metrics |
| `story.js` | the numbers of the story, computed with the engine from the model file; the scroll driver |
| `scenes.js` | the figures and their animations, one module per part of the story |
| `data/sets-umls-transe.js` | what the model predicted, written by `scripts/export_demo.py` |
| `data/benchmark.js` | the benchmark table of screen 17, written by the same script from `results/conformal/` |

## What it computes

No model runs in the browser. The page loads the scores that the model gave every
candidate of the 1,322 test queries of UMLS, and computes its numbers from them when it
opens: the rankings, the prediction sets (with the Softmax score, at 90% unless the reader
moves the coverage level of screen 11), coverage and set size over 100 random calibration
splits, calibration on only 10 or 100 queries, and Platt scaling on randomly generated
negatives. Two things are not computed in the browser: the benchmark table, which comes
from `results/conformal/`, and the counts in the text of screens 16 to 18.

## The model

`uv run scripts/export_demo.py` writes `data/` from `models/umls-transe/seed1.pt`: for
every test query, the scores of all candidates as 16-bit floats, with the known answers of
train and valid filtered out. The model is a TransE trained with
[configs/umls-transe.yaml](../../configs/umls-transe.yaml). It is not one of the tuned
models: it uses the Euclidean norm, so that the distances that the page draws are the
distances of the model. To train it again and export the new checkpoint:

```bash
uv run scripts/download_data.py umls
uv run kge start configs/umls-transe.yaml --folder runs/umls-transe --job.device cpu
uv run scripts/export_demo.py --checkpoint runs/umls-transe/checkpoint_best.pt
```

A retrained model is similar, not identical, so the numbers of the page change slightly.

## Checked against kgcp

The model file holds 12 reference results: the metrics that `kgcp` itself computed from
the exported numbers for a fixed calibration split (even rows calibrate, odd rows are
tested), for each of the six scores at the coverage levels 90% and 80%. The engine
recomputes them in the browser console:

```js
KGCP.verify(KGCP_DATA["sets-umls-transe"])
```

- 10 results agree in every metric to nine digits.
- APS and RAPS at 80% differ by less than 0.5%. These scores add up the probabilities of
  the candidates ranked above. Candidates with equal scores, which 16-bit floats make
  frequent, are ordered by their index in `engine.js` and in the order of `torch.sort` in
  `kgcp`. With a stable sort on the Python side, the thresholds, coverage and set sizes are
  identical.

`tests/test_demo.py` checks that the files in `data/` are what the export script writes
for the current code and results, so a change that alters them is noticed.

## Working on it

```bash
python3 -m http.server 8766 --directory docs/demo
```

serves the page at `http://localhost:8766/`.

Browsers cache styles and scripts, and an old script under a new page stops the page. So
`index.html` addresses each of them with a hash of its content (`?v=...`): a changed file
has a new address. After changing a style, a script or a data file, stamp the page again
(`tests/test_demo.py` checks that it is current); the export does it too:

```bash
uv run scripts/export_demo.py --stamp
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
rsync -a --delete --exclude README.md --exclude .DS_Store docs/demo/ ../ZhuYuqicheng.github.io/CP4KGE/
```

GitHub Pages stays off in this repository: its own site would take the address
`.../CP4KGE/` from that folder.

## Data

The page shows names of entities and relations, a few training triples and the test
queries of UMLS (Kok and Domingos, 2007). The last screen links the repository and the
trained models with the logos of GitHub and Hugging Face, which belong to them.
