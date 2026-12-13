# medical-ml-cicd

A small, complete machine learning project for a medical classification task: load data, train a
model, measure it on a held-out set, serve it over HTTP, and test all of it. The point is the
pipeline and the honesty of the numbers, not the model.

It runs with the Python standard library alone. No account, no API key, no network at run time:
the dataset is bundled.

```bash
git clone https://github.com/maharshibandari/medical-ml-cicd.git
cd medical-ml-cicd
python -m medml.cli report       # trains, evaluates, prints the numbers below
python -m pytest                 # 14 tests, no network
```

Python 3.10+. `pytest` is the only development dependency.

## What it does

The task: classify a breast tumour as malignant or benign from 30 numeric features measured on a
fine-needle aspirate. The data is the UCI Breast Cancer Wisconsin (Diagnostic) set, bundled
unchanged in `data/wdbc.data` (569 rows, 212 malignant) with its source in `data/README.md`.

- `medml/data.py` loads the CSV, names the 30 features, and makes a deterministic stratified
  80/20 split (seed 42), so every run sees the same 456 training rows and 113 test rows.
- `medml/model.py` is logistic regression written out in plain Python: standardise the features,
  minimise log loss with gradient descent and a small L2 penalty, store the weights as JSON.
- `medml/metrics.py` has confusion counts, accuracy, precision, recall, F1 and rank-based AUC,
  written directly so each number can be checked by hand.
- `medml/api.py` is an HTTP inference API on `http.server`: `GET /health`, `GET /schema`,
  `POST /predict`.
- `medml/cli.py` ties it together: `report`, `train`, `predict`, `serve`.

## Results

Held-out test set, 113 rows, threshold 0.5, one command:

| Metric | Value |
| --- | --- |
| accuracy | 0.991 |
| precision | 1.000 |
| recall | 0.976 |
| f1 | 0.988 |
| roc auc | 0.997 |

Confusion on those 113 rows: 41 true positives, 0 false positives, 71 true negatives,
1 false negative.

Reproduce with `python -m medml.cli report` (or `--json` for machine-readable output).
`tests/test_published_numbers.py` re-runs the pipeline and fails if this table stops matching, so
the numbers cannot go stale quietly.

### What those numbers do and do not mean

- One split, one seed, one model. There is no cross-validation and no repeated sampling, so the
  figures carry the variance of a single 113-row test set. A different seed moves them.
- This is an easy, well-separated dataset that has been used as a teaching set for decades. 0.99
  accuracy here says the pipeline is wired up correctly. It says nothing about a clinical task,
  where the class balance, the images and the consequences of an error are all different.
- Precision 1.000 means no benign case was called malignant in this split. It is a property of
  this split, not a guarantee: with 42 positives in the test set, one false positive would take it
  to 0.976.
- The model is a linear classifier on standardised features. It is not a claim that a linear
  model is the right tool for this problem.

## Run it

Train and save a model:

```bash
python -m medml.cli train --out model.json
```

Score one row (`data/example_row.json` is a real malignant row from the dataset):

```bash
python -m medml.cli predict --model model.json --row data/example_row.json
```

Serve it:

```bash
python -m medml.cli serve --model model.json --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d @<(python -c "import json;print(json.dumps({'features': json.load(open('data/example_row.json'))['features']}))")
```

The API answers `400` for a feature list that is not 30 numbers, and `404` for any other route.

## Tests

```bash
python -m pytest
```

14 tests: the dataset shape and the split's determinism, the metrics against hand-computed values,
the model on a separable toy problem plus a save/load round trip, the API over real HTTP including
its error cases, and the README numbers against a fresh run.

## Docker

```bash
docker build -t medical-ml-cicd .
docker run -p 8000:8000 medical-ml-cicd
```

The image trains the model at build time and serves it; nothing is downloaded at run time.

## CI

`.github/workflows/ci.yml` runs the tests on Python 3.11 for every push and pull request.

## Layout

```
medml/            data loading, model, metrics, report, HTTP API, CLI
data/             the bundled dataset, its source, and one example row
tests/            data, metrics, model, API and published-numbers tests
Dockerfile        trains at build time, serves on 8000
```

## Licence

MIT. The dataset is redistributed under its own terms; see `data/README.md`.
