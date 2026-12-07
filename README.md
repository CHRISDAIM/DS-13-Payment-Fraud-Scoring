# Payment fraud scoring

Prioritise limited reviews by ranking card transactions. Compare calibration, precision/recall at fixed capacity and an illustrative missed-amount cost.

[Open the report source](docs/index.html) · [Read machine-readable results](docs/results.json)

## Reproduce

Using Python 3.11+, run:

```sh
python -m venv .venv
# Activate .venv (Windows PowerShell: .venv/Scripts/Activate.ps1)
pip install -r requirements.txt
python run.py
python -m unittest discover
python -m http.server 8000 --directory docs
```

Open http://127.0.0.1:8000 for the static interface. No server or dashboard hosting is implied. Data are downloaded locally, not committed; use `DATA_CACHE` to reuse an input snapshot. Digests and URLs are recorded with results. Upstream series can be revised, so output is only identical with the same input hashes.

## Data

[Worldline/ULB, OpenML metadata](https://www.openml.org/search?id=1597&type=data) · [TensorFlow-hosted CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

## Limitations

European card transactions, two days in 2013. No account IDs, delayed labels, or production event stream. One split is not evidence of sustained false-positive performance.

## Monitoring plan

Check anonymised feature ranges and score quantiles on each batch; review delayed-label precision and fraud amounts by amount band. Refit only after backtesting against a newly held-out period.

This is a portfolio research prototype, not a production decision system.

## Optional local scoring API

`python run.py` fits the logistic comparator and writes an ignored, local-only model file. Run `uvicorn app:app --host 127.0.0.1` then open http://127.0.0.1:8000/docs (stop any static report server on the same port), or call `/metadata` for input names and `POST /score` with `{"features":{"V1":…,"V28":…,"Amount":…}}` (all 28 V fields required). Use benchmark-format features only. This is not a deployable card approval system: the publisher's PCA transform is not available for raw new transactions. Load artifacts only from your own training run.
