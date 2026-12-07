"""Shared standalone utilities (copied into each independent repo)."""
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("DATA_CACHE", HERE / ".cache"))
OUT = HERE / "docs"
manifest = {}

def fetch(name, url):
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / name
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".tmp")
        with urlopen(Request(url, headers={"User-Agent":"PortfolioResearch/1.0"}), timeout=120) as req:
            with tmp.open("wb") as f:
                for chunk in iter(lambda: req.read(1024 * 1024), b""):
                    f.write(chunk)
        tmp.replace(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    manifest[name] = {"url": url, "sha256": h.hexdigest(), "bytes": path.stat().st_size}
    return path

def publish(title, result, body=""):
    OUT.mkdir(exist_ok=True)
    result["provenance"] = manifest
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    heading = html.escape(title)
    boxes = []
    for key, value in result.items():
        if key == "provenance":
            continue
        boxes.append(f"<details open><summary>{html.escape(key.replace('_',' ').title())}</summary><pre>{html.escape(json.dumps(value,indent=2))}</pre></details>")
    doc = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
           '<style>body{background:#f4f8fb;color:#183041;margin:3rem auto;max-width:55rem;padding:0 1rem;font:16px system-ui}h1{font-size:2.4rem} details{background:#fff;border:1px solid #bbcbd8;border-radius:.5rem;padding:1rem;margin:.8rem 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;font-weight:bold}a{color:#0d5a83}</style>'
           f'<title>{heading}</title><main><p>CHRISDAIM · APPLIED DATA SCIENCE</p><h1>{heading}</h1>{body}<p><a href="results.json">Download evaluation JSON</a></p>'+"".join(boxes)+'</main></html>')
    (OUT / "index.html").write_text(doc)

def classify(y, p, k=None):
    import numpy as np
    from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss, log_loss)
    r = {"average_precision": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
         "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0,1]))}
    if k is not None:
        idx = np.argsort(-p, kind="stable")[:k]
        yy = np.asarray(y)
        r.update(review_slots=k, precision_at_capacity=float(yy[idx].mean()), recall_at_capacity=float(yy[idx].sum()/yy.sum()))
    return r
