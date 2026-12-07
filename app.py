"""Local-only scoring demo for historical benchmark features."""
from functools import lru_cache
from math import isfinite
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel

app = FastAPI(title="Historic fraud benchmark score demo")
ARTIFACT = Path(__file__).resolve().with_name(".fraud-model.joblib")

class Features(BaseModel):
    features: dict[str,float]

@lru_cache(maxsize=1)
def bundle():
    if not ARTIFACT.is_file():
        raise HTTPException(503,"Run python run.py to fit the local demonstration model first.")
    return joblib.load(ARTIFACT)

@app.get("/metadata")
def metadata():
    b=bundle()
    return {"ordered_feature_names":b["columns"],"training_input_sha256":b["sha256"],
            "scope":"Offline, educational; requires original benchmark's PCA features; cannot score a real merchant transaction."}

@app.post("/score")
def score(payload: Features):
    b=bundle()
    values=payload.features
    keys=b["columns"]
    if set(keys)!=set(values) or any(not isfinite(v) for v in values.values()) or values["Amount"] < 0:
        raise HTTPException(422,"Provide all and only the named, finite benchmark fields, including nonnegative Amount.")
    begin = perf_counter()
    X=pd.DataFrame([[values[k] for k in keys]],columns=keys)
    p=np.clip(b["model"].predict_proba(X)[:,1],1e-7,1-1e-7)
    plogit=np.log(p/(1-p)).reshape(-1,1)
    prob=float(b["calibrator"].predict_proba(plogit)[0,1])
    return {"historical_model_score":prob,"compute_ms":round((perf_counter()-begin)*1000,3),
            "scope":"Educational benchmark; not a request to block or approve payment."}
