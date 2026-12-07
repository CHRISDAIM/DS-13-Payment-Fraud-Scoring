from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import fetch, publish, classify, HERE

TASK = 13
TITLE = "Payment fraud scoring"
path = fetch("fraud.csv", "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv")
d = pd.read_csv(path).sort_values("Time", kind="stable").drop_duplicates().reset_index(drop=True)
y = d.pop("Class").astype(int)
X = d.drop(columns="Time")
assert {"V1","V28","Amount"} <= set(X)
train, test = np.split(np.arange(len(y)), [int(.75*len(y))])
# Keep whole elapsed seconds on one side of the split.
test = test[d["Time"].iloc[test].to_numpy() > d["Time"].iloc[train[-1]]]
assert d.Time.iloc[train].max() < d.Time.iloc[test].min()
k = int(.005*len(test))
split = "Elapsed-second split, oldest 75% for training; 0.5% manual review capacity."
slices = pd.cut(X.Amount, [-np.inf,10,100,np.inf]).astype(str)
notes = "European card transactions, two days in 2013. No account IDs, delayed labels, or production event stream. One split is not evidence of sustained false-positive performance."

assert set(y.unique()) == {0,1}
labels = y.iloc[test].to_numpy()
prevalence = float(y.iloc[train].mean())
base = np.full(len(test), prevalence)
models = {"historical rate": classify(labels, base, k)}
# Constant-score top-k corresponds to arbitrary rows; report the expectation for random choice instead.
models["historical rate"].update(precision_at_capacity=float(labels.mean()), recall_at_capacity=float(k/len(labels)))
specs = {
    "calibrated logistic": make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=500)),
    "calibrated histogram boosting": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=.08, random_state=2026,early_stopping=False)
}
if TASK == 13:
    cut = int(.8*len(train))
    fit, cal = train[:cut], train[cut:]
    cal = cal[d.Time.iloc[cal].to_numpy() > d.Time.iloc[fit[-1]]]
elif TASK == 16:
    fit, cal = [train[i] for i in next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=23).split(X.iloc[train],y.iloc[train],d.patient_nbr.iloc[train]))]
else:
    fit, cal = train_test_split(train,test_size=.2,stratify=y.iloc[train],random_state=23)

for name, model in specs.items():
    model.fit(X.iloc[fit], y.iloc[fit])
    def logits(indices):
        p = np.clip(model.predict_proba(X.iloc[indices])[:,1],1e-7,1-1e-7)
        return np.log(p/(1-p)).reshape(-1,1)
    lr = LogisticRegression().fit(logits(cal), y.iloc[cal])
    p = lr.predict_proba(logits(test))[:,1]
    models[name] = classify(labels,p,k)
    if name == "calibrated logistic":
        import joblib
        # Versioned internal bundle. Never load model artifacts from untrusted sources.
        joblib.dump({"model":model,"calibrator":lr,"columns":list(X.columns),
                     "sha256":__import__("common").manifest["fraud.csv"]["sha256"]},HERE/".fraud-model.joblib")
    if "boosting" in name:
        booster = p
        scorer = lambda inputs: lr.predict_proba(np.log((t:=np.clip(model.predict_proba(inputs)[:,1],1e-7,1-1e-7))/(1-t)).reshape(-1,1))[:,1]

selected = np.zeros(len(test), dtype=bool)
selected[np.argsort(-booster,kind="stable")[:k]] = True
cohort = {}
for value, z in slices.iloc[test].reset_index(drop=True).groupby(slices.iloc[test].reset_index(drop=True)):
    idx = z.index.to_numpy()
    if len(idx)<100 or labels[idx].sum()<10:
        continue
    cohort[str(value)] = {"n":len(idx),"positives":int(labels[idx].sum()),"actual_rate":float(labels[idx].mean()),
                          "predicted_rate":float(booster[idx].mean()),"selected_rate":float(selected[idx].mean()),
                          "recall_at_global_capacity":float((selected[idx]*labels[idx]).sum()/labels[idx].sum())}
rng=np.random.default_rng(2026)
audit=X.iloc[test].copy()
importance={}
for feature in audit.columns:
    shifted=audit.copy()
    shifted[feature]=rng.permutation(audit[feature].to_numpy())
    from sklearn.metrics import average_precision_score
    importance[feature]=round(models["calibrated histogram boosting"]["average_precision"]-average_precision_score(labels,scorer(shifted)),6)
result = {"split":split,"counts":{"fit":len(fit),"calibration":len(cal),"test":len(test),"test_positives":int(labels.sum())},
          "held_out_metrics":models,"boosting_slice_audit":cohort,
          "exploratory_global_permutation_ap_drop":dict(sorted(importance.items(),key=lambda x:-x[1])[:8]),"limitations":notes}
if TASK == 13:
    amount=X.Amount.iloc[test].to_numpy()
    result["review_cost_sensitivity"] = [{"assumed_review_cost":cost,
        "flagged_fraud_amount":float(amount[selected & (labels==1)].sum()),
        "missed_fraud_amount":float(amount[~selected & (labels==1)].sum()),
        "missed_amount_plus_review_cost":float(amount[~selected & (labels==1)].sum()+cost*k)}
        for cost in (1,5,10)]
    result["cost_note"] = "Fraud amount is a proxy; flagged fraud is not necessarily prevented, and review costs are illustrative assumptions."
publish(TITLE,result)
