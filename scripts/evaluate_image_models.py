import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.tree import DecisionTreeClassifier

from src.config import ARTIFACTS, REPORTS

SEED = 42
VERSION = "image_v1_effb0_frozen"
PROC = Path(r"D:\truthlens_data\processed")
MODELS = ["SVM_RBF", "LogisticRegression", "RandomForest"]
pd.set_option("display.width", 200)

split = pd.read_csv(PROC / "split_image.csv")
feat = pd.read_csv(PROC / "features_image.csv")
cols = [c for c in feat.columns if c != "sample_id"]
feat[cols] = feat[cols].astype(np.float32)
data = split.merge(feat, on="sample_id", how="inner", validate="one_to_one")
assert len(data) == len(split)
del feat

train = data[data["split"] == "train"]
baseline = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(
    train[["out_bytes"]], train["label"])
loaded = {m: joblib.load(Path(ARTIFACTS) / "image" / f"{m}.joblib") for m in MODELS}

rows, preds_out = [], []
for sname in ["test", "unseen_test"]:
    d = data[data["split"] == sname]
    X, y = d[cols].to_numpy(), d["label"].to_numpy()
    preds = {"FileSizeBaseline": baseline.predict(d[["out_bytes"]])}
    for m in MODELS:
        print(f"predicting {m} on {sname} ({len(d)} images)...", flush=True)
        preds[m] = loaded[m].predict(X)
    for m, p in preds.items():
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        rows.append({
            "split": sname, "model": m, "accuracy": accuracy_score(y, p),
            "precision": precision_score(y, p), "recall": recall_score(y, p),
            "f1": f1_score(y, p), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
        out = d[["sample_id", "split", "label", "generator"]].copy()
        out["model"], out["pred"], out["version"] = m, p, VERSION
        preds_out.append(out)

res = pd.DataFrame(rows)
print("\n" + "=" * 70)
print(f"version: {VERSION}   (positive class = AI-generated)")
print(res.round(3).to_string(index=False))

allp = pd.concat(preds_out, ignore_index=True)
allp["correct"] = (allp["label"] == allp["pred"]).astype(int)
print("\nFraction classified correctly per generator (AI rows = recall; Real = real kept as real):")
for sname in ["test", "unseen_test"]:
    t = allp[allp["split"] == sname].pivot_table(
        index="generator", columns="model", values="correct", aggfunc="mean")
    print(f"\n[{sname}]")
    print(t.round(3).to_string())

res.round(4).to_csv(Path(REPORTS) / "image_eval_final.csv", index=False)
allp.to_csv(PROC / "predictions_image_v1.csv", index=False)
print("\nsaved:", Path(REPORTS) / "image_eval_final.csv")
print("saved:", PROC / "predictions_image_v1.csv")