import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import ARTIFACTS, REPORTS

SEED = 42
PROC = Path(r"D:\truthlens_data\processed")
OUT_MODELS = Path(ARTIFACTS) / "image"
OUT_MODELS.mkdir(parents=True, exist_ok=True)
Path(REPORTS).mkdir(parents=True, exist_ok=True)

split = pd.read_csv(PROC / "split_image.csv", usecols=["sample_id", "label", "split"])
feat = pd.read_csv(PROC / "features_image.csv")
cols = [c for c in feat.columns if c != "sample_id"]
feat[cols] = feat[cols].astype(np.float32)

data = split.merge(feat, on="sample_id", how="inner", validate="one_to_one")
assert len(data) == len(split), "some samples have no features"
del feat

tr = data[data["split"] == "train"]
va = data[data["split"] == "val"]
del data  # test and unseen_test rows are dropped here on purpose
Xtr, ytr = tr[cols].to_numpy(), tr["label"].to_numpy()
Xva, yva = va[cols].to_numpy(), va["label"].to_numpy()
print(f"train {Xtr.shape}, val {Xva.shape} | features contain no labels or IDs: {len(cols)} columns f0..f1279")

GRID = {
    "LogisticRegression": [
        (f"C={c}", make_pipeline(StandardScaler(),
                                 LogisticRegression(C=c, max_iter=2000, random_state=SEED)))
        for c in (0.001, 0.01, 0.1, 1)
    ],
    "RandomForest": [
        (f"max_depth={d}", RandomForestClassifier(n_estimators=200, max_depth=d,
                                                  n_jobs=8, random_state=SEED))
        for d in (10, None)
    ],
    "SVM_RBF": [
        (f"C={c}", make_pipeline(StandardScaler(), SVC(C=c, kernel="rbf", gamma="scale")))
        for c in (1, 10)
    ],
}

rows, fitted = [], {}
for name, configs in GRID.items():
    for setting, model in configs:
        t0 = time.time()
        model.fit(Xtr, ytr)
        fit_s = time.time() - t0
        pv = model.predict(Xva)
        row = {
            "model": name, "setting": setting,
            "train_acc": accuracy_score(ytr, model.predict(Xtr)),
            "val_acc": accuracy_score(yva, pv),
            "val_precision": precision_score(yva, pv),
            "val_recall": recall_score(yva, pv),
            "val_f1": f1_score(yva, pv),
            "fit_seconds": fit_s,
        }
        rows.append(row)
        fitted[(name, setting)] = model
        print(f"{name:19s} {setting:14s} train {row['train_acc']:.3f} | val acc {row['val_acc']:.3f} "
              f"f1 {row['val_f1']:.3f} | fit {fit_s:.0f}s", flush=True)

res = pd.DataFrame(rows)
res.round(4).to_csv(Path(REPORTS) / "image_model_selection_val.csv", index=False)

print("\n" + "=" * 70)
print("BEST SETTING PER MODEL (chosen on validation F1):")
best = res.loc[res.groupby("model")["val_f1"].idxmax()].sort_values("val_f1", ascending=False)
print(best.round(4).to_string(index=False))

for _, r in best.iterrows():
    path = OUT_MODELS / f"{r['model']}.joblib"
    joblib.dump(fitted[(r["model"], r["setting"])], path)
    print(f"saved {path.name}: {path.stat().st_size / 1e6:.0f} MB ({r['setting']})")
print("\nsaved table:", Path(REPORTS) / "image_model_selection_val.csv")