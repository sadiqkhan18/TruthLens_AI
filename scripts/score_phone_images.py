import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

from src.config import ARTIFACTS, REPORTS
from src.image.features import extract, load_model
from src.image.standardize import prepare

VERSION = "image_v1_effb0_frozen"
ROOT = Path(r"D:\truthlens_data\real_world_tests\images")
MODELS = ["SVM_RBF", "LogisticRegression", "RandomForest"]

gt = pd.read_csv(ROOT / "ground_truth_phone_image.csv")
rows = []
for _, r in gt.iterrows():
    sub = "verified_real" if r["label"] == 0 else "ai_verified"
    p = ROOT / sub / r["sample_id"]
    if p.exists():
        rows.append((r["sample_id"], p, int(r["label"])))
    else:
        print("MISSING:", p)
n_real = sum(1 for _, _, l in rows if l == 0)
n_ai = sum(1 for _, _, l in rows if l == 1)
print(f"samples: {len(rows)} (real {n_real}, ai {n_ai})")

load_model()
imgs, meta = [], []
for sid, p, label in rows:
    try:
        with Image.open(p) as im:
            imgs.append(prepare(im))
        meta.append({"sample_id": sid, "file": p.name, "label": label})
    except Exception as e:
        print("cannot open:", p.name, "-", str(e)[:80])

feats = []
for s in range(0, len(imgs), 16):
    feats.append(extract(imgs[s:s + 16]))
X = np.vstack(feats)
print("features:", X.shape)

loaded = {m: joblib.load(Path(ARTIFACTS) / "image" / f"{m}.joblib") for m in MODELS}
out = pd.DataFrame(meta)
y = out["label"].to_numpy()

for name, model in loaded.items():
    out[f"pred_{name}"] = model.predict(X)
    if hasattr(model, "predict_proba"):
        out[f"score_{name}"] = model.predict_proba(X)[:, 1]  # P(AI)
    else:
        out[f"score_{name}"] = model.decision_function(X)    # SVM margin, not a probability

print("\n" + "=" * 70)
print(f"PHONE TEST, version {VERSION} (positive class = AI-generated)")
mrows = []
for name in MODELS:
    p = out[f"pred_{name}"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    mrows.append({"model": name, "accuracy": accuracy_score(y, p),
                  "precision": precision_score(y, p, zero_division=0),
                  "recall_ai": recall_score(y, p, zero_division=0),
                  "f1": f1_score(y, p, zero_division=0),
                  "real_flagged_as_ai": fp, "of_real": tn + fp,
                  "ai_missed": fn, "of_ai": tp + fn})
m = pd.DataFrame(mrows)
print(m.round(3).to_string(index=False))
print("\nNote: SVM score is a margin, not a probability. LR/RF scores are P(AI).")

# FP/FN log skeleton (guide requirement): one row per wrong prediction per model
fp_fn = []
for name in MODELS:
    wrong = out[out["label"] != out[f"pred_{name}"]]
    for _, r in wrong.iterrows():
        fp_fn.append({"sample_id": r["sample_id"], "model": name, "version": VERSION,
                      "actual": "real" if r["label"] == 0 else "ai",
                      "predicted": "ai" if r["label"] == 0 else "real",
                      "score": round(float(r[f"score_{name}"]), 4),
                      "possible_factors": "", "lesson_learned": "", "testable_improvement": ""})
pd.DataFrame(fp_fn).to_csv(Path(REPORTS) / "fp_fn_log_image_phone.csv", index=False)

out.to_csv(ROOT / "predictions_phone_image_v1.csv", index=False)
print("\nsaved:", ROOT / "predictions_phone_image_v1.csv")
print("saved:", Path(REPORTS) / "fp_fn_log_image_phone.csv",
      f"({len(fp_fn)} wrong predictions across {len(MODELS)} models)")
