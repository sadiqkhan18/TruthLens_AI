import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import REPORTS

ROOT = Path(r"D:\truthlens_data\real_world_tests\images")
LOG = Path(REPORTS) / "fp_fn_log_image_phone.csv"

log = pd.read_csv(LOG)
gt = pd.read_csv(ROOT / "ground_truth_phone_image.csv")
pred = pd.read_csv(ROOT / "predictions_phone_image_v1.csv")

file_of = dict(zip(gt["sample_id"], gt["original_file"]))
pcols = ["pred_SVM_RBF", "pred_LogisticRegression", "pred_RandomForest"]
p = pred.set_index("sample_id")
all3 = {sid for sid in pred["sample_id"]
        if int((p.loc[sid, pcols] == p.loc[sid, "label"]).sum()) == 0}
print("wrong under all 3 models:",
      sorted(f"{sid} ({file_of.get(sid, '?')})" for sid in all3))

FP_FACTORS = ("domain shift: 12 MP phone JPEG vs small ImageNet JPEGs in training; "
              "low-light smoothing hypothesis (consistent FPs shot 17:37-23:17)")
FN_FACTORS = ("generator gap: modern ChatGPT/Gemini-era output not represented among the "
              "2022-era GenImage training generators; subject mismatch (portraits vs "
              "ImageNet objects); AI images 1.0-1.6 MP vs phone 12 MP")

fills = []
for _, r in log.iterrows():
    if r["actual"] == "real":
        fills.append({
            "possible_factors": FP_FACTORS + ("; flagged by ALL 3 models" if r["sample_id"] in all3 else ""),
            "lesson_learned": ("v1 keys on ImageNet-domain cues; real-photo FP rate 17-24% (LR worst); "
                               "app must present scores as estimates, not proof"),
            "testable_improvement": ("v2: broaden real training data (high-res phone-like photos); "
                                     "tune the decision threshold on val for higher precision"),
        })
    else:
        fills.append({
            "possible_factors": FN_FACTORS + ("; missed by ALL 3 models" if r["sample_id"] in all3 else ""),
            "lesson_learned": ("cross-generator transfer is the core weakness: benchmark unseen_test "
                               "0.699 vs 0.669 baseline; phone AI recall 25% (6/24)"),
            "testable_improvement": ("v2: add modern generators to training, fine-tune the backbone, or "
                                     "add frequency-domain features; keep this set as the unseen check"),
        })

log[["possible_factors", "lesson_learned", "testable_improvement"]] = pd.DataFrame(fills)
log.to_csv(LOG, index=False)
print(f"\nfilled {len(fills)} rows -> {LOG}")
print(log[["sample_id", "model", "actual", "predicted"]].head(8).to_string(index=False))