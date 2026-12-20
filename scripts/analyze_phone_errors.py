import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

ROOT = Path(r"D:\truthlens_data\real_world_tests\images")
MODELS = ["SVM_RBF", "LogisticRegression", "RandomForest"]

pred = pd.read_csv(ROOT / "predictions_phone_image_v1.csv")
gt = pd.read_csv(ROOT / "ground_truth_phone_image.csv")
man = pd.read_csv(ROOT / "manifest_real.csv")[["file", "camera", "taken"]]

# keep only needed columns from gt so the two "label" columns don't collide
df = pred.merge(gt[["sample_id", "original_file", "tool"]], on="sample_id",
                how="left", validate="one_to_one")
assert "label" in df.columns, "label column missing after merge"

sizes = {}
for sub in ("verified_real", "ai_verified"):
    for p in (ROOT / sub).iterdir():
        if p.is_file():
            with Image.open(p) as im:
                sizes[p.name] = im.size
df["mp"] = df["sample_id"].map(lambda s: round(sizes[s][0] * sizes[s][1] / 1e6, 2))

real = df[df["label"] == 0].merge(man, left_on="original_file", right_on="file",
                                  how="left", suffixes=("", "_m"))
ai = df[df["label"] == 1]

print("=" * 70)
print("FALSE POSITIVES: real phone photos flagged as AI")
for m in MODELS:
    fp = real[real[f"pred_{m}"] == 1]
    print(f"\n[{m}] {len(fp)} of {len(real)} flagged")
    print(fp[["sample_id", "original_file", "camera", "taken", "mp", f"score_{m}"]]
          .to_string(index=False))

print("\n" + "=" * 70)
print("FALSE NEGATIVES: AI images predicted real")
for m in MODELS:
    fn = ai[ai[f"pred_{m}"] == 0]
    print(f"\n[{m}] {len(fn)} of {len(ai)} missed")
    print(fn[["sample_id", "original_file", "tool", "mp", f"score_{m}"]].to_string(index=False))

print("\n" + "=" * 70)
pcols = [f"pred_{m}" for m in MODELS]
print("flagged as AI by ALL 3 models:",
      real.loc[(real[pcols] == 1).all(axis=1), "original_file"].tolist())
print("missed by ALL 3 models:",
      ai.loc[(ai[pcols] == 0).all(axis=1), "original_file"].tolist())

print("\nresolution (megapixels) by true label:")
print(df.groupby("label")["mp"].describe().round(2))