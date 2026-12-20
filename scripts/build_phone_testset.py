import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\truthlens_data\real_world_tests\images")
EXCLUDE_AI = {
    "IMG_9415.JPG",
    "idea_mockup.png",
    "Neon Voice Control Assistant Dashboard.png",
}

manifest = pd.read_csv(ROOT / "manifest_real.csv")
tier_a = manifest[manifest["tier"] == "A_iphone_original"]

rows = []

dst = ROOT / "verified_real"
dst.mkdir(exist_ok=True)
missing = []
for i, (_, r) in enumerate(tier_a.iterrows(), 1):
    src = ROOT / "real" / r["file"]
    if not src.exists():
        missing.append(r["file"])
        continue
    new = f"real_{i:04d}{src.suffix.lower()}"
    shutil.copy2(src, dst / new)
    rows.append({"sample_id": new, "original_file": r["file"], "label": 0,
                 "source": "iPhone EXIF (manifest tier A)", "tool": "", "notes": ""})

dst = ROOT / "ai_verified"
dst.mkdir(exist_ok=True)
ai_files = sorted(p for p in (ROOT / "ai").iterdir()
                  if p.is_file() and p.name not in EXCLUDE_AI)
for i, src in enumerate(ai_files, 1):
    new = f"ai_{i:04d}{src.suffix.lower()}"
    shutil.copy2(src, dst / new)
    rows.append({"sample_id": new, "original_file": src.name, "label": 1,
                 "source": "AI generator (claimed ChatGPT)", "tool": "", "notes": ""})

gt = pd.DataFrame(rows)
out = ROOT / "ground_truth_phone_image.csv"
gt.to_csv(out, index=False)

print("real copied:", (gt["label"] == 0).sum(), "| ai copied:", (gt["label"] == 1).sum())
print("excluded ai files:", sorted(EXCLUDE_AI))
if missing:
    print("MISSING real files (in manifest but not on disk):", missing)
print("saved:", out)