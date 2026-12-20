import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time

import numpy as np
import pandas as pd
from PIL import Image

from src.image.features import N_FEATURES, extract, load_model

PROC = Path(r"D:\truthlens_data\processed")
IMGS = PROC / "images_224"
PARTS = PROC / "_feat_parts"
CHUNK, BATCH = 1000, 32

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0, help="speed test on N random images")
args = ap.parse_args()

split = pd.read_csv(PROC / "split_image.csv")
cols = [f"f{i}" for i in range(N_FEATURES)]
load_model()


def run(df: pd.DataFrame) -> pd.DataFrame:
    feats = []
    for s in range(0, len(df), BATCH):
        imgs = []
        for p in df["out_path"].iloc[s:s + BATCH]:
            with Image.open(IMGS / p) as im:
                im.load()
                imgs.append(im.copy())
        feats.append(extract(imgs))
    out = pd.DataFrame(np.vstack(feats), columns=cols)
    out.insert(0, "sample_id", df["sample_id"].to_numpy())
    return out


if args.limit:
    sample = split.sample(args.limit, random_state=42)
    t0 = time.time()
    out = run(sample)
    dt = time.time() - t0
    print(f"{args.limit} images in {dt:.1f}s = {args.limit / dt:.1f} images/sec")
    print(f"estimated time for all {len(split)}: {len(split) / (args.limit / dt) / 60:.0f} min")
    v = out[cols].to_numpy()
    print("shape:", v.shape, "| NaN:", int(np.isnan(v).sum()), "| inf:", int(np.isinf(v).sum()))
    print(f"mean {v.mean():.3f}  std {v.std():.3f}  min {v.min():.3f}  max {v.max():.3f}")
    print("all-zero columns:", int((v.std(axis=0) == 0).sum()), "of", N_FEATURES)
    sys.exit()

PARTS.mkdir(exist_ok=True)
n_chunks = (len(split) + CHUNK - 1) // CHUNK
t_start = time.time()
for c in range(n_chunks):
    part = PARTS / f"part_{c:03d}.csv"
    if part.exists():
        continue
    t0 = time.time()
    out = run(split.iloc[c * CHUNK:(c + 1) * CHUNK])
    out.to_csv(part, index=False, float_format="%.5g")
    print(f"chunk {c + 1}/{n_chunks}: {len(out)} rows, {len(out) / (time.time() - t0):.1f} img/s")

feat = pd.concat([pd.read_csv(p) for p in sorted(PARTS.glob("part_*.csv"))], ignore_index=True)
assert len(feat) == len(split), "row count mismatch"
assert (feat["sample_id"].to_numpy() == split["sample_id"].to_numpy()).all(), "order mismatch"
v = feat[cols].to_numpy()
assert not np.isnan(v).any() and not np.isinf(v).any(), "NaN or inf in features"
feat.to_csv(PROC / "features_image.csv", index=False)
print("\nsaved:", PROC / "features_image.csv", feat.shape)
print(f"total time {(time.time() - t_start) / 60:.1f} min")