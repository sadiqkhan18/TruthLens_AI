from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

SEED = 42
PROC = Path(r"D:\truthlens_data\processed")
UNSEEN_GEN = ["BigGAN", "Midjourney"]
N_REAL_UNSEEN = 5000

rng = np.random.default_rng(SEED)
meta = pd.read_csv(PROC / "metadata_image.csv", dtype={"pix_md5": str})
meta = meta[meta["ok"] == 1].copy()
meta["group"] = meta["pix_md5"]  # identical pixels -> same group -> same partition

# a duplicate group that spans seen and unseen generators would leak: drop it
meta["unseen_gen"] = meta["generator"].isin(UNSEEN_GEN)
span = meta.groupby("group")["unseen_gen"].nunique()
span = span[span > 1].index
print("groups spanning seen/unseen generators (dropped):", len(span))
meta = meta[~meta["group"].isin(span)].copy()


def shuffled(groups):
    arr = np.array(sorted(groups))
    rng.shuffle(arr)
    return arr.tolist()


def split_70_15_15(groups):
    groups = shuffled(groups)
    n = len(groups)
    a = int(round(n * 0.70))
    b = a + int(round(n * 0.15))
    out = {g: "train" for g in groups[:a]}
    out.update({g: "val" for g in groups[a:b]})
    out.update({g: "test" for g in groups[b:]})
    return out


mapping = {}
real_groups = shuffled(meta.loc[meta["label"] == 0, "group"].unique())
for g in real_groups[:N_REAL_UNSEEN]:
    mapping[g] = "unseen_test"
mapping.update(split_70_15_15(real_groups[N_REAL_UNSEEN:]))

for gen in sorted(meta.loc[meta["label"] == 1, "generator"].unique()):
    groups = meta.loc[meta["generator"] == gen, "group"].unique()
    if gen in UNSEEN_GEN:
        mapping.update({g: "unseen_test" for g in groups})
    else:
        mapping.update(split_70_15_15(groups))

meta["split"] = meta["group"].map(mapping)
assert meta["split"].notna().all(), "some rows got no split"
assert meta.groupby("group")["split"].nunique().max() == 1, "a group spans two splits"
assert meta["sample_id"].is_unique

keep = ["sample_id", "out_path", "label", "generator", "split", "group", "out_bytes"]
meta[keep].to_csv(PROC / "split_image.csv", index=False)

order = ["train", "val", "test", "unseen_test"]
print("\ngenerator x split:")
print(pd.crosstab(meta["generator"], meta["split"], margins=True)[order + ["All"]])
print("\nlabel x split:")
print(pd.crosstab(meta["label"], meta["split"], margins=True)[order + ["All"]])
print("\nleakage check passed: every group is in exactly one split")

# trivial baseline: real vs AI from stored file size alone, trained on train only
tr = meta[meta["split"] == "train"]
clf = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(tr[["out_bytes"]], tr["label"])
print("\nfile-size-only baseline (trained on train):")
for s in ["val", "test", "unseen_test"]:
    d = meta[meta["split"] == s]
    acc = (clf.predict(d[["out_bytes"]]) == d["label"]).mean()
    print(f"  {s}: accuracy {acc:.3f}")
print("\nsaved:", PROC / "split_image.csv")