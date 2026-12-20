import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

GEN = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
root = Path(r"D:\truthlens_data\raw\tiny_genimage")
shard = root / "data" / "train-00000-of-00014.parquet"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

text = (root / "README.md").read_text(encoding="utf-8")
print("README (continued):\n")
print(text[3000:7000])

pf = pq.ParquetFile(shard)
rows = []
for batch in pf.iter_batches(batch_size=200):
    for r in batch.to_pylist():
        raw = r["image"]["bytes"]
        with Image.open(io.BytesIO(raw)) as im:
            fmt, (w, h), mode = im.format, im.size, im.mode
        rows.append({
            "path": r["image"]["path"], "label": r["label"],
            "generator": GEN[r["generator"]], "format": fmt,
            "width": w, "height": h, "mode": mode, "kb": len(raw) / 1024,
        })
df = pd.DataFrame(rows)

print("\n" + "=" * 60)
print("rows:", len(df), "| duplicate paths:", int(df["path"].duplicated().sum()))
print("\ngenerator counts (0 means absent in this shard):")
print(df["generator"].value_counts().reindex(GEN, fill_value=0))

print("\nlabel x format:\n", pd.crosstab(df["label"], df["format"]))
print("\nlabel x mode:\n", pd.crosstab(df["label"], df["mode"]))
print("\ngenerator x format:\n", pd.crosstab(df["generator"], df["format"]))

summary = df.groupby("generator").agg(
    n=("kb", "size"),
    w_min=("width", "min"), w_med=("width", "median"), w_max=("width", "max"),
    h_min=("height", "min"), h_med=("height", "median"), h_max=("height", "max"),
    kb_mean=("kb", "mean"),
)
print("\nsize per generator:\n", summary.round(1))

real = df[df["label"] == 0]
prefix = real["path"].str.split("_").str[0]
print("\nreal images: distinct filename prefixes:", prefix.nunique())
print(prefix.value_counts().head(10))

print("\nsample AI filenames:")
for name, grp in df[df["label"] == 1].groupby("generator"):
    print(" ", name, list(grp["path"].head(3)))

df["is_png"] = (df["format"] == "PNG").astype(int)
df["rgba"] = (df["mode"] == "RGBA").astype(int)
df["bytes_per_px"] = df["kb"] * 1024 / (df["width"] * df["height"])
tests = {
    "width + height only": ["width", "height"],
    "all metadata (no pixels)": ["width", "height", "kb", "bytes_per_px", "is_png", "rgba"],
}
print("\nCan real vs AI be predicted WITHOUT looking at pixels? (5-fold CV, tiny decision tree)")
for name, cols in tests.items():
    s = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=42),
                        df[cols], df["label"], cv=5)
    print(f"  {name}: accuracy {s.mean():.3f}")