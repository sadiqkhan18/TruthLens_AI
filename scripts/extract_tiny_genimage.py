import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so "src" imports work

import hashlib
import io
import shutil
import time

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

from src.image.standardize import prepare, to_jpeg_bytes

GEN = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
RAW = Path(r"D:\truthlens_data\raw\tiny_genimage\data")
PROC = Path(r"D:\truthlens_data\processed")
OUT = PROC / "images_224"
PARTS = PROC / "_parts"
PARTS.mkdir(parents=True, exist_ok=True)
for g in GEN:
    (OUT / g).mkdir(parents=True, exist_ok=True)


def process_shard(shard: Path) -> pd.DataFrame:
    pf = pq.ParquetFile(shard)
    stem = shard.name.split("-of-")[0]  # e.g. train-00000
    rows, i = [], 0
    pbar = tqdm(total=pf.metadata.num_rows, desc=shard.name, leave=False)
    for batch in pf.iter_batches(batch_size=100):
        for r in batch.to_pylist():
            sid = f"{stem}_{i:04d}"
            i += 1
            raw = r["image"]["bytes"]
            rec = {
                "sample_id": sid, "label": r["label"], "generator": GEN[r["generator"]],
                "orig_name": r["image"]["path"], "orig_split": stem.split("-")[0],
                "orig_bytes": len(raw), "orig_md5": hashlib.md5(raw).hexdigest(),
                "ok": 0, "error": "",
            }
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    rec.update(orig_format=im.format, orig_w=im.size[0],
                               orig_h=im.size[1], orig_mode=im.mode)
                    prepared = prepare(im)
                data = to_jpeg_bytes(prepared)
                rel = Path(rec["generator"]) / f"{sid}.jpg"
                (OUT / rel).write_bytes(data)
                rec.update(out_path=rel.as_posix(), out_bytes=len(data),
                           pix_md5=hashlib.md5(prepared.tobytes()).hexdigest(), ok=1)
            except Exception as e:
                rec["error"] = str(e)[:200]
            rows.append(rec)
        pbar.update(len(batch))
    pbar.close()
    return pd.DataFrame(rows)


shards = sorted(RAW.glob("*.parquet"))
print(len(shards), "shards found (expected 18)")
for shard in shards:
    part = PARTS / (shard.stem + ".csv")
    if part.exists():
        print("skip (already done):", shard.name)
        continue
    t0 = time.time()
    df = process_shard(shard)
    df.to_csv(part, index=False)
    print(f"done {shard.name}: {len(df)} rows, {int(df['ok'].sum())} ok, {time.time() - t0:.0f}s")

meta = pd.concat(
    [pd.read_csv(p, dtype={"orig_md5": str, "pix_md5": str}) for p in sorted(PARTS.glob("*.csv"))],
    ignore_index=True,
)
meta.to_csv(PROC / "metadata_image.csv", index=False)

print("\n" + "=" * 60)
print("rows:", len(meta), "| converted OK:", int(meta["ok"].sum()), "| failed:", int((meta["ok"] == 0).sum()))
if (meta["ok"] == 0).any():
    print(meta.loc[meta["ok"] == 0, ["sample_id", "generator", "error"]].head(10))
ok = meta[meta["ok"] == 1].copy()

print("\ngenerator x label:\n", pd.crosstab(ok["generator"], ok["label"], margins=True))
print("\nextra copies by original bytes:", int(ok["orig_md5"].duplicated().sum()))
print("extra copies by standardized pixels:", int(ok["pix_md5"].duplicated().sum()))
both = ok.groupby("pix_md5")["label"].nunique()
print("pixel-identical images carrying BOTH labels:", int((both > 1).sum()))

print("\nmean stored JPEG size (KB) per generator:")
print((ok.groupby("generator")["out_bytes"].mean() / 1024).round(1))

s = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=42),
                    ok[["out_bytes"]], ok["label"], cv=5)
print(f"\nreal vs AI from stored file size alone (5-fold CV): accuracy {s.mean():.3f}")

for d in ("C:\\", "D:\\"):
    print(f"free space {d} {shutil.disk_usage(d).free / 1e9:.1f} GB")