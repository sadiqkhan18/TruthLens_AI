import os

os.environ.setdefault("HF_HOME", r"D:\ml_cache\hf")  # keep HF cache off C:
os.environ["HF_HUB_DISABLE_XET"] = "1"               # use the plain download path
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "TheKernel01/Tiny-GenImage"
GEN = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
dest = Path(r"D:\truthlens_data\raw\tiny_genimage")

info = HfApi().dataset_info(REPO, files_metadata=True)
wanted = sorted((f.rfilename, f.size) for f in info.siblings if f.rfilename.endswith(".parquet"))

failed = []
for i, (name, size) in enumerate(wanted, 1):
    target = dest / name
    if target.exists() and target.stat().st_size == size:
        print(f"[{i}/{len(wanted)}] already complete: {name}")
        continue
    for attempt in range(1, 6):
        try:
            print(f"[{i}/{len(wanted)}] downloading {name} ({size / 1e6:.0f} MB), attempt {attempt}")
            hf_hub_download(REPO, name, repo_type="dataset", local_dir=dest)
            if target.stat().st_size != size:
                raise RuntimeError("size mismatch after download")
            break
        except Exception as e:
            print(f"   failed: {str(e)[:200]}")
            time.sleep(10 * attempt)
    else:
        failed.append(name)

print("\nSTILL MISSING:", failed if failed else "none")

frames = []
for name, size in wanted:
    p = dest / name
    if p.exists() and p.stat().st_size == size:
        d = pq.ParquetFile(p).read(columns=["label", "generator"]).to_pandas()
        d["split"] = p.name.split("-")[0]
        frames.append(d)

df = pd.concat(frames, ignore_index=True)
df["generator"] = df["generator"].map(dict(enumerate(GEN)))
print(f"\ncomplete files: {len(frames)} of {len(wanted)} | rows: {len(df)} (full dataset: 35000)")
print("\ngenerator x split:")
print(pd.crosstab(df["generator"], df["split"], margins=True))
print("\nlabel x split:")
print(pd.crosstab(df["label"], df["split"], margins=True))