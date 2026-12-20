import io
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

repo = "TheKernel01/Tiny-GenImage"
dest = Path(r"D:\truthlens_data\raw\tiny_genimage")
dest.mkdir(parents=True, exist_ok=True)

info = HfApi().dataset_info(repo, files_metadata=True)
print("ALL FILES:")
for f in sorted(info.siblings, key=lambda x: x.rfilename):
    print(f"  {f.rfilename}  ({(f.size or 0) / 1e6:.0f} MB)")

readme = hf_hub_download(repo, "README.md", repo_type="dataset", local_dir=dest)
print("\n" + "=" * 60 + "\nREADME (first 3000 chars):\n")
print(Path(readme).read_text(encoding="utf-8")[:3000])

shard = hf_hub_download(
    repo, "data/train-00000-of-00014.parquet", repo_type="dataset", local_dir=dest
)
pf = pq.ParquetFile(shard)
schema = pf.schema_arrow
print("\n" + "=" * 60)
print("rows in this shard:", pf.metadata.num_rows)
print("schema:\n", schema)

meta = (schema.metadata or {}).get(b"huggingface")
if meta:
    print("\nHF metadata (first 1500 chars):\n", meta.decode("utf-8")[:1500])

img_cols = [f.name for f in schema if "struct" in str(f.type) and "bytes" in str(f.type)]
other = [n for n in schema.names if n not in img_cols]

if other:
    df = pf.read(columns=other).to_pandas()
    print("\nnon-image columns, head:\n", df.head())
    for c in other:
        if df[c].nunique() <= 30:
            print(f"\nvalue counts for '{c}':\n", df[c].value_counts())

for c in img_cols:
    print(f"\nfirst 10 images in column '{c}':")
    rows = next(pf.iter_batches(batch_size=10, columns=[c])).to_pylist()
    for r in rows:
        im = Image.open(io.BytesIO(r[c]["bytes"]))
        print("  ", r[c].get("path"), im.format, im.size, im.mode)