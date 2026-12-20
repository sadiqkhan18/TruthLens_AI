import sys
from collections import Counter
from pathlib import PurePosixPath

from huggingface_hub import HfApi

if len(sys.argv) < 2:
    sys.exit("usage: python scripts/hf_info.py OWNER/DATASET_NAME")

repo = sys.argv[1]
try:
    info = HfApi().dataset_info(repo, files_metadata=True)
except Exception as e:
    sys.exit(f"could not read {repo}: {e}")

files = info.siblings or []
total = sum((f.size or 0) for f in files)

print("=" * 60)
print("dataset:", repo)
print("license tags:", [t for t in (info.tags or []) if t.startswith("license:")])
print("files:", len(files), "| total size: %.2f GB" % (total / 1e9))

exts = Counter(PurePosixPath(f.rfilename).suffix.lower() or "(none)" for f in files)
print("\nfile types:", dict(exts.most_common(8)))

print("\nfolders (first two levels: file count, size in GB):")
folder_count, folder_size = Counter(), Counter()
for f in files:
    parts = PurePosixPath(f.rfilename).parts
    key = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else "(root)")
    folder_count[key] += 1
    folder_size[key] += f.size or 0
for key, n in folder_count.most_common(25):
    print(f"  {key}: {n} files, {folder_size[key] / 1e9:.2f} GB")

print("\nfirst 10 files:")
for f in files[:10]:
    print(f"  {f.rfilename}  ({(f.size or 0) / 1e6:.1f} MB)")