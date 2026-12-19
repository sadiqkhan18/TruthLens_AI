import argparse
import hashlib
import random
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import ALLOWED_IMAGE_EXT, DATA_PROCESSED, SEED


def _md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _inspect(path: Path, label: int) -> dict:
    row = {
        "path": str(path),
        "label": label,
        "ext": path.suffix.lower(),
        "bytes": path.stat().st_size,
        "md5": _md5(path),
        "ok": False,
        "format": None,
        "width": None,
        "height": None,
        "mode": None,
        "error": None,
    }
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() invalidates the handle, reopen
            row.update(format=im.format, width=im.width, height=im.height,
                       mode=im.mode, ok=True)
    except Exception as e:
        row["error"] = str(e)[:120]
    return row


def _list_images(folder: Path, limit: int | None, seed: int) -> list[Path]:
    files = sorted(p for p in Path(folder).rglob("*")
                   if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXT)
    if limit and len(files) > limit:
        random.Random(seed).shuffle(files)
        files = sorted(files[:limit])
    return files


def build_inventory(real_dir, fake_dir, limit=None, seed=SEED) -> pd.DataFrame:
    rows = []
    for label, folder in ((0, real_dir), (1, fake_dir)):
        files = _list_images(folder, limit, seed)
        for p in tqdm(files, desc=f"label={label} {Path(folder).name}"):
            rows.append(_inspect(p, label))
    df = pd.DataFrame(rows)
    df.insert(0, "sample_id", range(len(df)))
    return df


def summarize(df: pd.DataFrame) -> None:
    for label, g in df.groupby("label"):
        name = "REAL" if label == 0 else "AI"
        print(f"\n=== {name} (label {label}) ===")
        print("files:", len(g), "| corrupted:", int((~g["ok"]).sum()))
        print("extensions:", g["ext"].value_counts().to_dict())
        print("formats:", g["format"].value_counts().to_dict())
        ok = g[g["ok"]]
        if len(ok):
            print("width  min/median/max:", ok["width"].min(), ok["width"].median(), ok["width"].max())
            print("height min/median/max:", ok["height"].min(), ok["height"].median(), ok["height"].max())
            print("file KB median:", round(ok["bytes"].median() / 1024, 1))
            print("modes:", ok["mode"].value_counts().to_dict())
    dup = df[df.duplicated("md5", keep=False)]
    print("\n=== Duplicates (identical file bytes) ===")
    print("files involved:", len(dup), "| distinct hashes:", dup["md5"].nunique())
    cross = dup.groupby("md5")["label"].nunique()
    print("hashes appearing in BOTH classes:", int((cross > 1).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="folder of real images")
    ap.add_argument("--fake", required=True, help="folder of AI-generated images")
    ap.add_argument("--limit", type=int, default=None, help="max images per class")
    ap.add_argument("--out", default="inventory_image.csv")
    args = ap.parse_args()

    df = build_inventory(args.real, args.fake, args.limit)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / args.out
    df.to_csv(out, index=False)
    summarize(df)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()