import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

ROOT = Path(r"D:\truthlens_data\real_world_tests\images")
FOLDER = ROOT / "ai"

rows = []
for p in sorted(FOLDER.iterdir()):
    if not p.is_file():
        continue
    r = {"file": p.name, "ext": p.suffix.lower(), "format": "", "size": "",
         "mode": "", "kb": round(p.stat().st_size / 1024), "camera": "",
         "software": "", "text_keys": "", "md5": hashlib.md5(p.read_bytes()).hexdigest()}
    try:
        with Image.open(p) as im:
            r["format"], r["mode"] = im.format, im.mode
            r["size"] = f"{im.size[0]}x{im.size[1]}"
            ex = im.getexif()
            r["camera"] = f"{ex.get(271) or ''} {ex.get(272) or ''}".strip()
            r["software"] = str(ex.get(305) or "")
            r["text_keys"] = ",".join(k for k in im.info if isinstance(k, str))[:40]
    except Exception as e:
        r["format"] = f"ERROR {type(e).__name__}"
    rows.append(r)

df = pd.DataFrame(rows)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
print(df.drop(columns="md5").to_string(index=False))
print("\nfiles with camera metadata (possible real photos):",
      df.loc[df["camera"] != "", "file"].tolist())
print("exact duplicate files:", int(df["md5"].duplicated().sum()))
print("extension does not match content:",
      df.loc[(df["ext"].str.strip(".").replace("jpg", "jpeg") != df["format"].str.lower())
             & (df["format"] != ""), ["file", "ext", "format"]].to_dict("records"))

out = ROOT / "ai_ground_truth.csv"
if out.exists():
    print("\nground-truth file already exists, not overwritten:", out)
else:
    pd.DataFrame({"file": df["file"], "tool": "", "prompt": "",
                  "date_generated": "", "notes": ""}).to_csv(out, index=False)
    print("\ncreated template:", out)