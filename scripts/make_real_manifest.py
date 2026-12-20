import re
from pathlib import Path

import pandas as pd
from PIL import Image

try:  # optional: lets us read HEIC if pillow-heif is installed later
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

ROOT = Path(r"D:\truthlens_data\real_world_tests\images")
FOLDER = ROOT / "real"
SCREENS = {(1242, 2208), (1290, 2796), (1170, 2532), (1179, 2556),
           (1125, 2436), (750, 1334), (1080, 1920), (828, 1792)}

rows = []
for p in sorted(FOLDER.iterdir()):
    if not p.is_file():
        continue
    r = {"file": p.name, "ext": p.suffix.lower(), "real_format": "", "width": 0,
         "height": 0, "camera": "", "taken": "", "tier": "", "reason": "",
         "confirmed_own_camera": "", "notes": ""}
    try:
        with Image.open(p) as im:
            r["real_format"], (r["width"], r["height"]) = im.format, im.size
            ex = im.getexif()
            r["camera"] = f"{ex.get(271) or ''} {ex.get(272) or ''}".strip()
            r["taken"] = ex.get_ifd(0x8769).get(0x9003) or ex.get(306) or ""
    except Exception as e:
        r["tier"], r["reason"] = "P_cannot_open", f"{type(e).__name__} (HEIC needs pillow-heif)"
        rows.append(r)
        continue

    w, h = r["width"], r["height"]
    if re.match(r"^IMG-\d{8}-WA\d+", p.name):
        r["tier"], r["reason"] = "C_whatsapp", "WhatsApp file name pattern"
    elif re.match(r"^IMG_E\d+", p.name, re.I):
        r["tier"], r["reason"] = "B_edited_in_photos", "IMG_E prefix = edited copy"
    elif "iphone" in r["camera"].lower():
        r["tier"], r["reason"] = "A_iphone_original", "iPhone model in EXIF, not edited-named"
    elif r["camera"]:
        r["tier"], r["reason"] = "D_other_device", "camera is not an iPhone"
    elif (w, h) in SCREENS or (h, w) in SCREENS or r["real_format"] == "PNG":
        r["tier"], r["reason"] = "E_suspected_screenshot", "no camera EXIF, screen-sized or PNG"
    else:
        r["tier"], r["reason"] = "F_unknown_no_camera_data", "no camera EXIF"
    if r["ext"] in (".png",) and r["real_format"] != "PNG":
        r["reason"] += f" | extension {r['ext']} but content is {r['real_format']}"
    rows.append(r)

df = pd.DataFrame(rows)
out = ROOT / "manifest_real.csv"
df.to_csv(out, index=False)
print(df.groupby("tier").size().to_string())
print("\nA_iphone_original files:")
print(df.loc[df["tier"] == "A_iphone_original", ["file", "camera", "taken"]].to_string(index=False))
print("\ncannot open:", df.loc[df["tier"] == "P_cannot_open", "file"].tolist())
print("\nsaved:", out)