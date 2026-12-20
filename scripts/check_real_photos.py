from pathlib import Path

from PIL import Image

FOLDER = Path(r"D:\truthlens_data\real_world_tests\images\real")
rows = []
for p in sorted(FOLDER.iterdir()):
    if not p.is_file():
        continue
    ext = p.suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png"):
        rows.append((p.name, ext, "-", "-", "-", "skipped (HEIC/video: not read here)"))
        continue
    try:
        with Image.open(p) as im:
            ex = im.getexif()
            make, model = ex.get(271), ex.get(272)
            taken = ex.get_ifd(0x8769).get(0x9003) or ex.get(306)
            rows.append((p.name, im.format, f"{im.size[0]}x{im.size[1]}",
                         f"{make or ''} {model or ''}".strip() or "NONE",
                         taken or "NONE", ""))
    except Exception as e:
        rows.append((p.name, ext, "-", "-", "-", f"error: {str(e)[:60]}"))

print(f"{'file':16} {'fmt':5} {'size':10} {'camera':22} {'taken':20} note")
for r in rows:
    print(f"{r[0]:16} {r[1]:5} {r[2]:10} {r[3]:22} {r[4]:20} {r[5]}")
no_cam = [r[0] for r in rows if r[3] == "NONE"]
print("\nfiles with NO camera model in metadata:", len(no_cam))
print(no_cam)