"""One shared recipe for preparing images: used for training data AND app uploads."""
import io

from PIL import Image, ImageOps

SIZE = 224  # EfficientNet-B0 input size
JPEG_QUALITY = 95


def prepare(im: Image.Image, size: int = SIZE) -> Image.Image:
    """EXIF rotation, RGB, centre-crop to a square, resize."""
    im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    w, h = im.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    im = im.crop((left, top, left + side, top + side))
    return im.resize((size, size), Image.Resampling.LANCZOS)


def to_jpeg_bytes(im: Image.Image, quality: int = JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def standardize(im: Image.Image) -> Image.Image:
    """prepare + JPEG round trip: the same pixels that are stored on disk."""
    out = Image.open(io.BytesIO(to_jpeg_bytes(prepare(im))))
    out.load()
    return out