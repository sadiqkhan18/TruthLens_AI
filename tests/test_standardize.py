import io

import pytest
from PIL import Image

from src.image.standardize import SIZE, prepare, standardize, to_jpeg_bytes


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
@pytest.mark.parametrize("size", [(99, 75), (300, 500), (1024, 1024), (128, 128)])
def test_output_is_always_224_rgb(mode, size):
    out = standardize(Image.new(mode, size))
    assert out.size == (SIZE, SIZE)
    assert out.mode == "RGB"


def test_jpeg_bytes_decode_to_expected_size():
    data = to_jpeg_bytes(prepare(Image.new("RGB", (640, 480))))
    im = Image.open(io.BytesIO(data))
    assert im.format == "JPEG" and im.size == (SIZE, SIZE)


def test_centre_crop_keeps_the_middle():
    im = Image.new("RGB", (300, 100))
    im.paste((255, 0, 0), (0, 0, 100, 100))
    im.paste((0, 255, 0), (100, 0, 200, 100))
    im.paste((0, 0, 255), (200, 0, 300, 100))
    out = prepare(im)
    for xy in [(0, 0), (SIZE // 2, SIZE // 2), (SIZE - 1, SIZE - 1)]:
        r, g, b = out.getpixel(xy)
        assert g > 200 and r < 50 and b < 50