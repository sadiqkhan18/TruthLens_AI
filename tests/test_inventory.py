from PIL import Image
from src.image.inventory import build_inventory


def test_inventory_counts_and_corruption(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "fake").mkdir()
    Image.new("RGB", (64, 64), "red").save(tmp_path / "real" / "a.jpg")
    Image.new("RGB", (32, 32), "blue").save(tmp_path / "fake" / "b.png")
    (tmp_path / "fake" / "bad.png").write_bytes(b"not an image")

    df = build_inventory(tmp_path / "real", tmp_path / "fake")

    assert len(df) == 3
    assert int(df["ok"].sum()) == 2
    assert set(df["label"]) == {0, 1}