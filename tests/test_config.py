from src.config import ROOT, DATA_ROOT, MAX_MEDIA_SECONDS, ALLOWED_IMAGE_EXT


def test_root_exists():
    assert ROOT.exists()


def test_data_root_exists():
    assert DATA_ROOT.exists()


def test_limits():
    assert MAX_MEDIA_SECONDS == 15
    assert ".jpg" in ALLOWED_IMAGE_EXT
