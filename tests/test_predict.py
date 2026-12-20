import io

import numpy as np
import pytest
from PIL import Image

from src.config import ARTIFACTS
from src.image.predict import MODELS, predict_image
from pathlib import Path

MODEL_OK = (Path(ARTIFACTS) / "image" / "SVM_RBF.joblib").exists()
pytestmark = pytest.mark.skipif(not MODEL_OK, reason="trained model artifacts not present")


@pytest.mark.parametrize("model", MODELS)
def test_predict_returns_valid_result(model):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(300, 400, 3), dtype=np.uint8)
    res = predict_image(Image.fromarray(arr), model_name=model)
    assert res["label"] in (0, 1)
    assert res["label_name"] in ("real", "ai_generated")
    assert res["model"] == model and res["version"]
    assert isinstance(res["score"], float)


def test_predict_accepts_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (250, 250)).save(buf, format="JPEG")
    res = predict_image(buf.getvalue(), model_name="SVM_RBF")
    assert res["label"] in (0, 1)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        predict_image(Image.new("RGB", (100, 100)), model_name="nope")