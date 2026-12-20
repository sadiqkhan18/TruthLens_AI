"""Single-image prediction for the app: standardize -> features -> saved sklearn model."""
import os

os.environ.setdefault("TORCH_HOME", r"D:\ml_cache\torch")

import io
from pathlib import Path

import joblib
from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

from src.config import ARTIFACTS
from src.image.features import extract, load_model
from src.image.standardize import standardize

VERSION = "image_v1_effb0_frozen"
MODEL_DIR = Path(ARTIFACTS) / "image"
MODELS = ("SVM_RBF", "LogisticRegression", "RandomForest")
_loaded = {}


def _load(model_name: str):
    if model_name not in _loaded:
        path = MODEL_DIR / f"{model_name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        _loaded[model_name] = joblib.load(path)
    return _loaded[model_name]


def predict_image(image_source, model_name: str = "SVM_RBF") -> dict:
    """image_source: a file path, bytes, or an open PIL image.

    Returns a dict; the score is an estimate, never proof (phone FP rate 17-24% for v1).
    """
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name}; choose one of {MODELS}")
    if isinstance(image_source, (str, Path)):
        im = Image.open(image_source)
    elif isinstance(image_source, bytes):
        im = Image.open(io.BytesIO(image_source))
    else:
        im = image_source  # assume an already-open PIL image
    im.load()
    feats = extract([standardize(im)])
    model = _load(model_name)
    pred = int(model.predict(feats)[0])
    if hasattr(model, "predict_proba"):
        score, note = float(model.predict_proba(feats)[0, 1]), "P(AI)"
    else:
        score, note = float(model.decision_function(feats)[0]), "SVM margin (positive = AI); not a probability"
    return {"label": pred, "label_name": "ai_generated" if pred == 1 else "real",
            "score": round(score, 4), "score_note": note,
            "model": model_name, "version": VERSION}