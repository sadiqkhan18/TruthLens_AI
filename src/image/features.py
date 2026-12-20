"""Frozen EfficientNet-B0 feature extractor: used for training data AND app uploads."""
import os

os.environ.setdefault("TORCH_HOME", r"D:\ml_cache\torch")  # keep weights off C:

import numpy as np
import torch
from torchvision import models

N_FEATURES = 1280
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_model = None


def load_model(threads: int = 8):
    global _model
    torch.set_num_threads(threads)
    if _model is None:
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier = torch.nn.Identity()  # keep the 1280-d pooled features
        _model = m.eval()
    return _model


def to_tensor(images) -> torch.Tensor:
    arrs = []
    for im in images:
        if im.size != (224, 224):
            raise ValueError(f"expected a standardized 224x224 image, got {im.size}")
        arrs.append(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)
    x = (np.stack(arrs) - _MEAN) / _STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


@torch.inference_mode()
def extract(images) -> np.ndarray:
    """List of standardized PIL images -> array of shape (n, 1280)."""
    return load_model()(to_tensor(images)).numpy()