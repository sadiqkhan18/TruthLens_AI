from pathlib import Path

root = Path(".")

DIRS = [
    "app/pages", "app/styles",
    "backend/services", "backend/database",
    "src/image", "src/video", "src/audio", "src/training", "src/evaluation",
    "notebooks", "artifacts", "uploads", "reports", "tests",
    "D:/truthlens_data/raw", "D:/truthlens_data/processed",
    "D:/truthlens_data/real_world_tests",
]
PACKAGES = [
    "app", "backend", "backend/services", "backend/database",
    "src", "src/image", "src/video", "src/audio",
    "src/training", "src/evaluation",
]
KEEP = ["artifacts", "uploads", "reports"]

FILES = {}

FILES["pyproject.toml"] = r'''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "truthlens"
version = "0.1.0"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
include = ["src*", "backend*", "app*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
'''

FILES[".env"] = r'''DATA_ROOT=D:/truthlens_data
DATABASE_URL=sqlite:///truthlens.db
MAX_UPLOAD_MB=50
'''

FILES[".env.example"] = r'''DATA_ROOT=D:/truthlens_data
DATABASE_URL=sqlite:///truthlens.db
# DATABASE_URL=postgresql://user:password@localhost:5432/truthlens
MAX_UPLOAD_MB=50
'''

FILES[".gitignore"] = r'''.venv/
__pycache__/
*.pyc
.env
.ipynb_checkpoints/
*.db
uploads/*
artifacts/*
!**/.gitkeep
'''

FILES["src/config.py"] = r'''from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = Path(os.getenv("DATA_ROOT", ROOT / "data"))
DATA_RAW = DATA_ROOT / "raw"
DATA_PROCESSED = DATA_ROOT / "processed"
DATA_REAL_WORLD = DATA_ROOT / "real_world_tests"

ARTIFACTS = ROOT / "artifacts"
UPLOADS = ROOT / "uploads"
REPORTS = ROOT / "reports"

SEED = 42
MAX_MEDIA_SECONDS = 15
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", 50))

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi"}
ALLOWED_AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a"}

IMAGE_LABELS = {0: "REAL", 1: "AI-GENERATED"}
AUDIO_LABELS = {0: "REAL VOICE", 1: "AI-GENERATED / SPOOFED VOICE"}
VIDEO_LABELS = {0: "REAL", 1: "MANIPULATED"}

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///truthlens.db")
'''

FILES["tests/test_config.py"] = r'''from src.config import ROOT, DATA_ROOT, MAX_MEDIA_SECONDS, ALLOWED_IMAGE_EXT


def test_root_exists():
    assert ROOT.exists()


def test_data_root_exists():
    assert DATA_ROOT.exists()


def test_limits():
    assert MAX_MEDIA_SECONDS == 15
    assert ".jpg" in ALLOWED_IMAGE_EXT
'''

FILES["app/main.py"] = r'''import streamlit as st

st.set_page_config(page_title="TruthLens AI", page_icon="🔍", layout="wide")
st.title("🔍 TruthLens AI")
st.caption("Multimodal detection of real, AI-generated, or manipulated media")
st.info("Setup complete. Detection modules will be added phase by phase.")
c1, c2, c3 = st.columns(3)
c1.metric("Image module", "Not built")
c2.metric("Video module", "Not built")
c3.metric("Audio module", "Not built")
'''

FILES["README.md"] = "# TruthLens AI\n\nMultimodal detection of real, AI-generated and manipulated media.\n"
for empty in ["backend/validation.py", "backend/router.py", "app/styles/style.css"]:
    FILES[empty] = ""

for d in DIRS:
    Path(d).mkdir(parents=True, exist_ok=True)
for p in PACKAGES:
    (root / p / "__init__.py").touch()
for k in KEEP:
    (root / k / ".gitkeep").touch()

for name, content in FILES.items():
    path = root / name
    if path.exists():
        print("skipped (exists):", name)
    else:
        path.write_text(content, encoding="utf-8")
        print("created:", name)

print("Project skeleton created.")