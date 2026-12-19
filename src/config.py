from pathlib import Path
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
