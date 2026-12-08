import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = Path(os.getenv("DATA_PATH", ROOT_DIR / "data" / "cartsense_synthetic_cart_sessions_100k.csv"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", ROOT_DIR / "data" / "uploads"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT_DIR / "artifacts"))
DATASET_ARTIFACT_DIR = Path(os.getenv("DATASET_ARTIFACT_DIR", ARTIFACT_DIR / "datasets"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(ROOT_DIR / 'cartsense.db').as_posix()}")
ABANDONMENT_LOW_RISK = float(os.getenv("ABANDONMENT_LOW_RISK", "0.35"))
ABANDONMENT_HIGH_RISK = float(os.getenv("ABANDONMENT_HIGH_RISK", "0.65"))
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
).split(",")
