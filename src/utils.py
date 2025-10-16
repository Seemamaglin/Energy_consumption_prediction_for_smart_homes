import os
from pathlib import Path

DATA_DIR = Path("data")
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "model.pkl"


def ensure_directories() -> None:
    """Ensure required directories exist."""
    for d in (DATA_DIR, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
