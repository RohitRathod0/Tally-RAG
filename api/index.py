"""Vercel entrypoint: exposes the FastAPI app from src/tally_rag/api.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tally_rag.api import app  # noqa: E402,F401
