"""
config.py
---------
Model locations and secrets used by the pipeline, read from environment
variables (a local `.env` file is loaded if present; real environment
variables always win).

    GeminiAPIKey                 required — Google Gemini API key
    IMDU_LAYOUT_MODEL_PATH       DocLayout-YOLO weights file
                                 (default: pipeline/models/layout/doclayout_yolo.pt)
    IMDU_LAYOUT_MODEL_SHA256     expected SHA-256 of the weights
                                 (default: the pinned upstream file below;
                                 set to "skip" to disable verification)
    IMDU_LAYOUT_MODEL_URL        where scripts/fetch_models.py downloads from

No model is ever downloaded while serving requests. The layout weights must be
fetched ahead of time with `python scripts/fetch_models.py` (or the Docker
build step); PaddleOCR and the embedding model are cached by that same script.
"""

import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── DocLayout-YOLO weights ───────────────────────────────────────────────────
# Upstream: huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench, pinned to a
# commit so the file (and therefore its checksum) can never change under us.
_LAYOUT_REPO = "juliozhao/DocLayout-YOLO-DocStructBench"
_LAYOUT_REVISION = "8c3299a30b8ff29a1503c4431b035b93220f7b11"
_LAYOUT_FILE = "doclayout_yolo_docstructbench_imgsz1024.pt"
DEFAULT_LAYOUT_MODEL_URL = (
    f"https://huggingface.co/{_LAYOUT_REPO}/resolve/{_LAYOUT_REVISION}/{_LAYOUT_FILE}"
)
DEFAULT_LAYOUT_MODEL_SHA256 = (
    "9a2ee0220fe3d9ad31b47e1d9f1282f46959a54e4618fce9cffcc9715b8286e2"
)
DEFAULT_LAYOUT_MODEL_PATH = Path(__file__).parent / "models" / "layout" / "doclayout_yolo.pt"

LAYOUT_MODEL_PATH = Path(os.getenv("IMDU_LAYOUT_MODEL_PATH") or DEFAULT_LAYOUT_MODEL_PATH)
LAYOUT_MODEL_SHA256 = (os.getenv("IMDU_LAYOUT_MODEL_SHA256") or DEFAULT_LAYOUT_MODEL_SHA256).strip().lower()
LAYOUT_MODEL_URL = os.getenv("IMDU_LAYOUT_MODEL_URL") or DEFAULT_LAYOUT_MODEL_URL

# ── Page size limit ──────────────────────────────────────────────────────────
# Maximum pixels per page image (uploaded image, or PDF page rendered at
# 200 dpi). Protects the OCR worker from decompression bombs and giant pages.
# Default 40 MP ≈ 120 MB as RGB; an A4 page at 200 dpi is ~3.9 MP.
def _max_page_pixels() -> int:
    raw = (os.getenv("IMDU_MAX_PAGE_PIXELS") or "").strip()
    if not raw:
        return 40_000_000
    if not raw.isdigit() or int(raw) < 1:
        raise ConfigError(f"Environment variable IMDU_MAX_PAGE_PIXELS={raw!r} must be a positive integer.")
    return int(raw)

# ── Embedding model ──────────────────────────────────────────────────────────
# Not configurable on purpose: changing it changes retrieval behaviour.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class ConfigError(RuntimeError):
    """Raised at startup when required configuration is missing or invalid."""


MAX_PAGE_PIXELS = _max_page_pixels()


def get_gemini_api_key() -> str:
    key = (os.getenv("GeminiAPIKey") or "").strip()
    if not key:
        raise ConfigError(
            "Missing required environment variable 'GeminiAPIKey'. "
            "Locally, add it to the .env file in the project root (see .env.example). "
            "On a host, set it as a secret / environment variable. Never commit it."
        )
    return key


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_layout_model(path: Path = None) -> Path:
    """
    Make sure the layout weights exist and match the expected checksum.
    Raises ConfigError with instructions otherwise.
    """
    path = Path(path or LAYOUT_MODEL_PATH)
    if not path.is_file():
        raise ConfigError(
            f"DocLayout-YOLO weights not found at '{path}'. "
            "Run `python scripts/fetch_models.py` from the backend/ directory "
            "(or set IMDU_LAYOUT_MODEL_PATH to an existing file)."
        )
    if LAYOUT_MODEL_SHA256 == "skip":
        print(f"[config] WARNING: checksum verification disabled for {path}")
        return path
    actual = sha256_of(path)
    if actual != LAYOUT_MODEL_SHA256:
        raise ConfigError(
            f"DocLayout-YOLO weights at '{path}' failed SHA-256 verification "
            f"(expected {LAYOUT_MODEL_SHA256}, got {actual}). The file is corrupt or "
            "a different model. Delete it and run `python scripts/fetch_models.py`, "
            "or set IMDU_LAYOUT_MODEL_SHA256 to the checksum of your own weights."
        )
    return path
