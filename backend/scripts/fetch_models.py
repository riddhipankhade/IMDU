"""
fetch_models.py
---------------
Download / pre-cache every model IMDU needs, so nothing is downloaded while the
server handles requests. Run once per environment (and in the Docker build):

    cd backend
    python scripts/fetch_models.py            # layout weights + OCR + embeddings
    python scripts/fetch_models.py --layout-only

1. DocLayout-YOLO weights → IMDU_LAYOUT_MODEL_PATH
   (default pipeline/models/layout/doclayout_yolo.pt), downloaded from a pinned
   Hugging Face revision and verified against IMDU_LAYOUT_MODEL_SHA256.
   An existing valid file is left alone; an existing INVALID file is an error
   (use --force to replace it).
2. PaddleOCR models → PaddleX cache (PADDLE_PDX_CACHE_HOME, default ~/.paddlex)
3. Sentence-Transformers embedding model → Hugging Face cache (HF_HOME)

Steps 2 and 3 load the models exactly as the server does, which downloads them
into their caches. Does not need the Gemini API key.
"""

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from pipeline.config import (  # noqa: E402
    EMBEDDING_MODEL_NAME,
    LAYOUT_MODEL_PATH,
    LAYOUT_MODEL_SHA256,
    LAYOUT_MODEL_URL,
    ConfigError,
    sha256_of,
    verify_layout_model,
)


def fetch_layout_model(force: bool) -> None:
    path = LAYOUT_MODEL_PATH
    if path.is_file() and not force:
        verify_layout_model(path)  # raises with instructions if invalid
        print(f"[layout] OK, already present and verified: {path}")
        return
    if LAYOUT_MODEL_SHA256 == "skip":
        raise ConfigError("Refusing to download without a checksum: IMDU_LAYOUT_MODEL_SHA256=skip.")

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[layout] Downloading {LAYOUT_MODEL_URL}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        h = hashlib.sha256()
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(LAYOUT_MODEL_URL, timeout=60) as resp:
            while True:
                block = resp.read(1024 * 1024)
                if not block:
                    break
                h.update(block)
                out.write(block)
        if h.hexdigest() != LAYOUT_MODEL_SHA256:
            raise ConfigError(
                f"Downloaded layout weights failed SHA-256 verification "
                f"(expected {LAYOUT_MODEL_SHA256}, got {h.hexdigest()}). Nothing was installed."
            )
        os.replace(tmp, path)  # atomic: never leaves a half-written model behind
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    assert sha256_of(path) == LAYOUT_MODEL_SHA256
    print(f"[layout] OK, downloaded and verified: {path}")


def warm_ocr_models() -> None:
    print("[ocr] Loading PaddleOCR (downloads models into the PaddleX cache if missing)")
    import pipeline.ocr  # noqa: F401  — constructs PaddleOCR with the server's settings
    print("[ocr] OK")


def warm_embedding_model() -> None:
    print(f"[embeddings] Loading {EMBEDDING_MODEL_NAME} (downloads into the Hugging Face cache if missing)")
    from sentence_transformers import SentenceTransformer
    SentenceTransformer(EMBEDDING_MODEL_NAME)
    print("[embeddings] OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout-only", action="store_true", help="only fetch the DocLayout-YOLO weights")
    parser.add_argument("--force", action="store_true", help="re-download the layout weights even if present")
    args = parser.parse_args()
    try:
        fetch_layout_model(args.force)
        if not args.layout_only:
            warm_ocr_models()
            warm_embedding_model()
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("All models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
