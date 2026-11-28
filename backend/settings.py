"""
settings.py
-----------
Server settings, read once from environment variables at startup (a local
`.env` file is loaded if present; real environment variables always win).
Invalid values stop the server with a clear message. See .env.example.
"""

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class SettingsError(RuntimeError):
    pass


def _number(name: str, default: float, cast=float, minimum: float = 0) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return cast(default)
    try:
        value = cast(raw)
    except ValueError:
        raise SettingsError(f"Environment variable {name}={raw!r} is not a valid {cast.__name__}.")
    if value < minimum:
        raise SettingsError(f"Environment variable {name}={raw!r} must be >= {minimum}.")
    return value


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise SettingsError(f"Environment variable {name}={raw!r} must be true or false.")


# ── CORS ─────────────────────────────────────────────────────────────────────
# Comma-separated list of origins allowed to call the API from a browser, e.g.
#   IMDU_CORS_ORIGINS=https://imdu.example.com,https://imdu.vercel.app
# Unset: only http://localhost / http://127.0.0.1 (any port) — enough for local
# development, and no cross-origin access in production. The bundled frontend
# is served by this same server, so it never needs CORS.
# "*" allows every origin (not recommended for a public deployment).
CORS_ORIGINS = [o.strip().rstrip("/") for o in os.getenv("IMDU_CORS_ORIGINS", "").split(",") if o.strip()]
CORS_LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"

# ── Upload limits ────────────────────────────────────────────────────────────
MAX_UPLOAD_MB = _number("IMDU_MAX_UPLOAD_MB", 25, float, minimum=0.001)
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
# Any PDF (digital or scanned)
MAX_PDF_PAGES = _number("IMDU_MAX_PDF_PAGES", 100, int, minimum=1)
# Scanned PDFs go through layout detection + OCR (minutes per page on CPU)
MAX_OCR_PAGES = _number("IMDU_MAX_OCR_PAGES", 10, int, minimum=1)

# Extension → accepted Content-Type values. Browsers and curl send
# application/octet-stream when they do not know the type; the file's
# leading bytes are checked separately in main.py.
ALLOWED_TYPES = {
    ".pdf":  {"application/pdf"},
    ".png":  {"image/png"},
    ".jpg":  {"image/jpeg", "image/pjpeg"},
    ".jpeg": {"image/jpeg", "image/pjpeg"},
    ".tiff": {"image/tiff"},
    ".bmp":  {"image/bmp", "image/x-bmp", "image/x-ms-bmp"},
    ".webp": {"image/webp"},
}
GENERIC_CONTENT_TYPES = {"application/octet-stream", ""}

# ── Document sessions (in memory) ────────────────────────────────────────────
# Documents not accessed for this long are deleted (fractions allowed).
DOCUMENT_TTL_MINUTES = _number("IMDU_DOCUMENT_TTL_MINUTES", 60, float, minimum=0.01)
# Hard cap on documents kept in memory; the least recently used finished
# document is evicted first.
MAX_DOCUMENTS = _number("IMDU_MAX_DOCUMENTS", 20, int, minimum=1)
CLEANUP_INTERVAL_SECONDS = _number("IMDU_CLEANUP_INTERVAL_SECONDS", 60, float, minimum=1)
# Requests without a document_id fall back to the most recent upload. OFF by
# default: with it on, anyone could query the last document someone else
# uploaded. Enable only for local single-user use (IMDU_LATEST_DOCUMENT_FALLBACK=true in .env).
LATEST_DOCUMENT_FALLBACK = _flag("IMDU_LATEST_DOCUMENT_FALLBACK", False)

# ── Background jobs ──────────────────────────────────────────────────────────
# One OCR job runs at a time; this many more may wait. Beyond that, uploads
# get HTTP 503 (busy). Digital PDFs use their own single worker and limit.
MAX_QUEUED_JOBS = _number("IMDU_MAX_QUEUED_JOBS", 2, int, minimum=0)

# OCR helper process. A scanned document may take this long per page before
# its job is stopped (and the helper restarted). Measured ~2–3 min per page on
# a desktop CPU; slower hosts need more.
OCR_PAGE_TIMEOUT_SECONDS = _number("IMDU_OCR_PAGE_TIMEOUT_SECONDS", 600, float, minimum=1)
# Time allowed for the helper to load its models (at startup and after a restart).
WORKER_START_TIMEOUT_SECONDS = _number("IMDU_WORKER_START_TIMEOUT_SECONDS", 600, float, minimum=1)

# Request bodies: /upload may carry up to MAX_UPLOAD_BYTES plus this much
# multipart overhead; every other endpoint at most NON_UPLOAD_MAX_BODY_BYTES.
# Enforced while the body is being received, so oversized requests are cut off
# early instead of being buffered first.
UPLOAD_ENVELOPE_BYTES = 64 * 1024
NON_UPLOAD_MAX_BODY_BYTES = 1024 * 1024

# Temporary upload files live here and are deleted after processing.
UPLOAD_DIR = Path(os.getenv("IMDU_UPLOAD_DIR") or Path(tempfile.gettempdir()) / "imdu_uploads")
