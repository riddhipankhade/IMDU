"""
main.py
-------
FastAPI backend for IMDU (Intelligent Multilingual Document Understanding).

Endpoints:
    POST /upload          Upload a PDF or image → returns a document_id at once;
                          processing runs in the background
    GET  /document/status Processing status of a document (?document_id=...)
    POST /ask             Ask a question about a processed document
    GET  /limits          Upload limits, for the frontend
    GET  /health          Health check

Document state is TEMPORARY and IN MEMORY (see documents.py): a restart erases
all documents, and the server must run as exactly ONE process (no
`--workers N`, no multiple replicas), or documents and jobs will not be found.
Scanned documents are processed in one helper child process that this server
starts and owns (see pipeline_worker.py); it holds no document state.

Run with:
    uvicorn main:app --reload --port 8000
"""

import asyncio
import json
import logging
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # model-hub request noise
logger = logging.getLogger("imdu")

try:
    import settings
    from pipeline.config import MAX_PAGE_PIXELS, verify_layout_model
    from pipeline.ingest import DocumentReadError, PageTooLargeError, check_page_sizes, count_pages
    from pipeline.orchestrator import is_digital_pdf, process_document
    from pipeline.rag import ask_document, build_document_index, get_embedding_model
    from pipeline_worker import (
        PipelineWorker, WorkerCrashed, WorkerStartError, WorkerTimeout,
    )

    # Fail fast here, with a clear message, rather than inside the worker.
    verify_layout_model()
except Exception as exc:
    # Make configuration problems readable instead of a deep import traceback.
    if type(exc).__name__ in ("ConfigError", "SettingsError"):
        raise SystemExit(f"\n[IMDU] Startup failed: {exc}\n")
    raise

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from documents import (
    ERROR, PROCESSING, QUEUED, READY,
    Busy, Document, DocumentStore, JobLane, StoreFull,
)

# ── Documents + background jobs ──────────────────────────────────────────────

store = DocumentStore(
    ttl_seconds=settings.DOCUMENT_TTL_MINUTES * 60,
    max_documents=settings.MAX_DOCUMENTS,
)
# OCR (layout + PaddleOCR) is the memory-heavy path: one job at a time, run in
# a child process. Digital PDFs are cheap: processed in a thread of this
# process, with their own lane so they don't wait behind OCR.
worker = PipelineWorker(start_timeout=settings.WORKER_START_TIMEOUT_SECONDS)
lanes = {
    "ocr": JobLane("ocr", settings.MAX_QUEUED_JOBS),
    "digital": JobLane("digital", settings.MAX_QUEUED_JOBS),
}

UPLOAD_PREFIX = "imdu_"


def _remove_file(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        logger.exception("Could not delete temporary file %s", path)


def _public_error(exc: Exception) -> str:
    """A useful message for the user, without internals, paths or secrets."""
    if isinstance(exc, (DocumentReadError, PageTooLargeError,
                        WorkerCrashed, WorkerTimeout, WorkerStartError)):
        return str(exc)  # written to be shown to users
    if isinstance(exc, MemoryError):
        return "The server ran out of memory processing this document. Try a smaller file or fewer pages."
    return "Document processing failed due to an internal error. Please try again or use a different file."


def _run_job(doc_id: str, path: str, kind: str, pages: int) -> None:
    """Runs on a JobLane worker thread, never on the event loop."""
    started = time.time()
    store.update(doc_id, status=PROCESSING, progress="Starting")

    def report(msg: str) -> None:
        store.update(doc_id, progress=msg)

    try:
        if kind == "ocr":
            # Child process; blocks this thread only. Killed if it overruns.
            result = worker.run(doc_id, path,
                                timeout=settings.OCR_PAGE_TIMEOUT_SECONDS * max(pages, 1),
                                on_progress=report)
        else:
            result = process_document(path, on_progress=report)
        store.update(doc_id, progress="Building search index")
        embeddings, index = build_document_index(result["chunks"])
        # One atomic update: readers never see READY without chunks + index.
        store.update(
            doc_id,
            status=READY,
            progress=None,
            document_type=result["document_type"],
            metadata=result["metadata"],
            text=result["text"],
            chunks=result["chunks"],
            embeddings=embeddings,
            index=index,
        )
        logger.info("Document %s ready: %d chunks in %.1f s",
                    doc_id, len(result["chunks"]), time.time() - started)
    except Exception as exc:
        logger.exception("Document %s failed after %.1f s", doc_id, time.time() - started)
        store.update(doc_id, status=ERROR, progress=None, error=_public_error(exc))
    finally:
        _remove_file(path)


def _cleanup_loop(stop: threading.Event) -> None:
    while not stop.wait(settings.CLEANUP_INTERVAL_SECONDS):
        try:
            store.cleanup()
        except Exception:
            logger.exception("Document cleanup failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Remove upload files left behind by a previous run that was killed.
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for stale in settings.UPLOAD_DIR.glob(f"{UPLOAD_PREFIX}*"):
        _remove_file(str(stale))

    # Load models before accepting requests: embeddings here, layout + OCR in
    # the worker process. Nothing is downloaded or loaded per request.
    await asyncio.to_thread(get_embedding_model)
    await asyncio.to_thread(worker.start)

    stop = threading.Event()
    threading.Thread(target=_cleanup_loop, args=(stop,), name="imdu-cleanup", daemon=True).start()
    logger.info(
        "IMDU ready: max upload %g MB, max PDF pages %d (OCR %d), max page %g MP, "
        "OCR timeout %g s/page, document TTL %g min, max documents %d, queued jobs per lane %d, "
        "latest-document fallback %s, CORS %s",
        settings.MAX_UPLOAD_MB, settings.MAX_PDF_PAGES, settings.MAX_OCR_PAGES, MAX_PAGE_PIXELS / 1e6,
        settings.OCR_PAGE_TIMEOUT_SECONDS,
        settings.DOCUMENT_TTL_MINUTES, settings.MAX_DOCUMENTS, settings.MAX_QUEUED_JOBS,
        "on" if settings.LATEST_DOCUMENT_FALLBACK else "off",
        settings.CORS_ORIGINS or "localhost only",
    )
    yield
    stop.set()
    worker.shutdown()  # kills the OCR child; does not wait for a running job


# ── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="IMDU API",
    description="Intelligent Multilingual Document Understanding",
    version="1.1.0",
    lifespan=lifespan,
)

class _BodyTooLarge(Exception):
    pass


async def _send_413(send, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send({
        "type": "http.response.start",
        "status": 413,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"connection", b"close"),  # the rest of the body is never read
        ],
    })
    await send({"type": "http.response.body", "body": body})


class BodySizeLimitMiddleware:
    """
    Enforces request-body size limits WHILE the body is being received
    (pure ASGI, so it also covers chunked uploads without Content-Length).
    As soon as the limit is passed, reading stops, the partial upload is
    discarded and the client gets 413; nothing larger is ever spooled to disk.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if scope["method"] == "POST" and scope["path"] == "/upload":
            limit = settings.MAX_UPLOAD_BYTES + settings.UPLOAD_ENVELOPE_BYTES
            detail = _too_large_message()
        else:
            limit = settings.NON_UPLOAD_MAX_BODY_BYTES
            detail = "Request body is too large."

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                if value.isdigit() and int(value) > limit:
                    await _send_413(send, detail)
                    return
                break

        received = 0
        exceeded = False
        response_started = False

        async def limited_receive():
            nonlocal received, exceeded
            if exceeded:
                raise _BodyTooLarge()
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    logger.warning("Rejected request body for %s after %d bytes (limit %d)",
                                   scope["path"], received, limit)
                    raise _BodyTooLarge()
            return message

        async def guarded_send(message):
            nonlocal response_started
            if exceeded:
                return  # replace the app's own error response with our 413
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not exceeded:
                raise
        if exceeded and not response_started:
            await _send_413(send, detail)


app.add_middleware(BodySizeLimitMiddleware)


# CORS is only needed when the frontend is hosted on a different origin than
# this API. Configure with IMDU_CORS_ORIGINS (see settings.py). Added last so it
# wraps everything, including the 413 responses above.
_cors = dict(allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
if settings.CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS, **_cors)
else:
    app.add_middleware(CORSMiddleware, allow_origin_regex=settings.CORS_LOCAL_ORIGIN_REGEX, **_cors)


# Serve the frontend from /frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ── Request/Response models ───────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    document_id: Optional[str] = None

class StatusResponse(BaseModel):
    status: str                     # idle | queued | processing | ready | error
    document_type: Optional[str]
    metadata: dict
    filename: Optional[str]
    chunk_count: int
    error: Optional[str]
    document_id: Optional[str] = None
    progress: Optional[str] = None

class AnswerResponse(BaseModel):
    answer: str
    source_chunks: list

# ── Helpers ──────────────────────────────────────────────────────────────────

def _too_large_message() -> str:
    return f"File is too large. The maximum upload size is {settings.MAX_UPLOAD_MB:g} MB."


_IMAGE_SIGNATURES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*", b"BM")


def _content_matches(suffix: str, head: bytes) -> bool:
    """Check the file's leading bytes, not just its name."""
    if suffix == ".pdf":
        return b"%PDF-" in head[:1024]
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return True
    return head.startswith(_IMAGE_SIGNATURES)


_DOC_ID_CHARS = set("0123456789abcdef")


def _resolve_document(document_id: Optional[str]) -> Optional[Document]:
    """Find the requested document, or the latest one if allowed. None = nothing uploaded."""
    if document_id:
        if len(document_id) != 32 or not set(document_id) <= _DOC_ID_CHARS:
            raise HTTPException(status_code=400, detail="Invalid document_id.")
        doc = store.get(document_id)
        if doc is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found. It may have expired or the server restarted; please upload it again.",
            )
        return doc
    if not settings.LATEST_DOCUMENT_FALLBACK:
        raise HTTPException(status_code=400, detail="document_id is required.")
    latest = store.latest_id()
    return store.get(latest) if latest else None

# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def serve_frontend():
    """Serve the HTML frontend when visiting the root URL."""
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "IMDU API is running. Use /docs for API documentation."}


@app.get("/config.js", include_in_schema=False)
def serve_frontend_config():
    """Frontend runtime config (API base URL). Empty base = same origin."""
    path = FRONTEND_DIR / "config.js"
    if path.exists():
        return FileResponse(str(path), media_type="application/javascript")
    raise HTTPException(status_code=404)


@app.get("/limits")
def get_limits():
    return {
        "max_upload_mb": settings.MAX_UPLOAD_MB,
        "max_pdf_pages": settings.MAX_PDF_PAGES,
        "max_ocr_pages": settings.MAX_OCR_PAGES,
        "max_page_pixels": MAX_PAGE_PIXELS,
        "allowed_extensions": sorted(settings.ALLOWED_TYPES),
    }


@app.get("/document/status", response_model=StatusResponse)
def get_status(document_id: Optional[str] = Query(None)):
    doc = _resolve_document(document_id)
    if doc is None:
        return StatusResponse(status="idle", document_type=None, metadata={},
                              filename=None, chunk_count=0, error=None)
    return StatusResponse(
        status=doc.status,
        document_type=doc.document_type,
        metadata=doc.metadata,
        filename=doc.filename,
        chunk_count=len(doc.chunks),
        error=doc.error,
        document_id=doc.id,
        progress=doc.progress,
    )


@app.post("/upload", status_code=202)
def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF or image file.

    The file is validated, saved to a temporary file and queued for processing
    (text extraction, or layout detection + OCR). Returns immediately with a
    document_id; poll GET /document/status?document_id=... until status is
    "ready" (or "error"), then ask questions with POST /ask.

    Declared as a plain `def` so FastAPI runs it in a thread pool: copying and
    inspecting the file never blocks the event loop.
    """
    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="The upload has no filename.")

    suffix = Path(filename).suffix.lower()
    if suffix not in settings.ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix or filename}'. Allowed: {', '.join(sorted(settings.ALLOWED_TYPES))}",
        )

    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in settings.ALLOWED_TYPES[suffix] | settings.GENERIC_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Content type '{content_type}' does not match a {suffix} file.",
        )

    if file.size is not None and file.size > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=_too_large_message())

    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=UPLOAD_PREFIX, suffix=suffix, dir=settings.UPLOAD_DIR)
    handed_off = False
    try:
        # Copy with a running size check (covers uploads without Content-Length)
        size = 0
        head = b""
        with os.fdopen(fd, "wb") as out:
            while True:
                block = file.file.read(1024 * 1024)
                if not block:
                    break
                if not head:
                    head = block[:1024]
                size += len(block)
                if size > settings.MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=_too_large_message())
                out.write(block)

        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        if not _content_matches(suffix, head):
            raise HTTPException(
                status_code=415,
                detail=f"The file content is not a valid {suffix} file.",
            )

        # Page count first (cheap), BEFORE any page is scanned for a text layer
        if suffix == ".pdf":
            try:
                pages = count_pages(tmp_path)
            except Exception:
                raise HTTPException(status_code=400, detail="The PDF could not be opened. It may be corrupt or password-protected.")
            if pages == 0:
                raise HTTPException(status_code=400, detail="The PDF has no pages.")
            if pages > settings.MAX_PDF_PAGES:
                raise HTTPException(
                    status_code=413,
                    detail=f"The PDF has {pages} pages. The maximum is {settings.MAX_PDF_PAGES}.",
                )
            # Choose the pipeline: scans at most MAX_PDF_PAGES pages
            try:
                digital = is_digital_pdf(tmp_path)
            except Exception:
                raise HTTPException(status_code=400, detail="The PDF could not be opened. It may be corrupt or password-protected.")
            if not digital and pages > settings.MAX_OCR_PAGES:
                raise HTTPException(
                    status_code=413,
                    detail=(f"This PDF is scanned (no text layer) and has {pages} pages. "
                            f"Scanned documents are limited to {settings.MAX_OCR_PAGES} pages."),
                )
        else:
            pages, digital = 1, False

        # Pages that will be rendered/decoded for OCR must fit the pixel limit
        # (reads only page sizes / the image header).
        if not digital:
            try:
                check_page_sizes(tmp_path)
            except PageTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc))
            except DocumentReadError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception:
                raise HTTPException(status_code=400, detail="The file could not be opened. It may be corrupt.")

        # Reserve a queue slot FIRST: a rejected upload must not evict or add
        # any document.
        kind = "digital" if digital else "ocr"
        lane = lanes[kind]
        try:
            ahead = lane.reserve()
        except Busy:
            raise HTTPException(
                status_code=503,
                detail="The server is busy processing other documents. Please try again in a few minutes.",
                headers={"Retry-After": "60"},
            )
        try:
            doc = Document(id=store.new_id(), filename=filename, kind=kind, pages=pages)
            try:
                # May evict older finished documents; raises without evicting if it cannot fit.
                store.add(doc)
            except StoreFull:
                raise HTTPException(
                    status_code=503,
                    detail="The server is busy with other documents. Please try again in a few minutes.",
                    headers={"Retry-After": "60"},
                )
            lane.put(lambda: _run_job(doc.id, tmp_path, kind, pages))
        except BaseException:
            lane.release()
            raise
        handed_off = True  # the job now owns (and deletes) tmp_path

        logger.info("Accepted document %s (%s, %d page(s), %d bytes); %d job(s) ahead",
                    doc.id, kind, pages, size, ahead)
        current = store.get(doc.id, touch=False)
        return {
            "document_id": doc.id,
            "status": current.status if current else QUEUED,
            "filename": filename,
            "pages": pages,
            "processing_path": kind,
            "jobs_ahead": ahead,
        }
    finally:
        if not handed_off:
            _remove_file(tmp_path)


@app.post("/ask", response_model=AnswerResponse)
def ask_question(body: QuestionRequest):
    """
    Ask a question about a processed document.

    Send the document_id returned by /upload. Without one, the most recently
    uploaded document is used (if IMDU_LATEST_DOCUMENT_FALLBACK is on).
    """
    doc = _resolve_document(body.document_id)
    if doc is None:
        raise HTTPException(
            status_code=400,
            detail="No document loaded. Please upload a document first."
        )

    if doc.status in (QUEUED, PROCESSING):
        raise HTTPException(status_code=409, detail="The document is still being processed. Please wait.")
    if doc.status == ERROR:
        raise HTTPException(status_code=409, detail=f"This document could not be processed. {doc.error}")

    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask_document(body.question, doc.chunks, index=doc.index)
        return AnswerResponse(
            answer=result["answer"],
            source_chunks=result["source_chunks"],
        )
    except Exception as exc:
        logger.exception("Answer generation failed for document %s", doc.id)
        if type(exc).__name__ in ("ResourceExhausted", "TooManyRequests"):  # Gemini HTTP 429
            raise HTTPException(
                status_code=503,
                detail="The AI service's usage limit has been reached. Please try again later.",
                headers={"Retry-After": "60"},
            )
        raise HTTPException(
            status_code=502,
            detail="Answer generation failed: the language model request did not succeed. Please try again.",
        )
