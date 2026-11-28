"""
Focused tests for the reliability / security fixes (no OCR models, no Gemini calls).

Imports the FastAPI app (loads the embedding library and verifies the layout
weights' checksum) but never starts the OCR worker process.

Run from backend/:
    python -m unittest tests.test_reliability -v
"""

import asyncio
import os
import struct
import sys
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.environ.setdefault("GeminiAPIKey", "unit-test-dummy-key")  # never used for a request

import fitz  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
import settings  # noqa: E402
from documents import (  # noqa: E402
    ERROR, PROCESSING, READY, Busy, Document, DocumentStore, JobLane, StoreFull,
)
from pipeline import ingest  # noqa: E402


# ── fixtures ─────────────────────────────────────────────────────────────────

def png_header_only(width: int, height: int) -> bytes:
    """A PNG that declares width x height but has no pixel data (header-only check)."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


def pdf_bytes(pages: int, text: str = None, width: float = 595, height: float = 842) -> bytes:
    doc = fitz.open()
    for _ in range(pages):
        page = doc.new_page(width=width, height=height)
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


DIGITAL_PDF = pdf_bytes(1, "This is a digital PDF with a real text layer. " * 3)


def ready_doc(doc_id: str = None, chunks=1) -> Document:
    return Document(id=doc_id or DocumentStore.new_id(), filename="a.pdf", kind="digital",
                    pages=1, status=READY, chunks=[{"page": 1, "type": "t", "text": "x"}] * chunks,
                    index=object())


# ── document store ───────────────────────────────────────────────────────────

class DocumentStoreTests(unittest.TestCase):

    def test_expired_document_is_gone_before_cleanup_runs(self):
        store = DocumentStore(ttl_seconds=0.05, max_documents=5)
        doc = ready_doc()
        store.add(doc)
        self.assertIsNotNone(store.get(doc.id))
        time.sleep(0.1)
        self.assertIsNone(store.get(doc.id))          # no cleanup() call involved
        self.assertEqual(len(store), 0)                # and it was removed

    def test_access_within_ttl_keeps_document(self):
        store = DocumentStore(ttl_seconds=0.2, max_documents=5)
        doc = ready_doc()
        store.add(doc)
        for _ in range(4):
            time.sleep(0.1)
            self.assertIsNotNone(store.get(doc.id))

    def test_documents_in_progress_never_expire(self):
        store = DocumentStore(ttl_seconds=0.01, max_documents=5)
        doc = Document(id=store.new_id(), filename="s.png", kind="ocr", pages=1, status=PROCESSING)
        store.add(doc)
        time.sleep(0.05)
        self.assertIsNotNone(store.get(doc.id))

    def test_full_store_of_active_documents_rejects_without_evicting(self):
        store = DocumentStore(ttl_seconds=60, max_documents=2)
        active = [Document(id=store.new_id(), filename="x", kind="ocr", pages=1, status=PROCESSING)
                  for _ in range(2)]
        for d in active:
            store.add(d)
        with self.assertRaises(StoreFull):
            store.add(ready_doc())
        self.assertTrue(all(store.get(d.id) for d in active))

    def test_get_returns_snapshot_not_live_object(self):
        store = DocumentStore(ttl_seconds=60, max_documents=5)
        doc = Document(id=store.new_id(), filename="x", kind="ocr", pages=1, status=PROCESSING)
        store.add(doc)
        snap = store.get(doc.id)
        store.update(doc.id, status=READY, chunks=[1], index=object())
        self.assertEqual(snap.status, PROCESSING)      # earlier snapshot unchanged
        self.assertEqual(store.get(doc.id).status, READY)

    def test_concurrent_readers_never_see_partial_ready(self):
        store = DocumentStore(ttl_seconds=60, max_documents=5)
        doc = Document(id=store.new_id(), filename="x", kind="ocr", pages=1, status=PROCESSING)
        store.add(doc)
        stop = threading.Event()
        bad = []
        reads = [0]

        def writer():
            while not stop.is_set():
                store.update(doc.id, status=PROCESSING, chunks=[], index=None, embeddings=None)
                store.update(doc.id, status=READY, progress=None, chunks=[{"text": "x"}] * 3,
                             embeddings=object(), index=object())

        def reader():
            while not stop.is_set():
                d = store.get(doc.id)
                reads[0] += 1
                if d.status == READY and (not d.chunks or d.index is None or d.embeddings is None):
                    bad.append(d)

        threads = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(4)]
        for t in threads:
            t.start()
        time.sleep(1.5)
        stop.set()
        for t in threads:
            t.join()
        self.assertGreater(reads[0], 1000)
        self.assertEqual(bad, [], f"{len(bad)} partial READY snapshots out of {reads[0]} reads")


class JobLaneTests(unittest.TestCase):

    def test_reserve_release_accounting(self):
        lane = JobLane("t", max_waiting=1)
        release = threading.Event()
        lane.submit(release.wait)               # running
        time.sleep(0.05)
        self.assertEqual(lane.reserve(), 1)     # one waiting slot taken
        with self.assertRaises(Busy):
            lane.reserve()
        lane.release()                          # give it back
        self.assertEqual(lane.reserve(), 1)     # available again
        lane.release()
        release.set()


# ── API ──────────────────────────────────────────────────────────────────────

class ApiTests(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(main.app)      # no `with`: lifespan (OCR worker) not started
        self.store = DocumentStore(ttl_seconds=60, max_documents=5)
        self.lanes = {"ocr": JobLane("ocr-test", 1), "digital": JobLane("digital-test", 1)}
        self.jobs = []
        patches = [
            mock.patch.object(main, "store", self.store),
            mock.patch.object(main, "lanes", self.lanes),
            # record jobs instead of running the real pipeline
            mock.patch.object(main, "_run_job", lambda *a: self.jobs.append(a)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def upload(self, name, data, ctype=None):
        return self.client.post("/upload", files={"file": (name, data, ctype or "application/octet-stream")})

    def test_latest_document_fallback_off_by_default(self):
        if "IMDU_LATEST_DOCUMENT_FALLBACK" in os.environ:
            self.skipTest("IMDU_LATEST_DOCUMENT_FALLBACK is set in the environment")
        self.assertFalse(settings.LATEST_DOCUMENT_FALLBACK)
        self.store.add(ready_doc())
        r = self.client.get("/document/status")
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/ask", json={"question": "hi"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["detail"], "document_id is required.")

    def test_queue_full_rejection_does_not_evict_existing_document(self):
        self.store.max_documents = 1
        existing = ready_doc()
        self.store.add(existing)
        lane = JobLane("full", max_waiting=0)
        release = threading.Event()
        lane.submit(release.wait)                 # lane busy, no waiting slots
        time.sleep(0.05)
        self.lanes["digital"] = lane
        try:
            r = self.upload("paper.pdf", DIGITAL_PDF, "application/pdf")
            self.assertEqual(r.status_code, 503, r.text)
            self.assertIsNotNone(self.store.get(existing.id), "existing document was evicted")
            self.assertEqual(len(self.store), 1)
        finally:
            release.set()

    def test_store_full_rejection_releases_queue_slot(self):
        self.store.max_documents = 1
        self.store.add(Document(id=DocumentStore.new_id(), filename="x", kind="ocr", pages=1, status=PROCESSING))
        r = self.upload("paper.pdf", DIGITAL_PDF, "application/pdf")
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(self.lanes["digital"].reserve(), 0)  # slot was given back

    def test_accepted_upload_queues_job(self):
        r = self.upload("paper.pdf", DIGITAL_PDF, "application/pdf")
        self.assertEqual(r.status_code, 202, r.text)
        self.assertEqual(r.json()["processing_path"], "digital")
        time.sleep(0.2)
        self.assertEqual(len(self.jobs), 1)

    def test_page_limit_checked_before_text_layer_scan(self):
        big = pdf_bytes(5000)
        with mock.patch.object(main, "is_digital_pdf") as scan:
            t = time.time()
            r = self.upload("huge.pdf", big, "application/pdf")
            elapsed = time.time() - t
        self.assertEqual(r.status_code, 413, r.text)
        self.assertIn("5000 pages", r.json()["detail"])
        scan.assert_not_called()
        self.assertLess(elapsed, 10)

    def test_huge_image_dimensions_rejected(self):
        for w, h in ((10_000, 10_000), (20_000, 20_000)):   # 100 MP; 400 MP (> PIL bomb limit)
            with self.subTest(size=(w, h)):
                r = self.upload("big.png", png_header_only(w, h), "image/png")
                self.assertEqual(r.status_code, 413, r.text)
                self.assertIn("megapixels", r.json()["detail"])
        self.assertEqual(self.jobs, [])

    def test_huge_scanned_pdf_page_rejected(self):
        r = self.upload("poster.pdf", pdf_bytes(1, width=14_400, height=14_400), "application/pdf")
        self.assertEqual(r.status_code, 413, r.text)
        self.assertIn("Page 1 is too large", r.json()["detail"])

    def test_normal_sized_image_accepted(self):
        r = self.upload("ok.png", png_header_only(2000, 3000), "image/png")
        self.assertEqual(r.status_code, 202, r.text)

    def test_expired_document_returns_404_before_cleanup(self):
        self.store.ttl_seconds = 0.05
        doc = ready_doc()
        self.store.add(doc)
        self.assertEqual(self.client.get("/document/status", params={"document_id": doc.id}).status_code, 200)
        time.sleep(0.1)
        r = self.client.get("/document/status", params={"document_id": doc.id})
        self.assertEqual(r.status_code, 404)
        r = self.client.post("/ask", json={"question": "q", "document_id": doc.id})
        self.assertEqual(r.status_code, 404)

    def test_ask_and_status_never_see_partial_ready_document(self):
        doc = Document(id=DocumentStore.new_id(), filename="x", kind="ocr", pages=1, status=PROCESSING)
        self.store.add(doc)
        problems = []

        def fake_ask(question, chunks, index=None):
            if not chunks or index is None:
                problems.append("ask got READY document without chunks/index")
            return {"answer": "ok", "source_chunks": []}

        stop = threading.Event()

        def writer():
            while not stop.is_set():
                self.store.update(doc.id, status=PROCESSING, chunks=[], index=None)
                self.store.update(doc.id, status=READY, chunks=[{"page": 1, "type": "t", "text": "x"}],
                                  index=object())
                time.sleep(0.0005)  # let request threads run

        with mock.patch.object(main, "ask_document", fake_ask):
            t = threading.Thread(target=writer)
            t.start()
            try:
                codes = set()
                for _ in range(150):
                    s = self.client.get("/document/status", params={"document_id": doc.id}).json()
                    if s["status"] == "ready" and s["chunk_count"] == 0:
                        problems.append("status READY with 0 chunks")
                    r = self.client.post("/ask", json={"question": "q", "document_id": doc.id})
                    codes.add(r.status_code)
            finally:
                stop.set()
                t.join()
        self.assertEqual(problems, [])
        self.assertTrue(codes <= {200, 409}, codes)


# ── body size limit (ASGI level) ─────────────────────────────────────────────

class BodySizeLimitTests(unittest.TestCase):

    def run_middleware(self, path, chunks, headers=()):
        """Drive the middleware with a body delivered in chunks; return (status, chunks pulled)."""
        pulled = [0]
        sent = []

        async def receive():
            i = pulled[0]
            pulled[0] += 1
            if i >= len(chunks):
                return {"type": "http.disconnect"}
            return {"type": "http.request", "body": chunks[i], "more_body": i < len(chunks) - 1}

        async def send(message):
            sent.append(message)

        async def app(scope, receive, send):  # reads the whole body, like a form parser
            while True:
                m = await receive()
                if m["type"] != "http.request" or not m.get("more_body"):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        scope = {"type": "http", "method": "POST", "path": path, "headers": list(headers)}
        asyncio.run(main.BodySizeLimitMiddleware(app)(scope, receive, send))
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        return status, pulled[0]

    def test_chunked_upload_cut_off_at_limit(self):
        mib = b"x" * (1024 * 1024)
        with mock.patch.object(settings, "MAX_UPLOAD_BYTES", 5 * 1024 * 1024):
            status, pulled = self.run_middleware("/upload", [mib] * 200)   # 200 MiB offered
        self.assertEqual(status, 413)
        self.assertLessEqual(pulled, 6)        # stopped right after passing 5 MiB (+64 KiB)

    def test_upload_within_limit_passes(self):
        with mock.patch.object(settings, "MAX_UPLOAD_BYTES", 5 * 1024 * 1024):
            status, _ = self.run_middleware("/upload", [b"x" * 1024 * 1024] * 4)
        self.assertEqual(status, 200)

    def test_declared_content_length_rejected_without_reading(self):
        status, pulled = self.run_middleware(
            "/upload", [b"x"], headers=[(b"content-length", str(10 ** 10).encode())])
        self.assertEqual(status, 413)
        self.assertEqual(pulled, 0)

    def test_other_endpoints_limited_to_1_mib(self):
        status, _ = self.run_middleware("/ask", [b"x" * 600_000] * 4)
        self.assertEqual(status, 413)

    def test_full_app_returns_413_not_400_for_oversized_multipart(self):
        client = TestClient(main.app)
        with mock.patch.object(settings, "MAX_UPLOAD_BYTES", 1024 * 1024):
            body = b"%PDF-1.4\n" + b"0" * (3 * 1024 * 1024)

            def gen():  # streamed → no Content-Length header
                yield b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.pdf\"\r\n"
                yield b"Content-Type: application/pdf\r\n\r\n"
                for i in range(0, len(body), 65536):
                    yield body[i:i + 65536]
                yield b"\r\n--b--\r\n"

            r = client.post("/upload", content=gen(),
                            headers={"Content-Type": "multipart/form-data; boundary=b"})
        self.assertEqual(r.status_code, 413, r.text)


# ── ingest pixel guard (inside the OCR worker) ───────────────────────────────

class IngestPixelGuardTests(unittest.TestCase):

    def test_iter_pages_refuses_huge_pdf_page_without_rendering(self):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(pdf_bytes(1, width=14_400, height=14_400))
        try:
            t = time.time()
            with self.assertRaises(ingest.PageTooLargeError):
                next(ingest.iter_document_pages(f.name))
            self.assertLess(time.time() - t, 2)   # rendering 1.6 GP would take far longer
        finally:
            os.unlink(f.name)

    def test_iter_pages_refuses_huge_image_without_decoding(self):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(png_header_only(10_000, 10_000))
        try:
            with self.assertRaises(ingest.PageTooLargeError):
                next(ingest.iter_document_pages(f.name))
        finally:
            os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
