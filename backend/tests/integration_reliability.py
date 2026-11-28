"""
Integration tests against a REAL server with the real OCR worker and models.
Slow (about 10–15 minutes on a desktop CPU). Gemini answers depend on your API
quota; a quota error is reported as SKIP, not as a failure.

Run from backend/ with the project's virtualenv:
    python tests/integration_reliability.py            # everything
    python tests/integration_reliability.py chunked    # only tests whose name contains "chunked"

Covers: early cut-off of chunked oversized uploads on a real socket, OCR job
timeout + fresh worker, graceful shutdown during OCR, no orphan after the
server is killed, failure cleanup, and the digital / scanned / image +
per-document Q&A regression paths.
"""

import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import fitz
import psutil
import requests
from PIL import Image

BACKEND = Path(__file__).resolve().parent.parent
TESTDATA = BACKEND / "pipeline" / "testpdfimages"
SCREENSHOT = TESTDATA / "Screenshot 2025-11-06 122031.png"   # ~150–180 s of OCR here
RESEARCH_PDF = TESTDATA / "Research paper.pdf"                 # digital, 43 pages
OCR_TIMEOUT_FOR_TEST = 90                                       # seconds per page (server B)

WORK = Path(tempfile.mkdtemp(prefix="imdu_it_"))
results = []


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check(name, ok, detail=""):
    results.append((name, "PASS" if ok else "FAIL", detail))
    log(f"{'PASS' if ok else 'FAIL'}: {name} {detail}")


def skip(name, detail):
    results.append((name, "SKIP", detail))
    log(f"SKIP: {name} {detail}")


# ── fixtures ─────────────────────────────────────────────────────────────────

def make_fixtures():
    img = Image.open(SCREENSHOT).convert("RGB")
    crop = img.crop((0, 0, img.width, img.height // 3))
    crop.save(WORK / "crop.png")
    doc = fitz.open()                                   # image-only (scanned) PDF
    page = doc.new_page(width=crop.width * 0.75, height=crop.height * 0.75)
    page.insert_image(page.rect, filename=str(WORK / "crop.png"))
    doc.save(WORK / "scanned.pdf")
    doc.close()
    img.crop((0, 0, img.width, 90)).save(WORK / "tiny.png")  # small, fast OCR job
    data = (WORK / "crop.png").read_bytes()
    (WORK / "truncated.png").write_bytes(data[: len(data) // 3])  # valid header, broken data


# ── server handle ────────────────────────────────────────────────────────────

class Server:
    def __init__(self, port, **env_extra):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.upload_dir = WORK / f"uploads_{port}"
        env = dict(os.environ, PYTHONUNBUFFERED="1", IMDU_UPLOAD_DIR=str(self.upload_dir),
                   **{k: str(v) for k, v in env_extra.items()})
        self.log_path = WORK / f"server_{port}.log"
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        kwargs = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                  else {"start_new_session": True})
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port)],
                                     cwd=BACKEND, env=env, stdout=self._log, stderr=subprocess.STDOUT, **kwargs)
        deadline = time.time() + 900
        while time.time() < deadline:
            try:
                if requests.get(self.base + "/health", timeout=2).ok:
                    log(f"server on :{port} ready (pid {self.server_pid()}, OCR child {self.child_pid()})")
                    return
            except requests.RequestException:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited during startup; see {self.log_path}")
            time.sleep(2)
        raise RuntimeError("server did not start")

    def _tree(self):
        try:
            root = psutil.Process(self.proc.pid)
            return [root] + root.children(recursive=True)
        except psutil.NoSuchProcess:
            return []

    def _cmd(self, p):
        try:
            return " ".join(p.cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return ""

    def server_pid(self):
        # On Windows a venv python.exe is a launcher with the real interpreter as its child.
        cands = [p for p in self._tree() if "uvicorn" in self._cmd(p)]
        return cands[-1].pid if cands else None

    def child_pid(self):
        for p in self._tree():
            if "multiprocessing" in self._cmd(p) or "spawn_main" in self._cmd(p):
                return p.pid
        return None

    def log_text(self):
        self._log.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def graceful_stop(self):
        if os.name == "nt":
            os.kill(self.proc.pid, signal.CTRL_BREAK_EVENT)   # uvicorn handles SIGBREAK
        else:
            os.kill(self.server_pid(), signal.SIGTERM)

    def force_stop(self):
        for p in reversed(self._tree()):
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        self._log.close()

    # API helpers
    def upload(self, path, name=None):
        with open(path, "rb") as f:
            return requests.post(self.base + "/upload", files={"file": (name or Path(path).name, f)}, timeout=120)

    def status(self, doc_id):
        return requests.get(self.base + "/document/status", params={"document_id": doc_id}, timeout=30)

    def wait(self, doc_id, timeout=900, until=("ready", "error")):
        deadline = time.time() + timeout
        while time.time() < deadline:
            st = self.status(doc_id).json()
            if st["status"] in until:
                return st
            time.sleep(1)
        raise TimeoutError(doc_id)

    def ask(self, doc_id, question):
        return requests.post(self.base + "/ask", json={"question": question, "document_id": doc_id}, timeout=180)


def gone(pid):
    # Not psutil.pid_exists(): on Windows it can stay True after the process exited.
    if pid is None:
        return True
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def wait_gone(pids, timeout):
    t = time.time()
    while time.time() - t < timeout:
        if all(gone(p) for p in pids):
            return time.time() - t
        time.sleep(0.25)
    return None


# ── tests ────────────────────────────────────────────────────────────────────

def test_chunked_oversized_upload(srv):
    """Raw socket, chunked (no Content-Length), 200 MiB offered against the 25 MB limit."""
    s = socket.create_connection(("127.0.0.1", srv.port))
    s.settimeout(10)
    s.sendall(b"POST /upload HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n"
              b"Content-Type: multipart/form-data; boundary=b\r\n\r\n")

    def chunk(data):
        s.sendall(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    chunk(b'--b\r\nContent-Disposition: form-data; name="file"; filename="big.pdf"\r\n'
          b"Content-Type: application/pdf\r\n\r\n%PDF-1.4\n")
    block = b"0" * (1024 * 1024)
    sent, response = 0, b""
    for _ in range(200):
        if select.select([s], [], [], 0)[0]:
            break
        try:
            chunk(block)
            sent += len(block)
        except (OSError, socket.timeout):
            break
    try:
        response = s.recv(65536)
    except OSError:
        pass
    s.close()
    status_line = response.split(b"\r\n", 1)[0].decode(errors="replace")
    time.sleep(0.5)
    server_read = [line for line in srv.log_text().splitlines() if "Rejected request body" in line]
    access_413 = '"POST /upload HTTP/1.1" 413' in srv.log_text()
    # The server answers 413 and closes without reading the rest. A client that
    # is still sending may then get a TCP reset before it reads the response
    # (normal TCP behaviour, seen on Windows); the server-side 413 is what we check.
    check("chunked oversized upload answered with 413", access_413,
          f"(server access log 413: {access_413}; client saw {status_line or 'connection reset'!r})")
    check("client stopped long before sending 200 MiB", sent < 60 * 1024 * 1024,
          f"(sent {sent / 1048576:.0f} MiB)")
    check("server stopped reading just past the limit", bool(server_read),
          f"({server_read[-1].split(': ', 1)[-1] if server_read else 'no log line'})")
    leftovers = list(srv.upload_dir.glob("*")) if srv.upload_dir.exists() else []
    check("no upload file left behind", leftovers == [], str(leftovers))


def ask_check(srv, name, doc_id, question, expect_types=None, forbid_types=None):
    r = srv.ask(doc_id, question)
    if r.status_code == 503:
        skip(name, f"(Gemini quota: {r.json()['detail']})")
        return
    ok = r.status_code == 200 and r.json()["answer"].strip() != ""
    types = {c["type"] for c in r.json().get("source_chunks", [])} if r.status_code == 200 else set()
    if expect_types is not None:
        ok = ok and types <= expect_types
    if forbid_types is not None:
        ok = ok and not (types & forbid_types)
    check(name, ok, f"(HTTP {r.status_code}, sources {sorted(types)}, answer {r.json().get('answer', r.json())!r:.120})")


def test_regression_paths(srv):
    dig = srv.upload(RESEARCH_PDF).json()
    img = srv.upload(SCREENSHOT).json()
    pdf = srv.upload(WORK / "scanned.pdf").json()
    check("uploads accepted (digital, image, scanned PDF)",
          (dig["processing_path"], img["processing_path"], pdf["processing_path"]) == ("digital", "ocr", "ocr"))
    st = srv.wait(dig["document_id"])
    check("digital PDF ready", st["status"] == "ready" and st["chunk_count"] == 43, f"({st['chunk_count']} chunks)")
    ask_check(srv, "digital PDF Q&A uses only its own chunks", dig["document_id"],
              "What is the title of this paper?", expect_types={"digital_text"})
    st = srv.wait(img["document_id"])
    check("scanned image ready", st["status"] == "ready" and st["chunk_count"] > 0, f"({st['chunk_count']} chunks)")
    ask_check(srv, "image Q&A uses only its own chunks", img["document_id"],
              "What is this text about?", forbid_types={"digital_text"})
    st = srv.wait(pdf["document_id"])
    check("scanned PDF ready", st["status"] == "ready" and st["chunk_count"] > 0, f"({st['chunk_count']} chunks)")
    st_dig = srv.status(dig["document_id"]).json()
    check("documents isolated", st_dig["filename"] == RESEARCH_PDF.name and st_dig["chunk_count"] == 43)


def test_failure_cleanup(srv):
    r = srv.upload(WORK / "truncated.png")
    check("truncated image accepted for processing", r.status_code == 202, f"(HTTP {r.status_code})")
    st = srv.wait(r.json()["document_id"])
    check("truncated image fails with a readable error",
          st["status"] == "error" and "could not be read" in (st["error"] or ""), f"({st['error']!r})")
    time.sleep(0.5)
    check("temporary files removed after failure", list(srv.upload_dir.glob("*")) == [])


def test_graceful_shutdown_during_ocr(srv):
    doc_id = srv.upload(SCREENSHOT).json()["document_id"]
    srv.wait(doc_id, until=("processing",))
    while "Layout" not in (srv.status(doc_id).json()["progress"] or ""):
        time.sleep(0.5)
    server_pid, child_pid = srv.server_pid(), srv.child_pid()
    log(f"OCR running in child {child_pid}; sending graceful stop to server {server_pid}")
    t = time.time()
    srv.graceful_stop()
    took = wait_gone([server_pid, child_pid], timeout=60)
    check("graceful shutdown during OCR does not wait for the job", took is not None and took < 20,
          f"(server and OCR child gone after {took if took is None else round(took, 1)} s; job alone takes ~150 s)")
    if took is None:
        srv.force_stop()


def test_timeout_and_fresh_worker(srv):
    old_child = srv.child_pid()
    t = time.time()
    doc_id = srv.upload(SCREENSHOT).json()["document_id"]
    st = srv.wait(doc_id)
    took = time.time() - t
    check("OCR job over its time limit fails", st["status"] == "error" and "limit" in (st["error"] or ""),
          f"(after {took:.0f} s, limit {OCR_TIMEOUT_FOR_TEST} s: {st['error']!r})")
    check("timed-out OCR child was killed", gone(old_child), f"(old child {old_child})")
    tiny = srv.upload(WORK / "tiny.png").json()["document_id"]
    st = srv.wait(tiny)
    new_child = srv.child_pid()
    check("next OCR job succeeds on a fresh worker", st["status"] == "ready" and new_child not in (None, old_child),
          f"(status {st['status']}, {st['chunk_count']} chunks, new child {new_child})")


def test_no_orphan_after_server_killed(srv):
    server_pid, child_pid = srv.server_pid(), srv.child_pid()
    log(f"hard-killing server {server_pid} only (OCR child {child_pid} left alone)")
    psutil.Process(server_pid).kill()
    took = wait_gone([child_pid], timeout=30)
    check("OCR child exits when the server dies", took is not None,
          f"(gone after {took if took is None else round(took, 1)} s)")
    srv.force_stop()


def main():
    wanted = sys.argv[1:]

    def selected(fn):
        return not wanted or any(w in fn.__name__ for w in wanted)

    make_fixtures()
    log(f"work dir {WORK}")
    groups = [
        ({}, [test_chunked_oversized_upload, test_regression_paths, test_failure_cleanup,
              test_graceful_shutdown_during_ocr]),
        ({"IMDU_OCR_PAGE_TIMEOUT_SECONDS": OCR_TIMEOUT_FOR_TEST},
         [test_timeout_and_fresh_worker, test_no_orphan_after_server_killed]),
    ]
    for port, (env, tests) in zip((8781, 8782), groups):
        tests = [t for t in tests if selected(t)]
        if not tests:
            continue
        srv = Server(port, **env)
        try:
            for t in tests:
                t(srv)
        finally:
            srv.force_stop()

    print("\n=== summary ===")
    for name, outcome, detail in results:
        print(f"{outcome:4}  {name} {detail}")
    failed = [r for r in results if r[1] == "FAIL"]
    print(f"\n{len(results) - len(failed)} passed/skipped, {len(failed)} failed. Logs: {WORK}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
