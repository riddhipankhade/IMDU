"""
pipeline_worker.py
------------------
Runs the heavy OCR path (DocLayout-YOLO + PaddleOCR + Gemini classification)
in ONE dedicated child process.

Why a process and not a thread: PaddleOCR holds Python's GIL for seconds at a
time while it runs, so a worker *thread* froze the whole server (measured:
/health took up to ~14 s during OCR). In a separate process the server stays
responsive, and if OCR crashes or runs out of memory only that job fails.

The child is stateless compute: documents, queues and IDs stay in the server
process (see documents.py). The layout/OCR models are loaded once when the
child starts — never per request — and only in the child.

Lifecycle guarantees:
  * At most one child exists and it runs one job at a time.
  * A job that exceeds its timeout, or a child that does not finish starting
    in time, is killed; the next job starts a fresh child.
  * Server shutdown kills the child (it does not wait for a running job).
  * If the server process dies abruptly, the child notices and exits.

Protocol over one multiprocessing Pipe (all messages are tuples):
    parent → child: ("job", doc_id, path)
    child → parent: ("ready",) | ("init_error", traceback)
                    ("progress", message) ... then exactly one of
                    ("result", dict) | ("user_error", class_name, message)
                    ("memory_error",) | ("internal_error", traceback)
"""

import atexit
import logging
import multiprocessing
import os
import signal
import threading
import time
import traceback
from multiprocessing.connection import wait as _wait
from typing import Callable, Optional

logger = logging.getLogger("imdu.worker")

_ctx = multiprocessing.get_context("spawn")  # same behaviour on Windows and Linux


class WorkerCrashed(RuntimeError):
    """The child process died (e.g. killed for using too much memory)."""


class WorkerTimeout(RuntimeError):
    """The job took longer than its time limit; the child was killed."""


class WorkerStartError(RuntimeError):
    """The child could not be started (model loading failed or timed out)."""


class WorkerJobError(RuntimeError):
    """Unexpected error inside the child. str() is its traceback — log it, don't show it."""


# ── Code that runs inside the child process ─────────────────────────────────

def _exit_when_parent_dies() -> None:
    """Exit immediately if the server process goes away (no orphaned helper)."""
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch():
        _wait([parent.sentinel])
        os._exit(1)

    threading.Thread(target=watch, name="imdu-parent-watch", daemon=True).start()


def _child_main(conn) -> None:
    # Ctrl+C in a terminal reaches the whole process group; the server decides
    # when this process stops, so ignore it here.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):  # Windows Ctrl+Break, also sent to the whole group
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    _exit_when_parent_dies()

    try:
        # Load DocLayout-YOLO, PaddleOCR and the Gemini client, once.
        import pipeline.layout  # noqa: F401
        import pipeline.ocr  # noqa: F401
        import pipeline.metadata  # noqa: F401
        from pipeline.ingest import DocumentReadError, PageTooLargeError
        from pipeline.orchestrator import process_document
    except BaseException:
        conn.send(("init_error", traceback.format_exc()))
        return
    conn.send(("ready",))

    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return  # server closed the pipe
        if message[0] != "job":
            continue
        _, doc_id, path = message
        try:
            result = process_document(path, on_progress=lambda msg: conn.send(("progress", msg)))
            conn.send(("result", result))
        except (DocumentReadError, PageTooLargeError) as exc:
            conn.send(("user_error", type(exc).__name__, str(exc)))
        except MemoryError:
            conn.send(("memory_error",))
        except Exception:
            conn.send(("internal_error", traceback.format_exc()))


# ── Server-side handle ──────────────────────────────────────────────────────

class PipelineWorker:
    def __init__(self, start_timeout: float):
        self.start_timeout = start_timeout
        self._proc = None
        self._conn = None
        self._lock = threading.Lock()   # serialises start/run; never held by shutdown()
        self._closed = False
        atexit.register(self.shutdown)  # also covers exits that skip the app's shutdown

    # -- public --

    def start(self) -> None:
        """Start the child and wait until its models are loaded (blocking)."""
        with self._lock:
            self._ensure_started()

    def run(self, doc_id: str, path: str, timeout: float,
            on_progress: Optional[Callable[[str], None]] = None) -> dict:
        """
        Process one document in the child (blocking) and return its result.
        Raises WorkerTimeout / WorkerCrashed / WorkerStartError, or the job's
        own error (DocumentReadError, PageTooLargeError, MemoryError,
        WorkerJobError).
        """
        from pipeline.ingest import DocumentReadError, PageTooLargeError

        with self._lock:
            self._ensure_started()
            try:
                self._conn.send(("job", doc_id, path))
            except (OSError, ValueError):
                self._stop_locked()
                raise WorkerCrashed("The OCR worker process stopped unexpectedly.")

            deadline = time.monotonic() + timeout
            while True:
                try:
                    message = self._receive(deadline)
                except WorkerTimeout:
                    logger.warning("Document %s exceeded %.0f s; killing the OCR worker", doc_id, timeout)
                    self._stop_locked()
                    raise WorkerTimeout(
                        f"Processing took longer than the {timeout:.0f} s limit and was stopped. "
                        "Try a smaller document or fewer pages."
                    )
                except WorkerCrashed:
                    self._stop_locked()
                    raise

                kind = message[0]
                if kind == "progress":
                    if on_progress:
                        on_progress(message[1])
                elif kind == "result":
                    return message[1]
                elif kind == "user_error":
                    cls = PageTooLargeError if message[1] == "PageTooLargeError" else DocumentReadError
                    raise cls(message[2])
                elif kind == "memory_error":
                    raise MemoryError()
                elif kind == "internal_error":
                    raise WorkerJobError(message[1])

    def shutdown(self) -> None:
        """Kill the child now. Safe to call more than once, from any thread."""
        self._closed = True
        proc = self._proc  # no lock: a running job holds it
        if proc is not None and proc.is_alive():
            logger.info("Stopping OCR worker process (pid %s)", proc.pid)
            proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join(5)

    @property
    def pid(self) -> Optional[int]:
        proc = self._proc
        return proc.pid if proc is not None and proc.is_alive() else None

    # -- internal (caller holds self._lock) --

    def _ensure_started(self) -> None:
        if self._closed:
            raise WorkerCrashed("The server is shutting down.")
        if self._proc is not None and self._proc.is_alive():
            return
        self._stop_locked()

        parent_conn, child_conn = _ctx.Pipe(duplex=True)
        proc = _ctx.Process(target=_child_main, args=(child_conn,), name="imdu-ocr-worker")
        proc.start()
        child_conn.close()  # only the child holds this end now
        self._proc, self._conn = proc, parent_conn
        started = time.monotonic()

        try:
            message = self._receive(started + self.start_timeout)
        except WorkerTimeout:
            self._stop_locked()
            raise WorkerStartError(
                f"The OCR worker did not finish loading its models within {self.start_timeout:.0f} s."
            )
        except WorkerCrashed:
            self._stop_locked()
            raise WorkerStartError("The OCR worker process exited while starting; see the log for the cause.")
        if message[0] != "ready":
            logger.error("OCR worker failed to start:\n%s", message[1] if len(message) > 1 else message)
            self._stop_locked()
            raise WorkerStartError("The OCR worker failed to load its models; see the server log.")
        logger.info("OCR worker process ready (pid %s, %.1f s)", proc.pid, time.monotonic() - started)

    def _receive(self, deadline: float):
        """Next message from the child; WorkerTimeout at deadline; WorkerCrashed if it died."""
        conn, proc = self._conn, self._proc
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerTimeout()
            ready = _wait([conn, proc.sentinel], timeout=min(remaining, 5.0))
            if conn in ready:
                try:
                    return conn.recv()
                except (EOFError, OSError):
                    raise WorkerCrashed("The OCR worker process stopped unexpectedly (possibly out of memory).")
            if proc.sentinel in ready:
                raise WorkerCrashed("The OCR worker process stopped unexpectedly (possibly out of memory).")

    def _stop_locked(self) -> None:
        proc, conn = self._proc, self._conn
        self._proc = self._conn = None
        if proc is not None:
            if proc.is_alive():
                proc.kill()
            proc.join(10)
        if conn is not None:
            conn.close()
