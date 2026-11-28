"""
documents.py
------------
Per-document state and a minimal in-process job queue.

THIS IS TEMPORARY, IN-MEMORY STATE:
  * Everything lives in this Python process. A restart or redeploy erases all
    documents, and running more than one server process/worker (or replica)
    would give each its own separate store — run exactly ONE process.
  * A document_id is a random UUID4 (122 random bits). Knowing it is enough to
    read and query that document. It is NOT authentication or authorization.

Consistency: every change to a document happens under the store lock, and
readers get a snapshot copy taken under the same lock, so a reader never sees
a half-applied update (e.g. "ready" without its chunks and index).
"""

import logging
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

logger = logging.getLogger("imdu.documents")

# Status values
QUEUED, PROCESSING, READY, ERROR = "queued", "processing", "ready", "error"
FINISHED = (READY, ERROR)


@dataclass
class Document:
    id: str
    filename: str
    kind: str                       # "digital" | "ocr" — which pipeline/lane
    pages: int
    status: str = QUEUED
    progress: Optional[str] = None
    error: Optional[str] = None
    document_type: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    text: str = ""
    chunks: list = field(default_factory=list)
    embeddings: Any = None          # np.ndarray, built once after processing
    index: Any = None               # faiss index, reused by every /ask
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)


class StoreFull(Exception):
    pass


class DocumentStore:
    """Thread-safe dict of documents with idle expiry and a size cap."""

    def __init__(self, ttl_seconds: float, max_documents: int):
        self.ttl_seconds = ttl_seconds
        self.max_documents = max_documents
        self._docs: "OrderedDict[str, Document]" = OrderedDict()  # LRU order
        self._latest_id: Optional[str] = None
        self._lock = threading.Lock()

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def add(self, doc: Document) -> None:
        """
        Store a new document, evicting least-recently-used finished documents
        if the store is full. Raises StoreFull WITHOUT evicting anything when
        eviction could not make enough room.
        """
        with self._lock:
            self._cleanup_locked()
            needed = len(self._docs) - self.max_documents + 1
            if needed > 0:
                victims = [d.id for d in self._docs.values() if d.status in FINISHED][:needed]
                if len(victims) < needed:
                    raise StoreFull()
                for victim_id in victims:
                    logger.info("Evicting document %s (store full)", victim_id)
                    self._remove_locked(victim_id)
            self._docs[doc.id] = doc
            self._latest_id = doc.id

    def get(self, doc_id: str, touch: bool = True) -> Optional[Document]:
        """
        A consistent snapshot of the document, or None if it does not exist or
        has expired (expiry is enforced here too, not only by the sweeper).
        """
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc is None:
                return None
            if self._is_expired(doc, time.time()):
                self._remove_locked(doc_id)
                logger.info("Expired document %s on access", doc_id)
                return None
            if touch:
                doc.last_access = time.time()
                self._docs.move_to_end(doc_id)
            return replace(doc)

    def latest_id(self) -> Optional[str]:
        with self._lock:
            return self._latest_id if self._latest_id in self._docs else None

    def update(self, doc_id: str, **fields) -> None:
        """Apply all fields at once; readers see either none or all of them."""
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc is not None:
                for k, v in fields.items():
                    setattr(doc, k, v)

    def discard(self, doc_id: str) -> None:
        with self._lock:
            self._remove_locked(doc_id)

    def cleanup(self) -> int:
        with self._lock:
            return self._cleanup_locked()

    def __len__(self) -> int:
        with self._lock:
            return len(self._docs)

    # -- internal (caller holds the lock) --
    def _is_expired(self, doc: Document, now: float) -> bool:
        # Documents still queued/processing never expire.
        return doc.status in FINISHED and doc.last_access < now - self.ttl_seconds

    def _cleanup_locked(self) -> int:
        now = time.time()
        expired = [d.id for d in self._docs.values() if self._is_expired(d, now)]
        for doc_id in expired:
            self._remove_locked(doc_id)
        if expired:
            logger.info("Expired %d idle document(s)", len(expired))
        return len(expired)

    def _remove_locked(self, doc_id: str) -> None:
        self._docs.pop(doc_id, None)
        if self._latest_id == doc_id:
            # fall back to the most recently uploaded document still held
            newest = max(self._docs.values(), key=lambda d: d.created_at, default=None)
            self._latest_id = newest.id if newest else None


class Busy(Exception):
    pass


class JobLane:
    """
    One background worker thread running jobs strictly one at a time, with a
    bounded number of jobs allowed to wait. Keeps heavy model work off the
    async event loop and stops several OCR jobs from running at once.
    """

    def __init__(self, name: str, max_waiting: int):
        self.name = name
        self.max_waiting = max_waiting
        self._queue: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._lock = threading.Lock()
        self._waiting = 0
        self._running = False
        self._thread = threading.Thread(target=self._work, name=f"imdu-{name}", daemon=True)
        self._thread.start()

    def reserve(self) -> int:
        """
        Claim a queue slot BEFORE doing anything with side effects. Returns how
        many jobs are ahead. Raises Busy. Follow with put() or release().
        """
        with self._lock:
            ahead = self._waiting + (1 if self._running else 0)
            if ahead > self.max_waiting:
                raise Busy()
            self._waiting += 1
            return ahead

    def release(self) -> None:
        """Give back a slot from reserve() that will not be used."""
        with self._lock:
            self._waiting -= 1

    def put(self, job: Callable[[], None]) -> None:
        """Queue a job into a slot obtained from reserve()."""
        self._queue.put(job)

    def submit(self, job: Callable[[], None]) -> int:
        """reserve() + put(). Returns how many jobs are ahead. Raises Busy."""
        ahead = self.reserve()
        self.put(job)
        return ahead

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            with self._lock:
                self._waiting -= 1
                self._running = True
            try:
                job()
            except Exception:  # jobs handle their own errors; never kill the worker
                logger.exception("Unhandled error in %s job", self.name)
            finally:
                with self._lock:
                    self._running = False
