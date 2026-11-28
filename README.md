# 📄 IMDU — Intelligent Document Understanding

Upload a PDF or an image, and ask questions about it in plain English.

IMDU reads your document — whether it's a clean digital PDF or a messy scanned page — understands its layout, and lets you chat with it. It combines **layout detection**, **OCR**, and **Retrieval-Augmented Generation (RAG)** with a large language model to give you answers grounded in the actual document.

> **Status:** MVP / learning project. Documents are kept in temporary in-memory sessions (erased on restart). Built to explore Document AI, OCR, and RAG end-to-end.

---

## ✨ What it does

- 📥 **Upload** a PDF or image (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.bmp`, `.webp`)
- 🧠 **Understands** the document by picking the right path automatically:
  - **Digital PDFs** → text is extracted directly (fast, lossless)
  - **Scanned PDFs / images** → layout detection + OCR
- 🗂️ **Detects layout regions** (titles, paragraphs, tables, figures) so structure isn't lost
- 🔎 **Semantic search** over the document using vector embeddings + FAISS
- 💬 **Answers your questions** using Gemini, grounded in the retrieved text — with the source chunks shown so you can verify

---

## 🏗️ How it works

```text
                        Upload (PDF / image)
                                │
                     Is it a digital PDF with text?
                                │
              ┌─────────────────┴──────────────────┐
             YES                                    NO
              │                                     │
      Extract text directly              Render pages → images
        (PyMuPDF)                                   │
              │                        Classify type + language (Gemini)
              │                                     │
              │                        Detect layout (DocLayout-YOLO)
              │                                     │
              │                        OCR each region (PaddleOCR)
              └─────────────────┬──────────────────┘
                                │
                    Layout-aware chunks
                                │
              Embed chunks (Sentence-Transformers / MiniLM)
                                │
                     Index in FAISS (vector search)
                                │
                  ── When you ask a question ──
              Retrieve the most relevant chunks (top-k)
                                │
                 Answer with Gemini (grounded in context)
                                │
                        Answer + sources
```

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| **Backend / API** | FastAPI, Uvicorn |
| **Document parsing** | PyMuPDF (fitz), Pillow |
| **Layout detection** | DocLayout-YOLO |
| **OCR** | PaddleOCR |
| **Embeddings** | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| **Vector search** | FAISS |
| **LLM** | Google Gemini (`gemini-2.5-flash`) |
| **Frontend** | HTML / CSS / JavaScript (single page) |
| **Language** | Python 3.12 |

---

## 🐳 Run with Docker (recommended)

The image contains the backend, the frontend and all models (CPU-only). Nothing is downloaded when the container starts.

### Prerequisites

- **Docker Desktop** with the WSL 2 backend (Windows) or Docker Engine + Compose v2 (Linux/macOS)
- At least **3 GB of RAM** available to Docker (the container is capped at 3 GB; it peaked at ~2.4 GB in testing) and **~10 GB of free disk** where Docker stores its data (image ≈ 5 GB, plus build cache)
- The DocLayout-YOLO weights at `backend/pipeline/models/layout/doclayout_yolo.pt` *(optional)*. They are not in Git. If the file is present it is copied into the image and its SHA-256 is verified. If it is missing, the build downloads it from the pinned Hugging Face revision and verifies it. A file with the wrong checksum stops the build.

### Environment

Create `.env` in the project root (see [`.env.example`](.env.example)):

```env
GeminiAPIKey=your_google_gemini_api_key_here
```

The name is case-sensitive. The key is passed to the container at runtime. It is never copied into the image: `.dockerignore` excludes `.env`, `.git`, virtualenvs, caches and test data.

### Build and run

```bash
docker compose up --build -d        # first build takes a while (~35 min here, mostly downloads)
```

The first start takes **about 2 minutes** while the models load. Check `docker compose ps`: it shows `healthy` when the app is ready.

| Task | Command |
|---|---|
| Open the app | **http://localhost:8000** (API docs: http://localhost:8000/docs) |
| Follow logs | `docker compose logs -f` |
| Stop (keep the container) | `docker compose stop` |
| Start again | `docker compose start` |
| Stop and remove the container | `docker compose down` |
| Rebuild after code changes | `docker compose up --build -d` |

The port is bound to `127.0.0.1`, so the app is only reachable from this machine. To change a setting, add any `IMDU_*` variable from the [Configuration](#️-configuration) table under `environment:` in [`compose.yaml`](compose.yaml).

### What the container does

- Runs as a non-root user (`imdu`) behind a small init process (`tini`), which forwards stop signals.
- Runs **one** uvicorn process on `0.0.0.0:8000` inside the container, plus its single OCR helper process. Do not add `--workers`.
- Keeps models in fixed caches in the image (`/opt/imdu/cache`), and runs offline at startup (`HF_HUB_OFFLINE=1`, PaddleX connectivity check disabled).
- Is limited to **4 CPUs and 3 GB of RAM**, with thread pools set to 4 (`OMP_NUM_THREADS` etc.). Adjust `cpus` / `mem_limit` in `compose.yaml` for your machine.
- Has a health check on `GET /health` (start period 5 minutes, to allow for model loading).
- On `docker compose stop`, shuts down within seconds even mid-OCR. The OCR helper is killed and the job is not finished.

### Performance on CPU (measured: 4 CPUs, Docker Desktop/WSL 2)

| Document | Time |
|---|---|
| Digital PDF, 43 pages (text layer) | ~10 s |
| Small scanned image (one text line) | ~30 s |
| Scanned page or image region with a table and figures | ~2–2.5 min per page |

Scanned documents run one at a time (other uploads wait in a short queue). The default limit is 10 minutes per page (`IMDU_OCR_PAGE_TIMEOUT_SECONDS`); a job that runs longer is stopped and the OCR helper restarts (~70 s to reload its models).

### ⚠️ Data is temporary

Uploaded documents and their answers exist **only in the container's memory**. They are lost when the container stops, restarts or is rebuilt, and also expire after 60 minutes of inactivity. Uploaded files are deleted as soon as they have been processed. Nothing is written to a volume.

---

## 🚀 Getting Started (without Docker)

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/IMDU.git
cd IMDU
```

### 2. Install dependencies

Use **Python 3.12** in a virtual environment.

**Linux only — install CPU-only PyTorch first.** Otherwise pip installs the CUDA build, which is several GB:

```bash
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu
```

(On Windows, the default PyPI PyTorch wheel is already CPU-only, so skip this step.)

**All platforms:**

```bash
pip install -r requirements.txt

# Keep exactly one OpenCV package: opencv-contrib-python.
# pip also pulls in opencv-python and opencv-python-headless; all three ship the
# same `cv2` module and overwrite each other's files.
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
pip install --no-deps opencv-contrib-python==4.10.0.84
```

Why contrib and not headless: PaddleX looks for an installed package named `opencv-contrib-python==4.10.0.84` and refuses to start OCR without it (`DependencyError: OCR requires additional dependencies`), even if another OpenCV build is present.

On **Linux**, this OpenCV build needs two system libraries:

```bash
sudo apt-get install -y libgl1 libglib2.0-0
```

`pip check` will then warn that `doclayout-yolo` wants `opencv-python` and `albumentations`/`albucore` want `opencv-python-headless`. These warnings are expected: those packages only `import cv2`, which the contrib build provides.

### 3. Download the models

The DocLayout-YOLO weights are not in Git (`*.pt` is ignored). Fetch all models once, before starting the server:

```bash
cd backend
python scripts/fetch_models.py
```

This downloads the layout weights from a pinned Hugging Face revision and checks their SHA-256 (an existing valid file is kept), then caches the PaddleOCR and embedding models (~265 MB in total). The server never downloads models while handling requests. If the weights are missing or fail the checksum, it refuses to start and says how to fix it.

### 4. Add your Gemini API key

Copy `.env.example` to `.env` in the project root and set your key:

```env
GeminiAPIKey=your_google_gemini_api_key_here
```

> Get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 5. Run the backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Run **one** server process. Documents and the job queue live in that process's memory, so `--workers N` or several replicas would not share them. (The server itself starts one helper process for layout detection + OCR, so that OCR cannot freeze the API; it holds no documents.)

### 6. Open the app

Visit **http://localhost:8000** in your browser, upload a document, and start asking questions.

API docs are auto-generated at **http://localhost:8000/docs**.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/upload` | Upload a PDF/image. Returns `202` with a `document_id` straight away; processing runs in the background |
| `GET` | `/document/status?document_id=…` | Processing status: `queued`, `processing` (with `progress`), `ready` or `error` |
| `POST` | `/ask` | Ask a question: `{"question": "…", "document_id": "…"}` |
| `GET` | `/limits` | Upload limits (size, pages, file types) |
| `GET` | `/health` | Health check |

**Example:**

```bash
# 1. Upload → {"document_id": "3f2c…", "status": "queued", ...}
curl -F "file=@paper.pdf" http://localhost:8000/upload

# 2. Poll until "status" is "ready" (or "error")
curl "http://localhost:8000/document/status?document_id=3f2c…"

# 3. Ask
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main conclusion of this document?", "document_id": "3f2c…"}'
```

`document_id` is required. For local single-user use you can set `IMDU_LATEST_DOCUMENT_FALLBACK=true` in `.env`, and requests without one then use the most recently uploaded document. Never enable this on a public deployment.

**Errors:** `400` invalid request (empty file, no filename, unreadable file, bad or missing `document_id`), `404` unknown or expired document, `409` document not ready or failed, `413` request body, file size, page count or page dimensions over the limit, `415` unsupported file type, `502` the LLM request failed, `503` server busy or AI usage limit reached (retry later).

---

## ⚙️ Configuration

All settings are environment variables (or entries in `.env`). [`.env.example`](.env.example) lists them all with defaults. The main ones:

| Variable | Default | Purpose |
|---|---|---|
| `GeminiAPIKey` | — (required) | Google Gemini API key |
| `IMDU_CORS_ORIGINS` | *(empty = localhost only)* | Comma-separated origins allowed to call the API from another site |
| `IMDU_MAX_UPLOAD_MB` | `25` | Maximum upload size |
| `IMDU_MAX_PDF_PAGES` / `IMDU_MAX_OCR_PAGES` | `100` / `10` | Page limits for any PDF / for scanned PDFs |
| `IMDU_MAX_PAGE_PIXELS` | `40000000` | Largest page image (uploaded image, or PDF page at 200 dpi) |
| `IMDU_OCR_PAGE_TIMEOUT_SECONDS` | `600` | OCR time limit per page; an overrunning job is stopped and the OCR helper restarted |
| `IMDU_WORKER_START_TIMEOUT_SECONDS` | `600` | Time allowed for the OCR helper to load its models |
| `IMDU_DOCUMENT_TTL_MINUTES` | `60` | Idle documents are deleted after this long |
| `IMDU_MAX_DOCUMENTS` | `20` | Maximum documents held in memory |
| `IMDU_MAX_QUEUED_JOBS` | `2` | Uploads that may wait behind the running job before the server answers "busy" |
| `IMDU_LATEST_DOCUMENT_FALLBACK` | `false` | Requests without `document_id` use the latest upload (local use only) |
| `IMDU_LAYOUT_MODEL_PATH` | `backend/pipeline/models/layout/doclayout_yolo.pt` | Layout weights location |

**Frontend hosted separately** (e.g. on Vercel): set `window.IMDU_API_BASE` in `frontend/config.js` to the backend URL, and add the frontend's origin to `IMDU_CORS_ORIGINS` on the backend. When the backend serves the frontend (the default), leave it empty.

## 🧪 Tests

From `backend/`:

```bash
# Fast (~10 s): upload limits, document store, queue, body-size middleware. No OCR, no Gemini calls.
python -m unittest tests.test_reliability -v

# Slow (~15 min): starts real servers with the OCR worker (timeouts, shutdown, crash/orphan
# handling, digital/scanned/image regression). Uses your Gemini quota.
python tests/integration_reliability.py
```

---

## 📁 Project Structure

```text
IMDU/
├── backend/
│   ├── main.py                  # FastAPI app + endpoints
│   ├── settings.py              # Server settings from environment variables
│   ├── documents.py             # In-memory document sessions + background job queue
│   ├── scripts/
│   │   └── fetch_models.py      # Downloads/verifies all models ahead of time
│   └── pipeline/
│       ├── config.py            # Model paths, checksums, Gemini key check
│       ├── orchestrator.py      # Routes the file down the right path
│       ├── ingest.py            # Loads PDFs/images → page images
│       ├── text_extraction.py   # Digital-PDF text extraction (fast path)
│       ├── layout.py            # DocLayout-YOLO layout detection
│       ├── ocr.py               # PaddleOCR on each layout region
│       ├── metadata.py          # Gemini document type + language classifier
│       └── rag.py               # Chunking, embeddings, FAISS, Q&A
├── frontend/
│   ├── index.html               # Upload + chat UI
│   └── config.js                # API base URL (empty = same origin)
├── .env.example                 # All settings, with defaults
├── Dockerfile                   # CPU-only image with models baked in
├── compose.yaml                 # Local run: limits, health check, .env
├── .dockerignore                # Keeps secrets/venvs/test data out of the build
├── requirements.txt
├── runtime.txt
└── README.md
```

---

## 💡 Example Questions

Once a document is loaded, try asking:

- *What is the main objective of this document?*
- *Summarize the methodology.*
- *What datasets were used?*
- *List the key findings.*
- *What are the limitations discussed?*

If the answer isn't in the document, IMDU will tell you rather than make something up.

---

## ⚠️ Current Limitations

This is an MVP, and being upfront about scope:

- **Temporary in-memory sessions** — each upload gets its own `document_id`, but documents live only in server memory: they expire after `IMDU_DOCUMENT_TTL_MINUTES` of inactivity and a server restart erases them all
- **Single process only** — the server must run as one process (no `--workers`, no replicas); it manages its own single OCR helper process
- **Gemini free tier** — the free API tier allows only a small number of requests per day (20 per model at the time of writing). Each scanned upload uses one request and each question another; once the quota is used up, questions return "usage limit reached" until it resets
- **No authentication** — a `document_id` is a random, hard-to-guess ID, but anyone who has it can query that document. It is not access control
- **One OCR job at a time** — scanned documents are processed one after another (minutes per page on CPU); extra uploads wait in a short queue or get a "busy" response
- **English OCR** — PaddleOCR is currently configured for English
- **No evaluation suite yet** — retrieval and OCR quality aren't benchmarked
- **Tables** are detected as regions but not parsed into structured tables

---

## 🗺️ Roadmap

- [ ] Persistent vector storage + per-document sessions (multi-user)
- [ ] Retrieval evaluation (recall@k) and OCR accuracy (CER/WER) benchmarks
- [ ] Hybrid search (BM25 + vector) and a reranker
- [ ] Structured table extraction
- [ ] Multilingual OCR wired to the detected language
- [ ] Background processing with progress updates
- [ ] Cloud deployment

---

## 📝 License

This project is for research, experimentation, and learning purposes.

---

<p align="center">Built with FastAPI · DocLayout-YOLO · PaddleOCR · Sentence-Transformers · FAISS · Gemini</p>
