# syntax=docker/dockerfile:1
#
# IMDU backend + frontend, CPU-only.
#
#   docker compose up --build        (see README "Run with Docker")
#
# Python matches runtime.txt (3.12.9). Debian bookworm has glibc 2.36, which the
# CPU PyTorch wheels (manylinux_2_28) need.
FROM python:3.12.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System libraries:
#   libgl1, libglib2.0-0  OpenCV (opencv-contrib-python, required by PaddleX)
#   libgomp1              OpenMP runtime for PaddlePaddle
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# ── Python dependencies (pinned; same steps as README "Install dependencies") ──
WORKDIR /app
COPY requirements.txt .
# 1. CPU-only PyTorch first, so pip never pulls the CUDA build.
# 2. The pinned requirements.
# 3. Keep exactly one OpenCV package: opencv-contrib-python (PaddleX checks for it).
# 4. Fail the build if any CUDA/NVIDIA package slipped in.
RUN pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt \
 && pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python \
 && pip install --no-deps opencv-contrib-python==4.10.0.84 \
 && (pip check || true) \
 && if pip list 2>/dev/null | grep -iE '^(nvidia|cuda|triton)'; then echo "CUDA packages found" >&2; exit 1; fi \
 && python -c "import cv2, fitz, faiss, torch, paddle; print('imports ok: cv2', cv2.__version__, '| torch', torch.__version__, '| paddle', paddle.__version__)"

# ── Non-root user and fixed model cache locations ────────────────────────────
RUN useradd --create-home --uid 1000 imdu \
 && mkdir -p /opt/imdu/cache \
 && chown imdu:imdu /opt/imdu/cache
ENV HOME=/home/imdu \
    HF_HOME=/opt/imdu/cache/huggingface \
    PADDLE_PDX_CACHE_HOME=/opt/imdu/cache/paddlex \
    IMDU_UPLOAD_DIR=/tmp/imdu_uploads
USER imdu
WORKDIR /app/backend

# ── Models: baked into the image, verified, never downloaded at runtime ──────
# Only the files fetch_models.py needs are copied here, so code changes do not
# re-download the models on rebuild.
COPY --chown=imdu:imdu backend/pipeline/__init__.py backend/pipeline/config.py backend/pipeline/ocr.py ./pipeline/
COPY --chown=imdu:imdu backend/pipeline/models/ ./pipeline/models/
COPY --chown=imdu:imdu backend/scripts/ ./scripts/
# Verifies the DocLayout-YOLO weights' SHA-256 (downloads them from the pinned
# revision if absent), then caches the PaddleOCR and MiniLM models.
RUN python scripts/fetch_models.py

# ── Application ──────────────────────────────────────────────────────────────
COPY --chown=imdu:imdu backend/ /app/backend/
COPY --chown=imdu:imdu frontend/ /app/frontend/

# Runtime: models come from the caches above only — no network checks.
# Thread pools sized for a small CPU allocation (see compose.yaml "cpus").
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4

EXPOSE 8000

# Models load before the port opens (~1 min), hence the long start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

# ONE uvicorn process (documents and jobs live in its memory). It starts its
# own single OCR helper process. No --reload, no --workers.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
