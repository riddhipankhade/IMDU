"""
orchestrator.py
---------------
The main pipeline coordinator. Given a file path, runs the correct pipeline
branch and returns a unified result dict.

Two paths:
─────────────────────────────────────────────────────
FAST PATH  (Digital PDF with embedded text)
    PDF → has_text_layer? YES
        → extract_pdf_text()
        → create_chunks_from_text()

OCR PATH  (Scanned PDF or image file)
    file → iter_document_pages()  (render ONE page at a time to a PIL Image)
         → classify_document()  (Gemini vision: doc type + language, first page)
         → detect_layout()  (DocLayout-YOLO: find blocks, per page)
         → extract_text_from_layout()  (PaddleOCR on each block, per page)
         → create_layout_chunks()  (split blocks into RAG chunks)
─────────────────────────────────────────────────────

Return shape (both paths):
    {
        "document_type": "digital_pdf" | "ocr_document",
        "metadata":      { document_type, language, pages },
        "text":          str,       ← full concatenated text
        "chunks":        list[dict] ← list of {page, type, text}
    }
"""

from typing import Callable, Optional

from pipeline.ingest import count_pages, iter_document_pages
from pipeline.text_extraction import has_text_layer, extract_pdf_text
from pipeline.rag import create_layout_chunks, create_chunks_from_text


def is_digital_pdf(file_path: str) -> bool:
    """True when the file takes the fast path (PDF with an embedded text layer)."""
    return file_path.lower().endswith(".pdf") and has_text_layer(file_path)


def process_document(
    file_path: str,
    on_progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """
    Route the file through the correct processing pipeline.
    Raises exceptions on failure — caught by the caller (the background job).

    on_progress, if given, receives short human-readable progress messages.
    """
    progress = on_progress or (lambda message: None)

    # ── Fast Path: Digital PDF ───────────────────────────────────────────────
    if is_digital_pdf(file_path):

        progress("Extracting text")
        text = extract_pdf_text(file_path)
        chunks = create_chunks_from_text(text)

        return {
            "document_type": "digital_pdf",
            "metadata": {
                "document_type": "digital_pdf",
                "language": "detected_from_text",
                "pages": text.count("\n\n"),  # rough page count from separators
            },
            "text": text,
            "chunks": chunks,
        }

    # ── OCR Path: Scanned PDF or Image ──────────────────────────────────────
    # Pages are rendered and processed one at a time so memory stays flat
    # regardless of page count. Results are identical to processing the
    # whole list at once: every step below works page by page anyway.
    #
    # The OCR-path modules load their models on import, so they are imported
    # here, not at the top: the API server only takes the fast path itself and
    # sends OCR work to a separate worker process (backend/pipeline_worker.py).
    from pipeline.metadata import classify_document
    from pipeline.layout import detect_layout
    from pipeline.ocr import extract_text_from_layout

    num_pages = count_pages(file_path)
    metadata = None
    ocr_pages = []

    for page_num, page_img in iter_document_pages(file_path):

        if metadata is None:
            # Gemini classifies doc type + language from first page image
            progress("Classifying document")
            metadata = classify_document([page_img])

        progress(f"Layout + OCR: page {page_num} of {num_pages}")

        # YOLO detects layout regions (title, paragraph, table, figure, ...)
        layout = detect_layout([page_img])
        layout["pages"][0]["page"] = page_num  # detect_layout numbers from 1 per call

        # PaddleOCR extracts text from each region crop
        ocr_pages.extend(extract_text_from_layout([page_img], layout)["pages"])

        del page_img, layout

    if metadata is None:  # no pages at all
        metadata = classify_document([])
    metadata["pages"] = num_pages

    ocr_result = {"pages": ocr_pages}

    # Split into RAG-friendly chunks
    chunks = create_layout_chunks(ocr_result)

    # Concatenate all chunk text for the raw text field
    text = "\n\n".join(chunk["text"] for chunk in chunks)

    return {
        "document_type": "ocr_document",
        "metadata": metadata,
        "text": text,
        "chunks": chunks,
    }
