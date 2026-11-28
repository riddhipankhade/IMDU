''' document and image processing python librabry imports: -
1. typing: This is a standard Python module used for type hinting, which helps write 
more maintainable and readable code by specifying the expected types of variables,
 function arguments, and return values (e.g., List, Dict).

2. PIL (Pillow): Python Image Library, widely used for opening,
 manipulating, and saving many different image file formats. 

3. fitz (PyMuPDF): A highly efficient library for working with PDFs and other document formats. It allows you to extract text and images, manipulate pages, and even render pages as images. 
 '''

import math
from typing import Dict, Iterator, List, Tuple
from PIL import Image 
import fitz #PyMuPDF

from pipeline.config import MAX_PAGE_PIXELS

RENDER_DPI = 200


class DocumentReadError(Exception):
    """The file could not be opened/decoded. The message is safe to show users."""


class PageTooLargeError(Exception):
    """A page/image exceeds MAX_PAGE_PIXELS. The message is safe to show users."""


def _too_large(width: int, height: int, page_num: int = None) -> PageTooLargeError:
    where = f"Page {page_num}" if page_num else "The image"
    return PageTooLargeError(
        f"{where} is too large to process ({width} x {height} = {width * height / 1e6:.0f} megapixels; "
        f"the limit is {MAX_PAGE_PIXELS / 1e6:g} megapixels)."
    )


def _rendered_size(page) -> Tuple[int, int]:
    """Pixel size of a PDF page rendered at RENDER_DPI, without rendering it."""
    zoom = RENDER_DPI / 72
    return math.ceil(page.rect.width * zoom), math.ceil(page.rect.height * zoom)


def _open_image_checked(file_path: str) -> Image.Image:
    """Open an image lazily (header only) and enforce the pixel limit before decoding."""
    try:
        src = Image.open(file_path)
    except Image.DecompressionBombError:
        raise PageTooLargeError(
            f"The image is too large to process (the limit is {MAX_PAGE_PIXELS / 1e6:g} megapixels)."
        )
    except Exception as e:
        raise DocumentReadError("The file could not be read as an image. It may be corrupt or truncated.") from e
    width, height = src.size
    if width * height > MAX_PAGE_PIXELS:
        src.close()
        raise _too_large(width, height)
    return src


def check_page_sizes(file_path: str) -> None:
    """
    Raise PageTooLargeError if any page would exceed MAX_PAGE_PIXELS once
    rendered (PDF) or decoded (image). Reads only page sizes / image headers.
    """
    if file_path.lower().endswith(".pdf"):
        with fitz.open(file_path) as doc:
            for i in range(len(doc)):
                width, height = _rendered_size(doc.load_page(i))
                if width * height > MAX_PAGE_PIXELS:
                    raise _too_large(width, height, i + 1)
    else:
        _open_image_checked(file_path).close()


def count_pages(file_path: str) -> int:
    """Number of pages without rendering anything (images count as 1)."""
    if file_path.lower().endswith(".pdf"):
        with fitz.open(file_path) as doc:
            return doc.page_count
    return 1


def iter_document_pages(file_path: str) -> Iterator[Tuple[int, Image.Image]]:
    """
    Yield (page_number, page_image) one page at a time, 1-based.

    Only the current page is held in memory, so large scanned PDFs do not
    render every page up front (a 200 dpi A4 page is ~12 MB as RGB).
    """
    #case 1: pdf
    if file_path.lower().endswith(".pdf"):
        try:
            doc = fitz.open(file_path)
        except Exception as e:
            raise DocumentReadError("The PDF could not be read. It may be corrupt.") from e
        with doc:
            for i in range(len(doc)):
                page = doc.load_page(i)
                width, height = _rendered_size(page)
                if width * height > MAX_PAGE_PIXELS:
                    raise _too_large(width, height, i + 1)
                pix  = page.get_pixmap(dpi=RENDER_DPI)

                img = Image.frombytes(
                    "RGB",
                    [pix.width, pix.height],
                    pix.samples
                )
                del pix

                yield i + 1, img

    #case 2: an image
    else:
        src = _open_image_checked(file_path)
        try:
            with src:
                img = src.convert("RGB")
        except Exception as e:
            raise DocumentReadError("The file could not be read as an image. It may be corrupt or truncated.") from e
        yield 1, img


def load_document(file_path: str) -> Dict:#this function returns a dictionary
    """
    Load a doc (pdf or image) and conver it into page images 

    Renders ALL pages into memory. The server uses iter_document_pages()
    instead; this is kept for scripts and backwards compatibility.

    return: dict of pages and number of pages
    """
    pages = [img for _, img in iter_document_pages(file_path)]

    return {
        "pages" : pages,
        "num_pages" : len(pages)
    }