"""PDF / plain-text extraction with an OCR fallback for scanned pages."""
from __future__ import annotations

import io
import logging
from collections.abc import Callable
from dataclasses import dataclass

try:  # PyMuPDF >= 1.24 exposes `pymupdf`; older versions use `fitz`
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

logger = logging.getLogger(__name__)


class ParseError(Exception):
    """Raised when a document cannot be opened or contains no readable text."""


@dataclass
class ParsedPage:
    number: int
    text: str
    ocr: bool = False


@dataclass
class ParsedDocument:
    pages: list[ParsedPage]

    @property
    def ocr_pages(self) -> int:
        return sum(1 for p in self.pages if p.ocr)


OcrFn = Callable[[bytes, str], str]


def tesseract_ocr(png_bytes: bytes, lang: str) -> str:
    """OCR one page image with Tesseract. Returns '' if Tesseract is unavailable."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        logger.warning("pytesseract/Pillow not installed; skipping OCR")
        return ""
    try:
        return pytesseract.image_to_string(Image.open(io.BytesIO(png_bytes)), lang=lang)
    except Exception as exc:  # missing binary, missing language pack, corrupt image
        logger.warning("OCR failed: %s", exc)
        return ""


def parse_pdf(
    data: bytes,
    *,
    ocr_enabled: bool = True,
    ocr_lang: str = "eng",
    min_chars: int = 40,
    ocr_fn: OcrFn | None = None,
    ocr_dpi: int = 300,
) -> ParsedDocument:
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ParseError(f"Cannot open PDF: {exc}") from exc
    if doc.needs_pass:
        raise ParseError("PDF is password protected")
    ocr = ocr_fn or tesseract_ocr
    pages: list[ParsedPage] = []
    with doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text", sort=True) or ""
            used_ocr = False
            if ocr_enabled and len(text.strip()) < min_chars:
                pix = page.get_pixmap(dpi=ocr_dpi)
                ocr_text = ocr(pix.tobytes("png"), ocr_lang)
                if len(ocr_text.strip()) > len(text.strip()):
                    text, used_ocr = ocr_text, True
            pages.append(ParsedPage(i, text, used_ocr))
    if not pages:
        raise ParseError("PDF has no pages")
    return ParsedDocument(pages)


def parse_text(data: bytes) -> ParsedDocument:
    """Plain-text judgments. A form feed (\\f) is treated as a page break."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    parts = text.split("\f") if "\f" in text else [text]
    return ParsedDocument([ParsedPage(i, p) for i, p in enumerate(parts, start=1)])


def parse_document(data: bytes, filename: str, **kwargs) -> ParsedDocument:
    if filename.lower().endswith(".pdf"):
        return parse_pdf(data, **kwargs)
    return parse_text(data)
