"""
ingestion/render.py — PDF -> page images, via pypdfium2 (comes free with
docling's `format-pdf` extra; no separate pin needed — see the plan's
"what each extra buys" note).

Deliberately the only stage that touches the raw PDF bytes directly; every
later stage (precheck/preprocess/convert) works on PIL Image objects, and
convert.py additionally re-runs Docling's own PDF parse on the ORIGINAL
bytes (not the preprocessed images) for layout/table extraction — see
convert.py's docstring for why those are two separate inputs.
"""
from __future__ import annotations

import logging

from PIL import Image

logger = logging.getLogger(__name__)

RENDER_DPI = 150  # matches ingestion.precheck.DPI_MIN -- rendering below the
                   # threshold precheck itself flags would be self-defeating


def render_pdf_to_images(pdf_bytes: bytes, dpi: int = RENDER_DPI) -> list[Image.Image]:
    """Renders every page of `pdf_bytes` to a PIL Image at `dpi`. Raises
    ValueError on a corrupt/unparseable PDF (caller — worker.py — catches
    this and sets live_documents.status='failed' with the message, rather
    than this module deciding how a failure surfaces)."""
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(pdf_bytes)
    except Exception as exc:
        raise ValueError(f"could not open PDF: {exc}") from exc

    scale = dpi / 72.0  # pypdfium2 renders at 72 DPI baseline; scale up to target DPI
    images: list[Image.Image] = []
    try:
        for page in pdf:
            bitmap = page.render(scale=scale)
            images.append(bitmap.to_pil().convert("RGB"))
            page.close()
    finally:
        pdf.close()

    if not images:
        raise ValueError("PDF has zero pages")

    logger.info("render_pdf_to_images: %d pages rendered at %d DPI", len(images), dpi)
    return images


def image_to_webp_bytes(image: Image.Image, quality: int = 82) -> bytes:
    """WebP for the viewer/MinIO storage -- smaller than PNG at comparable
    visual quality for scanned-document-style pages, which is what keeps a
    200-page document's page-image footprint reasonable in MinIO."""
    import io
    buf = io.BytesIO()
    image.save(buf, format="WEBP", quality=quality)
    return buf.getvalue()
