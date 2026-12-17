"""
ingestion/convert.py — Docling layout + TableFormer + RapidOCR, converting
the (possibly precheck/preprocess-corrected) PDF into structured elements
that ingestion/chunker.py can consume, plus the extracted table/graph/photo
crops that ingestion/describe.py narrates.

Docling re-parses the ORIGINAL PDF bytes, not the corrected page images --
Docling's own PDF backend does its own rendering/rasterization internally
at whatever resolution its layout model wants, and handing it pre-rotated/
pre-sharpened PIL images instead of the source PDF would mean re-encoding
those images back into a synthetic PDF, discarding the vector text layer
Docling can otherwise read directly. The precheck/preprocess pass is used
for two things instead: (1) the OCR fallback path (RapidOCR) DOES run
against the corrected images, since OCR is exactly what benefits from
deskew/contrast/sharpen; (2) the quality report persists precheck/
preprocess findings regardless of whether Docling's own layout+text
extraction needed them.

Requires the sibling docling clone installed with:
    -e ../docling[format-pdf,convert-core,models-local,feat-ocr-rapidocr,feat-chunking,format-office]
(see requirements-worker.txt). This module is the one ingestion stage that
cannot be exercised in an environment without those heavy deps (torch +
docling-ibm-models) installed -- see the plan's "repo-state blockers" list.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from ragcore.core import config
from ingestion.chunker import Element

logger = logging.getLogger(__name__)


@dataclass
class ExtractedAsset:
    kind: str            # "table" | "graph" | "photo"
    caption: str | None
    page: int
    image_bytes: bytes
    table_markdown: str | None
    bbox: dict | None
    table_structure: dict | None = None  # kind=="table" only -- see _extract_table_structure


@dataclass
class ConvertResult:
    elements: list[Element]
    assets: list[ExtractedAsset]
    page_texts: dict[int, str]  # page -> full OCR/extracted text, for live_pages.page_text


def _extract_table_structure(item) -> dict | None:
    """Captures TableFormer's own per-cell grid (row/col spans, header
    flags, section groupings) -- the hierarchy information a flat markdown
    export can't represent at all (a merged multi-level header, or a
    row-group header spanning several data rows, collapses to duplicated
    or misaligned cells in markdown). Docling's TableFormer (running in
    ACCURATE mode -- see convert_document's pipeline_options) already
    computes exactly this per docling_core.types.doc.document.TableCell:
    row_span/col_span, start/end row/col offsets, and column_header/
    row_header/row_section booleans -- this was already being thrown away
    by only ever calling export_to_markdown(). Stored as a JSON-safe dict
    (live_tables.structure) alongside the markdown, so a consumer that
    cares about hierarchy (e.g. reconstructing a nested header, or knowing
    which rows belong to which section) doesn't have to re-parse markdown
    to guess at it, while everything that only wants the flat text keeps
    using table_markdown exactly as before. Returns None (not raise) if
    this item has no table data -- caller treats that as "no structure
    available", same posture as the existing image-extraction fallback."""
    data = getattr(item, "data", None)
    cells = getattr(data, "table_cells", None)
    if data is None or cells is None:
        return None
    return {
        "num_rows": data.num_rows,
        "num_cols": data.num_cols,
        "cells": [
            {
                "text": c.text,
                "row_span": c.row_span,
                "col_span": c.col_span,
                "start_row": c.start_row_offset_idx,
                "end_row": c.end_row_offset_idx,
                "start_col": c.start_col_offset_idx,
                "end_col": c.end_col_offset_idx,
                "column_header": bool(c.column_header),
                "row_header": bool(c.row_header),
                "row_section": bool(c.row_section),
            }
            for c in cells
        ],
    }


def _classify_picture(caption: str | None) -> str:
    """Docling's own item classification distinguishes tables from
    pictures, but not graphs-vs-photos within "picture" -- both come back
    as PictureItem. A caption-based heuristic (diagram/chart/architecture/
    flow keywords -> graph, else photo) is the cheap first cut; this is
    deliberately conservative (defaults to "graph", the more common case in
    an FRS) rather than trying to classify pixel content, since the VLM
    narration itself will describe what it actually is regardless of which
    bucket it's filed under -- the asset_type only affects search_live_
    asset_narrations's optional type filter, not correctness."""
    if not caption:
        return "graph"
    lowered = caption.lower()
    photo_hints = ("photo", "screenshot", "screen shot", "picture of")
    if any(h in lowered for h in photo_hints):
        return "photo"
    return "graph"


def convert_document(pdf_bytes: bytes, corrected_images: list) -> ConvertResult:
    """Runs Docling's DocumentConverter over `pdf_bytes` with RapidOCR
    force-enabled as a fallback layer (Docling only invokes OCR on pages/
    regions its own text layer can't cover, which is the right behavior for
    a mixed born-digital + scanned-page FRS) and TableFormer for table
    structure recognition. `corrected_images` (from ingestion.preprocess)
    is currently accepted but not fed into Docling directly -- see this
    module's docstring; kept as a parameter now so a future revision that
    DOES want to hand Docling corrected raster pages (e.g. by re-encoding
    them into a PDF for genuinely low-quality scans) doesn't need a
    signature change.
    """
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.datamodel.pipeline_options import (
        AcceleratorDevice, AcceleratorOptions, PdfPipelineOptions, RapidOcrOptions, TableFormerMode,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import DocItemLabel

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
    pipeline_options.ocr_options = RapidOcrOptions(force_full_page_ocr=False)
    # See config.DOCLING_NUM_THREADS's own comment -- Docling's default is
    # a fixed 4 threads regardless of host size; explicit CPU device since
    # `auto` would otherwise try the GPU, which is fully saturated by an
    # unrelated workload on this shared host.
    pipeline_options.accelerator_options = AcceleratorOptions(
        num_threads=config.DOCLING_NUM_THREADS, device=AcceleratorDevice.CPU,
    )
    # Without these, DocItem.get_image() returns None for every table/
    # picture (page.image is never populated) -- the two get_image() calls
    # below then raised AttributeError on every single asset, silently
    # swallowed by their bare `except`, so img_bytes was always b"" and
    # every VLM narration call downstream failed with "no image bytes
    # available" before ever reaching the VLM (confirmed live: 0/23, 0/10,
    # 0/30 narrations succeeded across three real documents -- the VLM
    # endpoint itself was never at fault).
    pipeline_options.generate_page_images = True
    pipeline_options.images_scale = 2.0

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)},
    )

    import io
    # DocumentConverter.convert() needs a DocumentStream (name + BytesIO),
    # a Path, or a str -- a raw BytesIO isn't a recognized source type
    # (confirmed live: passing one directly raises a pydantic
    # ValidationError enumerating the 4 source types it DOES accept). The
    # `name` only needs a .pdf extension so Docling's own format-sniffing
    # picks the right backend; it's never persisted or shown anywhere.
    result = converter.convert(DocumentStream(name="upload.pdf", stream=io.BytesIO(pdf_bytes)))
    doc = result.document

    elements: list[Element] = []
    assets: list[ExtractedAsset] = []
    page_texts: dict[int, str] = {}

    for item, tree_level in doc.iterate_items():
        prov = item.prov[0] if getattr(item, "prov", None) else None
        page_no = prov.page_no if prov else 1
        bbox = None
        if prov is not None and getattr(prov, "bbox", None) is not None:
            b = prov.bbox
            bbox = {"l": b.l, "t": b.t, "r": b.r, "b": b.b}

        label = getattr(item, "label", None)
        label_str = label.value if label is not None else None
        text = getattr(item, "text", None) or ""

        # Page-Header/Page-Footer (running page-number stamps, repeated
        # letterhead, etc.) are dropped from chunk content entirely --
        # pure noise with no retrieval value, same rule CRMS's own hocr
        # chunker already validated on a much larger, more varied real
        # corpus (see chunk_docs_hocr.py's module docstring). Without
        # this, they silently fell into the generic "text" branch below
        # and became ordinary body-text chunks repeated on every page.
        if label in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
            if text.strip():
                page_texts[page_no] = (page_texts.get(page_no, "") + "\n" + text).strip()
            continue

        if label in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER):
            level = 1 if label == DocItemLabel.TITLE else (getattr(item, "level", None) or 2)
            elements.append(Element(kind="heading", text=text, level=level, page=page_no, bbox=bbox, label=label_str, tree_level=tree_level))
        elif label == DocItemLabel.LIST_ITEM:
            elements.append(Element(kind="list_item", text=text, page=page_no, bbox=bbox, label=label_str, tree_level=tree_level))
        elif label == DocItemLabel.TABLE:
            try:
                table_md = item.export_to_markdown(doc=doc)
            except Exception:
                table_md = text
            caption = item.caption_text(doc) if hasattr(item, "caption_text") else None
            try:
                image_bytes = item.get_image(doc).convert("RGB")
                import io as _io
                buf = _io.BytesIO()
                image_bytes.save(buf, format="WEBP", quality=90)
                img_bytes = buf.getvalue()
            except Exception:
                logger.warning("convert_document: could not extract image for table on page %s", page_no, exc_info=True)
                img_bytes = b""
            try:
                table_structure = _extract_table_structure(item)
            except Exception:
                logger.warning("convert_document: could not extract table structure on page %s", page_no, exc_info=True)
                table_structure = None
            assets.append(ExtractedAsset(
                kind="table", caption=caption, page=page_no,
                image_bytes=img_bytes, table_markdown=table_md, bbox=bbox,
                table_structure=table_structure,
            ))
            elements.append(Element(kind="table", text=table_md, page=page_no, caption=caption, bbox=bbox, label=label_str, tree_level=tree_level))
        elif label == DocItemLabel.PICTURE:
            caption = item.caption_text(doc) if hasattr(item, "caption_text") else None
            try:
                pil_img = item.get_image(doc).convert("RGB")
                import io as _io
                buf = _io.BytesIO()
                pil_img.save(buf, format="WEBP", quality=90)
                img_bytes = buf.getvalue()
            except Exception:
                logger.warning("convert_document: could not extract image for picture on page %s", page_no, exc_info=True)
                img_bytes = b""
            assets.append(ExtractedAsset(
                kind=_classify_picture(caption), caption=caption, page=page_no,
                image_bytes=img_bytes, table_markdown=None, bbox=bbox,
            ))
            # Pictures do not become chunker Elements directly -- their
            # content reaches the chunk/embedding layer through their VLM
            # narration instead (ingestion/describe.py -> live_asset_
            # narrations), same division of labor as the corpus's own
            # assets_metadata/asset_narrations split.
        elif text.strip():
            elements.append(Element(kind="text", text=text, page=page_no, bbox=bbox, label=label_str, tree_level=tree_level))

        if text.strip():
            page_texts[page_no] = (page_texts.get(page_no, "") + "\n" + text).strip()

    logger.info(
        "convert_document: %d elements, %d assets (%d tables) across %d pages",
        len(elements), len(assets), sum(1 for a in assets if a.kind == "table"), len(page_texts),
    )
    return ConvertResult(elements=elements, assets=assets, page_texts=page_texts)
