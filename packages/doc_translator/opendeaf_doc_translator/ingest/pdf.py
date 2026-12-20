# SPDX-License-Identifier: Apache-2.0
"""Clean-room PDF ingestor: Structured Docling DOM + pure-Python pypdf fallback.

CRITICAL DESIGN RULES:
  1. Enforces the Track C MIT/Apache-2.0 License Firewall (blocks mineru/ultralytics/pymupdf).
  2. NEVER flattens a Docling document via ``export_to_markdown()``! Reads structured DOM
     elements directly to preserve tables (rowspan/colspan/headers/footnotes), headings,
     footnotes, and real physical page + bbox provenance.
  3. Never fabricates fake ``(0, 0, 0, 0)`` bboxes when layout coordinates are absent.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

from ..source_doc import (
    BBox,
    BlockKind,
    DomainRisk,
    SourceBlock,
    SourceDocument,
)
from .firewall import assert_backend_allowed
from .markup import _TextAccumulator, detect_block_language, link_bilingual_blocks
from .pii import attach_pii_index

_DOCLING_LABEL_MAP: dict[str, tuple[BlockKind, int | None]] = {
    "title": ("heading", 1),
    "section_header": ("heading", 2),
    "heading": ("heading", 2),
    "paragraph": ("paragraph", None),
    "text": ("paragraph", None),
    "list_item": ("list_item", None),
    "footnote": ("footnote", None),
    "caption": ("caption", None),
    "quote": ("quote_block", None),
    "quote_block": ("quote_block", None),
    "table": ("table", None),
}


@dataclass(frozen=True)
class DoclingDomBBox:
    """Structured provenance box matching Docling's (l, t, r, b) or (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float
    page: int
    coord_origin: Literal["TOPLEFT", "BOTTOMLEFT"] = "TOPLEFT"


@dataclass(frozen=True)
class DoclingDomTableCell:
    """Testable structured DOM representation of a PDF table cell."""

    row: int
    col: int
    text: str
    rowspan: int = 1
    colspan: int = 1
    is_header: bool = False
    headers: tuple[str, ...] = ()
    footnote_ids: tuple[str, ...] = ()
    bbox: DoclingDomBBox | None = None


@dataclass(frozen=True)
class DoclingDomNode:
    """Testable structured DOM node mirroring a Docling document item."""

    label: str
    text: str = ""
    heading_level: int | None = None
    page: int | None = None
    bbox: DoclingDomBBox | None = None
    footnote_id: str | None = None
    footnote_refs: tuple[str, ...] = ()
    cells: tuple[DoclingDomTableCell, ...] = ()
    bilingual_pair_id: str | None = None
    node_id: str | None = None


@dataclass(frozen=True)
class DoclingDomDocument:
    """Clean, testable structured DOM container for PDF ingestion without Markdown flattening."""

    nodes: tuple[DoclingDomNode, ...] = ()
    doc_id: str = "pdf_doc"
    language: str = "yue-Hant-HK"


def _to_bbox(raw: Any, fallback_page: int | None = None) -> tuple[int | None, BBox | None]:
    if raw is None:
        return fallback_page, None
    if isinstance(raw, BBox):
        return raw.page, raw
    if isinstance(raw, DoclingDomBBox):
        return raw.page, BBox(
            x0=raw.x0, y0=raw.y0, x1=raw.x1, y1=raw.y1, page=raw.page, coord_origin=raw.coord_origin
        )
    # Duck-type real Docling ProvenanceItem list (`item.prov`)
    prov = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
    page = getattr(prov, "page_no", None) or getattr(prov, "page", None) or fallback_page
    bb = getattr(prov, "bbox", None)
    if bb is None:
        return (int(page) if page is not None else None), None
    l_val = getattr(bb, "l", getattr(bb, "x0", None))
    t_val = getattr(bb, "t", getattr(bb, "y0", None))
    r_val = getattr(bb, "r", getattr(bb, "x1", None))
    b_val = getattr(bb, "b", getattr(bb, "y1", None))
    if None in (l_val, t_val, r_val, b_val) or page is None:
        return (int(page) if page is not None else None), None
    x0, x1 = sorted((float(l_val), float(r_val)))
    y0, y1 = sorted((float(t_val), float(b_val)))
    if x0 == 0.0 and y0 == 0.0 and x1 == 0.0 and y1 == 0.0:
        return int(page), None
    origin_raw = str(getattr(bb, "coord_origin", "TOPLEFT")).upper()
    origin: Literal["TOPLEFT", "BOTTOMLEFT"] = "BOTTOMLEFT" if "BOTTOM" in origin_raw else "TOPLEFT"
    return int(page), BBox(x0=x0, y0=y0, x1=x1, y1=y1, page=int(page), coord_origin=origin)


def _iter_docling_items(dom: Any) -> list[DoclingDomNode]:
    """Extract structured nodes from either ``DoclingDomDocument`` or a real Docling ``DoclingDocument``.

    NEVER calls ``export_to_markdown()``.
    """
    if isinstance(dom, DoclingDomDocument):
        return list(dom.nodes)

    nodes: list[DoclingDomNode] = []
    if hasattr(dom, "iterate_items"):
        raw_items = [item for item, _level in dom.iterate_items()]
    elif hasattr(dom, "nodes"):
        raw_items = list(dom.nodes)
    else:
        raise TypeError(f"Unsupported Docling DOM object: {type(dom)!r}")

    for item in raw_items:
        if isinstance(item, DoclingDomNode):
            nodes.append(item)
            continue
        label_obj = getattr(item, "label", "paragraph")
        label = str(getattr(label_obj, "value", label_obj)).lower()
        page, bbox = _to_bbox(getattr(item, "prov", None), getattr(item, "page", None))
        dom_bbox = (
            DoclingDomBBox(
                x0=bbox.x0, y0=bbox.y0, x1=bbox.x1, y1=bbox.y1, page=bbox.page, coord_origin=bbox.coord_origin
            )
            if bbox is not None
            else None
        )
        if label == "table" and hasattr(item, "data") and hasattr(item.data, "table_cells"):
            raw_cells = item.data.table_cells
            col_headers: dict[int, list[str]] = {}
            parsed_cells: list[DoclingDomTableCell] = []
            for tc in raw_cells:
                r0 = int(getattr(tc, "start_row_offset_idx", getattr(tc, "row", 0)))
                r1 = int(getattr(tc, "end_row_offset_idx", r0 + int(getattr(tc, "rowspan", 1))))
                c0 = int(getattr(tc, "start_col_offset_idx", getattr(tc, "col", 0)))
                c1 = int(getattr(tc, "end_col_offset_idx", c0 + int(getattr(tc, "colspan", 1))))
                rs = max(1, r1 - r0)
                cs = max(1, c1 - c0)
                is_hdr = bool(getattr(tc, "column_header", False) or getattr(tc, "row_header", False) or getattr(tc, "is_header", False))
                txt = str(getattr(tc, "text", "")).strip() or "-"
                if is_hdr:
                    for dc in range(cs):
                        col_headers.setdefault(c0 + dc, []).append(txt)
                _, c_bb = _to_bbox(getattr(tc, "bbox", None), page)
                c_dom_bb = (
                    DoclingDomBBox(x0=c_bb.x0, y0=c_bb.y0, x1=c_bb.x1, y1=c_bb.y1, page=c_bb.page, coord_origin=c_bb.coord_origin)
                    if c_bb is not None
                    else None
                )
                parsed_cells.append(
                    DoclingDomTableCell(
                        row=r0,
                        col=c0,
                        text=txt,
                        rowspan=rs,
                        colspan=cs,
                        is_header=is_hdr,
                        headers=tuple(getattr(tc, "headers", ())),
                        footnote_ids=tuple(getattr(tc, "footnote_ids", ())),
                        bbox=c_dom_bb,
                    )
                )
            # Backfill column headers if not already explicit
            enriched_cells: list[DoclingDomTableCell] = []
            for pc in parsed_cells:
                if not pc.is_header and not pc.headers:
                    hdrs: list[str] = []
                    for dc in range(pc.colspan):
                        for h in col_headers.get(pc.col + dc, ()):
                            if h not in hdrs:
                                hdrs.append(h)
                    enriched_cells.append(
                        DoclingDomTableCell(
                            row=pc.row,
                            col=pc.col,
                            text=pc.text,
                            rowspan=pc.rowspan,
                            colspan=pc.colspan,
                            is_header=pc.is_header,
                            headers=tuple(hdrs),
                            footnote_ids=pc.footnote_ids,
                            bbox=pc.bbox,
                        )
                    )
                else:
                    enriched_cells.append(pc)
            nodes.append(
                DoclingDomNode(
                    label="table",
                    page=page,
                    bbox=dom_bbox,
                    cells=tuple(enriched_cells),
                    node_id=getattr(item, "self_ref", None),
                )
            )
        else:
            txt = str(getattr(item, "text", "")).strip()
            if not txt:
                continue
            hlvl = getattr(item, "level", None)
            nodes.append(
                DoclingDomNode(
                    label=label,
                    text=txt,
                    heading_level=int(hlvl) if hlvl is not None else None,
                    page=page,
                    bbox=dom_bbox,
                    footnote_id=getattr(item, "footnote_id", None),
                    footnote_refs=tuple(getattr(item, "footnote_refs", ())),
                    node_id=getattr(item, "self_ref", None),
                )
            )
    return nodes


def ingest_docling_dom(
    dom: DoclingDomDocument | Any,
    *,
    doc_id: str | None = None,
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    index_pii: bool = True,
    pair_bilingual: bool = True,
) -> SourceDocument:
    """Ingest a structured Docling DOM directly into ``SourceDocument`` (no Markdown flattening)."""
    assert_backend_allowed("docling_dom_adapter")
    resolved_doc_id = doc_id or (dom.doc_id if isinstance(dom, DoclingDomDocument) else "pdf_doc")
    nodes = _iter_docling_items(dom)

    acc = _TextAccumulator()
    blocks: list[SourceBlock] = []
    node_id_to_block_id: dict[str, str] = {}
    pending_pairs: list[tuple[int, str]] = []

    for idx, node in enumerate(nodes, start=1):
        kind, default_hlvl = _DOCLING_LABEL_MAP.get(node.label.lower(), ("paragraph", None))
        page, bbox = _to_bbox(node.bbox, node.page)
        blk_id = node.node_id or f"{kind}_{idx}"
        if node.node_id:
            node_id_to_block_id[node.node_id] = blk_id

        if kind == "table":
            if not node.cells:
                continue
            # Build column headers map if needed
            col_headers: dict[int, list[str]] = {}
            for c in node.cells:
                if c.is_header:
                    for dc in range(c.colspan):
                        col_headers.setdefault(c.col + dc, []).append(c.text.strip())
            cell_specs: list[tuple[int, int, int, int, bool, tuple[str, ...], tuple[str, ...], str]] = []
            cell_bboxes: dict[tuple[int, int], BBox | None] = {}
            for c in node.cells:
                hdrs = c.headers
                if not c.is_header and not hdrs:
                    derived: list[str] = []
                    for dc in range(c.colspan):
                        for h in col_headers.get(c.col + dc, ()):
                            if h not in derived:
                                derived.append(h)
                    hdrs = tuple(derived)
                cell_specs.append((c.row, c.col, c.rowspan, c.colspan, c.is_header, hdrs, c.footnote_ids, c.text))
                _, c_bb = _to_bbox(c.bbox, page)
                cell_bboxes[(c.row, c.col)] = c_bb
            table_span, table_text, base_cells = acc.append_table(cell_specs)
            cells_with_bbox = tuple(
                c.model_copy(update={"bbox": cell_bboxes.get((c.row, c.col))}) for c in base_cells
            )
            all_fn_refs = tuple(dict.fromkeys([*node.footnote_refs, *(fn for c in cells_with_bbox for fn in c.footnote_ids)]))
            blocks.append(
                SourceBlock(
                    block_id=blk_id,
                    kind="table",
                    span=table_span,
                    text=table_text,
                    language=detect_block_language(table_text, language),
                    page=page,
                    bbox=bbox,
                    footnote_refs=all_fn_refs,
                    cells=cells_with_bbox,
                )
            )
        else:
            clean_text = node.text.strip()
            if not clean_text:
                continue
            hlvl = (node.heading_level or default_hlvl) if kind == "heading" else None
            span = acc.append_block_text(clean_text)
            if node.bilingual_pair_id:
                pending_pairs.append((len(blocks), node.bilingual_pair_id))
            blocks.append(
                SourceBlock(
                    block_id=blk_id,
                    kind=kind,
                    span=span,
                    text=clean_text,
                    language=detect_block_language(clean_text, language),
                    page=page,
                    bbox=bbox,
                    heading_level=hlvl,
                    footnote_id=node.footnote_id,
                    footnote_refs=node.footnote_refs,
                )
            )

    # Resolve explicit bilingual pairs from DOM nodes
    for b_idx, target_node_id in pending_pairs:
        target_blk_id = node_id_to_block_id.get(target_node_id, target_node_id)
        if any(b.block_id == target_blk_id for b in blocks) and blocks[b_idx].block_id != target_blk_id:
            blocks[b_idx] = blocks[b_idx].model_copy(update={"bilingual_pair_block_id": target_blk_id})

    final_blocks = link_bilingual_blocks(blocks) if pair_bilingual else tuple(blocks)
    doc = SourceDocument.create(
        doc_id=resolved_doc_id,
        source_format="pdf",
        source_uri=source_uri,
        canonical_text=acc.text,
        blocks=final_blocks,
        language=language,
        domain=domain,
        ingestor_backend="docling_dom_adapter",
    )
    return attach_pii_index(doc) if index_pii else doc


# --- Pure-Python pypdf & minimal uncompressed PDF fallback ---

_PDF_TEXT_OP_RE = re.compile(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj")
_PDF_ARRAY_OP_RE = re.compile(r"\[(.*?)\]\s*TJ", re.DOTALL)


def _unescape_pdf_literal(raw: str) -> str:
    return (
        raw.replace(r"\(", "(")
        .replace(r"\)", ")")
        .replace(r"\\", "\\")
        .replace(r"\n", "\n")
        .replace(r"\r", "\r")
        .replace(r"\t", "\t")
    )


def _extract_pages_stdlib_simple_pdf(pdf_bytes: bytes) -> list[str]:
    """Minimal pure-stdlib fallback for uncompressed single/multi-stream test PDFs."""
    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        raise ValueError("Input bytes do not appear to be a valid PDF (%PDF- header missing)")
    text_latin = pdf_bytes.decode("latin-1", errors="ignore")
    streams = re.findall(r"stream\r?\n(.*?)\r?\nendstream", text_latin, flags=re.DOTALL)
    pages: list[str] = []
    for st in streams:
        fragments: list[str] = []
        for m in _PDF_TEXT_OP_RE.finditer(st):
            fragments.append(_unescape_pdf_literal(m.group(1)))
        for m in _PDF_ARRAY_OP_RE.finditer(st):
            for inner in re.finditer(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", m.group(1)):
                fragments.append(_unescape_pdf_literal(inner.group(1)))
        joined = " ".join(f.strip() for f in fragments if f.strip()).strip()
        if joined:
            pages.append(joined)
    return pages


def ingest_pdf_pypdf(
    source: Path | str | bytes | BinaryIO,
    *,
    doc_id: str = "pdf_doc",
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    index_pii: bool = True,
    pair_bilingual: bool = True,
    pypdf_reader: Any | None = None,
) -> SourceDocument:
    """Pure-Python ``pypdf`` fallback (with stdlib uncompressed PDF fallback if ``pypdf`` is absent)."""
    assert_backend_allowed("pypdf")
    page_texts: list[str] = []
    backend_used = "pypdf"

    if pypdf_reader is not None:
        for page in pypdf_reader.pages:
            page_texts.append((page.extract_text() or "").strip())
    else:
        from ..multimodal import read_bounded

        raw_bytes = read_bounded(source)
        try:
            import pypdf
        except ImportError:
            pypdf = None
        # The original minimal uncompressed fixtures have no cross-reference table.
        # Preserve this subset even when optional pypdf is installed.
        if pypdf is None or b"startxref" not in raw_bytes:
            backend_used = "stdlib_pdf"
            page_texts = _extract_pages_stdlib_simple_pdf(raw_bytes)
        else:
            try:
                reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
                for page in reader.pages:
                    page_texts.append((page.extract_text() or "").strip())
            except (pypdf.errors.PyPdfError, KeyError, TypeError, IndexError) as exc:
                raise ValueError("Invalid or encrypted PDF.") from exc

    acc = _TextAccumulator()
    blocks: list[SourceBlock] = []
    idx = 0
    for page_no, page_text in enumerate(page_texts, start=1):
        if not page_text:
            continue
        normalized = page_text.replace("\r\n", "\n").replace("\r", "\n")
        for para in (p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()):
            idx += 1
            span = acc.append_block_text(para)
            blocks.append(
                SourceBlock(
                    block_id=f"p_{idx}",
                    kind="paragraph",
                    span=span,
                    text=para,
                    language=detect_block_language(para, language),
                    page=page_no,
                    bbox=None,  # pypdf text mode does not supply verified cell/block bboxes
                )
            )

    final_blocks = link_bilingual_blocks(blocks) if pair_bilingual else tuple(blocks)
    doc = SourceDocument.create(
        doc_id=doc_id,
        source_format="pdf",
        source_uri=source_uri or (str(source) if isinstance(source, (str, Path)) else None),
        canonical_text=acc.text,
        blocks=final_blocks,
        language=language,
        domain=domain,
        ingestor_backend=backend_used,
    )
    return attach_pii_index(doc) if index_pii else doc


def ingest_pdf(
    source: Path | str | bytes | BinaryIO | DoclingDomDocument,
    *,
    backend: str = "auto",
    doc_id: str = "pdf_doc",
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    index_pii: bool = True,
    pair_bilingual: bool = True,
) -> SourceDocument:
    """Unified clean-room PDF ingestion entrypoint protected by Track C License Firewall."""
    norm_backend = assert_backend_allowed(backend)

    if isinstance(source, DoclingDomDocument):
        return ingest_docling_dom(
            source,
            doc_id=doc_id,
            source_uri=source_uri,
            language=language,
            domain=domain,
            index_pii=index_pii,
            pair_bilingual=pair_bilingual,
        )

    from ..multimodal import (
        MAX_UPLOAD_BYTES,
        InputLimitError,
        ingest_scanned_pdf,
        read_bounded,
    )

    if isinstance(source, (str, Path)):
        if Path(source).stat().st_size > MAX_UPLOAD_BYTES:
            raise InputLimitError("Input exceeds 10 MiB.")
        source_uri = source_uri or str(source)
    else:
        source = read_bounded(source)  # replayable even for a non-seekable stream

    if norm_backend in ("docling", "docling_dom", "docling_dom_adapter", "auto"):
        try:
            from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]

            converter = DocumentConverter()
            result = converter.convert(source)
            # NEVER call result.document.export_to_markdown()! Consume structured DOM directly.
            structured = ingest_docling_dom(
                result.document,
                doc_id=doc_id,
                source_uri=source_uri or (str(source) if isinstance(source, (str, Path)) else None),
                language=language,
                domain=domain,
                index_pii=index_pii,
                pair_bilingual=pair_bilingual,
            )
            if structured.blocks or norm_backend != "auto":
                return structured
        except ImportError:
            if norm_backend == "docling":
                raise

    options = {
        "doc_id": doc_id, "source_uri": source_uri, "language": language, "domain": domain,
        "index_pii": index_pii, "pair_bilingual": pair_bilingual,
    }
    doc = ingest_pdf_pypdf(source, **options)
    if doc.blocks:
        return doc
    return ingest_scanned_pdf(source, **options)


__all__ = [
    "DoclingDomBBox",
    "DoclingDomDocument",
    "DoclingDomNode",
    "DoclingDomTableCell",
    "ingest_docling_dom",
    "ingest_pdf",
    "ingest_pdf_pypdf",
]
