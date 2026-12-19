# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib OOXML DOCX ingestor (zipfile + xml.etree.ElementTree).

Reads ``word/document.xml`` (headings, paragraphs, list items, ``w:tbl`` tables with
``w:gridSpan`` colspan and ``w:vMerge`` rowspan, and ``w:footnoteReference`` links)
and ``word/footnotes.xml`` without any third-party dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
from typing import BinaryIO
import xml.etree.ElementTree as ET
import zipfile

from ..source_doc import CodePointSpan, DomainRisk, SourceBlock, SourceDocument, TableCell
from .firewall import assert_backend_allowed
from .markup import _TextAccumulator, detect_block_language, link_bilingual_blocks
from .pii import attach_pii_index

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W = f"{{{_W_NS}}}"
_HEADING_STYLE_RE = re.compile(r"^(?:Heading|標題|标题)\s*([1-6])$", re.IGNORECASE)


def _attr(elem: ET.Element, name: str) -> str | None:
    return elem.attrib.get(f"{_W}{name}") or elem.attrib.get(name)


def _extract_paragraph_text_and_fn_refs(p_elem: ET.Element) -> tuple[str, tuple[str, ...]]:
    parts: list[str] = []
    fn_refs: list[str] = []
    for node in p_elem.iter():
        tag = node.tag
        if tag == f"{_W}t" and node.text:
            parts.append(node.text)
        elif tag == f"{_W}tab":
            parts.append("\t")
        elif tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
        elif tag == f"{_W}footnoteReference":
            fn_id = _attr(node, "id")
            if fn_id is not None and fn_id not in ("-1", "0"):
                fn_refs.append(fn_id)
    text = "".join(parts).strip()
    return text, tuple(dict.fromkeys(fn_refs))


def _detect_heading_level(p_elem: ET.Element) -> int | None:
    p_pr = p_elem.find(f"{_W}pPr")
    if p_pr is None:
        return None
    p_style = p_pr.find(f"{_W}pStyle")
    if p_style is not None:
        val = (_attr(p_style, "val") or "").strip()
        if val.lower() == "title":
            return 1
        m = _HEADING_STYLE_RE.match(val)
        if m:
            return int(m.group(1))
    outline = p_pr.find(f"{_W}outlineLvl")
    if outline is not None:
        val = _attr(outline, "val")
        if val is not None and val.isdigit():
            lvl = int(val) + 1
            if 1 <= lvl <= 6:
                return lvl
    return None


def _is_list_paragraph(p_elem: ET.Element) -> bool:
    p_pr = p_elem.find(f"{_W}pPr")
    return p_pr is not None and p_pr.find(f"{_W}numPr") is not None


@dataclass
class _DocxCellBuilder:
    row: int
    col: int
    rowspan: int
    colspan: int
    is_header: bool
    footnote_ids: list[str]
    text: str


def _parse_docx_table(
    tbl_elem: ET.Element,
) -> list[tuple[int, int, int, int, bool, tuple[str, ...], tuple[str, ...], str]]:
    """Parse ``w:tbl`` with ``w:gridSpan`` (colspan) and ``w:vMerge`` (rowspan)."""
    builders: list[_DocxCellBuilder] = []
    # Map grid col -> active vertical-merge origin cell builder
    active_vmerge: dict[int, _DocxCellBuilder] = {}
    col_headers: dict[int, list[str]] = {}

    rows = tbl_elem.findall(f"{_W}tr")
    for r_idx, tr in enumerate(rows):
        tr_pr = tr.find(f"{_W}trPr")
        is_tbl_header = (tr_pr is not None and tr_pr.find(f"{_W}tblHeader") is not None) or (r_idx == 0)
        col_cursor = 0
        for tc in tr.findall(f"{_W}tc"):
            tc_pr = tc.find(f"{_W}tcPr")
            colspan = 1
            vmerge_mode: str | None = None
            if tc_pr is not None:
                gs = tc_pr.find(f"{_W}gridSpan")
                if gs is not None:
                    gs_val = _attr(gs, "val")
                    if gs_val and gs_val.isdigit():
                        colspan = max(1, int(gs_val))
                vm = tc_pr.find(f"{_W}vMerge")
                if vm is not None:
                    vm_val = (_attr(vm, "val") or "continue").lower()
                    vmerge_mode = "restart" if vm_val == "restart" else "continue"

            p_texts: list[str] = []
            fn_refs: list[str] = []
            for p in tc.findall(f"{_W}p"):
                t, fns = _extract_paragraph_text_and_fn_refs(p)
                if t:
                    p_texts.append(t)
                fn_refs.extend(fns)
            cell_text = " ".join(p_texts).strip()

            if vmerge_mode == "continue" and col_cursor in active_vmerge:
                origin = active_vmerge[col_cursor]
                origin.rowspan += 1
                if cell_text:
                    origin.text = f"{origin.text} {cell_text}".strip()
                for fn in fn_refs:
                    if fn not in origin.footnote_ids:
                        origin.footnote_ids.append(fn)
            else:
                builder = _DocxCellBuilder(
                    row=r_idx,
                    col=col_cursor,
                    rowspan=1,
                    colspan=colspan,
                    is_header=is_tbl_header,
                    footnote_ids=list(dict.fromkeys(fn_refs)),
                    text=cell_text or "-",
                )
                builders.append(builder)
                if vmerge_mode == "restart":
                    for dc in range(colspan):
                        active_vmerge[col_cursor + dc] = builder
                else:
                    for dc in range(colspan):
                        active_vmerge.pop(col_cursor + dc, None)
                if is_tbl_header:
                    for dc in range(colspan):
                        col_headers.setdefault(col_cursor + dc, []).append(builder.text)

            col_cursor += colspan

    specs: list[tuple[int, int, int, int, bool, tuple[str, ...], tuple[str, ...], str]] = []
    for b in builders:
        hdrs: list[str] = []
        if not b.is_header:
            for dc in range(b.colspan):
                for h in col_headers.get(b.col + dc, ()):
                    if h not in hdrs:
                        hdrs.append(h)
        specs.append(
            (b.row, b.col, b.rowspan, b.colspan, b.is_header, tuple(hdrs), tuple(b.footnote_ids), b.text)
        )
    return specs


def _parse_footnotes_xml(xml_bytes: bytes) -> list[tuple[str, str]]:
    root = ET.fromstring(xml_bytes)
    out: list[tuple[str, str]] = []
    for fn in root.findall(f"{_W}footnote"):
        fn_type = (_attr(fn, "type") or "").lower()
        fn_id = _attr(fn, "id")
        if fn_type in ("separator", "continuationseparator", "continuationnotice"):
            continue
        if fn_id is None or fn_id in ("-1", "0"):
            continue
        parts: list[str] = []
        for p in fn.findall(f"{_W}p"):
            t, _ = _extract_paragraph_text_and_fn_refs(p)
            if t:
                parts.append(t)
        text = " ".join(parts).strip()
        if text:
            out.append((fn_id, text))
    return out


def ingest_docx(
    source: Path | str | bytes | BinaryIO,
    *,
    doc_id: str = "docx_doc",
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    index_pii: bool = True,
    pair_bilingual: bool = True,
) -> SourceDocument:
    """Parse a DOCX archive using pure Python stdlib (``zipfile`` + ``xml.etree.ElementTree``)."""
    assert_backend_allowed("zipfile_xml")

    if isinstance(source, bytes):
        zf_input: Path | str | BinaryIO = io.BytesIO(source)
    else:
        zf_input = source
        if source_uri is None and isinstance(source, (str, Path)):
            source_uri = str(source)

    with zipfile.ZipFile(zf_input, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid DOCX archive: missing word/document.xml")
        doc_xml = zf.read("word/document.xml")
        footnotes = (
            _parse_footnotes_xml(zf.read("word/footnotes.xml"))
            if "word/footnotes.xml" in zf.namelist()
            else []
        )

    root = ET.fromstring(doc_xml)
    body = root.find(f"{_W}body")
    if body is None:
        raise ValueError("Invalid DOCX word/document.xml: missing w:body")

    acc = _TextAccumulator()
    blocks: list[SourceBlock] = []
    idx = 0

    for child in body:
        if child.tag == f"{_W}p":
            text, fn_refs = _extract_paragraph_text_and_fn_refs(child)
            if not text:
                continue
            idx += 1
            heading_level = _detect_heading_level(child)
            if heading_level is not None:
                kind = "heading"
            elif _is_list_paragraph(child):
                kind = "list_item"
            else:
                kind = "paragraph"
            span = acc.append_block_text(text)
            blocks.append(
                SourceBlock(
                    block_id=f"{kind}_{idx}",
                    kind=kind,
                    span=span,
                    text=text,
                    language=detect_block_language(text, language),
                    page=None,
                    bbox=None,
                    heading_level=heading_level,
                    footnote_refs=fn_refs,
                )
            )
        elif child.tag == f"{_W}tbl":
            specs = _parse_docx_table(child)
            if not specs:
                continue
            idx += 1
            table_span, table_text, cells = acc.append_table(specs)
            all_fn_refs = tuple(dict.fromkeys(fn for c in cells for fn in c.footnote_ids))
            blocks.append(
                SourceBlock(
                    block_id=f"tbl_{idx}",
                    kind="table",
                    span=table_span,
                    text=table_text,
                    language=detect_block_language(table_text, language),
                    page=None,
                    bbox=None,
                    footnote_refs=all_fn_refs,
                    cells=cells,
                )
            )

    for fn_id, fn_text in footnotes:
        idx += 1
        span = acc.append_block_text(fn_text)
        blocks.append(
            SourceBlock(
                block_id=f"fn_{fn_id}",
                kind="footnote",
                span=span,
                text=fn_text,
                language=detect_block_language(fn_text, language),
                page=None,
                bbox=None,
                footnote_id=fn_id,
            )
        )

    final_blocks = link_bilingual_blocks(blocks) if pair_bilingual else tuple(blocks)
    doc = SourceDocument.create(
        doc_id=doc_id,
        source_format="docx",
        source_uri=source_uri,
        canonical_text=acc.text,
        blocks=final_blocks,
        language=language,
        domain=domain,
        ingestor_backend="zipfile_xml",
    )
    return attach_pii_index(doc) if index_pii else doc


__all__ = ["ingest_docx"]
