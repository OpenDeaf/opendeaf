# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib Markdown, HTML (with rowspan/colspan + boilerplate stripping), and TXT ingestors."""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import re
from typing import Sequence

from ..source_doc import (
    BlockKind,
    CodePointSpan,
    DomainRisk,
    SourceBlock,
    SourceDocument,
    TableCell,
)
from .firewall import assert_backend_allowed
from .pii import attach_pii_index

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_FN_DEF_RE = re.compile(r"^\[\^([^\]]+)\]:\s*(.+)$")
_MD_FN_REF_RE = re.compile(r"\[\^([^\]]+)\]")
_MD_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.+)$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


def detect_block_language(text: str, default: str = "und") -> str:
    """Detect whether a block is predominantly Chinese, English, mixed ZH+EN, or fallback."""
    cjk = len(_CJK_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if cjk > 0 and latin == 0:
        return "yue-Hant-HK"
    if latin > 0 and cjk == 0:
        return "en-HK"
    if cjk > 0 and latin > 0:
        # Mixed bilingual / code-switched paragraph (e.g., HK civic/news)
        if cjk >= latin * 0.25:
            return "yue-Hant-HK"
        return "en-HK"
    return default


def _is_pure_zh(text: str) -> bool:
    cjk = len(_CJK_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    return cjk >= 2 and cjk >= latin * 2


def _is_pure_en(text: str) -> bool:
    cjk = len(_CJK_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    return latin >= 4 and cjk == 0


def link_bilingual_blocks(blocks: Sequence[SourceBlock]) -> tuple[SourceBlock, ...]:
    """Pair adjacent parallel ZH/EN blocks of matching kind/heading_level (e.g. HK gov bilingual texts)."""
    mutable = list(blocks)
    i = 0
    while i + 1 < len(mutable):
        a = mutable[i]
        b = mutable[i + 1]
        if (
            a.bilingual_pair_block_id is None
            and b.bilingual_pair_block_id is None
            and a.kind == b.kind
            and a.kind in ("heading", "paragraph", "list_item", "quote_block", "footnote")
            and a.heading_level == b.heading_level
            and (
                (_is_pure_zh(a.text) and _is_pure_en(b.text))
                or (_is_pure_en(a.text) and _is_pure_zh(b.text))
            )
        ):
            mutable[i] = a.model_copy(update={"bilingual_pair_block_id": b.block_id})
            mutable[i + 1] = b.model_copy(update={"bilingual_pair_block_id": a.block_id})
            i += 2
            continue
        i += 1
    return tuple(mutable)


class _TextAccumulator:
    """Helper assembling immutable ``canonical_text`` with exact ``[lo, hi)`` code-point offsets."""

    def __init__(self, separator: str = "\n\n") -> None:
        self._parts: list[str] = []
        self._cursor: int = 0
        self._separator = separator

    def append_block_text(self, text: str) -> CodePointSpan:
        if self._parts:
            self._parts.append(self._separator)
            self._cursor += len(self._separator)
        lo = self._cursor
        self._parts.append(text)
        self._cursor += len(text)
        return CodePointSpan(lo=lo, hi=self._cursor)

    def append_table(
        self,
        cell_specs: Sequence[tuple[int, int, int, int, bool, tuple[str, ...], tuple[str, ...], str]],
    ) -> tuple[CodePointSpan, str, tuple[TableCell, ...]]:
        """Append a table with deterministic row/cell layout and exact cell spans inside the table span."""
        if self._parts:
            self._parts.append(self._separator)
            self._cursor += len(self._separator)
        table_lo = self._cursor

        rows_by_idx: dict[int, list[tuple[int, int, int, int, bool, tuple[str, ...], tuple[str, ...], str]]] = {}
        for spec in cell_specs:
            rows_by_idx.setdefault(spec[0], []).append(spec)

        table_chunks: list[str] = []
        cells: list[TableCell] = []
        sorted_rows = sorted(rows_by_idx.keys())
        for r_idx, row_num in enumerate(sorted_rows):
            if r_idx > 0:
                table_chunks.append("\n")
                self._cursor += 1
            row_specs = sorted(rows_by_idx[row_num], key=lambda s: s[1])
            for c_idx, (r, c, rs, cs, is_hdr, hdrs, fn_ids, cell_text) in enumerate(row_specs):
                if c_idx > 0:
                    table_chunks.append("\t")
                    self._cursor += 1
                clean_cell = cell_text.strip() or "-"
                c_lo = self._cursor
                table_chunks.append(clean_cell)
                self._cursor += len(clean_cell)
                c_hi = self._cursor
                cells.append(
                    TableCell(
                        row=r,
                        col=c,
                        rowspan=rs,
                        colspan=cs,
                        is_header=is_hdr,
                        headers=hdrs,
                        footnote_ids=fn_ids,
                        span=CodePointSpan(lo=c_lo, hi=c_hi),
                        text=clean_cell,
                        bbox=None,
                    )
                )

        table_text = "".join(table_chunks)
        self._parts.append(table_text)
        table_span = CodePointSpan(lo=table_lo, hi=self._cursor)
        return table_span, table_text, tuple(cells)

    @property
    def text(self) -> str:
        return "".join(self._parts)


def _split_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def ingest_markdown(
    markdown_text: str,
    *,
    doc_id: str = "md_doc",
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    index_pii: bool = True,
    pair_bilingual: bool = True,
) -> SourceDocument:
    """Ingest Markdown preserving headings, mixed ZH+EN paragraphs, GFM tables, and [^fn] footnotes."""
    assert_backend_allowed("markdown_stdlib")
    normalized = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    acc = _TextAccumulator()
    blocks: list[SourceBlock] = []
    block_idx = 0

    def next_id(prefix: str) -> str:
        nonlocal block_idx
        block_idx += 1
        return f"{prefix}_{block_idx}"

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # 1. Footnote definition: [^id]: text (supports multi-line indented continuation)
        m_fn = _MD_FN_DEF_RE.match(stripped)
        if m_fn:
            fn_id = m_fn.group(1).strip()
            fn_parts = [m_fn.group(2).strip()]
            i += 1
            while i < n and (lines[i].startswith("  ") or lines[i].startswith("\t")):
                cont = lines[i].strip()
                if cont:
                    fn_parts.append(cont)
                i += 1
            fn_text = " ".join(fn_parts)
            span = acc.append_block_text(fn_text)
            blocks.append(
                SourceBlock(
                    block_id=next_id("fn"),
                    kind="footnote",
                    span=span,
                    text=fn_text,
                    language=detect_block_language(fn_text, language),
                    footnote_id=fn_id,
                    footnote_refs=tuple(_MD_FN_REF_RE.findall(fn_text)),
                )
            )
            continue

        # 2. Heading
        m_h = _MD_HEADING_RE.match(stripped)
        if m_h:
            level = len(m_h.group(1))
            h_text = m_h.group(2).strip()
            span = acc.append_block_text(h_text)
            blocks.append(
                SourceBlock(
                    block_id=next_id("h"),
                    kind="heading",
                    span=span,
                    text=h_text,
                    language=detect_block_language(h_text, language),
                    heading_level=level,
                    footnote_refs=tuple(_MD_FN_REF_RE.findall(h_text)),
                )
            )
            i += 1
            continue

        # 3. GFM Pipe Table
        if "|" in stripped and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            header_cells = _split_md_table_row(lines[i])
            i += 2  # skip header + separator
            data_rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                data_rows.append(_split_md_table_row(lines[i]))
                i += 1

            cell_specs: list[tuple[int, int, int, int, bool, tuple[str, ...], tuple[str, ...], str]] = []
            for col_i, h_val in enumerate(header_cells):
                fn_ids = tuple(_MD_FN_REF_RE.findall(h_val))
                cell_specs.append((0, col_i, 1, 1, True, (), fn_ids, h_val))
            for row_offset, r_vals in enumerate(data_rows, start=1):
                for col_i, val in enumerate(r_vals):
                    hdrs = (header_cells[col_i],) if col_i < len(header_cells) and header_cells[col_i] else ()
                    fn_ids = tuple(_MD_FN_REF_RE.findall(val))
                    cell_specs.append((row_offset, col_i, 1, 1, False, hdrs, fn_ids, val))

            table_span, table_text, cells = acc.append_table(cell_specs)
            all_fn_refs = tuple(dict.fromkeys(fn for c in cells for fn in c.footnote_ids))
            blocks.append(
                SourceBlock(
                    block_id=next_id("tbl"),
                    kind="table",
                    span=table_span,
                    text=table_text,
                    language=detect_block_language(table_text, language),
                    footnote_refs=all_fn_refs,
                    cells=cells,
                )
            )
            continue

        # 4. Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_text = "\n".join(x for x in q_lines if x)
            if q_text:
                span = acc.append_block_text(q_text)
                blocks.append(
                    SourceBlock(
                        block_id=next_id("q"),
                        kind="quote_block",
                        span=span,
                        text=q_text,
                        language=detect_block_language(q_text, language),
                        footnote_refs=tuple(_MD_FN_REF_RE.findall(q_text)),
                    )
                )
            continue

        # 5. List item
        m_li = _MD_LIST_RE.match(line)
        if m_li:
            li_text = m_li.group(1).strip()
            span = acc.append_block_text(li_text)
            blocks.append(
                SourceBlock(
                    block_id=next_id("li"),
                    kind="list_item",
                    span=span,
                    text=li_text,
                    language=detect_block_language(li_text, language),
                    footnote_refs=tuple(_MD_FN_REF_RE.findall(li_text)),
                )
            )
            i += 1
            continue

        # 6. Paragraph (collect contiguous non-structural lines)
        para_lines: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or _MD_HEADING_RE.match(nxt)
                or _MD_FN_DEF_RE.match(nxt)
                or nxt.startswith(">")
                or _MD_LIST_RE.match(lines[i])
                or ("|" in nxt and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(nxt)
            i += 1
        p_text = " ".join(para_lines)
        span = acc.append_block_text(p_text)
        blocks.append(
            SourceBlock(
                block_id=next_id("p"),
                kind="paragraph",
                span=span,
                text=p_text,
                language=detect_block_language(p_text, language),
                footnote_refs=tuple(_MD_FN_REF_RE.findall(p_text)),
            )
        )

    final_blocks = link_bilingual_blocks(blocks) if pair_bilingual else tuple(blocks)
    doc = SourceDocument.create(
        doc_id=doc_id,
        source_format="markdown",
        source_uri=source_uri,
        canonical_text=acc.text,
        blocks=final_blocks,
        language=language,
        domain=domain,
        ingestor_backend="markdown_stdlib",
    )
    return attach_pii_index(doc) if index_pii else doc


# --- HTML Ingestor (Rowspan/Colspan Grid Expansion + News Boilerplate Stripping) ---

_BOILERPLATE_TAGS: frozenset[str] = frozenset({
    "script", "style", "noscript", "nav", "header", "footer", "aside", "form",
    "svg", "iframe", "template", "button", "select", "option", "canvas",
})
_BOILERPLATE_ATTR_TOKENS: frozenset[str] = frozenset({
    "nav", "navbar", "navigation", "sidebar", "footer", "header", "cookie",
    "advert", "advertisement", "ad", "ads", "ad-banner", "promo", "share",
    "share-bar", "social", "related", "related-articles", "breadcrumb",
    "breadcrumbs", "menu", "subscribe", "newsletter", "comments", "comment-box",
    "popup", "modal", "banner",
})


def _is_boilerplate_attrs(attrs: dict[str, str]) -> bool:
    role = attrs.get("role", "").lower()
    if role in ("navigation", "banner", "contentinfo", "complementary", "search"):
        return True
    tokens: set[str] = set()
    for attr_name in ("class", "id"):
        val = attrs.get(attr_name, "").lower()
        for part in re.split(r"[\s_]+", val):
            if part:
                tokens.add(part)
    return bool(tokens & _BOILERPLATE_ATTR_TOKENS)


@dataclass
class _HtmlRawCell:
    text_parts: list[str] = field(default_factory=list)
    rowspan: int = 1
    colspan: int = 1
    is_header: bool = False
    footnote_ids: list[str] = field(default_factory=list)


@dataclass
class _HtmlBlockRecord:
    kind: BlockKind
    text: str = ""
    heading_level: int | None = None
    footnote_id: str | None = None
    footnote_refs: tuple[str, ...] = ()
    raw_table_rows: list[list[_HtmlRawCell]] = field(default_factory=list)


class _StructuredHtmlParser(HTMLParser):
    def __init__(self, *, strip_boilerplate: bool = True) -> None:
        super().__init__(convert_charrefs=True)
        self.strip_boilerplate = strip_boilerplate
        self.records: list[_HtmlBlockRecord] = []
        self._skip_depth: int = 0
        self._in_footnotes_section: int = 0
        self._current_block_tag: str | None = None
        self._current_kind: BlockKind | None = None
        self._current_heading_level: int | None = None
        self._current_footnote_id: str | None = None
        self._current_text: list[str] = []
        self._current_fn_refs: list[str] = []
        self._in_table: bool = False
        self._table_rows: list[list[_HtmlRawCell]] = []
        self._current_row: list[_HtmlRawCell] | None = None
        self._current_cell: _HtmlRawCell | None = None

    def _flush_text_block(self) -> None:
        if self._current_kind is not None:
            text = re.sub(r"\s+", " ", "".join(self._current_text)).strip()
            if text:
                self.records.append(
                    _HtmlBlockRecord(
                        kind=self._current_kind,
                        text=text,
                        heading_level=self._current_heading_level,
                        footnote_id=self._current_footnote_id,
                        footnote_refs=tuple(dict.fromkeys(self._current_fn_refs)),
                    )
                )
        self._current_block_tag = None
        self._current_kind = None
        self._current_heading_level = None
        self._current_footnote_id = None
        self._current_text = []
        self._current_fn_refs = []

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs = {k.lower(): (v or "") for k, v in attrs_list}

        if self._skip_depth > 0:
            self._skip_depth += 1
            return

        if self.strip_boilerplate and (tag in _BOILERPLATE_TAGS or _is_boilerplate_attrs(attrs)):
            # Do not strip footnote sections
            cls_id = (attrs.get("class", "") + " " + attrs.get("id", "")).lower()
            if "footnote" not in cls_id:
                self._skip_depth = 1
                return

        cls_id = (attrs.get("class", "") + " " + attrs.get("id", "")).lower()
        if tag in ("section", "ol", "div") and "footnote" in cls_id:
            self._in_footnotes_section += 1

        if tag == "a":
            href = attrs.get("href", "")
            m = re.match(r"^#(?:fn|footnote)[-:]?([A-Za-z0-9_]+)$", href)
            if m:
                fn_ref = m.group(1)
                if self._current_cell is not None:
                    self._current_cell.footnote_ids.append(fn_ref)
                else:
                    self._current_fn_refs.append(fn_ref)

        if tag == "table":
            self._flush_text_block()
            self._in_table = True
            self._table_rows = []
            return
        if self._in_table:
            if tag == "tr":
                self._current_row = []
                return
            if tag in ("td", "th"):
                if self._current_row is None:
                    self._current_row = []
                try:
                    rs = max(1, int(attrs.get("rowspan", "1") or "1"))
                except ValueError:
                    rs = 1
                try:
                    cs = max(1, int(attrs.get("colspan", "1") or "1"))
                except ValueError:
                    cs = 1
                self._current_cell = _HtmlRawCell(rowspan=rs, colspan=cs, is_header=(tag == "th"))
                return
            if tag == "caption":
                self._current_block_tag = "caption"
                self._current_kind = "caption"
                self._current_text = []
                return
            return

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._flush_text_block()
            self._current_block_tag = tag
            self._current_kind = "heading"
            self._current_heading_level = int(tag[1])
        elif tag == "p":
            self._flush_text_block()
            self._current_block_tag = "p"
            self._current_kind = "footnote" if self._in_footnotes_section > 0 else "paragraph"
            if self._current_kind == "footnote":
                self._current_footnote_id = _extract_fn_id(attrs.get("id", ""))
        elif tag == "li":
            self._flush_text_block()
            self._current_block_tag = "li"
            fn_id = _extract_fn_id(attrs.get("id", ""))
            if self._in_footnotes_section > 0 or fn_id is not None:
                self._current_kind = "footnote"
                self._current_footnote_id = fn_id
            else:
                self._current_kind = "list_item"
        elif tag == "blockquote":
            self._flush_text_block()
            self._current_block_tag = "blockquote"
            self._current_kind = "quote_block"
        elif tag == "figcaption":
            self._flush_text_block()
            self._current_block_tag = "figcaption"
            self._current_kind = "caption"

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if tag in ("section", "ol", "div") and self._in_footnotes_section > 0:
            self._in_footnotes_section -= 1

        if self._in_table:
            if tag in ("td", "th") and self._current_cell is not None:
                if self._current_row is not None:
                    self._current_row.append(self._current_cell)
                self._current_cell = None
                return
            if tag == "tr":
                if self._current_row:
                    self._table_rows.append(self._current_row)
                self._current_row = None
                return
            if tag == "caption" and self._current_block_tag == "caption":
                self._flush_text_block()
                return
            if tag == "table":
                if self._table_rows:
                    self.records.append(_HtmlBlockRecord(kind="table", raw_table_rows=self._table_rows))
                self._in_table = False
                self._table_rows = []
                self._current_row = None
                self._current_cell = None
                return
            return

        if tag == self._current_block_tag:
            self._flush_text_block()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._current_cell is not None:
            self._current_cell.text_parts.append(data)
        elif self._current_kind is not None:
            self._current_text.append(data)


def _extract_fn_id(elem_id: str) -> str | None:
    m = re.match(r"^(?:fn|footnote)[-:]?([A-Za-z0-9_]+)$", elem_id.strip())
    return m.group(1) if m else None


def _expand_html_table_grid(
    rows: Sequence[Sequence[_HtmlRawCell]],
) -> list[tuple[int, int, int, int, bool, tuple[str, ...], tuple[str, ...], str]]:
    """Expand HTML rowspan/colspan cells into exact logical (row, col) grid coordinates + header links."""
    occupied: set[tuple[int, int]] = set()
    placed: list[tuple[int, int, int, int, bool, tuple[str, ...], str]] = []
    col_headers: dict[int, list[str]] = {}
    row_headers: dict[int, list[str]] = {}

    for r_idx, row in enumerate(rows):
        c_idx = 0
        for raw in row:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            text = re.sub(r"\s+", " ", "".join(raw.text_parts)).strip() or "-"
            for dr in range(raw.rowspan):
                for dc in range(raw.colspan):
                    occupied.add((r_idx + dr, c_idx + dc))
            fn_ids = tuple(dict.fromkeys(raw.footnote_ids))
            if raw.is_header:
                if r_idx == 0 or all(c.is_header for c in row):
                    for dc in range(raw.colspan):
                        col_headers.setdefault(c_idx + dc, []).append(text)
                else:
                    for dr in range(raw.rowspan):
                        row_headers.setdefault(r_idx + dr, []).append(text)
            placed.append((r_idx, c_idx, raw.rowspan, raw.colspan, raw.is_header, fn_ids, text))
            c_idx += raw.colspan

    specs: list[tuple[int, int, int, int, bool, tuple[str, ...], tuple[str, ...], str]] = []
    for r, c, rs, cs, is_hdr, fn_ids, text in placed:
        hdrs: list[str] = []
        if not is_hdr:
            for dc in range(cs):
                for h in col_headers.get(c + dc, ()):
                    if h not in hdrs:
                        hdrs.append(h)
            for dr in range(rs):
                for h in row_headers.get(r + dr, ()):
                    if h not in hdrs:
                        hdrs.append(h)
        specs.append((r, c, rs, cs, is_hdr, tuple(hdrs), fn_ids, text))
    return specs


def ingest_html(
    html_text: str,
    *,
    doc_id: str = "html_doc",
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "news",
    strip_boilerplate: bool = True,
    index_pii: bool = True,
    pair_bilingual: bool = True,
) -> SourceDocument:
    """Ingest HTML with rowspan/colspan table expansion and news boilerplate stripping."""
    assert_backend_allowed("html_stdlib")
    parser = _StructuredHtmlParser(strip_boilerplate=strip_boilerplate)
    parser.feed(html_text)
    parser.close()

    acc = _TextAccumulator()
    blocks: list[SourceBlock] = []
    block_idx = 0

    for rec in parser.records:
        block_idx += 1
        if rec.kind == "table":
            specs = _expand_html_table_grid(rec.raw_table_rows)
            if not specs:
                continue
            table_span, table_text, cells = acc.append_table(specs)
            all_fn_refs = tuple(dict.fromkeys(fn for c in cells for fn in c.footnote_ids))
            blocks.append(
                SourceBlock(
                    block_id=f"tbl_{block_idx}",
                    kind="table",
                    span=table_span,
                    text=table_text,
                    language=detect_block_language(table_text, language),
                    footnote_refs=all_fn_refs,
                    cells=cells,
                )
            )
        else:
            span = acc.append_block_text(rec.text)
            blocks.append(
                SourceBlock(
                    block_id=f"{rec.kind}_{block_idx}",
                    kind=rec.kind,
                    span=span,
                    text=rec.text,
                    language=detect_block_language(rec.text, language),
                    heading_level=rec.heading_level,
                    footnote_id=rec.footnote_id,
                    footnote_refs=rec.footnote_refs,
                )
            )

    final_blocks = link_bilingual_blocks(blocks) if pair_bilingual else tuple(blocks)
    doc = SourceDocument.create(
        doc_id=doc_id,
        source_format="html",
        source_uri=source_uri,
        canonical_text=acc.text,
        blocks=final_blocks,
        language=language,
        domain=domain,
        ingestor_backend="html_stdlib",
    )
    return attach_pii_index(doc) if index_pii else doc


def ingest_txt(
    plain_text: str,
    *,
    doc_id: str = "txt_doc",
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    index_pii: bool = True,
    pair_bilingual: bool = True,
) -> SourceDocument:
    """Ingest plain UTF-8 text into paragraph blocks with exact [lo, hi) code-point spans."""
    assert_backend_allowed("txt_stdlib")
    normalized = plain_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]

    acc = _TextAccumulator()
    blocks: list[SourceBlock] = []
    for idx, para in enumerate(raw_paras, start=1):
        span = acc.append_block_text(para)
        blocks.append(
            SourceBlock(
                block_id=f"p_{idx}",
                kind="paragraph",
                span=span,
                text=para,
                language=detect_block_language(para, language),
            )
        )

    final_blocks = link_bilingual_blocks(blocks) if pair_bilingual else tuple(blocks)
    doc = SourceDocument.create(
        doc_id=doc_id,
        source_format="txt",
        source_uri=source_uri,
        canonical_text=acc.text,
        blocks=final_blocks,
        language=language,
        domain=domain,
        ingestor_backend="txt_stdlib",
    )
    return attach_pii_index(doc) if index_pii else doc


__all__ = [
    "detect_block_language",
    "ingest_html",
    "ingest_markdown",
    "ingest_txt",
    "link_bilingual_blocks",
]
