# SPDX-License-Identifier: Apache-2.0
"""Tests for immutable SourceDocument v2, Unicode code-point spans, ingestors, firewall & PCPD PII."""

from __future__ import annotations

import io
import zipfile

from pydantic import ValidationError
import pytest

from opendeaf_doc_translator import (
    BBox,
    CodePointSpan,
    DoclingDomBBox,
    DoclingDomDocument,
    DoclingDomNode,
    DoclingDomTableCell,
    LicensePolicyError,
    LiveAsrDocumentBuilder,
    SourceDocument,
    assert_backend_allowed,
    audit_imported_modules,
    index_pii_spans,
    ingest_docling_dom,
    ingest_docx,
    ingest_html,
    ingest_markdown,
    ingest_pdf,
    ingest_pdf_pypdf,
    ingest_txt,
)


def _build_test_docx_bytes() -> bytes:
    """Build a minimal valid OOXML DOCX archive in memory with headings, merged table & footnotes."""
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>醫院管理局通告</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>申請人須繳付 HK$12,500</w:t></w:r>
      <w:r><w:footnoteReference w:id="1"/></w:r>
      <w:r><w:t>，聯絡電郵 applicant@example.com。</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:trPr><w:tblHeader/></w:trPr>
        <w:tc><w:p><w:r><w:t>項目</w:t></w:r></w:p></w:tc>
        <w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>收費標準</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>急症室</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>本地居民</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>HK$180</w:t></w:r><w:r><w:footnoteReference w:id="1"/></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc>
        <w:tc><w:p><w:r><w:t>非符合資格人士</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>HK$1,230</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""

    footnotes_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>---</w:t></w:r></w:p></w:footnote>
  <w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:r><w:t>---</w:t></w:r></w:p></w:footnote>
  <w:footnote w:id="1"><w:p><w:r><w:t>依據第10B條生效，長者可豁免。</w:t></w:r></w:p></w:footnote>
</w:footnotes>"""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", document_xml.encode("utf-8"))
        zf.writestr("word/footnotes.xml", footnotes_xml.encode("utf-8"))
    return buf.getvalue()


def _build_minimal_pdf_bytes(text_line: str) -> bytes:
    """Create a tiny valid uncompressed PDF with one text stream for pure-stdlib fallback test."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text_line}) Tj ET".encode("latin-1")
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
        b"4 0 obj << /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream
        + b"\nendstream\nendobj\n%%EOF\n"
    )


def test_source_document_immutability_and_unicode_codepoint_spans() -> None:
    # Include supplementary-plane Unicode code points (U+1F3E5 hospital emoji & U+20000 CJK Ext B)
    raw = "🏥急症室通告𠀀\n\n請於2026-12-18前提交申請。"
    doc = ingest_txt(raw, doc_id="unicode_test")
    assert doc.schema_version == "opendeaf.source_doc.v2"
    assert doc.sha256 == SourceDocument.compute_sha256(doc.canonical_text)
    assert len(doc.blocks) == 2

    for blk in doc.blocks:
        assert doc.canonical_text[blk.span.lo : blk.span.hi] == blk.text
        assert doc.slice_span(blk.span) == blk.text
        assert blk.page is None and blk.bbox is None

    # Verify strict frozen immutability
    with pytest.raises(ValidationError):
        doc.canonical_text = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        BBox(x0=0.0, y0=0.0, x1=0.0, y1=0.0, page=1)


def test_license_firewall_blocks_agpl_and_nc_backends() -> None:
    for blocked in ("mineru", "MinerU", "magic-pdf", "ultralytics", "pymupdf", "fitz", "nougat", "marker"):
        with pytest.raises(LicensePolicyError):
            assert_backend_allowed(blocked)
        with pytest.raises(LicensePolicyError):
            ingest_pdf(b"%PDF-1.4", backend=blocked)

    for allowed in ("docling", "pypdf", "stdlib", "zipfile_xml", "auto"):
        assert assert_backend_allowed(allowed)

    offenders = audit_imported_modules(["json", "pydantic", "fitz.utils", "ultralytics.yolo"])
    assert offenders == ["fitz.utils", "ultralytics.yolo"]
    with pytest.raises(LicensePolicyError):
        audit_imported_modules(["mineru.cli"], strict=True)


def test_pdf_docling_dom_preserves_structure_without_markdown_flattening() -> None:
    # Spy Docling-like object whose export_to_markdown() blows up if ever called!
    class _SpyProv:
        def __init__(self, page_no: int, l: float, t: float, r: float, b: float) -> None:
            self.page_no = page_no
            self.bbox = type("BB", (), {"l": l, "t": t, "r": r, "b": b, "coord_origin": "TOPLEFT"})()

    class _SpyCell:
        def __init__(self, r0: int, r1: int, c0: int, c1: int, text: str, col_hdr: bool = False, fns=()) -> None:
            self.start_row_offset_idx = r0
            self.end_row_offset_idx = r1
            self.start_col_offset_idx = c0
            self.end_col_offset_idx = c1
            self.text = text
            self.column_header = col_hdr
            self.row_header = False
            self.footnote_ids = fns

    class _SpyItem:
        def __init__(self, label: str, text: str = "", prov=None, data=None, level=None, fn_id=None) -> None:
            self.label = label
            self.text = text
            self.prov = [prov] if prov else []
            self.data = data
            self.level = level
            self.footnote_id = fn_id

    class _SpyDoclingDoc:
        def export_to_markdown(self) -> str:
            raise AssertionError("MUST NOT flatten structured PDF via export_to_markdown()!")

        def iterate_items(self):
            tbl_data = type(
                "TblData",
                (),
                {
                    "table_cells": [
                        _SpyCell(0, 1, 0, 1, "類別", col_hdr=True),
                        _SpyCell(0, 1, 1, 2, "金額", col_hdr=True),
                        _SpyCell(1, 3, 0, 1, "長者醫療券"),
                        _SpyCell(1, 2, 1, 2, "HK$2,000", fns=("fn1",)),
                        _SpyCell(2, 3, 1, 2, "HK$2,500", fns=("fn1",)),
                    ]
                },
            )()
            return [
                (_SpyItem("title", "2026年財政預算案", _SpyProv(1, 50, 40, 500, 80), level=1), 0),
                (_SpyItem("table", "", _SpyProv(1, 50, 100, 520, 260), data=tbl_data), 0),
                (_SpyItem("footnote", "適用於年滿65歲香港居民。", _SpyProv(1, 50, 720, 500, 750), fn_id="fn1"), 0),
            ]

    doc = ingest_docling_dom(_SpyDoclingDoc(), doc_id="budget_pdf", domain="civic_gov")
    assert doc.source_format == "pdf"
    assert [b.kind for b in doc.blocks] == ["heading", "table", "footnote"]
    assert doc.blocks[0].heading_level == 1
    assert doc.blocks[0].bbox is not None and doc.blocks[0].bbox.page == 1
    tbl = doc.blocks[1]
    assert len(tbl.cells) == 5
    merged = next(c for c in tbl.cells if c.text == "長者醫療券")
    assert merged.rowspan == 2 and merged.colspan == 1
    amt = next(c for c in tbl.cells if c.text == "HK$2,000")
    assert amt.headers == ("金額",)
    assert amt.footnote_ids == ("fn1",)
    assert doc.slice_span(amt.span) == "HK$2,000"
    assert doc.blocks[2].footnote_id == "fn1"

    # Also test DoclingDomDocument directly + pypdf fallback (mock reader + stdlib minimal PDF)
    dom = DoclingDomDocument(
        doc_id="dom_direct",
        nodes=(
            DoclingDomNode(
                label="section_header",
                text="第一節",
                heading_level=2,
                page=2,
                bbox=DoclingDomBBox(x0=10, y0=20, x1=200, y1=40, page=2),
            ),
            DoclingDomNode(
                label="table",
                page=2,
                bbox=DoclingDomBBox(x0=10, y0=50, x1=400, y1=180, page=2),
                cells=(
                    DoclingDomTableCell(row=0, col=0, text="項目", is_header=True),
                    DoclingDomTableCell(row=0, col=1, text="費用", is_header=True),
                    DoclingDomTableCell(row=1, col=0, text="申請費"),
                    DoclingDomTableCell(row=1, col=1, text="HK$250"),
                ),
            ),
        ),
    )
    doc2 = ingest_pdf(dom, domain="civic_gov")
    assert doc2.blocks[0].page == 2 and doc2.blocks[1].cells[3].headers == ("費用",)

    # Mock pypdf reader fallback
    fake_reader = type(
        "FakePdfReader",
        (),
        {"pages": [type("P", (), {"extract_text": lambda self: "Page one text\n\nSecond paragraph."})()]},
    )()
    doc3 = ingest_pdf_pypdf(b"%PDF-1.4", pypdf_reader=fake_reader, doc_id="pypdf_mock")
    assert len(doc3.blocks) == 2 and doc3.blocks[0].page == 1 and doc3.blocks[0].bbox is None

    # Pure-stdlib uncompressed PDF bytes fallback
    raw_pdf = _build_minimal_pdf_bytes("Cap. 1 Section 10B bilingual notice")
    doc4 = ingest_pdf_pypdf(raw_pdf, doc_id="stdlib_pdf_test")
    assert "Cap. 1 Section 10B" in doc4.canonical_text


def test_docx_pure_stdlib_headings_merged_table_and_footnotes() -> None:
    docx_bytes = _build_test_docx_bytes()
    doc = ingest_docx(docx_bytes, doc_id="ha_notice_docx", domain="medical")
    assert doc.source_format == "docx"
    assert doc.ingestor_backend == "zipfile_xml"
    assert [b.kind for b in doc.blocks] == ["heading", "paragraph", "table", "footnote"]

    h1 = doc.blocks[0]
    assert h1.heading_level == 1 and h1.text == "醫院管理局通告"
    p1 = doc.blocks[1]
    assert p1.footnote_refs == ("1",)

    tbl = doc.blocks[2]
    # Header row has gridSpan=2 on "收費標準"
    hdr_span = next(c for c in tbl.cells if c.text == "收費標準")
    assert hdr_span.colspan == 2 and hdr_span.is_header is True
    # "急症室" has vMerge restart + continue -> rowspan=2
    vmerged = next(c for c in tbl.cells if c.text == "急症室")
    assert vmerged.rowspan == 2 and vmerged.row == 1 and vmerged.col == 0
    fee_cell = next(c for c in tbl.cells if c.text == "HK$180")
    assert fee_cell.headers == ("收費標準",)
    assert fee_cell.footnote_ids == ("1",)
    assert doc.slice_span(fee_cell.span) == "HK$180"

    # Footnote extracted from word/footnotes.xml (separators -1 and 0 filtered out)
    fn = doc.blocks[3]
    assert fn.footnote_id == "1" and "第10B條" in fn.text

    # Email inside paragraph indexed non-destructively
    assert any(p.category == "email" for p in doc.pii_spans)
    assert "applicant@example.com" in doc.canonical_text
    assert "[EMAIL]" in doc.redacted_excerpt(p1.span)


def test_markdown_and_html_ingestors_tables_footnotes_and_boilerplate() -> None:
    md = """# 醫療券計劃

長者每年可獲 HK$2,000 醫療券[^1]，支援 mixed ZH+EN paragraphs。

| 項目 | 金額 |
| --- | --- |
| 基本津貼 | HK$2,000[^1] |
| 獎賞 | HK$500 |

[^1]: 詳見第10B條及致電1823查詢。
"""
    md_doc = ingest_markdown(md, doc_id="md_civic", domain="civic_gov")
    assert [b.kind for b in md_doc.blocks] == ["heading", "paragraph", "table", "footnote"]
    assert md_doc.blocks[0].heading_level == 1
    assert md_doc.blocks[1].footnote_refs == ("1",)
    assert md_doc.blocks[3].footnote_id == "1"
    for b in md_doc.blocks:
        assert md_doc.slice_span(b.span) == b.text

    html = """<!doctype html>
<html>
<head><script>alert('ad');</script><style>.x{color:red}</style></head>
<body>
  <nav class="navbar"><p>Home | Politics | Subscribe</p></nav>
  <aside class="ad-banner"><p>BUY NOW 50% OFF</p></aside>
  <article>
    <h1>天文台發出八號風球</h1>
    <p>天文台表示，市民應留在室內<a href="#fn1">[1]</a>。</p>
    <table>
      <tr><th>區域</th><th colspan="2">風速</th></tr>
      <tr><td rowspan="2">維港</td><td>平均</td><td>65km/h</td></tr>
      <tr><td>陣風</td><td>90km/h</td></tr>
    </table>
    <section class="footnotes">
      <ol><li id="fn1">緊急求助請致電999。</li></ol>
    </section>
  </article>
  <footer><p>Copyright 2026 News Corp</p></footer>
</body>
</html>"""
    html_doc = ingest_html(html, doc_id="news_html", domain="news")
    # Boilerplate stripped
    assert "BUY NOW" not in html_doc.canonical_text
    assert "Subscribe" not in html_doc.canonical_text
    assert "Copyright 2026" not in html_doc.canonical_text
    assert "alert" not in html_doc.canonical_text

    # Article structure & rowspan/colspan grid preserved!
    tbl = next(b for b in html_doc.blocks if b.kind == "table")
    hdr_wind = next(c for c in tbl.cells if c.text == "風速")
    assert hdr_wind.col == 1 and hdr_wind.colspan == 2
    harbour = next(c for c in tbl.cells if c.text == "維港")
    assert harbour.row == 1 and harbour.col == 0 and harbour.rowspan == 2
    # Row 2 ("陣風") must be pushed right to col=1 because (2,0) is occupied by rowspan!
    gust_lbl = next(c for c in tbl.cells if c.text == "陣風")
    gust_val = next(c for c in tbl.cells if c.text == "90km/h")
    assert gust_lbl.row == 2 and gust_lbl.col == 1
    assert gust_val.row == 2 and gust_val.col == 2
    assert gust_val.headers == ("風速",)


def test_live_asr_builder_monotonic_spans_and_nbest() -> None:
    builder = LiveAsrDocumentBuilder(doc_id="live_meeting")
    b1 = builder.append_turn(
        "各位市民早晨",
        start_ms=0,
        end_ms=1400,
        speaker_id="spk_1",
        confidence=0.95,
        nbest=(("各位市民早晨", 0.95), ("各位市民早安", 0.04)),
    )
    snap1 = builder.snapshot()
    b2 = builder.append_turn(
        "今日氣溫二十五度",
        start_ms=1500,
        end_ms=3200,
        speaker_id="spk_1",
        confidence=0.92,
    )
    snap2 = builder.snapshot()

    # Prefix span immutability invariant
    assert snap1.blocks[0].span == snap2.blocks[0].span == b1.span
    assert snap2.slice_span(b1.span) == "各位市民早晨"
    assert b2.span.lo >= b1.span.hi
    assert snap2.slice_span(b2.span) == "今日氣溫二十五度"
    assert snap2.blocks[0].asr_meta is not None
    assert len(snap2.blocks[0].asr_meta.nbest) == 2

    # Regressing timestamp must be rejected
    with pytest.raises(ValueError):
        builder.append_turn("倒退", start_ms=1000, end_ms=1200)


def test_pcpd_pii_non_destructive_and_excludes_public_hotlines() -> None:
    text = (
        "病人陳大文，HKID A123456(7)，手提 +852 9123-4567，"
        "銀行戶口 012-345-6-789012-3，電郵 chan@example.com。"
        "緊急求助請打 999，政府熱線 1823，防騙熱線 18222。"
    )
    doc = ingest_txt(text, doc_id="pii_test", domain="medical")
    # canonical_text is NEVER mutated!
    assert doc.canonical_text == text
    assert "A123456(7)" in doc.canonical_text
    assert "+852 9123-4567" in doc.canonical_text
    assert "012-345-6-789012-3" in doc.canonical_text
    assert "chan@example.com" in doc.canonical_text

    categories = {p.category for p in doc.pii_spans}
    assert categories == {"hkid", "hk_phone", "bank_account", "email"}
    # Public hotlines MUST NOT be indexed as PII
    pii_surfaces = {doc.slice_span(p.span) for p in doc.pii_spans}
    assert not any(h in s for h in ("999", "1823", "18222") for s in pii_surfaces)

    # Redacted excerpt masks all PII while keeping public hotlines visible
    excerpt = doc.redacted_excerpt()
    assert "A123456(7)" not in excerpt and "[HKID]" in excerpt
    assert "9123-4567" not in excerpt and "[HK_PHONE]" in excerpt
    assert "789012" not in excerpt and "[BANK_ACCOUNT]" in excerpt
    assert "chan@hk.org" not in excerpt and "[EMAIL]" in excerpt
    assert "999" in excerpt and "1823" in excerpt and "18222" in excerpt

    # Partial overlap excerpt NEVER leaks half an HKID
    hkid_pii = next(p for p in doc.pii_spans if p.category == "hkid")
    partial = doc.redacted_excerpt(CodePointSpan(lo=hkid_pii.span.lo - 2, hi=hkid_pii.span.lo + 4))
    assert "A123" not in partial and "[HKID]" in partial
    assert index_pii_spans("致電 999 或 1823 或 18222") == ()
