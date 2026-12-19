# SPDX-License-Identifier: Apache-2.0
"""End-to-end TwoTierRouter tests across Daily, Edge Escalation, PDF, DOCX, MD, News HTML & Civic Gov."""

from __future__ import annotations

import io
import zipfile

from opendeaf_doc_translator import (
    DeterministicFastPlanner,
    DoclingDomBBox,
    DoclingDomDocument,
    DoclingDomNode,
    DoclingDomTableCell,
    EdgeR30M17Planner,
    ProDocPlanner,
    TwoTierRouter,
    ingest_docx,
    ingest_html,
    ingest_markdown,
    ingest_pdf,
    ingest_txt,
)


def _civic_docx_bytes() -> bytes:
    doc_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>長者津貼指南</w:t></w:r></w:p>
    <w:p><w:r><w:t>長者可領取兩萬五蚊津貼</w:t></w:r><w:r><w:footnoteReference w:id="1"/></w:r><w:r><w:t>，唔使排隊。</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:trPr><w:tblHeader/></w:trPr>
        <w:tc><w:p><w:r><w:t>階段</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>截止日期</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>第一階段</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>2026-12-18</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    fn_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:footnote w:id="1"><w:p><w:r><w:t>詳情致電1823。</w:t></w:r></w:p></w:footnote>
</w:footnotes>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
        zf.writestr("word/footnotes.xml", fn_xml.encode("utf-8"))
    return buf.getvalue()


def test_router_tier0_daily_fast_path_under_5ms() -> None:
    router = TwoTierRouter()
    doc = ingest_txt("今日天氣幾好。", doc_id="daily_1", domain="general")
    # Warm call + timed call to verify <5ms deterministic fast-path budget
    router.translate(doc)
    res = router.translate(doc)
    assert res.routing.initial_tier == "tier0_deterministic"
    assert res.routing.selected_tier == "tier0_deterministic"
    assert res.routing.escalated_from is None
    assert res.routing.latency_ms < 5.0
    assert res.verification.passed is True
    assert res.gate.action == "emit"
    assert res.gate.frames_emitted_allowed is True


def test_router_tier1_edge_and_dynamic_escalation_to_pro() -> None:
    # 1. General multi-clause everyday utterance -> Tier 1 OpenDeaf-Edge r30m17
    router = TwoTierRouter()
    doc = ingest_txt("我聽朝九點半出門，之後去飲茶，唔會遲到。", doc_id="edge_daily", domain="general")
    res = router.translate(doc)
    assert res.routing.initial_tier == "tier1_edge_r30m17"
    assert res.routing.selected_tier == "tier1_edge_r30m17"
    assert res.verification.passed is True
    assert res.gate.action == "emit"

    # 2. Tier 1 emits low confidence -> escalates automatically to Tier 2 ProDocPlanner
    low_conf_edge = EdgeR30M17Planner(default_confidence=0.55)
    router_esc = TwoTierRouter(tier1_planner=low_conf_edge)
    res_esc = router_esc.translate(doc)
    assert res_esc.routing.initial_tier == "tier1_edge_r30m17"
    assert res_esc.routing.selected_tier == "tier2_pro_doc"
    assert res_esc.routing.escalated_from == "tier1_edge_r30m17"
    assert any(r.startswith("low_confidence:") for r in res_esc.routing.escalation_reasons)
    assert res_esc.verification.passed is True
    assert res_esc.gate.action == "emit"

    # 3. Tier 1 hallucinates a flipped Status6 -> Verifier catches it & escalates to Tier 2 Pro which heals it!
    base_det = DeterministicFastPlanner()

    def _corrupt_edge_model(_prompt, d, led, disc):
        good = base_det.plan(d, led, disc)
        c0_bad = good.clauses[0].model_copy(update={"status": "PROHIBITED"})
        return good.model_copy(update={"clauses": (c0_bad, *good.clauses[1:])})

    router_heal = TwoTierRouter(tier1_planner=EdgeR30M17Planner(model_fn=_corrupt_edge_model))
    res_heal = router_heal.translate(doc)
    assert res_heal.routing.escalated_from == "tier1_edge_r30m17"
    assert res_heal.routing.selected_tier == "tier2_pro_doc"
    assert any(r.startswith("verification_failed:") for r in res_heal.routing.escalation_reasons)
    assert res_heal.verification.passed is True
    assert res_heal.gate.action == "emit"


def test_end_to_end_pdf_docx_markdown_news_html_and_civic() -> None:
    router = TwoTierRouter()

    # 1. PDF (Structured Docling DOM with table + footnote + real bboxes)
    pdf_dom = DoclingDomDocument(
        doc_id="civic_pdf",
        nodes=(
            DoclingDomNode(
                label="title",
                text="財政資助計劃",
                heading_level=1,
                page=1,
                bbox=DoclingDomBBox(x0=40, y0=30, x1=520, y1=70, page=1),
            ),
            DoclingDomNode(
                label="paragraph",
                text="每名申請人可獲不超過 HK$20,000，仲未截止。",
                page=1,
                bbox=DoclingDomBBox(x0=40, y0=90, x1=520, y1=140, page=1),
                footnote_refs=("fn1",),
            ),
            DoclingDomNode(
                label="table",
                page=1,
                bbox=DoclingDomBBox(x0=40, y0=160, x1=520, y1=280, page=1),
                cells=(
                    DoclingDomTableCell(row=0, col=0, text="類別", is_header=True),
                    DoclingDomTableCell(row=0, col=1, text="資助額", is_header=True),
                    DoclingDomTableCell(row=1, col=0, text="長者"),
                    DoclingDomTableCell(row=1, col=1, text="HK$12,500", footnote_ids=("fn1",)),
                ),
            ),
            DoclingDomNode(
                label="footnote",
                text="依據第10B條執行，查詢熱線 1823。",
                page=1,
                bbox=DoclingDomBBox(x0=40, y0=720, x1=520, y1=760, page=1),
                footnote_id="fn1",
            ),
        ),
    )
    pdf_doc = ingest_pdf(pdf_dom, domain="civic_gov")
    pdf_res = router.translate(pdf_doc)
    assert pdf_res.routing.selected_tier == "tier2_pro_doc"
    assert pdf_res.verification.passed is True
    assert pdf_res.gate.action == "emit"
    assert pdf_res.plan.discourse_epochs >= 2  # Table transition triggered epoch reset!

    # 2. DOCX end-to-end
    docx_doc = ingest_docx(_civic_docx_bytes(), doc_id="civic_docx", domain="civic_gov")
    docx_res = router.translate(docx_doc)
    assert docx_res.routing.selected_tier == "tier2_pro_doc"
    assert docx_res.verification.passed is True
    assert docx_res.gate.action == "emit"
    # Verify 兩萬五蚊 -> 25000 HKD preserved in plan
    assert any(
        q.unit_canonical == "HKD" and q.value_num == 25_000 and q.value_den == 1
        for q in docx_res.ledger.quantities
    )

    # 3. Markdown end-to-end
    md = """# 交通及醫療更新

巴士78號改道，請於 18樓 1205室登記[^a]。

| 藥物 | 劑量 |
| --- | --- |
| 止痛藥 | 500mg |

[^a]: 每日服食 1/2粒，切勿過量。
"""
    md_doc = ingest_markdown(md, doc_id="md_e2e", domain="medical")
    md_res = router.translate(md_doc)
    assert md_res.routing.selected_tier == "tier2_pro_doc"
    assert md_res.verification.passed is True
    assert md_res.gate.action == "emit"

    # 4. News HTML end-to-end
    news_html = """<html><body>
      <nav><p>Menu</p></nav>
      <article>
        <h1>股市收市報告</h1>
        <p>恒指升 15.5%，成交 1.2億港元，美匯維持 US$50 水準。</p>
      </article>
      <footer><p>All rights reserved</p></footer>
    </body></html>"""
    html_doc = ingest_html(news_html, doc_id="news_e2e", domain="news")
    html_res = router.translate(html_doc)
    assert html_res.routing.selected_tier == "tier2_pro_doc"
    assert html_res.verification.passed is True
    assert html_res.gate.action == "emit"
    assert {q.unit_canonical for q in html_res.ledger.quantities} >= {"percent", "HKD", "USD"}

    # 5. Civic High-Stakes with OOV + PII MUST fail-closed abstain_to_human with 0 frames & redacted PII!
    strict_pro = ProDocPlanner(
        fallback_planner=DeterministicFastPlanner(known_lexicon={"病人", "服用", "毫克"})
    )
    strict_router = TwoTierRouter(tier2_planner=strict_pro)
    med_doc = ingest_txt(
        "病人 HKID K123456(0) 須服用 Methotrexate 500mg，聯絡 +852 9876-5432。",
        doc_id="oov_pii_med",
        domain="medical",
    )
    med_res = strict_router.translate(med_doc)
    assert med_res.routing.selected_tier == "tier2_pro_doc"
    assert med_res.gate.action == "abstain_to_human"
    assert med_res.gate.frames_emitted_allowed is False
    assert med_res.gate.wire_event["frames"] == 0
    # Verify PII NEVER leaks into abstention redacted_excerpts or wire_event!
    joined_excerpts = " ".join(med_res.gate.redacted_excerpts)
    assert "K123456(0)" not in joined_excerpts and "[HKID]" in joined_excerpts
    assert "9876-5432" not in joined_excerpts and "[HK_PHONE]" in joined_excerpts
    # While canonical_text itself was never mutated
    assert "K123456(0)" in med_res.document.canonical_text
