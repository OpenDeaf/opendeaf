# SPDX-License-Identifier: Apache-2.0
"""Comprehensive FastAPI TestClient suite for Pillar B `/api/v3/doc` endpoints."""

from __future__ import annotations

import hashlib
import io
import zipfile

from fastapi.testclient import TestClient
import pytest

from opendeaf_bridge import main as bridge_main
from opendeaf_bridge.doc_api import MAX_UPLOAD_BYTES


@pytest.fixture
def client() -> TestClient:
    with TestClient(bridge_main.app) as test_client:
        yield test_client


def _build_minimal_docx_bytes() -> bytes:
    """Create a real minimal OOXML .docx archive in memory (heading + paragraph + table + footnote)."""
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>長者津貼申請須知</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>合資格長者可領取 HK$12,500 津貼</w:t></w:r>
      <w:r><w:footnoteReference w:id="1"/></w:r>
      <w:r><w:t>，唔使親身排隊。</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:trPr><w:tblHeader/></w:trPr>
        <w:tc><w:p><w:r><w:t>階段</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>資助金額</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>第一階段</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>HK$2,500</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    footnotes_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:footnote w:id="1">
    <w:p><w:r><w:t>查詢請致電 1823。</w:t></w:r></w:p>
  </w:footnote>
</w:footnotes>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", document_xml.encode("utf-8"))
        zf.writestr("word/footnotes.xml", footnotes_xml.encode("utf-8"))
    return buf.getvalue()


def _build_minimal_pdf_bytes(line: str) -> bytes:
    """Create a tiny valid uncompressed PDF in memory for pure-stdlib PDF ingestion tests."""
    stream = f"BT /F1 12 Tf 72 720 Td ({line}) Tj ET".encode("latin-1")
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
        b"4 0 obj << /Length "
        + str(len(stream)).encode("ascii")
        + b" >>\nstream\n"
        + stream
        + b"\nendstream\nendobj\n%%EOF\n"
    )


def test_doc_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v3/doc/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "package": "opendeaf_doc_translator",
        "supported_formats": ["txt", "md", "html", "docx", "pdf"],
        "license_firewall": "apache-2.0-clean-room",
    }


def test_translate_hk_cantonese_news_html_strips_boilerplate_and_emits_stream_payloads(
    client: TestClient,
) -> None:
    news_html = """<!DOCTYPE html>
<html lang="zh-HK">
<head><title>港聞速遞</title><style>.ad{display:block;}</style></head>
<body>
  <header><p>導覽列主選單</p></header>
  <nav><p>熱門新聞 立即訂閱</p></nav>
  <div class="ad-banner"><p>限時優惠廣告內容</p></div>
  <article>
    <h1>香港週末天氣及交通消息</h1>
    <p>今日天氣幾好，市民可以去公園散步。</p>
    <p>港鐵維持正常班次，車費維持 HK$12，恒指上升 15.5%。</p>
  </article>
  <aside class="sidebar"><p>延伸閱讀推薦</p></aside>
  <footer><p>版權所有 2026 模擬媒體</p></footer>
  <script>console.log("tracking_pixel");</script>
</body>
</html>"""

    resp = client.post(
        "/api/v3/doc/translate",
        json={
            "text": news_html,
            "format": "html",
            "sign_language": "hksl",
            "domain": "news",
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["document_id"]
    assert len(body["source_sha256"]) == 64
    assert body["source_format"] == "html"
    assert body["block_count"] == 3
    assert body["pii_span_count"] == 0
    assert body["tier_used"] == "tier2_pro_doc"
    assert body["escalation_reason"] is None
    assert isinstance(body["latency_ms"], (int, float)) and body["latency_ms"] >= 0.0
    assert body["abstain"] is False
    assert body["abstain_reason"] is None
    assert body["is_high_stakes"] is False
    assert body["verification"]["passed"] is True
    assert body["verification"]["violations"] == []
    assert set(body["verification"]["checked_rules"]) == {"V1", "V2", "V3", "V4", "V5", "V6"}

    # Boilerplate must be completely stripped from excerpt and clauses
    all_clause_text = " ".join(c["text"] for c in body["clauses"])
    for stripped_phrase in (
        "導覽列主選單",
        "熱門新聞",
        "限時優惠廣告內容",
        "延伸閱讀推薦",
        "版權所有",
        "tracking_pixel",
    ):
        assert stripped_phrase not in body["redacted_excerpt"]
        assert stripped_phrase not in all_clause_text

    # Real article content preserved
    assert "香港週末天氣及交通消息" in all_clause_text
    assert "今日天氣幾好" in all_clause_text
    assert len(body["clauses"]) >= 4

    # Every emitted clause has a strict MotionV3SynthesisCommand-compatible stream_payload
    for clause in body["clauses"]:
        assert clause["clause_id"]
        assert clause["text"]
        assert clause["status6"] == "ASSERTED"
        assert clause["nmm_controls"]["sign_language"] == "hksl"
        assert clause["nmm_controls"]["use_headshake"] is False
        assert clause["gloss_tokens"]
        sp = clause["stream_payload"]
        assert sp is not None
        assert "[HEADSHAKE_NEG]" not in sp["nmm_tags"]
        validated = bridge_main.MotionV3SynthesisCommand.model_validate(sp)
        assert validated.type == "synthesize"
        assert validated.sign_language == "hksl"
        assert validated.plan is not None and len(validated.plan) == 1
        assert validated.text[validated.plan[0].char_start : validated.plan[0].char_end] == validated.plan[0].text

    # Exact zero-float rational quantities preserved (HK$12 and 15.5% = 31/2)
    qty_by_unit = {q["unit_canonical"]: q for q in body["quantities"]}
    assert qty_by_unit["HKD"]["value_num"] == 12
    assert qty_by_unit["HKD"]["value_den"] == 1
    assert type(qty_by_unit["HKD"]["value_num"]) is int
    assert type(qty_by_unit["HKD"]["value_den"]) is int
    assert qty_by_unit["percent"]["value_num"] == 31
    assert qty_by_unit["percent"]["value_den"] == 2


def test_translate_hk_gov_markdown_exact_numerals_status6_and_passive_role(
    client: TestClient,
) -> None:
    gov_md = """# 香港特區政府醫療資助通告

本計劃不斷進步，每名申請人可獲 HK$12,500 津貼。

病人畀醫生轉介到專科門診，現時仲未截止，長者唔使排隊。
"""
    resp = client.post(
        "/api/v3/doc/translate",
        json={
            "text": gov_md,
            "format": "md",
            "sign_language": "hksl",
            "domain": "civic",
            "civic_strict": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["source_format"] == "markdown"
    assert body["domain"] == "civic_gov"
    assert body["tier_used"] == "tier2_pro_doc"
    assert body["is_high_stakes"] is True
    assert body["verification"]["passed"] is True
    assert body["verification"]["violations"] == []
    assert body["abstain"] is False
    assert body["abstain_reason"] is None

    # 1. Exact zero-float numeral preservation for HK$12,500
    hkd_quantities = [q for q in body["quantities"] if q["unit_canonical"] == "HKD"]
    assert len(hkd_quantities) == 1
    q_hkd = hkd_quantities[0]
    assert q_hkd["value_num"] == 12_500
    assert q_hkd["value_den"] == 1
    assert type(q_hkd["value_num"]) is int
    assert type(q_hkd["value_den"]) is int
    assert q_hkd["range_hi_num"] is None
    assert "港元" in q_hkd["glosses"]

    # Helper to find clauses by substring
    def _clause_containing(sub: str) -> dict:
        matches = [c for c in body["clauses"] if sub in c["text"]]
        assert matches, f"No clause containing {sub!r} in {[c['text'] for c in body['clauses']]}"
        return matches[0]

    # 2. Zero false negation on 不斷進步 -> ASSERTED + neg_backward_tilt=False + use_headshake=False
    c_progress = _clause_containing("不斷進步")
    assert c_progress["status6"] == "ASSERTED"
    assert c_progress["nmm_controls"]["neg_backward_tilt"] is False
    assert c_progress["nmm_controls"]["use_headshake"] is False
    assert not (set(c_progress["gloss_tokens"]) & {"唔", "不", "未", "不可以", "唔使"})

    # 3. Exact NOT_YET on 仲未
    c_not_yet = _clause_containing("仲未")
    assert c_not_yet["status6"] == "NOT_YET"
    assert "未" in c_not_yet["gloss_tokens"]
    assert c_not_yet["nmm_controls"]["use_headshake"] is False

    # 4. Exact NOT_REQUIRED on 唔使
    c_not_req = _clause_containing("唔使")
    assert c_not_req["status6"] == "NOT_REQUIRED"
    assert "唔使" in c_not_req["gloss_tokens"]
    assert c_not_req["nmm_controls"]["use_headshake"] is False

    # 5. Cantonese passive role inversion preserved: 病人畀醫生轉介 -> actor=醫生, recipient=病人
    c_passive = _clause_containing("病人畀醫生轉介")
    assert len(c_passive["directional_arcs"]) == 1
    arc = c_passive["directional_arcs"][0]
    assert arc["verb_gloss"] == "轉介"
    assert arc["actor_surface"] == "醫生"
    assert arc["recipient_surface"] == "病人"
    assert arc["actor_locus"] != arc["recipient_locus"]

    roles_by_entity = {a["entity"]: a for a in c_passive["loci_assignments"]}
    assert roles_by_entity["醫生"]["role"] == "actor"
    assert roles_by_entity["病人"]["role"] == "recipient"
    assert roles_by_entity["醫生"]["slot"] == arc["actor_locus"]
    assert roles_by_entity["病人"]["slot"] == arc["recipient_locus"]

    # Civic strict stream payloads carry civic_receipt_v1 capability & pass strict validation
    for clause in body["clauses"]:
        sp = clause["stream_payload"]
        assert sp is not None
        assert "civic_receipt_v1" in sp["capabilities"]
        assert sp["is_high_stakes"] is True
        bridge_main.MotionV3SynthesisCommand.model_validate(sp)


def test_upload_real_in_memory_docx_and_pdf_documents(client: TestClient) -> None:
    docx_bytes = _build_minimal_docx_bytes()
    resp = client.post(
        "/api/v3/doc/upload",
        files={
            "file": (
                "hk_elderly_notice.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
        data={"domain": "civic", "sign_language": "hksl", "civic_strict": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["source_format"] == "docx"
    assert body["ingestor_backend"] == "zipfile_xml"
    assert body["block_count"] == 4  # heading + paragraph + table + footnote
    assert body["pii_span_count"] == 0  # Public hotline 1823 must NOT be flagged as PII!
    assert body["tier_used"] == "tier2_pro_doc"
    assert body["verification"]["passed"] is True
    assert body["abstain"] is False
    assert body["is_high_stakes"] is True

    # Quantities from both body paragraph (HK$12,500) and table cell (HK$2,500) and hotline (1823)
    hkd_vals = sorted(
        (q["value_num"], q["value_den"])
        for q in body["quantities"]
        if q["unit_canonical"] == "HKD"
    )
    assert hkd_vals == [(2_500, 1), (12_500, 1)]
    assert any(q["kind"] == "phone_hotline" and q["literal_id"] == "1823" for q in body["quantities"])
    assert any(c["status6"] == "NOT_REQUIRED" for c in body["clauses"])

    # Also verify minimal uncompressed .pdf upload works cleanly through clean-room ingest_pdf
    pdf_bytes = _build_minimal_pdf_bytes("Community notice fee HK$300")
    pdf_resp = client.post(
        "/api/v3/doc/upload",
        files={"file": ("notice.pdf", pdf_bytes, "application/pdf")},
        data={"domain": "general"},
    )
    assert pdf_resp.status_code == 200
    pdf_body = pdf_resp.json()
    assert pdf_body["source_format"] == "pdf"
    assert pdf_body["tier_used"] == "tier2_pro_doc"
    assert pdf_body["verification"]["passed"] is True
    assert pdf_body["abstain"] is False
    assert any(q["unit_canonical"] == "HKD" and q["value_num"] == 300 for q in pdf_body["quantities"])


def test_high_stakes_bilingual_conflict_and_ambiguous_pronoun_fail_closed_abstain(
    client: TestClient,
) -> None:
    # 1. Cap. 1 Section 10B bilingual conflict (ZH PROHIBITED + HK$500 vs EN NOT_REQUIRED + US$500)
    bilingual_conflict = (
        "市民不得進入限制區，罰款 HK$500。\n\n"
        "Citizens need not enter the restricted zone, fee US$500.\n"
    )
    resp = client.post(
        "/api/v3/doc/translate",
        json={
            "text": bilingual_conflict,
            "format": "auto",
            "domain": "legal",
            "civic_strict": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["abstain"] is True
    assert body["is_high_stakes"] is True
    assert body["frames_emitted_allowed"] is False
    assert body["gate_action"] == "abstain_to_human"
    assert body["wire_event"]["type"] == "abstain"
    assert body["wire_event"]["frames"] == 0
    assert body["abstain_reason"] is not None
    assert "V6_SECTION_10B_CONFLICT" in body["abstain_reason"]
    assert body["verification"]["passed"] is False
    assert body["verification"]["rules"]["V6"]["passed"] is False
    assert any(v["code"] == "V6_SECTION_10B_CONFLICT" for v in body["verification"]["violations"])
    # Fail-closed: ZERO stream payloads emitted when abstaining!
    assert all(c["stream_payload"] is None for c in body["clauses"])

    # 2. High-stakes medical text with ambiguous 3P pronoun + PCPD PII redaction
    ambiguous_med = "醫生同病人 HKID K123456(0) 見面，佢要食藥 500mg，聯絡 +852 9876-5432。"
    resp_med = client.post(
        "/api/v3/doc/translate",
        json={
            "text": ambiguous_med,
            "format": "txt",
            "domain": "medical",
            "civic_strict": True,
        },
    )
    assert resp_med.status_code == 200
    med_body = resp_med.json()

    assert med_body["abstain"] is True
    assert med_body["is_high_stakes"] is True
    assert med_body["frames_emitted_allowed"] is False
    assert med_body["abstain_reason"] is not None
    assert "ambiguous_pronoun_in_high_stakes" in med_body["abstain_reason"]
    assert all(c["stream_payload"] is None for c in med_body["clauses"])

    # PCPD non-destructive PII protection: raw PII never leaks into redacted_excerpt or clause texts
    assert med_body["pii_span_count"] == 2
    assert "K123456(0)" not in med_body["redacted_excerpt"]
    assert "9876-5432" not in med_body["redacted_excerpt"]
    assert "[HKID]" in med_body["redacted_excerpt"]
    assert "[HK_PHONE]" in med_body["redacted_excerpt"]
    for c in med_body["clauses"]:
        assert "K123456(0)" not in c["text"]
        assert "9876-5432" not in c["text"]

    # Source SHA-256 still binds the unmutated canonical text
    assert med_body["source_sha256"] == hashlib.sha256(ambiguous_med.encode("utf-8")).hexdigest()


def test_tier0_fast_path_and_civic_strict_prevents_downgrade(client: TestClient) -> None:
    # Simple daily single-clause utterance routes to Tier 0 deterministic fast-path
    resp = client.post(
        "/api/v3/doc/translate",
        json={"text": "今日天氣幾好。", "format": "auto", "domain": "general"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["tier_used"] == "tier0_deterministic"
    assert body["abstain"] is False
    assert body["is_high_stakes"] is False

    # civic_strict=True promotes domain and refuses client tier_hint downgrade to tier0
    strict_resp = client.post(
        "/api/v3/doc/translate",
        json={
            "text": "今日天氣幾好。",
            "format": "txt",
            "domain": "general",
            "civic_strict": True,
            "tier_hint": "tier0",
        },
    )
    assert strict_resp.status_code == 200
    strict_body = strict_resp.json()
    assert strict_body["tier_used"] == "tier2_pro_doc"
    assert strict_body["domain"] == "civic_gov"
    assert strict_body["is_high_stakes"] is True


def test_upload_rejects_oversized_unsupported_malformed_and_prohibited_license_backend(
    client: TestClient,
) -> None:
    # 1. Oversized upload (> 10 MB) -> 413
    oversized = b"a" * (MAX_UPLOAD_BYTES + 1)
    resp_big = client.post(
        "/api/v3/doc/upload",
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert resp_big.status_code == 413

    # 2. Unsupported file formats -> 400
    for filename, mime in (
        ("archive.zip", "application/zip"),
        ("photo.png", "image/png"),
        ("slides.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("payload.exe", "text/plain"),
    ):
        resp_bad = client.post(
            "/api/v3/doc/upload",
            files={"file": (filename, b"dummy content", mime)},
        )
        assert resp_bad.status_code == 400, f"Expected 400 for {filename}, got {resp_bad.status_code}"

    # 3. Empty upload -> 400
    resp_empty = client.post(
        "/api/v3/doc/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert resp_empty.status_code == 400

    # 4. Malformed .docx archive -> 400
    resp_corrupt = client.post(
        "/api/v3/doc/upload",
        files={
            "file": (
                "corrupt.docx",
                b"not a real zip archive",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert resp_corrupt.status_code == 400

    # 5. Prohibited AGPL/NC PDF backend blocked by Track C License Firewall -> 400
    pdf_bytes = _build_minimal_pdf_bytes("Clean room firewall check")
    for prohibited in ("mineru", "pymupdf", "fitz", "ultralytics"):
        resp_fw = client.post(
            "/api/v3/doc/upload",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
            data={"pdf_backend": prohibited},
        )
        assert resp_fw.status_code == 400, f"LicenseFirewall failed to block {prohibited}"
        assert "License Firewall" in resp_fw.json()["detail"] or "prohibited" in resp_fw.json()["detail"].lower()


def test_auto_format_dynamic_escalation_text_uploads_and_motion_stream_handshake(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Auto-format detection across html, md, txt
    r_html = client.post(
        "/api/v3/doc/translate",
        json={"text": "<article><h1>通知</h1><p>今日天氣幾好。</p></article>", "format": "auto"},
    )
    assert r_html.status_code == 200 and r_html.json()["source_format"] == "html"

    r_md = client.post(
        "/api/v3/doc/translate",
        json={"text": "# 通知\n\n今日天氣幾好。", "format": "auto"},
    )
    assert r_md.status_code == 200 and r_md.json()["source_format"] == "markdown"

    # 2. Dynamic escalation from Tier 1 Edge -> Tier 2 Pro populates escalation_reason
    r_esc = client.post(
        "/api/v3/doc/translate",
        json={"text": "爸爸同媽媽傾計，佢去飲茶。", "format": "txt", "domain": "general"},
    )
    assert r_esc.status_code == 200
    esc_body = r_esc.json()
    assert esc_body["initial_tier"] == "tier1_edge_r30m17"
    assert esc_body["tier_used"] == "tier2_pro_doc"
    assert esc_body["escalated_from"] == "tier1_edge_r30m17"
    assert esc_body["escalation_reason"] is not None
    assert "ambiguous_pronoun" in esc_body["escalation_reason"]
    assert esc_body["abstain"] is False

    # 3. Invalid translate inputs rejected cleanly (422 for schema, 400 for bad tier_hint)
    assert client.post("/api/v3/doc/translate", json={"text": "   "}).status_code == 422
    assert client.post("/api/v3/doc/translate", json={"text": "你好", "format": "docx"}).status_code == 422
    assert client.post("/api/v3/doc/translate", json={"text": "你好", "tier_hint": "tier99"}).status_code == 400

    # 4. Upload .md, .html, .txt files cleanly through /api/v3/doc/upload
    for fname, mime, payload, expected_fmt in (
        ("guide.md", "text/markdown", "# 標題\n\n市民唔使排隊。".encode("utf-8"), "markdown"),
        ("news.html", "text/html", "<article><p>今日天氣幾好。</p></article>".encode("utf-8"), "html"),
        ("note.txt", "text/plain", "今日天氣幾好。".encode("utf-8"), "txt"),
    ):
        ru = client.post("/api/v3/doc/upload", files={"file": (fname, payload, mime)})
        assert ru.status_code == 200
        assert ru.json()["source_format"] == expected_fmt
        assert ru.json()["verification"]["passed"] is True

    # 5. End-to-end wire compatibility: emitted stream_payload is accepted by /api/v3/motion/stream
    for name in ("VAE_CKPT", "CFM_CKPT", "TEXT_ENCODER", "DEVICE", "DTYPE", "SAMPLES_DIR"):
        monkeypatch.delenv(f"OPENDEAF_V3_{name}", raising=False)
    monkeypatch.setattr(bridge_main, "motion_v3_runtime", bridge_main.MotionV3Runtime())

    r_ok = client.post(
        "/api/v3/doc/translate",
        json={"text": "we eat dinner at home", "format": "txt", "domain": "general"},
    )
    assert r_ok.status_code == 200
    sp = r_ok.json()["clauses"][0]["stream_payload"]
    assert sp is not None
    with client.websocket_connect("/api/v3/motion/stream") as ws:
        ws.send_json(sp)
        msg = ws.receive_json()
        # With unconfigured checkpoints, stream reaches model dispatch (NOT invalid_request / safety_blocked)
        assert msg["type"] == "error"
        assert msg["code"] == "v3_model_unavailable"


def test_doc_tiers_catalog_and_pro35_aliases(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default catalog exposes OpenDeaf1-4B + OpenDeaf1-35B-A3B-Pro + 0.8B offline bundle
    monkeypatch.delenv("OPENDEAF_PRO35_ENDPOINT", raising=False)
    monkeypatch.setenv("OPENDEAF_EDGE4B_ADAPTER", "taopd4bv2")
    monkeypatch.setenv("OPENDEAF_PRO35_ADAPTER", "od1pro35")

    r_tiers = client.get("/api/v3/doc/tiers")
    assert r_tiers.status_code == 200
    body = r_tiers.json()
    assert body["status"] == "ok"
    assert body["tiers"]["tier1_edge_r30m17"]["adapter_tag"] == "taopd4bv2"
    assert body["tiers"]["tier2_pro_doc"]["model_id"] == "OpenDeaf1-35B-A3B-Pro"
    assert body["tiers"]["tier2_pro_doc"]["adapter_tag"] == "od1pro35"
    assert body["tiers"]["tier2_pro_doc"]["live_endpoint_configured"] is False
    assert body["tiers"]["tier2_pro_doc"]["backend_mode"] == "verified_deterministic_fallback"
    assert body["offline_mobile_bundle"]["target_size_mb"] == 590

    # New OpenDeaf1 model-name tier hints route cleanly and surface model_used provenance
    r_pro = client.post(
        "/api/v3/doc/translate",
        json={"text": "今日天氣幾好。", "format": "txt", "domain": "general", "tier_hint": "pro35"},
    )
    assert r_pro.status_code == 200
    pro_body = r_pro.json()
    assert pro_body["tier_used"] == "tier2_pro_doc"
    assert pro_body["model_used"] == "OpenDeaf1-35B-A3B-Pro (od1pro35)"
    assert pro_body["tier_backend_mode"] == "verified_deterministic_fallback"

    r_4b = client.post(
        "/api/v3/doc/translate",
        json={"text": "今日天氣幾好。", "format": "txt", "domain": "general", "tier_hint": "taopd4bv2"},
    )
    assert r_4b.status_code == 200
    b4 = r_4b.json()
    assert b4["tier_used"] == "tier1_edge_r30m17"
    assert b4["model_used"] == "OpenDeaf1-4B (taopd4bv2)"
    assert b4["tier_backend_mode"] == "edge_planner_verified"

    # When OPENDEAF_PRO35_ENDPOINT is configured, /tiers reflects live Pro35 wiring
    monkeypatch.setenv("OPENDEAF_PRO35_ENDPOINT", "http://127.0.0.1:8735/v1/plan")
    r_live = client.get("/api/v3/doc/tiers")
    assert r_live.status_code == 200
    assert r_live.json()["tiers"]["tier2_pro_doc"]["live_endpoint_configured"] is True
    assert r_live.json()["tiers"]["tier2_pro_doc"]["backend_mode"] == "live_pro35_endpoint"

