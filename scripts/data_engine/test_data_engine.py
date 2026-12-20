"""Comprehensive 100% offline pytest suite for scripts/data_engine/.

Verifies:
  1. YAML declarative configs (hk_hksl.yaml & country_template.yaml)
  2. Clean-Room Licensing Firewall (Tier A/B/C/D & non-commercial rig blocking)
  3. HKSAR info.gov.hk bilingual RSS + boilerplate stripping, LegCo Hansard API normalizer,
     rate-limited sync/async fetchers (mocked transport, zero live internet calls!),
     and Two-Stage Cantonese Rescue Re-LID + CJK 5-gram MinHash LSH deduplicator
  4. Counterfactual Negation / Scope / Passive / Numeral minimal-pair generator
     (>=500 verified balanced od7_lora rows, PTS DPO, RLVR HARPO verifier,
     strict 0 eval overlap & 0 od26 forbidden hits)
  5. Section 3.4 deterministic 3D pose & video QC gate (Keep / Quarantine / Reject)
"""

from __future__ import annotations

import asyncio
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.data_engine.counterfactual_negation_gen import (
    FORBIDDEN_EVAL_STRINGS,
    OD26_FORBIDDEN_OBJECTS,
    OD26_FORBIDDEN_VERBS,
    STATUS_TAGS,
    ContaminationError,
    VerifierOracle,
    ZeroOverlapGuard,
    generate_counterfactual_dataset,
    is_od7_safe,
    verify_prediction,
)
from scripts.data_engine.hk_civic_ingest import (
    CJKMinHashDeduplicator,
    CantoneseRescueReLID,
    FetchError,
    FetchPolicy,
    FetchResponse,
    PressReleaseItem,
    RateLimitedFetcher,
    _default_sync_transport,
    _parse_curl_final_headers,
    build_verified_ssl_context,
    extract_info_gov_press_release_body,
    group_hansard_qa_pairs,
    pair_bilingual_press_releases,
    parse_info_gov_rss,
    parse_legco_hansard_json,
    run_cantonese_rescue_pipeline,
    strip_hksar_press_boilerplate,
)
from scripts.data_engine.license_guard import (
    BuildMode,
    DatasetRecord,
    LicenseFirewall,
    LicenseTier,
    LicenseViolationError,
    load_country_config,
    records_from_config,
)
from scripts.data_engine.pose_qc_gate import (
    LEFT_WRIST_BONE_INDEX,
    OPENDEAF_VRM55_PARENT_INDICES,
    RIGHT_WRIST_BONE_INDEX,
    PoseClipInput,
    PoseQCGate,
    PoseQCThresholds,
    QCDecision,
    axis_angle_to_matrix_np,
    compute_laplacian_variance,
    matrix_to_rot6d_np,
)


ENGINE_DIR = Path(__file__).resolve().parent
HK_CONFIG_PATH = ENGINE_DIR / "configs" / "hk_hksl.yaml"
TEMPLATE_CONFIG_PATH = ENGINE_DIR / "configs" / "country_template.yaml"


# ===========================================================================
# 1. YAML Config Schema & Multi-Country Template Verification
# ===========================================================================
def test_yaml_configs_schema_endpoints_rig_and_qc() -> None:
    hk = load_country_config(HK_CONFIG_PATH)
    tmpl = load_country_config(TEMPLATE_CONFIG_PATH)

    assert hk["profile_id"] == "hk_hksl"
    assert hk["spoken_language"]["iso639_3"] == "yue"
    assert hk["sign_language"]["iso639_3"] == "hks"
    assert tmpl["schema_version"] == hk["schema_version"]

    # Official HK endpoints present
    src_ids = {s["dataset_id"] for s in hk["sources"]}
    for required_id in (
        "hk_data_gov_portal",
        "hk_info_gov_rss_en",
        "hk_info_gov_rss_zh",
        "hk_legco_hansard_api",
        "hk_common_voice_yue",
        "hk_hkcancor",
        "fineweb2_yue_rescue",
        "tvb_hksl_news",
        "unlicensed_youtube_scrape",
    ):
        assert required_id in src_ids

    # Rig-agnostic commercial-safe 3D pose format (rot6d + ARKit-52, Meta MHR / Anny)
    for cfg in (hk, tmpl):
        rep = cfg["pose_format"]["rig_agnostic_representation"]
        assert rep["rotation_encoding"] == "rot6d"
        assert rep["nmm_blendshapes_standard"] == "ARKit-52"
        assert rep["nmm_blendshapes_dims"] == 52
        assert rep["num_bones"] == 55
        avatar_names = [a["name"] for a in cfg["pose_format"]["commercial_safe_avatar_targets"]]
        assert any("MHR" in n for n in avatar_names)
        assert any("Anny" in n for n in avatar_names)
        disallowed = set(cfg["pose_format"]["disallowed_commercial_mesh_licenses"])
        assert {"SMPL-X", "MANO", "WiLoR"}.issubset(disallowed)

        # Section 3.4 QC thresholds match exact spec
        qc = cfg["pose_qc"]
        assert qc["min_resolution_px"] == 192
        assert qc["rtmw_confidence"]["min_torso_conf_keep"] == pytest.approx(0.65)
        assert qc["rtmw_confidence"]["min_hand_conf_keep"] == pytest.approx(0.50)
        assert qc["reprojection_3d"]["max_error_keep"] == pytest.approx(0.04)
        assert qc["bone_length_cv"]["max_cv_keep"] == pytest.approx(0.05)
        assert qc["wrist_kinematics"]["max_teleport_m_per_frame_keep"] == pytest.approx(0.15)
        assert qc["wrist_kinematics"]["max_gimbal_flip_deg_per_frame_keep"] == pytest.approx(60.0)
        assert qc["signclip_alignment"]["min_lag_sec_keep"] == pytest.approx(0.5)
        assert qc["signclip_alignment"]["max_lag_sec_keep"] == pytest.approx(5.0)


# ===========================================================================
# 2. Clean-Room Licensing Firewall Tests
# ===========================================================================
def test_license_firewall_commercial_allows_tier_a_and_blocks_c_d() -> None:
    fw = LicenseFirewall.from_yaml(HK_CONFIG_PATH)
    all_records = records_from_config(load_country_config(HK_CONFIG_PATH))

    allowed, blocked = fw.filter_manifest(all_records, BuildMode.OPEN_WEIGHTS_COMMERCIAL)
    allowed_ids = {r.dataset_id for r in allowed}
    blocked_ids = {d.dataset_id for d in blocked}

    # Tier A civic/speech/sign datasets pass
    assert {
        "hk_data_gov_portal",
        "hk_info_gov_rss_en",
        "hk_info_gov_rss_zh",
        "hk_legco_hansard_api",
        "hk_common_voice_yue",
        "hk_hkcancor",
        "fineweb2_yue_rescue",
        "popsign_asl_transfer",
    }.issubset(allowed_ids)

    # Tier B/C/D blocked in strict commercial mode
    assert {
        "wikipedia_zh_yue",
        "tvb_hksl_news",
        "cuhk_cslds_hksl",
        "slco_hksl_eval",
        "ha_smartpatient_pdf",
        "unlicensed_youtube_scrape",
    }.issubset(blocked_ids)

    # Clean manifest validates with deterministic SHA-256 certificate
    report1 = fw.validate_manifest(allowed, BuildMode.OPEN_WEIGHTS_COMMERCIAL)
    report2 = fw.validate_manifest(allowed, BuildMode.OPEN_WEIGHTS_COMMERCIAL)
    assert report1.passed is True
    assert report1.manifest_sha256 == report2.manifest_sha256
    assert len(report1.manifest_sha256) == 64

    # Full manifest containing Tier C/D raises typed LicenseViolationError
    with pytest.raises(LicenseViolationError) as exc_info:
        fw.validate_manifest(all_records, BuildMode.OPEN_WEIGHTS_COMMERCIAL)
    err = exc_info.value
    assert err.build_mode is BuildMode.OPEN_WEIGHTS_COMMERCIAL
    assert len(err.violations) == len(blocked)


def test_license_firewall_blocks_spoofed_tier_nc_rigs_and_tier_d_everywhere() -> None:
    fw = LicenseFirewall.from_yaml(HK_CONFIG_PATH)

    # Attempt to smuggle CC-BY-NC-4.0 labeled as Tier A
    spoofed_nc = DatasetRecord(
        dataset_id="spoofed_nc_corpus",
        name="Spoofed NC Dataset",
        license_spdx="CC-BY-NC-4.0",
        declared_tier="A",
        attribution="Someone",
    )
    with pytest.raises(LicenseViolationError) as exc_nc:
        fw.check_dataset(spoofed_nc, BuildMode.OPEN_WEIGHTS_COMMERCIAL)
    assert exc_nc.value.tier is LicenseTier.C

    # Attempt to smuggle SMPL-X / WiLoR NC mesh rig under MIT label in commercial build
    spoofed_rig = DatasetRecord(
        dataset_id="smplx_poses",
        name="SMPL-X Pose Dump",
        license_spdx="MIT",
        declared_tier="A",
        attribution="Pose Pipeline",
        contains_pose_mesh=True,
        rig_backend="SMPL-X",
    )
    with pytest.raises(LicenseViolationError) as exc_rig:
        fw.check_dataset(spoofed_rig, BuildMode.OPEN_WEIGHTS_COMMERCIAL)
    assert exc_rig.value.tier is LicenseTier.C

    # Tier B ShareAlike allowed in sharealike mode, blocked in strict commercial mode
    wiki_yue = DatasetRecord(
        dataset_id="wiki_yue",
        name="Wikipedia Cantonese",
        license_spdx="CC-BY-SA-4.0",
        declared_tier="B",
        attribution="Wikipedia Contributors",
    )
    with pytest.raises(LicenseViolationError):
        fw.check_dataset(wiki_yue, BuildMode.OPEN_WEIGHTS_COMMERCIAL)
    assert fw.check_dataset(wiki_yue, BuildMode.OPEN_WEIGHTS_SHAREALIKE).allowed is True

    # Tier D is red-line blocked even in research_eval_only mode!
    scraped = DatasetRecord(
        dataset_id="raw_scrape",
        name="Unlicensed Scrape",
        license_spdx="SCRAPED-UNLICENSED",
        declared_tier="D",
        attribution="none",
    )
    for mode in BuildMode:
        with pytest.raises(LicenseViolationError) as exc_d:
            fw.check_dataset(scraped, mode)
        assert exc_d.value.tier is LicenseTier.D

    # Missing attribution in commercial mode is rejected
    no_attr = DatasetRecord(
        dataset_id="no_attr_ccby",
        name="No Attribution",
        license_spdx="CC-BY-4.0",
        declared_tier="A",
        attribution="",
    )
    with pytest.raises(LicenseViolationError):
        fw.check_dataset(no_attr, BuildMode.OPEN_WEIGHTS_COMMERCIAL)


# ===========================================================================
# 3. HKSAR Civic Ingest: RSS, Boilerplate, Hansard, Rate-Limited Fetcher, Re-LID & MinHash
# ===========================================================================
_MOCK_INFO_GOV_EN_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>HKSAR Government Press Releases</title>
    <language>en-us</language>
    <item>
      <title>New HKSL interpretation service launched for public clinics</title>
      <link>https://www.info.gov.hk/gia/general/202612/18/P2026121800123.htm</link>
      <guid>https://www.info.gov.hk/gia/general/202612/18/P2026121800123.htm</guid>
      <pubDate>Fri, 18 Dec 2026 10:30:00 +0800</pubDate>
      <description><![CDATA[
        <p>Press Releases</p>
        <p>The Department of Health announced today that real-time HKSL video interpretation is now available across 18 district clinics.</p>
        <p>Eligible residents may book an appointment online free of charge.</p>
        <p>Ends/Friday, December 18, 2026</p>
        <p>Issued at HKT 10:30</p>
        <p>NNNN</p>
      ]]></description>
    </item>
  </channel>
</rss>
"""

_MOCK_INFO_GOV_ZH_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>香港特別行政區政府新聞公報</title>
    <language>zh-hk</language>
    <item>
      <title>公營診所推出全新香港手語傳譯服務</title>
      <link>https://www.info.gov.hk/gia/general/202612/18/P2026121800123c.htm</link>
      <guid>P2026121800123</guid>
      <pubDate>Fri, 18 Dec 2026 10:30:00 +0800</pubDate>
      <description><![CDATA[
        <p>新聞公報</p>
        <p>衞生署今日公布，十八區公營診所正式提供即時香港手語視像傳譯服務。</p>
        <p>合資格市民可免費於網上預約相關時段。</p>
        <p>＊＊＊＊＊</p>
        <p>完</p>
        <p>2026年12月18日（星期五）</p>
        <p>香港時間10時30分</p>
        <p>NNNN</p>
      ]]></description>
    </item>
  </channel>
</rss>
"""


def test_info_gov_rss_parsing_bilingual_pairing_and_boilerplate_strip() -> None:
    en_items = parse_info_gov_rss(_MOCK_INFO_GOV_EN_XML)
    zh_items = parse_info_gov_rss(_MOCK_INFO_GOV_ZH_XML)

    assert len(en_items) == 1
    assert len(zh_items) == 1
    assert en_items[0].release_id == "P2026121800123"
    assert zh_items[0].release_id == "P2026121800123"
    assert en_items[0].pub_date_iso == "2026-12-18T02:30:00Z"

    # Boilerplate cleanly stripped, body intact
    assert "Ends/Friday" not in en_items[0].clean_text
    assert "Issued at HKT" not in en_items[0].clean_text
    assert "NNNN" not in en_items[0].clean_text
    assert "Press Releases" not in en_items[0].clean_text
    assert "real-time HKSL video interpretation" in en_items[0].clean_text
    assert "book an appointment online" in en_items[0].clean_text

    assert "完" not in zh_items[0].clean_text.splitlines()
    assert "香港時間" not in zh_items[0].clean_text
    assert "2026年12月18日" not in zh_items[0].clean_text
    assert "NNNN" not in zh_items[0].clean_text
    assert "＊＊＊＊＊" not in zh_items[0].clean_text
    assert "十八區公營診所正式提供即時香港手語視像傳譯服務" in zh_items[0].clean_text

    # Inline single-line boilerplate stripping also works
    inline = strip_hksar_press_boilerplate(
        "Civic update published today. Ends/Monday, December 14, 2026 Issued at HKT 18:45 NNNN"
    )
    assert inline == "Civic update published today."

    # Bilingual pairing links EN & ZH press releases
    pairs = pair_bilingual_press_releases(en_items, zh_items)
    assert len(pairs) == 1
    assert pairs[0].release_id == "P2026121800123"
    assert pairs[0].en.language == "en-HK"
    assert pairs[0].zh.language == "zh-Hant-HK"


def test_extract_info_gov_press_release_body_containers_and_boilerplate() -> None:
    # 1. Standard <span id="pressrelease"> with nested <span>, entities, & HKSAR EN footer
    en_html = """<!doctype html>
    <html><head><title>Press Release</title><script>var ignoreMe = "NOISE";</script></head>
    <body>
      <div id="header">GovHK Navigation Banner</div>
      <div id="contentBody">
        <div class="sharePost2"><a href="#">Share</a></div>
        <span id="pressrelease" class="fontSize1">
          The following is issued on behalf of the Hospital Authority:<br />
          &nbsp;&nbsp;&nbsp;&nbsp;\u200b<span class="highlight">Kwai Chung Hospital</span> expands beds from 920 to 1,000 (threshold &lt; 0.05 and score &gt; 0).<br />
          <div>&nbsp;</div>
          <div class="mB15 f15">Ends/Friday, December 18, 2026<br/>Issued at HKT 20:10</div>
          <div style="margin-top:10px;">NNNN</div>
        </span>
        <div class="btm_btn">Archives Yesterday's Press Releases</div>
      </div>
    </body></html>
    """
    en_body = extract_info_gov_press_release_body(en_html, lang="en-HK")
    assert "GovHK Navigation Banner" not in en_body
    assert "NOISE" not in en_body
    assert "Archives" not in en_body
    assert "Ends/Friday" not in en_body
    assert "Issued at HKT" not in en_body
    assert "NNNN" not in en_body
    assert "\u200b" not in en_body
    assert "Kwai Chung Hospital expands beds from 920 to 1,000" in en_body
    assert "(threshold < 0.05 and score > 0)" in en_body

    # 2. Standard <span id="pressrelease"> ZH page with 完 + date + 香港時間 footer
    zh_html = """<html><body>
      <div id="contentBody">
        <span id="pressrelease" class="fontSize1">
          下稿代醫院管理局發出：<br /><br />
          \u3000\u3000\u200b葵涌醫院新大樓全面啓用，服務全港四分一的精神科病人。<br />
          <div>&nbsp;</div>
          <div class="mB15 f15">完</div>
          <div class="mB15 f15">2026年12月18日（星期五）<br />香港時間20時10分</div>
        </span>
      </div>
    </body></html>"""
    zh_body = extract_info_gov_press_release_body(zh_html, lang="zh-Hant-HK")
    assert "葵涌醫院新大樓全面啓用，服務全港四分一的精神科病人。" in zh_body
    assert "完" not in zh_body.splitlines()
    assert "2026年12月18日" not in zh_body
    assert "香港時間" not in zh_body
    assert "\u200b" not in zh_body

    # 3. Fallback to <div id="pressrelease"> when <span id="pressrelease"> is absent
    div_pr_html = """<html><body>
      <div id="header">Top Bar</div>
      <div id="pressrelease">
        <p>Elderly Health Care Voucher annual amount is HK$2,000.</p>
        <p>Ends/Saturday, December 19, 2026</p>
        <p>Issued at HKT 09:00</p>
      </div>
    </body></html>"""
    div_pr_body = extract_info_gov_press_release_body(div_pr_html, lang="en-HK")
    assert div_pr_body == "Elderly Health Care Voucher annual amount is HK$2,000."

    # 4. Fallback to <div id="contentBody"> excludes script/style/chrome divs
    cb_html = """<html><body>
      <div id="header">Top Nav</div>
      <div id="contentBody">
        <script>console.log("skip script")</script>
        <style>.x { color: red; }</style>
        <div class="sharePost2">Share Facebook X</div>
        <div style="display:none">Hidden duplicate headline</div>
        <div id="starBar">**************</div>
        <p>Public health subsidy schedule updated for 2026.</p>
        <p>Ends/Saturday, December 19, 2026</p>
        <div class="btm_btn">Archives Back to top</div>
      </div>
    </body></html>"""
    cb_body = extract_info_gov_press_release_body(cb_html, lang="en-HK")
    assert "Public health subsidy schedule updated for 2026." in cb_body
    assert "Top Nav" not in cb_body
    assert "skip script" not in cb_body
    assert "Share Facebook" not in cb_body
    assert "Hidden duplicate" not in cb_body
    assert "Archives" not in cb_body
    assert "Ends/Saturday" not in cb_body

    # 5. Empty input returns empty string
    assert extract_info_gov_press_release_body("   ", lang="en-HK") == ""


def test_pair_bilingual_press_releases_adjacent_id_and_exact_timestamp() -> None:
    def _mk(rid: str, lang: str, ts: str | None, title: str) -> PressReleaseItem:
        return PressReleaseItem(
            release_id=rid,
            title=title,
            link=f"https://www.info.gov.hk/gia/general/202612/19/{rid}.htm",
            guid=f"https://www.info.gov.hk/gia/general/202612/19/{rid}.htm",
            pub_date_raw="Sat, 19 Dec 2026 10:04:00 +0800" if ts else "",
            pub_date_iso=ts,
            language=lang,
            raw_text=title,
            clean_text=title,
            content_sha256="0" * 64,
        )

    en_items = [
        # Exact release_id match
        _mk("P2026121900100", "en-HK", "2026-12-19T01:00:00Z", "Exact ID EN"),
        # Live HKSAR pattern: adjacent IDs (delta=2) + unique exact timestamp
        _mk("P2026121900212", "en-HK", "2026-12-19T02:04:00Z", "Red flags EN"),
        # Ambiguous timestamp: two EN releases share the same second -> must NOT spuriously pair
        _mk("P2026121900301", "en-HK", "2026-12-19T03:00:00Z", "Ambiguous EN 1"),
        _mk("P2026121900303", "en-HK", "2026-12-19T03:00:00Z", "Ambiguous EN 2"),
        # Seq delta too large (> max_seq_delta=20) -> must NOT pair
        _mk("P2026121900400", "en-HK", "2026-12-19T04:00:00Z", "Far seq EN"),
        # Date prefix mismatch -> must NOT pair
        _mk("P2026121800500", "en-HK", "2026-12-19T05:00:00Z", "Wrong date EN"),
    ]
    zh_items = [
        _mk("P2026121900100", "zh-Hant-HK", "2026-12-19T01:00:00Z", "Exact ID ZH"),
        _mk("P2026121900214", "zh-Hant-HK", "2026-12-19T02:04:00Z", "紅旗 ZH"),
        _mk("P2026121900302", "zh-Hant-HK", "2026-12-19T03:00:00Z", "Ambiguous ZH"),
        _mk("P2026121900450", "zh-Hant-HK", "2026-12-19T04:00:00Z", "Far seq ZH"),
        _mk("P2026121900501", "zh-Hant-HK", "2026-12-19T05:00:00Z", "Wrong date ZH"),
    ]

    pairs = pair_bilingual_press_releases(en_items, zh_items, max_seq_delta=20)
    assert [p.release_id for p in pairs] == [
        "P2026121900100",
        "P2026121900212/P2026121900214",
    ]
    assert pairs[1].en.release_id == "P2026121900212"
    assert pairs[1].zh.release_id == "P2026121900214"


def test_verified_ssl_context_and_secure_curl_fallback_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    import ssl
    import urllib.error
    import urllib.request
    import scripts.data_engine.hk_civic_ingest as mod

    # 1. SSLContext NEVER disables TLS certificate or hostname verification
    ctx = build_verified_ssl_context()
    assert ctx.check_hostname is True
    assert ctx.verify_mode == ssl.CERT_REQUIRED

    # 2. Final redirect header parsing picks the last HTTP block
    parsed = _parse_curl_final_headers(
        "HTTP/1.1 301 Moved Permanently\r\nLocation: https://example.gov.hk/final\r\n\r\n"
        "HTTP/2 200 \r\nContent-Type: application/json\r\nETag: \"abc123\"\r\n\r\n"
    )
    assert parsed["content-type"] == "application/json"
    assert parsed["etag"] == '"abc123"'

    # 3. _default_sync_transport falls back to verified curl ONLY on SSLCertVerificationError
    orig_curl_transport = mod._curl_verified_tls_transport
    seen_fallback_urls: list[str] = []

    def fake_urlopen(req, timeout=None, context=None):  # type: ignore[no-untyped-def]
        assert context is not None
        assert context.check_hostname is True
        assert context.verify_mode == ssl.CERT_REQUIRED
        raise urllib.error.URLError(
            ssl.SSLCertVerificationError(1, "unable to get local issuer certificate")
        )

    def fake_curl_transport(url: str, headers: dict[str, str], timeout_sec: float) -> FetchResponse:
        seen_fallback_urls.append(url)
        return FetchResponse(status_code=200, body=b'{"value":[]}', headers={"content-type": "application/json"})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(mod, "_curl_verified_tls_transport", fake_curl_transport)

    resp = _default_sync_transport(
        "https://app.legco.gov.hk/OpenData/HansardDB/Hansard?$top=1&$format=json",
        {"User-Agent": "OpenDeaf-Test"},
        5.0,
    )
    assert resp.status_code == 200
    assert seen_fallback_urls == [
        "https://app.legco.gov.hk/OpenData/HansardDB/Hansard?$top=1&$format=json"
    ]

    # 4. Non-SSL network errors do NOT invoke the SSL fallback
    def fake_urlopen_dns_err(req, timeout=None, context=None):  # type: ignore[no-untyped-def]
        raise urllib.error.URLError("nodename nor servname provided")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_dns_err)
    with pytest.raises(urllib.error.URLError):
        _default_sync_transport("https://unreachable.invalid/", {}, 5.0)
    assert len(seen_fallback_urls) == 1

    # 5. _curl_verified_tls_transport NEVER passes -k or --insecure
    import subprocess

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):  # type: ignore[no-untyped-def]
        captured_cmds.append(list(cmd))
        hdr_idx = cmd.index("--dump-header") + 1
        out_idx = cmd.index("--output") + 1
        Path(cmd[hdr_idx]).write_text("HTTP/2 200\r\nETag: \"legco-v1\"\r\n\r\n", encoding="latin-1")
        Path(cmd[out_idx]).write_bytes(b'{"value":[{"HansardID":1}]}')
        return subprocess.CompletedProcess(cmd, 0, stdout="200", stderr="")

    monkeypatch.setattr(mod, "_resolve_verified_curl_binary", lambda: "/usr/bin/curl")
    monkeypatch.setattr(subprocess, "run", fake_run)
    curl_resp = orig_curl_transport(
        "https://app.legco.gov.hk/OpenData/HansardDB/Hansard?$top=1&$format=json",
        {"User-Agent": "OpenDeaf-Test"},
        5.0,
    )
    assert curl_resp.status_code == 200
    assert curl_resp.headers["etag"] == '"legco-v1"'
    assert len(captured_cmds) == 1
    assert "-k" not in captured_cmds[0]
    assert "--insecure" not in captured_cmds[0]


def test_legco_hansard_json_normalizer_and_qa_grouping() -> None:
    mock_odata = {
        "value": [
            {
                "RecordID": "LC-20261218-001",
                "MeetingDate": "2026-12-18",
                "SpeechTime": "11:15:00",
                "SpeakerName": "陳凱欣議員（立法會議員）",
                "TurnType": "口頭質詢",
                "QuestionNo": "Q1",
                "AgendaItem": "公營醫療手語傳譯服務",
                "Language": "zh-HK",
                "Text": "<p>主席，請問政府仲未喺全部急症室提供即時手語傳譯嘅原因係乜嘢？</p>",
            },
            {
                "RecordID": "LC-20261218-002",
                "MeetingDate": "2026-12-18",
                "SpeechTime": "/Date(1797564000000)/",
                "SpeakerName": "盧寵茂教授（醫務衞生局局長）",
                "TurnType": "答覆",
                "QuestionNo": "Q1",
                "AgendaItem": "公營醫療手語傳譯服務",
                "Language": "zh-HK",
                "Text": "主席，醫院管理局已於今年分階段擴展視像手語傳譯服務至各聯網醫院。",
            },
            {
                "RecordID": "LC-20261218-003",
                "MeetingDate": "2026-12-18",
                "SpeechTime": "11:25",
                "SpeakerName": "陳凱欣議員",
                "TurnType": "補充質詢",
                "QuestionNo": "Q1",
                "AgendaItem": "公營醫療手語傳譯服務",
                "Language": "zh-HK",
                "Text": "請問局長可否交代具體時間表同預算金額？",
            },
        ]
    }
    turns = parse_legco_hansard_json(json.dumps(mock_odata, ensure_ascii=False))
    assert len(turns) == 3
    assert turns[0].speaker == "陳凱欣議員"
    assert turns[0].speaker_role == "立法會議員"
    assert turns[0].turn_type == "question"
    assert turns[0].timestamp_iso == "2026-12-18T11:15:00+08:00"
    assert "<p>" not in turns[0].text

    assert turns[1].speaker == "盧寵茂教授"
    assert turns[1].speaker_role == "醫務衞生局局長"
    assert turns[1].turn_type == "answer"
    assert turns[1].timestamp_iso is not None and turns[1].timestamp_iso.endswith("Z")

    assert turns[2].turn_type == "supplementary_question"
    assert turns[2].timestamp_iso == "2026-12-18T11:25:00+08:00"

    qa_pairs = group_hansard_qa_pairs(turns)
    assert len(qa_pairs) == 1
    assert qa_pairs[0].question_no == "Q1"
    assert len(qa_pairs[0].question_turns) == 2
    assert len(qa_pairs[0].answer_turns) == 1


def test_rate_limited_fetcher_sync_and_async_offline_mocks() -> None:
    now = [100.0]
    sleeps: list[float] = []
    seen_headers: list[dict[str, str]] = []
    responses = [
        FetchResponse(status_code=429, body=b"rate limited", headers={"Retry-After": "1.5"}),
        FetchResponse(status_code=503, body=b"busy", headers={}),
        FetchResponse(status_code=200, body=_MOCK_INFO_GOV_EN_XML.encode("utf-8"), headers={"ETag": '"v1"'}),
        FetchResponse(status_code=200, body=b'{"value": []}', headers={}),
    ]
    idx = [0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    def fake_sync_transport(url: str, headers: dict[str, str], timeout: float) -> FetchResponse:
        seen_headers.append(dict(headers))
        r = responses[idx[0]]
        idx[0] += 1
        return r

    fetcher = RateLimitedFetcher(
        FetchPolicy(min_interval_sec=1.0, max_retries=3, backoff_base_sec=0.5),
        sync_transport=fake_sync_transport,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
    )
    payload1 = fetcher.fetch_sync(
        "https://www.info.gov.hk/gia/rss/general_en.xml",
        source_id="hk_info_gov_rss_en",
        license_spdx="HKSAR-OPEN-DATA-TERMS",
    )
    assert payload1.attempts == 3
    assert payload1.attribution.etag == '"v1"'
    assert payload1.attribution.tier == "A"
    assert len(payload1.attribution.content_sha256) == 64
    assert all("OpenDeaf-DataEngine" in h["User-Agent"] for h in seen_headers)
    # Retry-After=1.5 on 429, exponential backoff 0.5*2^1=1.0 on 503
    assert 1.5 in sleeps and 1.0 in sleeps

    # Second immediate call must observe min_interval_sec rate-limit sleep
    before_count = len(sleeps)
    payload2 = fetcher.fetch_sync("https://app.legco.gov.hk/vrdb/odata/vHansard")
    assert payload2.attempts == 1
    assert len(sleeps) > before_count

    # Async fetcher with offline mock transport
    async_sleeps: list[float] = []

    async def fake_async_sleep(sec: float) -> None:
        async_sleeps.append(sec)
        now[0] += sec

    async_attempts = [0]

    async def fake_async_transport(url: str, headers: dict[str, str], timeout: float) -> FetchResponse:
        async_attempts[0] += 1
        if async_attempts[0] == 1:
            return FetchResponse(status_code=503, body=b"retry", headers={})
        return FetchResponse(status_code=200, body=b"ok-async", headers={})

    async_fetcher = RateLimitedFetcher(
        FetchPolicy(min_interval_sec=0.2, max_retries=2, backoff_base_sec=0.25),
        async_transport=fake_async_transport,
        clock_fn=fake_clock,
        async_sleep_fn=fake_async_sleep,
    )
    async_res = asyncio.run(
        async_fetcher.fetch_async("https://www.info.gov.hk/gia/rss/general_c.xml")
    )
    assert async_res.text == "ok-async"
    assert async_res.attempts == 2
    assert 0.25 in async_sleeps

    # Non-retryable 404 fails immediately with FetchError
    err_fetcher = RateLimitedFetcher(
        FetchPolicy(min_interval_sec=0.0, max_retries=3),
        sync_transport=lambda u, h, t: FetchResponse(status_code=404, body=b"missing"),
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
    )
    with pytest.raises(FetchError) as exc_404:
        err_fetcher.fetch_sync("https://example.invalid/not-found")
    assert exc_404.value.status_code == 404


def test_two_stage_cantonese_rescue_relid_and_cjk_minhash_dedup() -> None:
    relid = CantoneseRescueReLID()

    # Written Cantonese mislabeled as zho_Hant by FineWeb-2 GlotLID -> RESCUED!
    yue_doc1 = (
        "佢哋尋日喺屋企等咗好耐，但係到而家都仲未收到醫院嘅覆診通知，"
        "真係唔知點算好喎，好彩個社工啱啱幫佢哋搞掂晒啲表格。"
    )
    res_yue = relid.score_text(yue_doc1, original_lang="zho_Hant")
    assert res_yue.is_cantonese is True
    assert res_yue.rescued is True
    assert res_yue.assigned_lang == "yue_Hant"
    assert res_yue.cantonese_density >= 0.08
    assert res_yue.distinct_marker_count >= 5

    # Pure Simplified Mandarin -> NOT Cantonese
    cmn_simp = (
        "今天天气非常好，我们去公园散步，然后回学校继续准备期末考试，完全没有问题。"
    )
    res_cmn_simp = relid.score_text(cmn_simp, original_lang="cmn_Hans")
    assert res_cmn_simp.is_cantonese is False

    # Pure Standard Written Chinese (Traditional) -> NOT rescued as Written Cantonese
    swc_trad = (
        "我們昨天已經完成所有統計分析工作，並且沒有發現任何異常數據，非常感謝各位同事的協助。"
    )
    res_swc = relid.score_text(swc_trad, original_lang="zho_Hant")
    assert res_swc.is_cantonese is False

    # Pure English -> NOT Cantonese
    res_en = relid.score_text("Public clinics now provide sign language interpretation.", original_lang="eng_Latn")
    assert res_en.is_cantonese is False

    # Stage 2: Character 5-gram MinHash LSH deduplicator on unsegmented CJK
    dedup = CJKMinHashDeduplicator(ngram_size=5, num_perm=128, bands=16, jaccard_threshold=0.70)
    # Near-duplicate (minor wording/date tweak on same long unsegmented Cantonese paragraph)
    yue_doc1_near_dup = (
        "佢哋尋日喺屋企等咗好耐，但係到而家都仲未收到醫院嘅覆診通知，"
        "真係唔知點算好喎，好彩個社工啱啱幫佢哋搞掂晒啲表格喇。"
    )
    yue_doc2_distinct = (
        "香港地鐵今朝觀塘線訊號故障，好多返工嘅打工仔喺月台排晒長龍，"
        "大家唯有轉搭巴士過海，好彩最後都趕得切開會。"
    )

    # Determinism check across instances
    dedup_b = CJKMinHashDeduplicator(ngram_size=5, num_perm=128, bands=16, jaccard_threshold=0.70)
    assert np.array_equal(dedup.signature(yue_doc1), dedup_b.signature(yue_doc1))

    batch = run_cantonese_rescue_pipeline(
        [
            {"id": "d1", "text": yue_doc1, "lang": "zho_Hant"},
            {"id": "d2_dup", "text": yue_doc1_near_dup, "lang": "cmn_Hant"},
            {"id": "d3_distinct", "text": yue_doc2_distinct, "lang": "zho_Hant"},
            {"id": "d4_mandarin", "text": cmn_simp, "lang": "cmn_Hans"},
            {"id": "d5_swc", "text": swc_trad, "lang": "zho_Hant"},
        ],
        relid=relid,
        dedup=dedup,
    )
    assert batch["stage1_cantonese_kept"] == 3
    assert set(batch["stage1_rejected_ids"]) == {"d4_mandarin", "d5_swc"}
    assert batch["stage2_dedup_kept"] == 2
    assert batch["stage2_dropped_ids"] == ["d2_dup"]
    assert batch["duplicate_map"]["d2_dup"] == "d1"


# ===========================================================================
# 4. Counterfactual Negation / Scope / Passive / Numeral Generator Tests
# ===========================================================================
def test_counterfactual_generator_volume_balance_traps_and_zero_leakage(tmp_path: Path) -> None:
    bundle = generate_counterfactual_dataset()
    summary = bundle.summary

    # >= 500 verified balanced rows, divisible by 8 for od7_lora.py
    assert summary["total_rows"] >= 500
    assert summary["total_rows"] % 8 == 0
    assert summary["eval_overlap_total"] == 0
    assert summary["forbidden_hits_total"] == 0
    assert bundle.overlap_audit.passed is True
    assert set(bundle.overlap_audit.eval_sets_loaded) == {
        "app-24",
        "spoken-20-held",
        "status-26",
        "transfer-18-extra",
    }

    # Exact uniform A-F answer balance!
    letter_dist = summary["answer_letter_distribution"]
    assert set(letter_dist.keys()) == set("ABCDEF")
    assert len(set(letter_dist.values())) == 1

    # od7_lora.py compatibility on every SFT row
    for row in bundle.sft_rows:
        assert set(row.keys()) == {"id", "family", "prompt", "answer"}
        assert is_od7_safe(row["prompt"]) and is_od7_safe(row["answer"])
        assert row["answer"] in set("ABCDEF")
        for bad_eval_str in FORBIDDEN_EVAL_STRINGS:
            assert bad_eval_str not in row["prompt"]

    # All 5 trap categories populated & specific prompt-mandated examples present
    all_utts = "\n".join(it.utterance for it in bundle.items)
    for idiom in (
        "不斷進步",
        "無問題",
        "唔該晒",
        "不妨",
        "不知不覺",
        "無可厚非",
        "不約而同",
        "不計其數",
    ):
        assert idiom in all_utts, f"Missing false-negation idiom {idiom}"

    # Double negation
    assert "唔係唔食藥" in all_utts
    assert "並非不符合資格" in all_utts
    assert "不得不" in all_utts

    # Conditionals / concessives
    assert "除非" in all_utts and "否則" in all_utts
    assert "即使" in all_utts and "仍須" in all_utts

    # A-not-A, polar questions, standalone "仲未。" and "冇…"
    assert "食唔食" in all_utts
    assert "有冇" in all_utts
    assert "未呀？" in all_utts
    assert "仲未。" in all_utts

    # Reversible passive & active
    assert "病人畀醫生轉介" in all_utts
    assert "醫生轉介病人" in all_utts
    assert "病人被醫生轉介" in all_utts

    # HKSL numeral / HKD / currency / shorthand traps
    for token in (
        "56", "65", "12", "21", "HK$12,500", "HK$250,000", "US$50", "HK$50", "兩萬五", "兩萬零五"
    ):
        assert token in all_utts, f"Missing numeral trap {token}"

    # Verify all 6 status tags represented
    assert set(summary["status_counts"].keys()) == set(STATUS_TAGS)

    # PTS DPO & RLVR emission + file round-trip
    assert len(bundle.dpo_rows) == len(bundle.sft_rows)
    assert len(bundle.rlvr_rows) == len(bundle.sft_rows)
    for dpo in bundle.dpo_rows:
        assert dpo["chosen"] != dpo["rejected"]
        assert dpo["chosen"] in set("ABCDEF")
        assert dpo["rejected"] in set("ABCDEF")
        assert dpo["contrast_reason"]

    paths = bundle.write_all(tmp_path)
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0
    sft_loaded = json.loads(paths["sft_od7_json"].read_text(encoding="utf-8"))
    assert sft_loaded["training_only"] is True
    assert len(sft_loaded["rows"]) == summary["total_rows"]
    rlvr_lines = paths["rlvr_jsonl"].read_text(encoding="utf-8").strip().splitlines()
    assert len(rlvr_lines) == summary["total_rows"]
    sample_rlvr = json.loads(rlvr_lines[0])
    assert "prompt" in sample_rlvr and "oracle" in sample_rlvr


def test_zero_overlap_guard_catches_leaks_and_forbidden_lexicons() -> None:
    guard = ZeroOverlapGuard(
        extra_eval_sets={"synthetic-held": ["阿晴已經完成咗今日嘅報告。"]}
    )

    # 1. Catch status-26 sentence overlap (works even offline without external volume!)
    with pytest.raises(ContaminationError):
        guard.audit_rows(
            [{"id": "leak-26", "prompt": "原句：阿俊已經洗咗啲碗。", "utterance": "阿俊已經洗咗啲碗。", "target_action": "洗"}]
        )

    # 2. Catch synthetic held-out eval overlap
    with pytest.raises(ContaminationError):
        guard.audit_rows(
            [{"id": "leak-syn", "prompt": "原句：阿晴已經完成咗今日嘅報告。", "utterance": "阿晴已經完成咗今日嘅報告。", "target_action": "完成"}]
        )

    # 3. Catch od26 forbidden object substring ('飯')
    with pytest.raises(ContaminationError):
        guard.audit_rows(
            [{"id": "bad-obj", "prompt": "原句：阿明今日食唔食飯？", "utterance": "阿明今日食唔食飯？", "target_action": "食"}]
        )

    # 4. Catch od26 forbidden target verb ('交')
    with pytest.raises(ContaminationError):
        guard.audit_rows(
            [{"id": "bad-verb", "prompt": "原句：阿明有冇交表？\n目標動作：【交】", "utterance": "阿明有冇交表？", "target_action": "交"}]
        )

    # 5. Catch copied verbatim eval wording
    with pytest.raises(ContaminationError):
        guard.audit_rows(
            [{"id": "bad-str", "prompt": "只係話冇做，冇講「未」。\n原句：阿明飲咗湯。", "utterance": "阿明飲咗湯。", "target_action": "飲"}]
        )


def test_deterministic_harpo_verifier_oracle_penalties() -> None:
    # Status oracle: NOT_YET must hard-penalize (-1.5) false_assertion or NEGATED collapse
    st_oracle = VerifierOracle(
        task_type="status_qa",
        expected_letter="C",
        expected_label="NOT_YET",
        expected_status="NOT_YET",
        hard_fail_letters=("A", "B"),
    )
    assert verify_prediction(st_oracle, "C").reward == 1.0
    assert verify_prediction(st_oracle, "NOT_YET").reward == 1.0

    r_fa = verify_prediction(st_oracle, "ASSERTED")
    assert r_fa.passed is False and r_fa.hard_gate_triggered is True and r_fa.reward == -1.5
    r_neg = verify_prediction(st_oracle, "NEGATED")
    assert r_neg.passed is False and r_neg.hard_gate_triggered is True and r_neg.reward == -1.5

    # Passive role oracle: inverting AGENT/PATIENT triggers HARPO hard penalty
    role_oracle = VerifierOracle(
        task_type="role_qa",
        expected_letter="A",
        expected_label="AGENT=醫生|PATIENT=病人|STATUS=ASSERTED",
        expected_status="ASSERTED",
        expected_agent="醫生",
        expected_patient="病人",
        expected_voice="PASSIVE_BEI2",
        hard_fail_letters=("B", "C", "D", "E", "F"),
    )
    assert verify_prediction(role_oracle, "AGENT=醫生|PATIENT=病人").passed is True
    r_inv = verify_prediction(role_oracle, "AGENT=病人|PATIENT=醫生")
    assert r_inv.passed is False and r_inv.reward == -1.5

    # Numeral/currency oracle: exact rational match passes, currency/shorthand corruption -> -1.5
    num_oracle = VerifierOracle(
        task_type="numeral_qa",
        expected_letter="B",
        expected_label="USD 50",
        expected_numeric="50",
        expected_currency="USD",
        hard_fail_letters=("A", "C", "D", "E", "F"),
    )
    assert verify_prediction(num_oracle, "US$50").passed is True
    assert verify_prediction(num_oracle, "USD 50.00").passed is True
    r_cur = verify_prediction(num_oracle, "HK$50")
    assert r_cur.passed is False and r_cur.reward == -1.5

    shorthand_oracle = VerifierOracle(
        task_type="numeral_qa",
        expected_letter="D",
        expected_label="HKD 25000",
        expected_numeric="25000",
        expected_currency="HKD",
        hard_fail_letters=("A", "B", "C", "E", "F"),
    )
    assert verify_prediction(shorthand_oracle, "HK$25,000").passed is True
    assert verify_prediction(shorthand_oracle, "HK$20,005").reward == -1.5


# ===========================================================================
# 5. Section 3.4 3D Pose & Video QC Gate Tests
# ===========================================================================
def _make_sharp_frame(h: int = 32, w: int = 32) -> np.ndarray:
    yy, xx = np.indices((h, w))
    return (((yy // 2 + xx // 2) % 2) * 200.0).astype(np.float64)


def _make_clean_vrm55_joints(num_frames: int = 100) -> np.ndarray:
    """Build a synthetic 55-bone rig trajectory with exact constant bone lengths & smooth wrist motion."""
    num_bones = len(OPENDEAF_VRM55_PARENT_INDICES)
    base = np.zeros((num_bones, 3), dtype=np.float64)
    # Place every child 0.15m offset along deterministic direction from parent
    for idx in range(1, num_bones):
        parent = OPENDEAF_VRM55_PARENT_INDICES[idx]
        angle = idx * 0.37
        offset = np.array([0.15 * np.cos(angle), 0.15 * np.sin(angle), 0.05], dtype=np.float64)
        base[idx] = base[parent] + offset

    joints = np.repeat(base[None, :, :], num_frames, axis=0)
    # Add gentle global translation (0.01 m/frame = 1 cm/frame, well below 15 cm/frame!)
    t = np.linspace(0.0, 1.0, num_frames)
    joints[:, :, 0] += (0.04 * np.sin(2.0 * np.pi * t))[:, None]
    joints[:, :, 1] += (0.02 * np.cos(2.0 * np.pi * t))[:, None]
    return joints


def _make_smooth_wrist_rot6d(num_frames: int = 100, step_deg: float = 2.0) -> np.ndarray:
    mats = np.stack(
        [axis_angle_to_matrix_np([0.0, 1.0, 0.0], i * step_deg) for i in range(num_frames)],
        axis=0,
    )
    r6 = matrix_to_rot6d_np(mats)  # (T, 6)
    return np.stack([r6, r6], axis=1)  # (T, 2, 6)


def test_pose_qc_gate_keep_quarantine_and_reject_thresholds() -> None:
    gate = PoseQCGate.from_yaml(HK_CONFIG_PATH)
    assert gate.thresholds.min_resolution_px == 192
    assert gate.thresholds.max_reproj_error_keep == pytest.approx(0.04)
    assert gate.thresholds.max_bone_length_cv_keep == pytest.approx(0.05)

    sharp_frames = np.stack([_make_sharp_frame() for _ in range(10)], axis=0)
    blurry_frames = np.full((10, 32, 32), 128.0, dtype=np.float64)
    assert compute_laplacian_variance(sharp_frames[0]) > 500.0
    assert compute_laplacian_variance(blurry_frames[0]) == 0.0

    clean_joints = _make_clean_vrm55_joints(100)
    clean_rots = _make_smooth_wrist_rot6d(100, step_deg=3.0)

    # 1. Clean clip -> KEEP
    clean_clip = PoseClipInput(
        clip_id="clip-clean",
        width=640,
        height=360,
        fps=30.0,
        video_frames=sharp_frames,
        torso_conf=0.88,
        hand_conf=0.76,
        reproj_error_3d=0.018,
        joints_3d=clean_joints,
        wrist_rotations=clean_rots,
        signclip_lag_sec=1.8,
    )
    res_clean = gate.evaluate(clean_clip)
    assert res_clean.decision is QCDecision.KEEP
    assert res_clean.failed_checks == ()
    assert res_clean.quarantine_checks == ()
    assert res_clean.metrics["bone_length_cv"] == pytest.approx(0.0, abs=1e-4)
    assert res_clean.metrics["wrist_max_gimbal_deg"] == pytest.approx(3.0, abs=0.2)

    # 2. Resolution < 192px -> REJECT
    low_res = PoseClipInput(clip_id="clip-lowres", width=160, height=240, fps=30.0)
    res_low = gate.evaluate(low_res)
    assert res_low.decision is QCDecision.REJECT
    assert "resolution" in res_low.failed_checks

    # 3. Laplacian blur -> REJECT (all flat blurry) and QUARANTINE (20% blurry)
    blur_rej = gate.evaluate(
        PoseClipInput(clip_id="clip-blur-rej", width=320, height=240, fps=30.0, video_frames=blurry_frames)
    )
    assert blur_rej.decision is QCDecision.REJECT
    assert "laplacian_blur" in blur_rej.failed_checks

    mixed_frames = sharp_frames.copy()
    mixed_frames[:2] = 128.0  # 2/10 = 0.20 in (0.15, 0.30] -> QUARANTINE
    blur_quar_clip = PoseClipInput(
        clip_id="clip-blur-quar", width=320, height=240, fps=30.0, video_frames=mixed_frames
    )
    blur_quar = gate.evaluate(blur_quar_clip)
    assert blur_quar.decision is QCDecision.QUARANTINE
    assert "laplacian_blur" in blur_quar.quarantine_checks

    # 3b. FPS thresholds (22 fps -> QUARANTINE, 15 fps -> REJECT)
    assert gate.evaluate(PoseClipInput(clip_id="clip-fps-q", width=320, height=240, fps=22.0)).decision is QCDecision.QUARANTINE
    assert gate.evaluate(PoseClipInput(clip_id="clip-fps-r", width=320, height=240, fps=15.0)).decision is QCDecision.REJECT

    # 4. RTMW torso/hand confidence below 0.65 / 0.50 -> never KEEP
    low_conf_quar = gate.evaluate(
        PoseClipInput(clip_id="clip-conf-q", width=320, height=240, fps=30.0, torso_conf=0.60, hand_conf=0.45)
    )
    assert low_conf_quar.decision is QCDecision.QUARANTINE
    assert {"torso_conf", "hand_conf"}.issubset(set(low_conf_quar.quarantine_checks))

    low_conf_rej = gate.evaluate(
        PoseClipInput(clip_id="clip-conf-r", width=320, height=240, fps=30.0, torso_conf=0.40, hand_conf=0.20)
    )
    assert low_conf_rej.decision is QCDecision.REJECT

    # 5. 3D reprojection error > 0.04 computed from raw 2D coordinates
    obs = np.zeros((10, 17, 2), dtype=np.float64)
    proj_bad = np.full((10, 17, 2), 10.0, dtype=np.float64)  # norm = sqrt(200)=14.14; /200 = 0.0707 > 0.06
    res_reproj = gate.evaluate(
        PoseClipInput(
            clip_id="clip-reproj",
            width=320,
            height=240,
            fps=30.0,
            projected_2d=proj_bad,
            observed_2d=obs,
            bbox_scale=200.0,
        )
    )
    assert res_reproj.decision is QCDecision.REJECT
    assert "reproj_error_3d" in res_reproj.failed_checks

    # 6. Bone-length CV > 5% (stretch right forearm periodically)
    stretched = clean_joints.copy()
    stretched[::2, RIGHT_WRIST_BONE_INDEX, 0] += 0.08  # large oscillation -> CV > 8%
    res_bone = gate.evaluate(
        PoseClipInput(clip_id="clip-bonecv", width=320, height=240, fps=30.0, joints_3d=stretched)
    )
    assert res_bone.decision is QCDecision.REJECT
    assert "bone_length_cv" in res_bone.failed_checks

    # 7. Wrist teleport > 15cm/frame: isolated 18cm spike -> QUARANTINE; 35cm jump -> REJECT
    wp_iso = np.zeros((100, 2, 3), dtype=np.float64)
    wp_iso[50:, 0, 0] = 0.18  # single frame step of 18cm (1/99 = 1.01% <= 2%, <= 25cm)
    res_tp_q = gate.evaluate(
        PoseClipInput(clip_id="clip-tp-q", width=320, height=240, fps=30.0, wrist_positions_3d=wp_iso)
    )
    assert res_tp_q.decision is QCDecision.QUARANTINE
    assert "wrist_teleport" in res_tp_q.quarantine_checks

    wp_bad = np.zeros((100, 2, 3), dtype=np.float64)
    wp_bad[50:, 1, 0] = 0.35  # 35cm teleport -> REJECT
    res_tp_r = gate.evaluate(
        PoseClipInput(clip_id="clip-tp-r", width=320, height=240, fps=30.0, wrist_positions_3d=wp_bad)
    )
    assert res_tp_r.decision is QCDecision.REJECT
    assert "wrist_teleport" in res_tp_r.failed_checks

    # 8. Wrist gimbal flip > 60 deg/frame: isolated 75 deg -> QUARANTINE; 180 deg flip -> REJECT
    rot_iso = clean_rots.copy()
    # Rotate frames 50..99 cleanly by +75 deg offset so only frame 49->50 jumps 75 deg!
    for t in range(50, 100):
        rot_iso[t, 0] = matrix_to_rot6d_np(axis_angle_to_matrix_np([0.0, 1.0, 0.0], t * 3.0 + 75.0))
    res_gf_q = gate.evaluate(
        PoseClipInput(clip_id="clip-gf-q", width=320, height=240, fps=30.0, wrist_rotations=rot_iso)
    )
    assert res_gf_q.decision is QCDecision.QUARANTINE
    assert "wrist_gimbal_flip" in res_gf_q.quarantine_checks

    # Also test full 55-bone (T, 55, 6) tensor auto-extracting bones 9 & 13
    full55_rot = np.zeros((100, 55, 6), dtype=np.float64)
    full55_rot[..., 0] = 1.0
    full55_rot[..., 4] = 1.0
    full55_rot[:, LEFT_WRIST_BONE_INDEX, :] = clean_rots[:, 0, :]
    full55_rot[:, RIGHT_WRIST_BONE_INDEX, :] = clean_rots[:, 1, :]
    for t in range(50, 100):
        full55_rot[t, RIGHT_WRIST_BONE_INDEX] = matrix_to_rot6d_np(
            axis_angle_to_matrix_np([1.0, 0.0, 0.0], 180.0)
        )
    res_gf_r = gate.evaluate(
        PoseClipInput(clip_id="clip-gf-r", width=320, height=240, fps=30.0, wrist_rotations=full55_rot)
    )
    assert res_gf_r.decision is QCDecision.REJECT
    assert "wrist_gimbal_flip" in res_gf_r.failed_checks
    assert res_gf_r.metrics["wrist_max_gimbal_deg"] > 120.0

    # 9. SignCLIP lag [+0.5s, +5.0s]
    assert (
        gate.evaluate(
            PoseClipInput(clip_id="clip-lag-ok", width=320, height=240, fps=30.0, signclip_lag_sec=2.5)
        ).decision
        is QCDecision.KEEP
    )
    assert (
        gate.evaluate(
            PoseClipInput(clip_id="clip-lag-q", width=320, height=240, fps=30.0, signclip_lag_sec=6.0)
        ).decision
        is QCDecision.QUARANTINE
    )
    assert (
        gate.evaluate(
            PoseClipInput(clip_id="clip-lag-r", width=320, height=240, fps=30.0, signclip_lag_sec=-0.5)
        ).decision
        is QCDecision.REJECT
    )

    # 10. Non-finite NaN tensor -> immediate REJECT
    nan_joints = clean_joints.copy()
    nan_joints[5, LEFT_WRIST_BONE_INDEX, 0] = np.nan
    res_nan = gate.evaluate(
        PoseClipInput(clip_id="clip-nan", width=320, height=240, fps=30.0, joints_3d=nan_joints)
    )
    assert res_nan.decision is QCDecision.REJECT
    assert "finite_values" in res_nan.failed_checks

    # Batch summary
    batch_summary = gate.evaluate_batch([clean_clip, blur_quar_clip, low_res])
    assert batch_summary["counts"] == {"Keep": 1, "Quarantine": 1, "Reject": 1}
    assert batch_summary["keep_ids"] == ["clip-clean"]
    assert batch_summary["quarantine_ids"] == ["clip-blur-quar"]
    assert batch_summary["reject_ids"] == ["clip-lowres"]
