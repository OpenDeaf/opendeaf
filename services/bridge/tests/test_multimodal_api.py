# SPDX-License-Identifier: Apache-2.0
"""In-process bridge checks. No listener, network model, or private media required."""

import io
import json
import shutil
import wave

import pytest
from fastapi.testclient import TestClient
from opendeaf_bridge import doc_api, main
from opendeaf_bridge.main import app
from opendeaf_doc_translator import media_backends as engines

TRANSLATE = "/api/v3/multimodal/translate"
UPLOAD = "/api/v3/doc/upload"
CAPABILITIES = "/api/v3/multimodal/capabilities"


@pytest.fixture
def client(monkeypatch):
    for key in ("VLM_ENDPOINT", "ASR_ENDPOINT", "PRO35_ENDPOINT", "REDACT_REMOTE_PII", "V3_NO_LIMIT"):
        monkeypatch.delenv("OPENDEAF_" + key, raising=False)
    monkeypatch.setattr(engines, "_local_models", dict)
    with TestClient(app) as test_client:
        yield test_client


def upload(client, name, data, mime, route=TRANSLATE, **fields):
    return client.post(route, files={"file": (name, data, mime)}, data=fields)


def image(fmt="PNG"):
    Image = pytest.importorskip("PIL.Image")
    data = io.BytesIO()
    Image.new("RGB", (240, 100), "white").save(data, fmt)
    return data.getvalue()


def audio():
    data = io.BytesIO()
    with wave.open(data, "wb") as out:
        out.setparams((1, 2, 8000, 0, "NONE", ""))
        out.writeframes(b"\0" * 16000)
    return data.getvalue()


def test_capabilities_report_missing_and_configured_without_probes(client, monkeypatch):
    monkeypatch.setattr(engines.shutil, "which", lambda _: None)
    monkeypatch.setenv("OPENDEAF_VLM_ENDPOINT", "https://sensitive.invalid/v1")
    monkeypatch.setenv("OPENDEAF_ASR_ENDPOINT", "http://localhost:9001")
    monkeypatch.setattr(engines, "_post", lambda *a, **kw: pytest.fail("unexpected probe"))
    response = client.get(CAPABILITIES)
    assert response.status_code == 200
    info = response.json()
    assert info["modalities"] == {
        "document": True,
        "subtitles": True,
        "scanned_pdf": False,
        "audio": False,
        "image": False,
        "video": False,
    }
    assert {"srt", "vtt", "pdf", "docx"} <= set(info["available_formats"])
    assert {"mp4", "m4a", "jpg", "png", "mov", "mp3", "wav", "webp"} <= set(info["supported_formats"])
    assert info["backends"]["vlm_endpoint"] == "blocked_by_privacy"
    assert info["backends"]["asr_endpoint"] == "configured_unprobed"
    assert "sensitive.invalid" not in response.text
    assert "mp4" not in info["available_formats"]


@pytest.mark.parametrize("route", [TRANSLATE, UPLOAD])
@pytest.mark.parametrize("fmt", ["srt", "vtt"])
def test_synchronized_bilingual_verified_plans(client, route, fmt):
    cues = "1\n00:00:01,000 --> 00:00:02,250\n長者可領取 HK$2,000。\n\n2\n00:00:03,050 --> 00:00:06,000\nFee HK$30."
    if fmt == "vtt":
        cues = "WEBVTT\n\n" + cues.replace("01,000", "01.000").replace("02,250", "02.250").replace(
            "03,050", "03.050"
        ).replace("06,000", "06.000")
    response = upload(
        client,
        "notice." + fmt,
        cues.encode(),
        "text/vtt" if fmt == "vtt" else "application/x-subrip",
        route,
        tier_hint="tier0",
        civic_strict="true",
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["segment_count"] == 2 and body["source_format"] == fmt
    a, b = body["segments"]
    assert [(c["start_s"], c["end_s"]) for c in (a, b)] == [(1, 2.25), (3.05, 6)]
    assert a["document_id"] != b["document_id"]
    for cue, amount in zip((a, b), (2000, 30), strict=True):
        assert cue["tier_used"] == "tier2_pro_doc"
        assert cue["verification"]["passed"]
        assert cue["verification"]["checked_rules"] == ["V1", "V2", "V3", "V4", "V5", "V6"]
        assert cue["quantities"][0]["value_num"] == amount
        command = cue["clauses"][0]["stream_payload"]
        assert command["type"] == "synthesize"
        assert command["plan"][0]["source_span_id"].startswith(cue["document_id"] + ":")


@pytest.mark.parametrize(
    ("name", "mime", "raw"),
    [
        ("guide.txt", "text/plain", "Hello"),
        ("guide.md", "text/markdown", "# Hello"),
        ("guide.html", "text/html", "<p>Hello</p>"),
    ],
)
def test_legacy_parity(client, name, mime, raw):
    body = upload(client, name, raw.encode(), mime).json()
    other = upload(client, name, raw.encode(), mime, UPLOAD).json()
    assert body["verification"]["passed"]
    assert body["clauses"] == other["clauses"] and body["source_sha256"] == other["source_sha256"]


@pytest.mark.parametrize(("route", "fmt"), [(TRANSLATE, "PNG"), (TRANSLATE, "PDF"), (UPLOAD, "PDF")])
def test_image_and_scanned_pdf(client, monkeypatch, route, fmt):
    if fmt == "PDF":
        pytest.importorskip("pypdfium2")
    monkeypatch.setattr(engines, "recognize", lambda data: ([("paragraph", "長者可領取 HK$2,000。")], "vlm"))
    response = upload(
        client, "label." + fmt.lower(), image(fmt), "application/pdf" if fmt == "PDF" else "image/png", route
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ingestor_backend"] == "vlm"
    assert body["verification"]["passed"] and body["quantities"][0]["value_num"] == 2000
    assert body["clauses"][0]["stream_payload"]["type"] == "synthesize"


def test_real_wave_to_verified_plan(client, monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    monkeypatch.setattr(
        engines,
        "transcribe",
        lambda path: ([{"start": 0.125, "end": 0.88, "text": "車費 HK$12。"}], "asr_endpoint"),
    )
    response = upload(client, "notice.wav", audio(), "audio/wav")
    assert response.status_code == 200, response.text
    cue = response.json()["segments"][0]
    assert cue["start_s"] == 0.125 and cue["end_s"] == 0.88
    assert cue["verification"]["passed"] and cue["quantities"][0]["value_num"] == 12


@pytest.mark.parametrize(
    ("name", "data", "mime"),
    [
        ("../x.txt", b"hello", "text/plain"),
        ("..\\evil.wav", b"fake", "audio/wav"),
        ("%2e%2e%2Fx.txt", b"hello", "text/plain"),
        ("notice.srt", b"junk", "text/plain"),
        ("file.png", b"fake", "text/plain"),
        ("file.mp4", b"#EXTM3U\nfile:/private", "video/mp4"),
        ("notice.wav", b"RIFF", "audio/wav"),
        ("fake.txt", b"abc\0def", "text/plain"),
        ("notice.png.exe", b"data", "image/png"),
        ("bad.pdf", b"bad", "application/pdf"),
    ],
)
def test_invalid_files_are_rejected_before_backends(client, monkeypatch, name, data, mime):
    monkeypatch.setattr(engines, "_post", lambda *a, **kw: pytest.fail("unexpected remote call"))
    assert upload(client, name, data, mime).status_code == 400


def test_oversized_and_unconfigured(client, monkeypatch):
    assert upload(client, "file.mp4", b"x" * (doc_api.MAX_UPLOAD_BYTES + 1), "video/mp4").status_code == 413
    monkeypatch.setattr(engines.shutil, "which", lambda name: None)
    for name, data, mime in [("file.wav", audio(), "audio/wav"), ("scan.png", image(), "image/png")]:
        response = upload(client, name, data, mime)
        assert response.status_code == 503 and response.json()["detail"]["code"] == "unsupported_backend"


def test_cue_pii_redacted_before_optional_pro_call(client, monkeypatch):
    monkeypatch.setenv("OPENDEAF_PRO35_ENDPOINT", "https://example.invalid/v1/status6")
    calls = []

    def record(endpoint, clauses):
        calls.extend(clauses)
        return {"results": [{"status6": "AFFIRMED", "confidence": 0.95} for _ in clauses]}

    monkeypatch.setattr(doc_api, "_call_live_pro35_status6", record)
    raw = "00:00:01,000 --> 00:00:03,000\n身份證 A123456(7) 。"
    result = upload(client, "notice.srt", raw.encode(), "text/plain", tier_hint="pro")
    assert result.status_code == 200
    cue = result.json()["segments"][0]
    assert "[HKID]" in cue["text"] and cue["pro35_neural_verified"]
    assert calls and "A123456" not in json.dumps(calls)


def test_private_generic_pro_prompt_stays_local(client, monkeypatch):
    monkeypatch.setenv("OPENDEAF_PRO35_ENDPOINT", "https://example.invalid/plan")
    monkeypatch.setattr(
        doc_api.ProDocPlanner, "_invoke_http_endpoint", lambda *_: pytest.fail("PII exported")
    )
    result = upload(
        client,
        "notice.srt",
        b"00:00:01,000 --> 00:00:04,000\nHKID A123456(7)",
        "application/x-subrip",
        tier_hint="pro",
    )
    assert result.status_code == 200
    cue = result.json()["segments"][0]
    assert cue["tier_backend_mode"] == "verified_deterministic_fallback"
    assert not cue["pro35_neural_verified"] and "[HKID]" in cue["text"]


def test_media_endpoint_unconfigured_and_invalid_response(client, monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    missing = upload(client, "clip.wav", audio(), "audio/wav")
    assert missing.status_code == 503
    assert "OPENDEAF_ASR_ENDPOINT" in missing.json()["detail"]["message"]
    monkeypatch.setenv("OPENDEAF_ASR_ENDPOINT", "http://localhost:9000")
    monkeypatch.setattr(engines, "_post", lambda *args, **kwargs: {"text": "No segment timestamps"})
    invalid = upload(client, "clip.wav", audio(), "audio/wav")
    assert invalid.status_code == 502 and invalid.json()["detail"]["code"] == "backend_error"


def test_remote_chat_masks_indexed_and_unlabelled_identifiers(client, monkeypatch):
    source = "HKID: A1234567, bank account: 1234567890, a@example.org, 91234567"
    masked = main._redact_remote_text(source)
    assert masked == "HKID: [HKID], bank account: [BANK_ACCOUNT], [EMAIL], [HK_PHONE]"
    monkeypatch.setenv("OPENDEAF_REDACT_REMOTE_PII", "0")
    assert main._redact_remote_text(source) == source


def test_translator_accepts_worker_json_and_line_boxes(client, monkeypatch):
    from scripts.multimodal_workers import ocr_vlm_worker as ocr

    # Pass the actual translator request to the worker without opening a port.
    tsv = (
        "level\tblock_num\tpar_num\tline_num\tleft\ttop\twidth\theight\ttext\n"
        "5\t1\t1\t1\t10\t20\t40\t12\tNotice\n"
        "5\t1\t1\t2\t10\t40\t40\t12\tHK$30\n"
    )
    rows = ocr.layout(tsv)
    monkeypatch.setattr(ocr, "recognize", lambda _: ("tesseract", "Notice\nHK$30", rows))
    monkeypatch.setenv("OPENDEAF_VLM_ENDPOINT", "http://127.0.0.1:8736/v1")
    with TestClient(ocr.app) as worker:
        def post(kind, **kwargs):
            assert kind == "VLM"
            response = worker.post("/v1/chat/completions", **kwargs)
            assert response.status_code == 200
            return response.json()

        monkeypatch.setattr(engines, "_post", post)
        response = upload(client, "notice.png", image(), "image/png")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["ingestor_backend"] == "vlm"
    assert result["block_count"] == 2
    assert result["quantities"][0]["value_num"] == 30
