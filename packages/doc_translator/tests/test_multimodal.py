# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import wave
from pathlib import Path

import pytest
from opendeaf_doc_translator import (
    BackendError,
    InputLimitError,
    TimelineTranslationResult,
    UnsupportedBackendError,
    ingest_image,
    ingest_media_timeline,
    ingest_pdf,
    ingest_subtitles,
)
from opendeaf_doc_translator import media_backends as engines
from opendeaf_doc_translator import multimodal as mm

SRT = """1
00:00:00,125 --> 00:00:01,500
長者可領取 HK$2,000。

2
00:00:02,000 --> 00:00:03,250
Fee HK$30.
"""
VTT = """WEBVTT

NOTE translator note
not a subtitle

station-announcement
00:00.125 --> 00:01.500 align:start position:20%
<v Announcer>長者可領取 <b>HK$2,000</b>。

00:02.000 --> 00:03.250
Fee HK$30.
"""


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    for var in ("VLM_ENDPOINT", "ASR_ENDPOINT", "REDACT_REMOTE_PII", "VLM_API_KEY", "ASR_API_KEY"):
        monkeypatch.delenv("OPENDEAF_" + var, raising=False)


def picture(fmt="PNG", text="NOTICE 2000"):
    Image = pytest.importorskip("PIL.Image")
    from PIL import ImageDraw, ImageFont

    image = Image.new("RGB", (900, 160), "white")
    ImageDraw.Draw(image).text((35, 25), text, fill="black", font=ImageFont.load_default(size=86))
    data = io.BytesIO()
    image.save(data, fmt)
    return data.getvalue()


def completion(payload):
    return {"choices": [{"message": {"content": json.dumps(payload)}}]}


@pytest.mark.parametrize(
    ("fmt", "suffix"), [("PNG", "png"), ("JPEG", "jpg"), ("BMP", "bmp"), ("TIFF", "tiff"), ("WEBP", "webp")]
)
def test_vlm_real_images_and_source_provenance(monkeypatch, fmt, suffix):
    pytest.importorskip("httpx")
    monkeypatch.setenv("OPENDEAF_VLM_ENDPOINT", "http://127.0.0.1:9001/v1")

    def post(kind, **kwargs):
        assert kind == "VLM"
        request = kwargs["json"]
        assert request["temperature"] == 0
        assert request["messages"][0]["content"][1]["image_url"]["url"].startswith(
            "data:image/png;base64,iVBOR"
        )
        return completion(
            {
                "text": "NOTICE 2000",
                "numbers": ["2000"],
                "warnings": [],
                "layout": [{"kind": "heading", "text": "NOTICE 2000"}],
            }
        )

    monkeypatch.setattr(engines, "_post", post)
    doc = ingest_image(picture(fmt), filename="label." + suffix)
    assert doc.ingestor_backend == "vlm" and doc.source_format == "image"
    assert doc.blocks[0].kind == "heading"
    assert doc.slice_span(doc.blocks[0].span) == "NOTICE 2000"


def test_live_tesseract_and_vlm_failure_fallback(monkeypatch):
    if not shutil.which("tesseract"):
        pytest.skip("Optional system OCR unavailable")
    monkeypatch.setenv("OPENDEAF_VLM_ENDPOINT", "http://localhost:9001")
    monkeypatch.setattr(engines, "_post", lambda *a, **kw: completion({"text": "10", "numbers": ["999"]}))
    doc = ingest_image(picture(), filename="notice.png")
    assert doc.ingestor_backend == "tesseract" and "2000" in doc.canonical_text.replace(" ", "")


def test_scanned_pdf_fallback_replays_bytes_and_retains_pages(monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("pypdfium2")
    pytest.importorskip("pypdf")
    pdf = io.BytesIO()
    with Image.open(io.BytesIO(picture())) as page:
        page.save(pdf, format="PDF", save_all=True, append_images=[page.copy()])
    pdf.seek(0)
    seen = []

    def recognize(data):
        assert data.startswith(b"\x89PNG")
        seen.append(len(data))
        return [("paragraph", f"Page {len(seen)} HK$300")], "tesseract"

    monkeypatch.setattr(engines, "recognize", recognize)
    doc = ingest_pdf(pdf, backend="pypdf", doc_id="scan", domain="medical")
    assert doc.doc_id == "scan" and doc.domain == "medical" and doc.source_format == "pdf"
    assert doc.ingestor_backend == "tesseract" and len(seen) == 2
    assert [b.page for b in doc.blocks] == [1, 2]
    assert [doc.slice_span(b.span) for b in doc.blocks] == ["Page 1 HK$300", "Page 2 HK$300"]


def test_blank_corrupt_and_mismatched_images(monkeypatch):
    monkeypatch.setattr(engines, "recognize", lambda _: ([], "vlm"))
    with pytest.raises(ValueError, match="No readable text"):
        ingest_image(picture(text=""))
    with pytest.raises(ValueError, match="Invalid image"):
        ingest_image(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ValueError, match="extension"):
        ingest_image(picture(), filename="fake.jpg")
    with pytest.raises(InputLimitError):
        ingest_image(b"x" * (mm.MAX_UPLOAD_BYTES + 1))


@pytest.mark.parametrize(("fmt", "text"), [("srt", SRT), ("vtt", VTT)])
def test_real_timed_files(tmp_path, fmt, text):
    path = tmp_path / f"notice.{fmt}"
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8-sig"))
    result = ingest_subtitles(path)
    assert isinstance(result, TimelineTranslationResult)
    assert result.source_format == fmt
    assert result.source_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [(s.start_s, s.end_s) for s in result.segments] == [(0.125, 1.5), (2.0, 3.25)]
    for i, (s, amount) in enumerate(zip(result.segments, (2000, 30), strict=True), 1):
        tr = s.translation
        assert tr.verification.passed and tr.verification.checked_rules == (
            "V1",
            "V2",
            "V3",
            "V4",
            "V5",
            "V6",
        )
        assert tr.ledger.quantities[0].value_num == amount
        assert tr.plan.clauses and tr.gate.frames_emitted_allowed
        assert tr.document.doc_id.endswith(f"_cue_{i}")
        assert tr.document.canonical_text == s.text
        assert tr.document.slice_span(tr.plan.clauses[0].source_span) == tr.ledger.clauses[0].text
        meta = tr.document.blocks[0].asr_meta
        assert (meta.start_ms, meta.end_ms) == (s.start_s * 1000, s.end_s * 1000)


def test_vtt_entities_notes_overlaps_and_multiline():
    result = ingest_subtitles(
        "WEBVTT\n\n00:00.000 --> 00:02.000\nA &amp; B\nHello\n\n00:01.000 --> 00:03.000\nC"
    )
    assert [s.text for s in result.segments] == ["A & B\nHello", "C"]


@pytest.mark.parametrize(
    "raw",
    [
        b"junk",
        b"WEBVTT\n",
        b"00:01.000 --> 00:00.000\nbad",
        b"00:70.000 --> 00:71.000\nbad",
        b"00:01.000 --> 00:02.000\n",
    ],
)
def test_malformed_subtitles(raw):
    with pytest.raises(ValueError):
        ingest_subtitles(raw)


@pytest.fixture
def wav_bytes():
    data = io.BytesIO()
    with wave.open(data, "wb") as output:
        output.setparams((2, 2, 8000, 0, "NONE", ""))
        output.writeframes(b"\x02\x00\x03\x00" * 16000)
    return data.getvalue()


@pytest.mark.parametrize("ext", ["wav", "mp4", "mov", "mkv", "mp3", "m4a", "ogg"])
def test_actual_ffmpeg_and_timestamped_asr(tmp_path, monkeypatch, wav_bytes, ext):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    pytest.importorskip("httpx")
    src = tmp_path / "original.wav"
    src.write_bytes(wav_bytes)
    if ext != "wav":
        path = tmp_path / ("test." + ext)
        video = (
            ["-f", "lavfi", "-i", "color=black:s=32x32:d=2", "-c:v", "mpeg4"]
            if ext in {"mp4", "mkv", "mov"}
            else []
        )
        codec = ["-c:a", "libopus"] if ext == "ogg" else []
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), *video, *codec, str(path)], check=True)
        src = path
    saved = []

    def post(kind, files, data):
        assert kind == "ASR" and data["response_format"] == "verbose_json"
        name, file, mime = files["file"]
        saved.append(Path(file.name))
        assert name == "audio.wav" and mime == "audio/wav"
        with wave.open(file, "rb") as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        return {
            "segments": [
                {"start": 0.2, "end": 1.15, "text": "票價 HK$12。"},
                {"start": 1.15, "end": 1.9, "text": "Next stop."},
            ]
        }

    monkeypatch.setenv("OPENDEAF_ASR_ENDPOINT", "http://127.0.0.1:9000/v1")
    monkeypatch.setattr(engines, "_post", post)
    result = ingest_media_timeline(src)
    assert result.source_format == ext
    assert [(s.start_s, s.end_s) for s in result.segments] == [(0.2, 1.15), (1.15, 1.9)]
    assert all(s.translation.verification.passed and s.translation.plan.clauses for s in result.segments)
    assert result.segments[0].translation.ledger.quantities[0].value_num == 12
    assert saved and all(not p.parent.exists() for p in saved)


def test_no_remote_bytes_or_guessed_timestamps(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENDEAF_ASR_ENDPOINT", "https://example.invalid/v1")
    monkeypatch.setenv("OPENDEAF_VLM_ENDPOINT", "http://127.0.0.1@example.invalid/v1")
    monkeypatch.setattr(engines, "_local_models", dict)
    monkeypatch.setattr(engines.shutil, "which", lambda _: None)
    monkeypatch.setattr(engines, "_post", lambda *a, **kw: pytest.fail("raw media transmitted"))
    with pytest.raises(UnsupportedBackendError, match="OPENDEAF_ASR_ENDPOINT"):
        engines.transcribe(tmp_path / "unused.wav")
    with pytest.raises(UnsupportedBackendError, match="OPENDEAF_VLM_ENDPOINT"):
        engines.recognize(b"private")
    assert engines.backend_status()["asr_endpoint"] == "blocked_by_privacy"
    assert engines.backend_status()["vlm_endpoint"] == "invalid"
    pytest.importorskip("httpx")
    monkeypatch.setenv("OPENDEAF_REDACT_REMOTE_PII", "0")
    assert engines._endpoint("ASR")[0] == "https://example.invalid/v1/audio/transcriptions"


def test_asr_failure_cleans_directory(monkeypatch, wav_bytes):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    saved = []

    def broken(path):
        saved.append(path)
        return [{"text": "no times"}], "asr_endpoint"

    monkeypatch.setattr(engines, "transcribe", broken)
    with pytest.raises(BackendError, match="timestamps"):
        ingest_media_timeline(wav_bytes, filename="clip.wav")
    assert not saved[0].parent.exists()
    with pytest.raises(ValueError, match="header"):
        ingest_media_timeline(b"#EXTM3U\nhttps://example.invalid", filename="fake.mp4")


def test_http_adapters_send_only_normalized_media_and_reject_redirects(monkeypatch, tmp_path, wav_bytes):
    httpx = pytest.importorskip("httpx")
    paths = []

    def handle(request):
        paths.append(request.url.path)
        if request.url.path == "/v1/audio/transcriptions":
            assert b'filename="audio.wav"' in request.content
            assert b"patient.wav" not in request.content
            assert b"verbose_json" in request.content
            return httpx.Response(200, json={"segments": [{"start": 0, "end": 1, "text": "Hello"}]})
        if request.url.path == "/v1/chat/completions":
            assert b"patient.png" not in request.content
            assert b"image_url" in request.content
            return httpx.Response(200, json=completion({"text": "HK$300"}))
        return httpx.Response(307, headers={"Location": "https://example.invalid/media"})

    original = httpx.Client

    def client(**kwargs):
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        return original(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setenv("OPENDEAF_ASR_ENDPOINT", "http://127.0.0.1:9001/v1/")
    monkeypatch.setenv("OPENDEAF_VLM_ENDPOINT", "http://127.0.0.1:9002")
    path = tmp_path / "patient.wav"
    path.write_bytes(wav_bytes)
    assert engines.transcribe(path)[0][0]["text"] == "Hello"
    assert ingest_image(picture(), filename="patient.png").canonical_text == "HK$300"
    monkeypatch.setenv("OPENDEAF_VLM_ENDPOINT", "http://localhost:9000/redirect")
    with pytest.raises(BackendError):
        engines._post("VLM", json={})
    assert paths == ["/v1/audio/transcriptions", "/v1/chat/completions", "/redirect"]


def test_local_asr_after_endpoint_failure(monkeypatch, tmp_path, wav_bytes):
    pytest.importorskip("httpx")
    path = tmp_path / "local.wav"
    path.write_bytes(wav_bytes)

    class LocalWhisper:
        def transcribe(self, filename, fp16):
            assert filename == str(path) and not fp16
            return {"segments": [{"start": 0.5, "end": 1.25, "text": "你好"}]}

    monkeypatch.setenv("OPENDEAF_ASR_ENDPOINT", "http://localhost:9000")
    monkeypatch.setattr(engines, "_post", lambda *a, **kw: {"text": "missing timestamps"})
    monkeypatch.setattr(engines, "_local_models", lambda: {"whisper": tmp_path / "base.pt"})
    monkeypatch.setattr(engines, "_load_model", lambda *args: LocalWhisper())
    rows, backend = engines.transcribe(path)
    assert backend == "whisper" and rows[0]["start"] == 0.5


def test_subtitle_limits_apply_before_routing(monkeypatch):
    monkeypatch.setattr(mm, "MAX_CUES", 1)
    with pytest.raises(InputLimitError):
        ingest_subtitles(SRT)
    monkeypatch.setattr(mm, "MAX_CUES", 2)
    with pytest.raises(ValueError, match="out-of-order"):
        ingest_subtitles("00:00:03,000 --> 00:00:04,000\nHello\n\n00:00:01,000 --> 00:00:02,000\nBye")
