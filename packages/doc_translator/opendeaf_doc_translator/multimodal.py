# SPDX-License-Identifier: Apache-2.0
"""Bounded OCR and time-aligned ingestion, sharing the document router and verifier."""

from __future__ import annotations

import hashlib
import html
import io
import math
import re
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from threading import Lock
from typing import BinaryIO

from pydantic import BaseModel, ConfigDict

from . import media_backends as backends
from .clause_plan_v2 import PlannerTierName
from .ingest import LiveAsrDocumentBuilder, assert_backend_allowed, attach_pii_index
from .ingest.markup import (
    _TextAccumulator,
    detect_block_language,
    link_bilingual_blocks,
)
from .media_backends import BackendError, UnsupportedBackendError
from .router import TranslationResult, TwoTierRouter
from .source_doc import DomainRisk, SourceBlock, SourceDocument

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_PAGES = 32
MAX_CUES = 1000
MAX_MEDIA_SECONDS = 600
IMAGE_FORMATS = ("png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff")
MEDIA_FORMATS = ("mp4", "mov", "mkv", "wav", "mp3", "m4a", "ogg")
SUBTITLE_FORMATS = ("srt", "vtt")
_PDFIUM_LOCK = Lock()
BinarySource = Path | str | bytes | BinaryIO


class InputLimitError(ValueError):
    """Input exceeds a byte, decoded size, page, duration or cue budget."""


def read_bounded(source: BinarySource) -> bytes:
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as stream:
            return read_bounded(stream)
    data = source if isinstance(source, bytes) else source.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise InputLimitError("Input exceeds 10 MiB.")
    if not data:
        raise ValueError("Empty input.")
    return data


def _format(source: BinarySource, filename: str | None, allowed: tuple[str, ...]) -> str:
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    fmt = Path(name).suffix.lower().lstrip(".")
    if name and fmt not in allowed:
        raise ValueError("Unexpected file extension.")
    return fmt


def _png(image) -> bytes:
    # Re-encode only pixels. Never pass through EXIF, filenames or embedded profiles.
    if image.has_transparency_data:
        from PIL import Image

        rgba = image.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
    else:
        rgb = image.convert("RGB")
    rgb.info.clear()
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    if buf.tell() > 3 * MAX_UPLOAD_BYTES:
        raise InputLimitError("Decoded image too large.")
    return buf.getvalue()


def _ocr_document(
    pages: Iterable[bytes],
    *,
    doc_id: str,
    source_uri: str | None,
    language: str,
    domain: DomainRisk,
    index_pii: bool,
    pair_bilingual: bool,
    pdf: bool,
) -> SourceDocument:
    acc = _TextAccumulator()
    blocks: list[SourceBlock] = []
    engines = []
    chars = 0
    for page, png in enumerate(pages, 1):
        layout, backend = backends.recognize(png)
        engines.append(backend)
        for kind, raw in layout:
            for text in re.split(r"\n\s*\n", raw.strip()):
                text = text.strip()
                if not text:
                    continue
                chars += len(text)
                if chars > 250_000 or len(text) > 100_000 or len(blocks) >= 2000:
                    raise InputLimitError("OCR output too large.")
                blocks.append(
                    SourceBlock(
                        block_id=f"page_{page}_block_{len(blocks) + 1}",
                        page=page,
                        kind=kind,
                        text=text,
                        span=acc.append_block_text(text),
                        language=detect_block_language(text, language),
                        heading_level=1 if kind == "heading" else None,
                    )
                )
    if not blocks:
        raise ValueError("No readable text. Try a clearer scan.")
    doc = SourceDocument.create(
        doc_id=doc_id,
        source_uri=source_uri,
        language=language,
        domain=domain,
        source_format="pdf" if pdf else "image",
        canonical_text=acc.text,
        blocks=link_bilingual_blocks(blocks) if pair_bilingual else blocks,
        ingestor_backend="+".join(dict.fromkeys(engines)),
    )
    return attach_pii_index(doc) if index_pii else doc


def ingest_image(
    source: BinarySource,
    *,
    filename: str | None = None,
    doc_id: str = "image",
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    index_pii: bool = True,
    pair_bilingual: bool = True,
) -> SourceDocument:
    data = read_bounded(source)
    fmt = _format(source, filename, IMAGE_FORMATS)
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise UnsupportedBackendError("Install Pillow and Tesseract or configure a VLM.") from exc

    def frames():
        try:
            with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP", "BMP", "TIFF"]) as img:
                if fmt and img.format != {"jpg": "JPEG", "tif": "TIFF"}.get(fmt, fmt.upper()):
                    raise ValueError("File extension does not match image contents.")
                if img.format != "TIFF" and getattr(img, "is_animated", False):
                    raise ValueError("Animated images are unsupported.")
                for i in range(MAX_PAGES + 1):
                    try:
                        img.seek(i)
                    except EOFError:
                        return
                    if i == MAX_PAGES or img.width * img.height > MAX_PIXELS:
                        raise InputLimitError("Image exceeds page or pixel limit.")
                    yield _png(ImageOps.exif_transpose(img))
        except Image.DecompressionBombError as exc:
            raise InputLimitError("Image exceeds pixel limit.") from exc
        except (OSError, SyntaxError) as exc:
            raise ValueError("Invalid image.") from exc

    with closing(frames()) as decoded:
        return _ocr_document(
            decoded,
            doc_id=doc_id,
            source_uri=source_uri or filename,
            language=language,
            domain=domain,
            index_pii=index_pii,
            pair_bilingual=pair_bilingual,
            pdf=False,
        )


def ingest_scanned_pdf(
    source: BinarySource,
    *,
    doc_id: str = "pdf_doc",
    source_uri: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    index_pii: bool = True,
    pair_bilingual: bool = True,
) -> SourceDocument:
    data = read_bounded(source)
    if not data.lstrip().startswith(b"%PDF-"):
        raise ValueError("Invalid PDF header.")
    assert_backend_allowed("pypdfium2")
    try:
        import pypdfium2 as pdfium
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise UnsupportedBackendError(
            "Install pypdfium2 and Pillow plus Tesseract or a VLM for scans."
        ) from exc

    def pages():
        # PDFium is process-global. Release the lock before running each slow OCR call.
        try:
            with _PDFIUM_LOCK:
                pdf = pdfium.PdfDocument(data)
            try:
                with _PDFIUM_LOCK:
                    count = len(pdf)
                if count > MAX_PAGES:
                    raise InputLimitError("Scanned PDF exceeds 32 pages.")
                for i in range(count):
                    with _PDFIUM_LOCK, closing(pdf[i]) as page:
                        w, h = page.get_size()
                        if not (0 < w <= 14400 and 0 < h <= 14400):
                            raise ValueError("Invalid PDF dimensions.")
                        scale = min(2.5, 3600 / max(w, h))
                        with closing(page.render(scale=scale)) as bitmap:
                            png = _png(bitmap.to_pil())
                    yield png
            finally:
                with _PDFIUM_LOCK:
                    pdf.close()
        except pdfium.PdfiumError as exc:
            raise ValueError("Unreadable scanned PDF.") from exc

    with closing(pages()) as rendered:
        return _ocr_document(
            rendered,
            doc_id=doc_id,
            source_uri=source_uri,
            language=language,
            domain=domain,
            index_pii=index_pii,
            pair_bilingual=pair_bilingual,
            pdf=True,
        )


class TimelineSegment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    start_s: float
    end_s: float
    text: str
    translation: TranslationResult


class TimelineTranslationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    document_id: str
    source_format: str
    source_sha256: str
    ingestor_backend: str
    segments: tuple[TimelineSegment, ...]


def _timeline(
    data: bytes,
    fmt: str,
    backend: str,
    cues: list[tuple[float, float, str]],
    *,
    doc_id: str | None,
    language: str,
    domain: DomainRisk,
    router: TwoTierRouter | None,
    force_tier: PlannerTierName | None,
) -> TimelineTranslationResult:
    if not cues:
        raise ValueError("No subtitle or speech segments.")
    if len(cues) > MAX_CUES or sum(len(c[2]) for c in cues) > 250_000:
        raise InputLimitError("Too many cues or too much transcript text.")
    previous = 0.0
    for start, end, text in cues:
        if not previous <= start < end or not math.isfinite(end) or end > 360_000:
            raise ValueError("Invalid or out-of-order timestamps.")
        if not text.strip() or "\x00" in text:
            raise ValueError("Empty or invalid cue text.")
        if len(text) > 4000:
            raise InputLimitError("Cue exceeds 4,000 characters.")
        previous = start

    digest = hashlib.sha256(data).hexdigest()
    identity = doc_id or f"{fmt}_{digest[:12]}"
    planner = router or TwoTierRouter()
    segments = []
    for i, (start, end, text) in enumerate(cues, 1):
        cue_id = f"{identity}_cue_{i}"
        builder = LiveAsrDocumentBuilder(doc_id=cue_id, language=language, domain=domain)
        builder.append_turn(
            text,
            turn_id=cue_id,
            start_ms=round(start * 1000),
            end_ms=round(end * 1000),
            language=detect_block_language(text, language),
        )
        doc = builder.snapshot().model_copy(update={"ingestor_backend": backend})
        segments.append(
            TimelineSegment(
                start_s=start,
                end_s=end,
                text=doc.canonical_text,
                translation=planner.translate(doc, force_tier=force_tier),
            )
        )
    return TimelineTranslationResult(
        document_id=identity,
        source_format=fmt,
        source_sha256=digest,
        ingestor_backend=backend,
        segments=tuple(segments),
    )


_TIME = r"(?:(?:\d{2,}):)?[0-5]\d:[0-5]\d[.,]\d{3}"
_TIMING = re.compile(rf"({_TIME})\s+-->\s+({_TIME})(?:\s+.*)?")
_TAGS = re.compile(r"</?(?:b|i|u|font|ruby|rt|c|v|lang)(?:[. ][^>]*)?>|<" + _TIME + ">", re.IGNORECASE)


def _seconds(stamp: str) -> float:
    whole, ms = stamp[:-4], stamp[-3:]
    parts = [int(part) for part in whole.split(":")]
    return (sum(t * 60**i for i, t in enumerate(reversed(parts))) * 1000 + int(ms)) / 1000


def ingest_subtitles(
    source: BinarySource,
    *,
    filename: str | None = None,
    doc_id: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    router: TwoTierRouter | None = None,
    force_tier: PlannerTierName | None = None,
) -> TimelineTranslationResult:
    """Parse UTF-8 SRT/WebVTT. Preserve overlapping cues, optional IDs, markup text and line breaks."""
    if isinstance(source, str) and ("\n" in source or "-->" in source):
        source = source.encode()
    data = read_bounded(source)
    if len(data) > 2 * 1024 * 1024:
        raise InputLimitError("Subtitle source exceeds 2 MiB.")
    text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").strip()
    vtt = bool(re.match(r"WEBVTT(?:\s|$)", text))
    fmt = _format(source, filename, SUBTITLE_FORMATS) or ("vtt" if vtt else "srt")
    if vtt != (fmt == "vtt"):
        raise ValueError("Expected matching WebVTT header and file extension.")
    cues = []
    for i, block in enumerate(re.split(r"\n[ \t]*\n+", text)):
        if vtt and ((i == 0 and "-->" not in block) or re.match(r"(?:NOTE|STYLE|REGION)(?:\s|$)", block)):
            continue
        if len(block) > 16_384:
            raise InputLimitError("Subtitle block too large.")
        lines = block.strip().splitlines()
        if not lines:
            continue
        row = 0 if "-->" in lines[0] else 1
        match = _TIMING.fullmatch(lines[row].strip()) if row < len(lines) else None
        if not match or any("-->" in line for line in lines[row + 1 :]):
            raise ValueError("Malformed subtitle timing or missing cue separator.")
        caption = html.unescape(_TAGS.sub("", "\n".join(lines[row + 1 :]))).strip()
        cues.append((_seconds(match[1]), _seconds(match[2]), caption))
        if len(cues) > MAX_CUES:
            raise InputLimitError("Too many subtitle cues.")
    return _timeline(
        data,
        fmt,
        f"{fmt}_stdlib",
        cues,
        doc_id=doc_id,
        language=language,
        domain=domain,
        router=router,
        force_tier=force_tier,
    )


def _demuxer(data: bytes, fmt: str) -> str:
    if fmt == "wav" and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if fmt == "mp3" and (
        data.startswith(b"ID3") or (data[:1] == b"\xff" and len(data) > 1 and data[1] & 0xE0 == 0xE0)
    ):
        return "mp3"
    if fmt in {"mov", "mp4", "m4a"} and data[4:8] in {b"ftyp", b"moov", b"mdat", b"wide"}:
        return "mov"
    if fmt == "mkv" and data.startswith(b"\x1aE\xdf\xa3"):
        return "matroska"
    if fmt == "ogg" and data.startswith(b"OggS"):
        return "ogg"
    raise ValueError("Media header does not match file extension.")


def ingest_media_timeline(
    source: BinarySource,
    *,
    filename: str | None = None,
    doc_id: str | None = None,
    language: str = "yue-Hant-HK",
    domain: DomainRisk = "general",
    router: TwoTierRouter | None = None,
    force_tier: PlannerTierName | None = None,
) -> TimelineTranslationResult:
    fmt = _format(source, filename, MEDIA_FORMATS)
    data = read_bounded(source)
    demuxer = _demuxer(data, fmt)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise UnsupportedBackendError("Install the ffmpeg executable to decode audio/video.")
    with tempfile.TemporaryDirectory(prefix="opendeaf-media-") as directory:
        src, wav = Path(directory) / f"input.{fmt}", Path(directory) / "audio.wav"
        src.write_bytes(data)
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-f",
                    demuxer,
                    "-i",
                    str(src),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-sn",
                    "-dn",
                    "-map_metadata",
                    "-1",
                    "-t",
                    str(MAX_MEDIA_SECONDS + 1),
                    "-af",
                    "aresample=16000:async=1:first_pts=0",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(wav),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=60,
            )
            with wave.open(str(wav), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
        except (subprocess.SubprocessError, OSError, wave.Error, EOFError) as exc:
            raise ValueError("Unable to extract an audio stream.") from exc
        if duration > MAX_MEDIA_SECONDS:
            raise InputLimitError("Audio exceeds the 10 minute limit.")
        if not duration:
            raise ValueError("Empty audio stream.")
        rows, backend = backends.transcribe(wav)
    cues = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("text"), str)
            or any(type(row.get(k)) not in (int, float) for k in ("start", "end"))
            or not 0 <= row["start"] < row["end"] <= duration + 0.05
            or (cues and row["start"] < cues[-1][0])
        ):
            raise BackendError("ASR returned missing or invalid segment timestamps or text.")
        cues.append((row["start"], row["end"], row["text"].strip()))
    return _timeline(
        data,
        fmt,
        backend,
        cues,
        doc_id=doc_id,
        language=language,
        domain=domain,
        router=router,
        force_tier=force_tier,
    )
