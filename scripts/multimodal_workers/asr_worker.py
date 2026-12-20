# SPDX-License-Identifier: Apache-2.0
"""CPU-only local CTranslate2 Whisper. Bridge supplies mono 16 kHz PCM WAV."""
from email.message import Message
from email.parser import BytesHeaderParser
from functools import lru_cache
from importlib.util import find_spec
from io import BytesIO
import math
import os
from pathlib import Path
import re
import wave

import numpy as np

if __package__:
    from .worker_http import MIB, Rejected, worker
else:
    from worker_http import MIB, Rejected, worker

RATE = 16_000
MAX_SECONDS = 480
MODEL_FILES = ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json")
LANGUAGES = {"auto": None, "en": "en", "en-us": "en", "en-gb": "en",
             "zh": "zh", "zh-cn": "zh", "zh-tw": "zh", "zh-hant": "zh",
             "zh-hans": "zh", "zh-hk": "yue", "yue": "yue", "yue-hk": "yue"}


def model_path():
    return Path(os.environ.get("OPENDEAF_WHISPER_DIR", "")).expanduser()


def readiness():
    path = model_path()
    ready = (path.is_absolute() and find_spec("faster_whisper") is not None
             and all((path / f).is_file() and (path / f).stat().st_size for f in MODEL_FILES))
    return "faster-whisper", ready


@lru_cache(maxsize=1)
def load_model():
    if not readiness()[1]:
        raise Rejected(503, "Local Whisper CT2 model or runtime missing")
    # Require a complete local tokenizer so the library cannot fall back to a Hub ID.
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="")
    from faster_whisper import WhisperModel

    return WhisperModel(str(model_path()), device="cpu", compute_type="int8",
                        cpu_threads=2, num_workers=1, local_files_only=True)


def parse_form(content_type, body):
    """Bounded binary multipart subset. No UploadFile, disk spool or path use.

    Split only at CRLF-delimited MIME boundaries, never strip binary payload bytes.
    The email library parses small headers only. Bridge sends plain form fields
    and exactly one unencoded media file.
    """
    if len(content_type) > 256 or "\r" in content_type or "\n" in content_type:
        raise Rejected(400, "Invalid content type")
    header = Message()
    header["Content-Type"] = content_type
    if header.get_content_type() != "multipart/form-data":
        raise Rejected(415, "Expected multipart/form-data")
    boundary = header.get_boundary()
    if not boundary or not re.fullmatch(r"[0-9A-Za-z'()+_,./:=?-]{1,70}", boundary):
        raise Rejected(400, "Invalid multipart boundary")
    marker = b"--" + boundary.encode("ascii")
    parts = body.split(b"\r\n" + marker, 17)
    if (len(parts) > 17 or len(parts) < 2 or not parts[0].startswith(marker + b"\r\n")
            or parts.pop() not in (b"--", b"--\r\n")):
        raise Rejected(400, "Malformed multipart envelope")
    parts[0] = parts[0][len(marker):]
    fields = {}
    for part in parts:
        if not part.startswith(b"\r\n"):
            raise Rejected(400, "Invalid part separator")
        end = part.find(b"\r\n\r\n", 2, 4096)
        if end < 0:
            raise Rejected(400, "Missing form headers")
        headers = BytesHeaderParser().parsebytes(part[2:end])
        name = headers.get_param("name", header="content-disposition")
        if (headers.get_content_disposition() != "form-data" or headers.defects
                or len(headers.get_all("content-disposition", [])) != 1
                or "Content-Transfer-Encoding" in headers or not isinstance(name, str)
                or not name or name in fields):
            raise Rejected(400, "Invalid or duplicate field")
        value = part[end + 4:]
        if name == "file":
            fields[name] = value
        else:
            if len(value) > 1024 or not value.isascii():
                raise Rejected(400, "Invalid form value")
            fields[name] = value.decode("ascii")
    if not fields.get("file"):
        raise Rejected(400, "Expected one WAV file")
    return fields


def decode_pcm(data):
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise Rejected(415, "Expected RIFF WAV")
    try:
        with wave.open(BytesIO(data), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (
                    1, 2, RATE, "NONE"):
                raise Rejected(415, "Use mono 16 kHz 16-bit PCM WAV")
            frames = wav.getnframes()
            pcm = wav.readframes(MAX_SECONDS * RATE + 1)
    except (wave.Error, EOFError, OSError, ValueError, RuntimeError):
        raise Rejected(415, "Invalid PCM WAV") from None
    if len(pcm) > 2 * RATE * MAX_SECONDS:
        raise Rejected(413, "Audio exceeds eight minutes")
    # FFmpeg's pipe output uses size 0xffffffff for an unseekable data chunk.
    if not pcm or len(pcm) % 2 or frames not in (len(pcm) // 2, 0x7fffffff):
        raise Rejected(400, "Empty or truncated WAV")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.


def transcribe(content_type, body):
    fields = parse_form(content_type, body)
    requested = fields.get("language", "auto").lower().replace("_", "-")
    if requested not in LANGUAGES:
        raise Rejected(400, "Expected yue, zh, en or auto")
    fmt = fields.get("response_format", "json")
    if fmt not in ("json", "verbose_json"):
        raise Rejected(400, "Expected json or verbose_json")
    samples = decode_pcm(fields["file"])
    duration = len(samples) / RATE
    segments, info = load_model().transcribe(
        samples, language=LANGUAGES[requested], task="transcribe", beam_size=3,
        temperature=0., condition_on_previous_text=False, without_timestamps=False)
    timeline = []
    for segment in segments:
        start, end, text = float(segment.start), float(segment.end), segment.text.strip()
        if not text:
            continue
        if (not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end
                or end > duration + .1 or (timeline and start < timeline[-1][0])):
            raise Rejected(502, "Invalid model timestamps")
        timeline.append([start, end, text])
    # Preserve original float boundaries. OpenAI verbose clients consume named fields.
    records = [{"id": i, "start": a, "end": b, "text": t}
               for i, (a, b, t) in enumerate(timeline)]
    return {"task": "transcribe", "language": info.language, "duration": duration,
            "text": " ".join(row[2] for row in timeline), "timeline": timeline,
            "segments": records if fmt == "verbose_json" else timeline}


app = worker("/v1/audio/transcriptions", 16 * MIB, readiness, transcribe)
