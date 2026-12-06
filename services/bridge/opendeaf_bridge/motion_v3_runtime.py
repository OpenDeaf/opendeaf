"""Optional OpenSign V3 inference and OD3M sample streaming."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence
from uuid import UUID, uuid4

from .neural_runtime import _REPO_ROOT

from opendeaf_pose.motion_v3 import (
    FPS,
    FRAME_SIZE,
    HEADER,
    RIG_HASH,
    RIG_ID,
    SCHEMA_ID,
    LociMessage,
    MotionChunk,
    MotionFrame,
    StartMessage,
    pack_chunk,
    unpack_chunk,
)

_GOLDEN_DIR = _REPO_ROOT / "packages/pose/spec/motion-v3/golden"
_ENGINE_DIR = _REPO_ROOT / "models/opensign-v3"
MAX_CHUNK_FRAMES = 0xffff
_MAX_SAMPLE_BYTES = HEADER.size + MAX_CHUNK_FRAMES * FRAME_SIZE
DEFAULT_SAMPLE = "diag_thumb_index_pinch"
logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    pass


class ModelBusyError(RuntimeError):
    pass


class SampleNotFoundError(FileNotFoundError):
    pass


def stream_frames_as_od3m_chunks(
    frames: Sequence[MotionFrame],
    *,
    chunk_size: int = 6,
    stream_id: UUID | str | None = None,
    loci_anchors: dict | None = None,
    source_span_ids: Sequence[str] | None = None,
) -> tuple[dict, dict | None, list[bytes]]:
    """Package a new stream with contiguous zero-based frame indices."""
    if type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_FRAMES:
        raise ValueError("chunk_size must fit in a nonzero uint16")
    stream_uuid = uuid4() if stream_id is None else UUID(str(stream_id))
    start = StartMessage(
        type="start", schema_id=SCHEMA_ID, stream_id=str(stream_uuid), metadata_revision=0,
        rig_id=RIG_ID, rig_hash=RIG_HASH, fps=FPS, t0_us=time.time_ns() // 1000,
    )
    loci = None
    if loci_anchors is not None or source_span_ids is not None:
        loci = LociMessage.model_validate_json(json.dumps({
            "type": "loci", "schema_id": SCHEMA_ID, "stream_id": start.stream_id,
            "metadata_revision": 1,
            "anchors": loci_anchors if loci_anchors is not None else {"LOC_L": None, "LOC_R": None},
            "source_span_ids": list(source_span_ids) if source_span_ids is not None else [],
        }))
    revision = loci.metadata_revision if loci is not None else start.metadata_revision
    chunks = [
        pack_chunk(MotionChunk(
            stream_uuid, first, revision, first + chunk_size >= len(frames),
            tuple(frames[first:first + chunk_size]),
        ))
        for first in range(0, max(1, len(frames)), chunk_size)
    ]
    return start.model_dump(mode="json"), loci.model_dump(mode="json") if loci else None, chunks


class MotionV3Runtime:
    stream_frames_as_od3m_chunks = staticmethod(stream_frames_as_od3m_chunks)

    def __init__(self):
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._config: tuple[str | None, ...] | None = None
        self._engine: Any = None
        self._engine_info: dict[str, Any] | None = None

    def _load_engine(self) -> tuple[Any, dict[str, Any] | None]:
        vae_dir = os.getenv("OPENDEAF_V3_VAE_CKPT", "").strip()
        cfm_dir = os.getenv("OPENDEAF_V3_CFM_CKPT", "").strip()
        text_encoder_model = os.getenv("OPENDEAF_V3_TEXT_ENCODER")
        device = os.getenv("OPENDEAF_V3_DEVICE", "auto")
        dtype = os.getenv("OPENDEAF_V3_DTYPE", "bfloat16")
        config = (vae_dir, cfm_dir, text_encoder_model, device, dtype)
        with self._load_lock:
            if config != self._config:
                self._config = config
                self._engine = self._engine_info = None
                if vae_dir and cfm_dir:
                    try:
                        if str(_ENGINE_DIR) not in sys.path:
                            sys.path.insert(0, str(_ENGINE_DIR))
                        from opensign_v3.inference import OpenSignV3Engine

                        engine = OpenSignV3Engine.from_checkpoints(
                            vae_dir, cfm_dir, text_encoder_model=text_encoder_model,
                            device=device, dtype=dtype,
                        )
                        self._engine_info = engine.info()
                        self._engine = engine
                    except Exception as exc:
                        logger.warning("OpenSign V3 model unavailable (%s)", type(exc).__name__)
            return self._engine, self._engine_info

    def synthesize(self, text: str, **options: Any) -> list[MotionFrame]:
        if not self._inference_lock.acquire(blocking=False):
            raise ModelBusyError
        try:
            engine, _ = self._load_engine()
            if engine is None:
                raise ModelUnavailableError
            return engine.synthesize(text, **options)
        finally:
            self._inference_lock.release()

    def _sample_paths(self) -> dict[str, Path]:
        configured = os.getenv("OPENDEAF_V3_SAMPLES_DIR", "")
        directories = [_GOLDEN_DIR, *(Path(p).expanduser() for p in configured.split(os.pathsep) if p)]
        samples: dict[str, Path] = {}
        for index, directory in enumerate(directories):
            try:
                root = directory.resolve()
                pattern = "diag_*.od3m" if index == 0 else "*.od3m"
                for path in root.glob(pattern):
                    if (
                        not path.name.startswith(".") and "\\" not in path.name
                        and path.name.isprintable() and not path.is_symlink() and path.is_file()
                    ):
                        samples[path.stem] = path
            except (OSError, RuntimeError) as exc:
                logger.warning("Could not list OD3M samples (%s)", type(exc).__name__)
        return samples

    def samples(self) -> list[dict]:
        result = []
        for name, path in sorted(self._sample_paths().items()):
            try:
                result.append({"name": name, "size_bytes": path.stat().st_size})
            except OSError:
                continue
        return result

    def sample_path(self, name: str) -> Path | None:
        paths = self._sample_paths()
        return paths.get(name) or paths.get(name.removesuffix(".od3m"))

    def sample_frames(self, name: str) -> tuple[MotionFrame, ...]:
        path = self.sample_path(name)
        if path is None:
            raise SampleNotFoundError
        try:
            with path.open("rb") as file:
                return unpack_chunk(file.read(_MAX_SAMPLE_BYTES + 1)).frames
        except FileNotFoundError as exc:
            raise SampleNotFoundError from exc

    def status(self) -> dict:
        engine, engine_info = self._load_engine()
        return {
            "schema_id": SCHEMA_ID, "rig_id": RIG_ID, "rig_hash": RIG_HASH, "fps": FPS,
            "v3_model_ready": engine is not None, "engine_info": engine_info,
            "available_samples": [row["name"] for row in self.samples()],
        }
