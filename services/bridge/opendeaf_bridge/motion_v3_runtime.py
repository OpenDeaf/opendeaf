"""Optional OpenSign V3 inference and OD3M sample streaming."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import UUID, uuid4

from .neural_runtime import _REPO_ROOT

from opendeaf_pose.diagnostic_fixtures_v3 import get_diagnostic_fixture_metadata
from opendeaf_pose.motion_v3 import (
    FPS,
    FRAME_SIZE,
    HEADER,
    PROVENANCE_SCHEMA_ID,
    RIG_HASH,
    RIG_ID,
    SCHEMA_ID,
    LociMessage,
    MotionChunk,
    MotionFrame,
    ProvenanceMessage,
    StartMessage,
    pack_chunk,
    unpack_chunk,
)

_GOLDEN_DIR = _REPO_ROOT / "packages/pose/spec/motion-v3/golden"
_ENGINE_DIR = _REPO_ROOT / "models/opensign-v3"
MAX_CHUNK_FRAMES = 0xffff
_MAX_SAMPLE_BYTES = HEADER.size + MAX_CHUNK_FRAMES * FRAME_SIZE
DEFAULT_SAMPLE = "diag_thumb_index_pinch"
SERVER_CAPABILITIES: tuple[str, ...] = ("provenance_v1", "clause_plan_v1")
logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    pass


class ModelBusyError(RuntimeError):
    pass


class SampleNotFoundError(FileNotFoundError):
    pass


@dataclass(frozen=True)
class _LoadedEngine:
    config: tuple[str | None, ...]
    engine: Any
    info: dict[str, Any]


@dataclass(frozen=True)
class _FailedLoad:
    config: tuple[str | None, ...]
    error_type: str
    failed_at: float
    next_retry_at: float
    attempts: int


def _engine_accepts_plan(engine: Any) -> bool:
    """Inspect engine.synthesize ABI for an explicit `plan` keyword parameter."""
    synthesize_fn = getattr(engine, "synthesize", None)
    if synthesize_fn is None:
        return False
    try:
        sig = inspect.signature(synthesize_fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("plan")
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _extract_requested_controls(plan: Sequence[Any] | None) -> tuple[str, ...]:
    if not plan:
        return ()
    controls: list[str] = []
    for clause in plan:
        raw = getattr(clause, "controls_requested", None)
        if raw is None and isinstance(clause, dict):
            raw = clause.get("controls_requested", clause.get("nmm_tags", ()))
        if raw:
            for item in raw:
                if isinstance(item, str) and item not in controls:
                    controls.append(item)
    return tuple(controls)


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

    def __init__(
        self,
        *,
        retry_backoff_s: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._loaded_state: _LoadedEngine | None = None
        self._failed_load: _FailedLoad | None = None
        self._retry_backoff_s = retry_backoff_s
        self._monotonic = monotonic
        self._sample_cache_lock = threading.Lock()
        self._sample_cache_key: tuple[Any, ...] | None = None
        self._sample_cache_paths: dict[str, Path] = {}

    def _effective_retry_backoff_s(self) -> float:
        if self._retry_backoff_s is not None:
            return max(0.0, float(self._retry_backoff_s))
        raw = os.getenv("OPENDEAF_V3_LOAD_RETRY_BACKOFF_S", "").strip()
        if not raw:
            return 0.0
        try:
            return max(0.0, float(raw))
        except ValueError:
            return 0.0

    def _desired_config(self) -> tuple[str | None, ...]:
        vae_dir = os.getenv("OPENDEAF_V3_VAE_CKPT", "").strip()
        cfm_dir = os.getenv("OPENDEAF_V3_CFM_CKPT", "").strip()
        text_encoder_model = os.getenv("OPENDEAF_V3_TEXT_ENCODER")
        device = os.getenv("OPENDEAF_V3_DEVICE", "auto")
        dtype = os.getenv("OPENDEAF_V3_DTYPE", "bfloat16")
        return (vae_dir, cfm_dir, text_encoder_model, device, dtype)

    def ensure_loaded(
        self, config: tuple[str | None, ...] | None = None
    ) -> tuple[Any, dict[str, Any] | None]:
        """Single-flight checkpoint loader committing state ONLY after load & info succeed."""
        target = self._desired_config() if config is None else config
        vae_dir, cfm_dir, text_encoder_model, device, dtype = target
        with self._load_lock:
            if self._loaded_state is not None:
                if self._loaded_state.config == target:
                    return self._loaded_state.engine, self._loaded_state.info
                # Config changed: invalidate cached engine & prior failure state.
                self._loaded_state = None
                self._failed_load = None

            if not vae_dir or not cfm_dir:
                self._failed_load = None
                return None, None

            now = self._monotonic()
            if (
                self._failed_load is not None
                and self._failed_load.config == target
                and now < self._failed_load.next_retry_at
            ):
                return None, None

            prev_attempts = (
                self._failed_load.attempts
                if self._failed_load is not None and self._failed_load.config == target
                else 0
            )
            try:
                if str(_ENGINE_DIR) not in sys.path:
                    sys.path.insert(0, str(_ENGINE_DIR))
                from opensign_v3.inference import OpenSignV3Engine

                engine = OpenSignV3Engine.from_checkpoints(
                    vae_dir, cfm_dir, text_encoder_model=text_encoder_model,
                    device=device, dtype=dtype,
                )
                info = dict(engine.info())
            except Exception as exc:
                backoff = self._effective_retry_backoff_s()
                failed_at = self._monotonic()
                self._failed_load = _FailedLoad(
                    config=target,
                    error_type=type(exc).__name__,
                    failed_at=failed_at,
                    next_retry_at=failed_at + backoff,
                    attempts=prev_attempts + 1,
                )
                logger.warning("OpenSign V3 model unavailable (%s)", type(exc).__name__)
                return None, None

            # Commit loaded state atomically ONLY after both from_checkpoints() and info() succeeded.
            self._loaded_state = _LoadedEngine(config=target, engine=engine, info=info)
            self._failed_load = None
            return engine, info

    def _load_engine(self) -> tuple[Any, dict[str, Any] | None]:
        return self.ensure_loaded()

    def synthesize_with_metadata(
        self,
        text: str,
        *,
        plan: Sequence[Any] | None = None,
        **options: Any,
    ) -> tuple[list[MotionFrame], dict[str, Any] | None, tuple[str, ...]]:
        """Synthesize frames using ABI-gated `plan=` forwarding and checkpoint control gating."""
        if not self._inference_lock.acquire(blocking=False):
            raise ModelBusyError
        try:
            engine, engine_info = self.ensure_loaded()
            if engine is None:
                raise ModelUnavailableError
            supported_controls = tuple(
                str(c) for c in ((engine_info or {}).get("supported_controls") or ())
            )
            requested_controls = _extract_requested_controls(plan)
            controls_applied = tuple(c for c in requested_controls if c in supported_controls)
            if plan is not None and _engine_accepts_plan(engine):
                frames = engine.synthesize(text, plan=plan, **options)
            else:
                frames = engine.synthesize(text, **options)
            return frames, engine_info, controls_applied
        finally:
            self._inference_lock.release()

    def synthesize(
        self,
        text: str,
        *,
        plan: Sequence[Any] | None = None,
        **options: Any,
    ) -> list[MotionFrame]:
        frames, _, _ = self.synthesize_with_metadata(text, plan=plan, **options)
        return frames

    def _sample_paths(self) -> dict[str, Path]:
        configured = os.getenv("OPENDEAF_V3_SAMPLES_DIR", "")
        directories = [_GOLDEN_DIR, *(Path(p).expanduser() for p in configured.split(os.pathsep) if p)]
        cache_key_parts: list[Any] = [configured]
        resolved_dirs: list[tuple[int, Path]] = []
        for index, directory in enumerate(directories):
            try:
                root = directory.resolve()
                st = root.stat()
                cache_key_parts.append((str(root), st.st_mtime_ns))
                resolved_dirs.append((index, root))
            except (OSError, RuntimeError):
                cache_key_parts.append((str(directory), None))
        cache_key = tuple(cache_key_parts)
        with self._sample_cache_lock:
            if self._sample_cache_key == cache_key:
                return dict(self._sample_cache_paths)

        samples: dict[str, Path] = {}
        for index, root in resolved_dirs:
            try:
                pattern = "diag_*.od3m" if index == 0 else "*.od3m"
                for path in root.glob(pattern):
                    if (
                        not path.name.startswith(".") and "\\" not in path.name
                        and path.name.isprintable() and not path.is_symlink() and path.is_file()
                    ):
                        samples[path.stem] = path
            except (OSError, RuntimeError) as exc:
                logger.warning("Could not list OD3M samples (%s)", type(exc).__name__)
        with self._sample_cache_lock:
            self._sample_cache_key = cache_key
            self._sample_cache_paths = dict(samples)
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

    def sample_provenance(
        self,
        name: str,
        *,
        stream_id: UUID | str | None = None,
        metadata_revision: int = 0,
        sample_fallback: bool = False,
    ) -> dict[str, Any]:
        """Return validated `opendeaf.provenance.v1` snapshot for a named OD3M sample."""
        path = self.sample_path(name)
        if path is None:
            raise SampleNotFoundError
        stem = path.stem
        diag_meta = get_diagnostic_fixture_metadata(stem)
        if diag_meta is not None:
            msg = diag_meta.to_provenance_message(
                stream_id=stream_id,
                metadata_revision=metadata_revision,
                sample_fallback=sample_fallback,
            )
            return msg.model_dump(mode="json")

        resolved_id = str(UUID(int=0)) if stream_id is None else str(UUID(str(stream_id)))
        msg = ProvenanceMessage(
            schema_id=PROVENANCE_SCHEMA_ID,
            stream_id=resolved_id,
            metadata_revision=metadata_revision,
            stream_kind="diagnostic_sample",
            sample_fallback=sample_fallback,
            root_axis_support=(True, True, True),
            per_eye_source=("unobserved", "unobserved"),
            forearm_twist_owner=("renderer", "renderer"),
            source_jaw_encoding="scalar_derived",
            source_jaw_gain_rad=0.25,
            calibration_version=RIG_ID,
            controls_applied=[],
            pinch_intent_active=(False, False),
            thumb_index_relation=("unknown", "unknown"),
            source_id=stem,
            lineage="external_od3m_sample",
            measurement_support="unknown",
        )
        return msg.model_dump(mode="json")

    def generated_provenance(
        self,
        *,
        stream_id: UUID | str,
        metadata_revision: int = 0,
        controls_applied: Sequence[str] = (),
        engine_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return validated `opendeaf.provenance.v1` snapshot for generated V3 synthesis."""
        info = engine_info or {}
        calibration = str(info.get("calibration_version") or RIG_ID)
        msg = ProvenanceMessage(
            schema_id=PROVENANCE_SCHEMA_ID,
            stream_id=str(UUID(str(stream_id))),
            metadata_revision=metadata_revision,
            stream_kind="generated_render",
            sample_fallback=False,
            root_axis_support=(True, True, True),
            per_eye_source=("derived_listing", "derived_listing"),
            forearm_twist_owner=("renderer", "renderer"),
            source_jaw_encoding="scalar_derived",
            source_jaw_gain_rad=0.25,
            calibration_version=calibration,
            controls_applied=list(controls_applied),
            pinch_intent_active=(False, False),
            thumb_index_relation=("unknown", "unknown"),
            source_id=str(info.get("cfm_mode") or "opensign-v3"),
            lineage="opensign_v3_generated",
            measurement_support="generated",
        )
        return msg.model_dump(mode="json")

    def status(self) -> dict:
        """Strictly read-only status snapshot. NEVER acquires `_load_lock` or loads checkpoints."""
        desired = self._desired_config()
        configured = bool(desired[0] and desired[1])
        loaded = self._loaded_state
        failed = self._failed_load

        if not configured:
            model_state = "unconfigured"
            ready = False
            can_synthesize = False
            engine_info = None
        elif loaded is not None and loaded.config == desired:
            model_state = "ready"
            ready = True
            can_synthesize = True
            engine_info = loaded.info
        elif (
            failed is not None
            and failed.config == desired
            and self._monotonic() < failed.next_retry_at
        ):
            model_state = "load_backoff"
            ready = False
            can_synthesize = False
            engine_info = None
        else:
            model_state = "configured_cold"
            ready = False
            can_synthesize = True
            engine_info = None

        supported_controls = list((engine_info or {}).get("supported_controls") or ())
        return {
            "schema_id": SCHEMA_ID,
            "rig_id": RIG_ID,
            "rig_hash": RIG_HASH,
            "fps": FPS,
            "v3_model_ready": ready,
            "can_synthesize": can_synthesize,
            "model_state": model_state,
            "capabilities": list(SERVER_CAPABILITIES),
            "supported_controls": supported_controls,
            "engine_info": engine_info,
            "available_samples": [row["name"] for row in self.samples()],
        }
