"""Optional OpenDeaf Motion inference and OD3M sample streaming."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass
import inspect
from itertools import chain
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator, Sequence
from uuid import UUID, uuid4

import anyio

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
_ENGINE_DIR = _REPO_ROOT / "models/opendeaf-motion"
MAX_CHUNK_FRAMES = 0xffff
_MAX_SAMPLE_BYTES = HEADER.size + MAX_CHUNK_FRAMES * FRAME_SIZE
DEFAULT_SAMPLE = "diag_thumb_index_pinch"
SERVER_CAPABILITIES: tuple[str, ...] = ("provenance_v1", "clause_plan_v1", "incremental_commits_v1")
logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    pass


class ModelBusyError(RuntimeError):
    pass


class MotionPlanRejected(ValueError):
    """The optional learned planner could not supply renderable motion."""


def _prepare_schedule(engine, text, **kwargs):
    if not getattr(engine, "planner_adapter", None):
        return engine.prepare_anchor_schedule(text, **kwargs)
    from opendeaf_motion.learned_plan_handoff import LearnedPlanRejected

    try:
        return engine.prepare_anchor_schedule(text, **kwargs)
    except LearnedPlanRejected as exc:
        raise MotionPlanRejected(str(exc)) from exc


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


def _controls_applied(
    engine_info: dict[str, Any] | None,
    plan: Sequence[Any] | None,
    nmm_tags: Sequence[str] = (),
) -> tuple[str, ...]:
    supported = (engine_info or {}).get("supported_controls") or ()
    controls = list(nmm_tags)
    for clause in plan or ():
        raw = getattr(clause, "controls_requested", None)
        if raw is None and isinstance(clause, dict):
            raw = clause.get("controls_requested", clause.get("nmm_tags", ()))
        if raw:
            controls.extend(item for item in raw if isinstance(item, str))
    return tuple(tag for tag in dict.fromkeys(controls) if tag in supported)


def motion_stream_metadata(
    stream_uuid: UUID,
    *,
    loci_anchors: dict | None = None,
    source_span_ids: Sequence[str] | None = None,
    loci_revision: int = 1,
) -> tuple[dict, dict | None]:
    start = StartMessage(
        type="start", schema_id=SCHEMA_ID, stream_id=str(stream_uuid), metadata_revision=0,
        rig_id=RIG_ID, rig_hash=RIG_HASH, fps=FPS, t0_us=time.time_ns() // 1000,
    )
    loci = None
    if loci_anchors is not None or source_span_ids is not None:
        loci = LociMessage.model_validate_json(json.dumps({
            "type": "loci", "schema_id": SCHEMA_ID, "stream_id": start.stream_id,
            "metadata_revision": loci_revision,
            "anchors": loci_anchors if loci_anchors is not None else {"LOC_L": None, "LOC_R": None},
            "source_span_ids": list(source_span_ids) if source_span_ids is not None else [],
        }))
    return start.model_dump(mode="json"), loci.model_dump(mode="json") if loci else None


def stream_frames_as_od3m_chunks(
    frames: Sequence[MotionFrame],
    *,
    chunk_size: int = 6,
    first_chunk_frames: int | None = None,
    stream_id: UUID | str | None = None,
    loci_anchors: dict | None = None,
    source_span_ids: Sequence[str] | None = None,
) -> tuple[dict, dict | None, list[bytes]]:
    """Package buffered motion with contiguous zero-based frame indices."""
    first_size = chunk_size if first_chunk_frames is None else first_chunk_frames
    if any(type(size) is not int or not 1 <= size <= MAX_CHUNK_FRAMES for size in (chunk_size, first_size)):
        raise ValueError("Chunk sizes must fit in a nonzero uint16")
    stream_uuid = uuid4() if stream_id is None else UUID(str(stream_id))
    start, loci = motion_stream_metadata(
        stream_uuid, loci_anchors=loci_anchors, source_span_ids=source_span_ids,
    )
    revision = (loci if loci is not None else start)["metadata_revision"]
    chunks = []
    for first in chain((0,), range(first_size, len(frames), chunk_size)):
        end = first + (chunk_size if first else first_size)
        chunks.append(pack_chunk(MotionChunk(
            stream_uuid, first, revision, end >= len(frames), tuple(frames[first:end]),
        )))
    return start, loci, chunks


def pack_incremental_chunks(
    chunks: Iterator[Sequence[MotionFrame]], stream_id: UUID,
) -> Iterator[bytes]:
    first = 0
    for frames in chunks:
        if not frames:
            raise ValueError("OpenDeaf Motion returned an empty motion chunk")
        yield pack_chunk(MotionChunk(stream_id, first, 0, False, tuple(frames)))
        first += len(frames)
    if first == 0:
        raise ValueError("OpenDeaf Motion returned no motion frames")
    yield pack_chunk(MotionChunk(stream_id, first, 0, True, ()))


@dataclass(frozen=True)
class PreparedMotionStream:
    engine_info: dict[str, Any] | None
    controls_applied: tuple[str, ...]
    motion: Sequence[MotionFrame] | Iterator[Sequence[MotionFrame]]
    anchor_schedule: Any | None = None

    def __iter__(self):
        # Keep the original metadata/controls/motion tuple-unpacking API.
        return iter((self.engine_info, self.controls_applied, self.motion))


_PREVIEW_PLAN = object()


class MotionV3Runtime:
    stream_frames_as_od3m_chunks = staticmethod(stream_frames_as_od3m_chunks)

    def __init__(
        self,
        *,
        retry_backoff_s: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self._load_lock = threading.Lock()
        self._synth_lock = threading.Lock()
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
        unified_dir = os.getenv("OPENDEAF_V3_UNIFIED_MODEL", "").strip()
        device = os.getenv("OPENDEAF_V3_DEVICE", "auto")
        dtype = os.getenv("OPENDEAF_V3_DTYPE", "bfloat16")
        if unified_dir:
            bank = os.getenv("OPENDEAF_V3_LEXICON_BANK", "").strip() or None
            return ("__unified__", unified_dir, bank, device, dtype)
        vae_dir = os.getenv("OPENDEAF_V3_VAE_CKPT", "").strip()
        cfm_dir = os.getenv("OPENDEAF_V3_CFM_CKPT", "").strip()
        text_encoder_model = os.getenv("OPENDEAF_V3_TEXT_ENCODER")
        base = (vae_dir, cfm_dir, text_encoder_model, device, dtype)
        planner = os.getenv("OPENDEAF_V3_PLANNER_ADAPTER", "").strip()
        return base + (planner, os.getenv("OPENDEAF_V3_PLANNER_BASE_MODEL") or None,
                       os.getenv("OPENDEAF_V3_PLANNER_BINDINGS") or None) if planner else base

    def ensure_loaded(
        self, config: tuple[str | None, ...] | None = None
    ) -> tuple[Any, dict[str, Any] | None]:
        """Single-flight checkpoint loader committing state ONLY after load & info succeed."""
        target = self._desired_config() if config is None else config
        vae_dir, cfm_dir, text_encoder_model, device, dtype = target[:5]
        planner_options = dict(planner_adapter=target[5], planner_base_model=target[6]) if len(target) >= 7 else {}
        if len(target) == 8:
            planner_options["planner_bindings"] = target[7]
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
                from opendeaf_motion.inference import OpenDeafMotionEngine

                if vae_dir == "__unified__":
                    engine = OpenDeafMotionEngine.from_unified(
                        cfm_dir,
                        device=device,
                        dtype=dtype,
                        lexicon_bank_path=text_encoder_model,
                    )
                else:
                    engine = OpenDeafMotionEngine.from_checkpoints(
                        vae_dir, cfm_dir, text_encoder_model=text_encoder_model,
                        device=device, dtype=dtype, **planner_options,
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
                logger.warning("OpenDeaf Motion model unavailable (%s)", type(exc).__name__)
                return None, None

            # Commit loaded state atomically ONLY after both from_checkpoints() and info() succeeded.
            self._loaded_state = _LoadedEngine(config=target, engine=engine, info=info)
            self._failed_load = None
            return engine, info

    def _load_engine(self) -> tuple[Any, dict[str, Any] | None]:
        return self.ensure_loaded()

    @contextmanager
    def _synthesis_slot(self) -> Iterator[None]:
        if not self._synth_lock.acquire(blocking=False):
            raise ModelBusyError
        try:
            yield
        finally:
            self._synth_lock.release()

    def _require_engine(self) -> tuple[Any, dict[str, Any] | None]:
        engine, engine_info = self.ensure_loaded()
        if engine is None:
            raise ModelUnavailableError
        return engine, engine_info

    @staticmethod
    def _synthesize(
        engine: Any, text: str, plan: Sequence[Any] | None, options: dict[str, Any],
    ) -> list[MotionFrame]:
        if plan is not None and _engine_accepts_plan(engine):
            return engine.synthesize(text, plan=plan, **options)
        return engine.synthesize(text, **options)

    def synthesize_with_metadata(
        self,
        text: str,
        *,
        plan: Sequence[Any] | None = None,
        **options: Any,
    ) -> tuple[list[MotionFrame], dict[str, Any] | None, tuple[str, ...]]:
        """Synthesize frames using ABI-gated `plan=` forwarding and checkpoint control gating."""
        with self._synthesis_slot():
            engine, engine_info = self._require_engine()
            frames = self._synthesize(engine, text, plan, options)
            return frames, engine_info, _controls_applied(engine_info, plan)

    def _prepare_stream_synthesis(
        self,
        text: str,
        plan: Sequence[Any] | None,
        first_chunk_frames: int,
        steady_chunk_frames: int,
        options: dict[str, Any],
    ) -> PreparedMotionStream:
        engine, engine_info = self._require_engine()
        stream_chunks = getattr(engine, "stream_chunks", None)
        if not callable(stream_chunks):
            frames = self._synthesize(engine, text, plan, options)
            return PreparedMotionStream(engine_info, _controls_applied(engine_info, plan), frames)

        applied = _controls_applied(engine_info, plan, options.get("nmm_tags", ()))
        schedule = options.get("anchor_schedule")
        prepare = getattr(engine, "prepare_anchor_schedule", None)
        learned = getattr(engine, "planner_adapter", None) and options.get("sign_language", "hksl").strip().lower() == "hksl"
        if learned:
            if "anchor_schedule" in options:
                raise MotionPlanRejected("The bridge prepares learned HKSL schedules from the full source text")
            if options.get("nmm_tags") or options.get("caption_register") is not None:
                raise MotionPlanRejected("The isolated HKSL motion binding cannot carry caller conditioning overrides")
        if callable(prepare) and "anchor_schedule" not in options:
            schedule = _prepare_schedule(engine, text, plan=plan, sign_language=options.get("sign_language", "hksl"),
                               duration_frames=options.get("duration_frames"),
                               use_lexicon=options.get("use_lexicon", True))
            options = dict(options, anchor_schedule=schedule)
        chunks = iter(stream_chunks(
            text, plan=plan, first_chunk_frames=first_chunk_frames,
            steady_chunk_frames=steady_chunk_frames, **options,
        ))
        return PreparedMotionStream(engine_info, applied, chunks, schedule)

    @asynccontextmanager
    async def stream_synthesize(
        self,
        text: str,
        *,
        plan: Sequence[Any] | None = None,
        first_chunk_frames: int = 3,
        steady_chunk_frames: int = 6,
        **options: Any,
    ) -> AsyncIterator[PreparedMotionStream]:
        """Hold the synthesis slot until the caller finishes consuming the engine iterator."""
        with self._synthesis_slot():
            stream = await anyio.to_thread.run_sync(
                self._prepare_stream_synthesis, text, plan, first_chunk_frames, steady_chunk_frames, options,
            )
            motion = stream.motion
            if isinstance(motion, Iterator):
                try:
                    yield stream
                finally:
                    close = getattr(motion, "close", None)
                    if callable(close):
                        # Thread pulls finish before AnyIO unwinds cancellation. Close before releasing the slot.
                        with anyio.CancelScope(shield=True):
                            await anyio.to_thread.run_sync(close)
                return
        yield stream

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
            source_id=str(info.get("cfm_mode") or "opendeaf-motion"),
            lineage="opendeaf_motion_generated",
            measurement_support="generated",
        )
        return msg.model_dump(mode="json")

    def build_civic_receipt(
        self,
        text: str,
        *,
        sign_language: str = "hksl",
        is_high_stakes: bool = False,
        stream_id: str | None = None,
        anchor_schedule: Any = _PREVIEW_PLAN,
    ) -> dict[str, Any]:
        """Build a machine-verifiable civic receipt using the loaded HKSL compiler & bank."""
        import hashlib

        clauses_summary: list[dict[str, Any]] = []
        oov_spans: list[str] = []
        semantic_matches: list[dict[str, str]] = []
        anchor_coverage = 0.0
        dropped_token_count = 0
        verification_passed = False
        violations: list[str] = []

        schedule = anchor_schedule
        desired = self._desired_config()
        loaded = self._loaded_state
        learned_configured = len(desired) > 5
        stale = loaded is not None and (
            loaded.config != desired or (learned_configured and not getattr(loaded.engine, "planner_adapter", None))
        )
        if stale:
            loaded = None
        if anchor_schedule is _PREVIEW_PLAN:
            schedule = None
            bank = getattr(loaded.engine, "lexicon_bank", None) if loaded is not None else None
            if sign_language.strip().lower() == "hksl" and loaded is not None and (
                    bank is not None or getattr(loaded.engine, "planner_adapter", None)):
                with self._synthesis_slot():
                    if getattr(loaded.engine, "planner_adapter", None):
                        try:
                            schedule = _prepare_schedule(loaded.engine, text, sign_language="hksl")
                        except MotionPlanRejected as exc:
                            violations.append(str(exc))
                    else:
                        schedule = bank.plan_utterance_anchors(text, sign_language="hksl")
        elif schedule is not None and loaded is None and (stale or learned_configured):
            violations.append("active_schedule_issuer_unavailable")
            schedule = None
        elif schedule is not None and loaded is not None and getattr(loaded.engine, "planner_adapter", None):
            from opendeaf_motion.learned_plan_handoff import LearnedPlanRejected
            try:
                if sign_language.strip().lower() != "hksl":
                    raise LearnedPlanRejected("A learned HKSL schedule requires an HKSL receipt")
                schedule = loaded.engine._issued_learned_schedules.accepted(text, schedule)
            except LearnedPlanRejected:
                violations.append("unissued_or_modified_learned_schedule")
                schedule = None
        if schedule is None:
            violations.append("preview_schedule_unavailable" if anchor_schedule is _PREVIEW_PLAN
                              else "rendered_schedule_unavailable")
        elif schedule.source_text != text:
            raise ValueError("Receipt source differs from the rendered schedule")

        windows = []
        if schedule is not None:
            compiled = schedule.compiled
            dropped_token_count = len(schedule.dropped_tokens)
            verification_passed = compiled.verification.passed
            violations = list(compiled.verification.violations)
            if compiled.grammar_meta.get("compiler") == "learned_planner":
                verification_passed = False
                violations.append("learned_plan_semantics_unreviewed")
            anchor_coverage = round(schedule.rendered_coverage, 4)
            for cl in compiled.clauses:
                for tok in cl.tokens:
                    if tok.matched_key is None:
                        oov_spans.append(tok.surface)
                    elif tok.origin == "semantic":
                        semantic_matches.append({"surface": tok.surface, "matched_key": tok.matched_key})
                clauses_summary.append({
                    "clause_index": cl.ledger.clause_index,
                    "text": cl.ledger.text,
                    "polarity": cl.polarity,
                    "nmm_cues": list(cl.nmm_cues),
                    "glosses": [t.matched_key or t.gloss for t in cl.tokens],
                })
            offset = 0
            for win in schedule.windows:
                windows.append({
                    "clause_index": win.clause_index, "start_frame": offset, "end_frame": offset + win.total_frames,
                    "anchors": [{"clip_id": span.clip_id, "start_frame": offset + span.start_frame,
                                 "end_frame": offset + span.end_frame} for span in win.spans],
                    "spatial": asdict(win.spatial) if win.spatial is not None else None,
                })
                offset += win.total_frames
        manifest_src = json.dumps(
            {"text": text, "sign_language": sign_language, "clauses": clauses_summary, "windows": windows},
            ensure_ascii=False, sort_keys=True,
        )
        manifest_hash = hashlib.sha256(manifest_src.encode("utf-8")).hexdigest()[:24]
        compiler_high_stakes = schedule is not None and schedule.compiled.is_high_stakes
        effective_high_stakes = bool(is_high_stakes or compiler_high_stakes)
        safety_banner_required = bool(effective_high_stakes or (not verification_passed))
        return {
            "type": "civic_receipt",
            "schema_id": "opendeaf.civic_receipt.v1",
            "stream_id": stream_id,
            "manifest_hash": manifest_hash,
            "sign_language": sign_language,
            "clause_count": len(clauses_summary),
            "clauses": clauses_summary,
            "windows": windows,
            "anchor_coverage": anchor_coverage,
            "dropped_token_count": dropped_token_count,
            "oov_spans": oov_spans,
            "semantic_matches": semantic_matches,
            "verification_passed": verification_passed,
            "violations": violations,
            "is_high_stakes": effective_high_stakes,
            "safety_banner_required": safety_banner_required,
            "bend_laws_verified": verification_passed,
        }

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
