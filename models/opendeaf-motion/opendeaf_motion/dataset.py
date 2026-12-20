"""Random-access, worker-safe reader for uncompressed WebDataset tar containers."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tarfile
import threading
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

TRACK_ORDER: dict[str, int] = {"commercial_apache": 0, "commercial_sam": 1, "research": 2}


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compress_zstd(data: bytes, level: int = 3) -> bytes:
    """Compress bytes to RFC 8878 Zstandard via `zstandard` or the `zstd` CLI."""
    try:
        import zstandard as zstd  # type: ignore[import-not-found]

        return zstd.ZstdCompressor(level=level).compress(data)
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise RuntimeError("Neither `zstandard` Python package nor `zstd` CLI is installed.")
    proc = subprocess.run(
        [zstd_bin, f"-{int(level)}", "-q", "-c"],
        input=data,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def decompress_zstd(data: bytes) -> bytes:
    """Decompress RFC 8878 Zstandard bytes via `zstandard` or the `zstd` CLI."""
    try:
        import zstandard as zstd  # type: ignore[import-not-found]

        return zstd.ZstdDecompressor().decompress(data)
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise RuntimeError("Neither `zstandard` Python package nor `zstd` CLI is installed.")
    proc = subprocess.run(
        [zstd_bin, "-d", "-q", "-c"],
        input=data,
        capture_output=True,
        check=True,
    )
    return proc.stdout

ShardPaths = str | Path | Iterable[str | Path]
CaptionSampling = Literal["priority", "random_dual"]
CaptionMode = Literal["legacy", "language_prefix"]
MOTION_KEYS = ("root_xyz", "rot6d", "face_weights", "contact_word", "bone_mask", "face_mask", "padding_mask")
DURATION_CENSOR_CODES = {"complete": 0, "right_censored_gt": 1, "lower_bound_ge": 2, "interior_uninformative": 3}
_STATUS_BLOB_DTYPES = {"float16": torch.float16, "float32": torch.float32}
_CONTRASTIVE_STATUS_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2),  # NEGATED <-> NOT_YET (highest priority)
    (3, 5),  # PROHIBITED <-> NOT_REQUIRED
    (1, 3),  # NEGATED <-> PROHIBITED
    (2, 5),  # NOT_YET <-> NOT_REQUIRED
    (0, 1),  # ASSERTED <-> NEGATED
    (0, 2),  # ASSERTED <-> NOT_YET
    (0, 3),  # ASSERTED <-> PROHIBITED
    (0, 4),  # ASSERTED <-> UNSPECIFIED
    (0, 5),  # ASSERTED <-> NOT_REQUIRED
    (1, 5),  # NEGATED <-> NOT_REQUIRED
    (2, 3),  # NOT_YET <-> PROHIBITED
    (1, 4),  # NEGATED <-> UNSPECIFIED
    (2, 4),  # NOT_YET <-> UNSPECIFIED
    (3, 4),  # PROHIBITED <-> UNSPECIFIED
    (4, 5),  # UNSPECIFIED <-> NOT_REQUIRED
)


@dataclass
class ClipRecord:
    path: Path
    offset: int
    size: int
    meta: dict
    text: str

    @property
    def caption_valid(self) -> bool:
        return bool(self.text.strip())

    @property
    def all_captions(self) -> dict[str, str]:
        return _captions(self.meta)

    @property
    def sign_language(self):
        return self.meta.get("sign_language")

    @property
    def source_broadcast_id(self):
        return self.meta.get("source_broadcast_id")

    @property
    def register_tag(self):
        return self.meta.get("register_tag")

    def caption_choices(self, sampling: CaptionSampling):
        captions = self.all_captions
        if sampling == "random_dual" and (self.sign_language or "").strip().lower() == "hksl":
            pair = [(k, captions[k]) for k in ("text_yue", "text_zh_hant") if k in captions]
            if pair:
                return pair
        return list(captions.items())[:1]


def _shards(paths: ShardPaths) -> list[Path]:
    result = set()
    for name in ([paths] if isinstance(paths, (str, Path)) else paths):
        path = Path(name).expanduser()
        if path.is_file():
            matches = [path]
        else:
            matches = sorted(path.glob("*.tar")) if path.is_dir() else map(Path, glob.glob(str(path)))
        matches = [p.resolve() for p in matches if p.is_file()]
        if not matches:
            raise FileNotFoundError(f"No shards match {name}")
        result.update(matches)
    if not result:
        raise ValueError("Provide at least one shard")
    return sorted(result)


def _release_track(track):
    track = {"research_only": "research", "commercial": "commercial_apache"}.get(track, track)
    if track not in TRACK_ORDER:
        raise ValueError(f"Invalid release_track {track!r}")
    return track


def _training_provenance(meta, path, manifest_entry):
    from opendeaf_data.manifest import (
        NONCOMMERCIAL_RESEARCH_LICENSES, OPEN_COMMERCIAL_LICENSES, PRIVATE_LICENSES, SHAREALIKE_LICENSES,
        ManifestEntry, detect_known_corpus_floor, validate_entry_for_policy,
    )
    from opendeaf_lift3d.shard import ClipProvenanceSidecar, ProvenanceMetadata, validate_provenance_policy

    # Embedded provenance and outer fields must agree. A valid payload digest says
    # nothing about whether its owner permits training or whether this is a render.
    provenance = meta.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("Invalid embedded provenance")
    for key in provenance.keys() & meta.keys():
        if provenance[key] != meta[key]:
            raise ValueError(f"Conflicting provenance {key} for {meta['clip_id']}")
    fields = {**provenance, **meta}
    if fields.get("quarantined", False) is not False or fields.get("status") == "quarantined":
        raise ValueError(f"Quarantined clip {meta['clip_id']}")
    if fields.get("allow_public_training", True) is not True:
        raise ValueError(f"Public training blocked for {meta['clip_id']}")
    if fields.get("parent_artifact_hashes") and manifest_entry is None:
        raise ValueError(f"Missing upstream artifact manifest for {meta['clip_id']}")
    if any(k in meta for k in ("provenance_digest_sha256", "sidecar_version", "schema_id")):
        # Versioned factory sidecars sign all schema fields, including their captions.
        if fields.get("sidecar_version") != 2 or fields.get("schema_id") != "opendeaf.provenance.v1":
            raise ValueError("Invalid training sidecar schema/version")
        record = ClipProvenanceSidecar.model_validate({k: fields[k] for k in ClipProvenanceSidecar.model_fields
                                                       if k in fields})
        record.verify_digest()
    else:
        policy = {k: fields[k] for k in ProvenanceMetadata.model_fields if k in fields}
        policy["release_track"] = _release_track(policy.get("release_track"))
        if policy["release_track"] == "research":
            # Pre-sidecar research shards did not require a recorded fitter.
            policy.setdefault("fitter_lineage", ["unrecorded"])
            # A signer-keyed legacy capture may have no broadcast. Leave the raw
            # metadata intact so evaluation never counts the signer as a broadcast.
            if policy.get("source_broadcast_id") in (None, "") and policy.get("signer_id"):
                policy["source_broadcast_id"] = "unknown"
        if isinstance(policy.get("gloss"), list):
            policy.pop("gloss")  # Legacy gloss arrays are handled by _caption below.
        record = ProvenanceMetadata.model_validate(policy)
    try:
        validate_provenance_policy(record, for_training=True)
    except PermissionError as exc:
        raise ValueError(str(exc)) from exc

    track = record.release_track
    commercial = track != "research"
    if "source" in provenance and (not isinstance(provenance["source"], str) or
            provenance["source"].strip().casefold() != record.source_dataset.strip().casefold()):
        raise ValueError(f"Embedded provenance source disagrees with source_dataset for {record.clip_id}")
    # Manifest grants contain permissions/attributions that factory OD3M sidecars
    # do not store. Use their validator for embedded grant fields and enforce its
    # written-permission/expiry floor even on standalone legacy research records.
    entry, policy_track = manifest_entry, track
    if entry is None:
        permissions = {k: fields[k] for k in ("allow_public_training", "allow_commercial_redistribution",
                                              "attribution", "extractor_version") if k in fields}
        has_manifest_grant = "allow_public_training" in permissions or "allow_commercial_redistribution" in permissions
        if commercial and record.grant_status == "cleared_open":
            permissions.setdefault("allow_public_training", True)
            permissions.setdefault("allow_commercial_redistribution", True)
        elif (
            not commercial
            and record.grant_status == "grant_verified"
            and record.license.strip().lower() == "research-written-permission"
            and (record.consent_note or "").strip()
        ):
            permissions.setdefault("allow_public_training", True)
        entry = ManifestEntry(clip_id=record.clip_id, dataset_name=record.source_dataset,
                              sign_language=record.sign_language, signer_id=record.signer_id,
                              source_video_id=record.source_broadcast_id, shard_path=str(path),
                              num_frames=fields.get("num_frames", 1), license=record.license,
                              consent_note=record.consent_note, release_track=track, **permissions)
        if not has_manifest_grant and not commercial:
            policy_track = "private_family"
    ok, reason = validate_entry_for_policy(entry, policy_track)
    if not ok:
        raise ValueError(reason)
    license_id = record.license.strip().lower()
    allowed = OPEN_COMMERCIAL_LICENSES
    if not commercial:
        allowed = allowed | NONCOMMERCIAL_RESEARCH_LICENSES | PRIVATE_LICENSES | SHAREALIKE_LICENSES
    if license_id not in allowed:
        raise ValueError(f"Unapproved license {license_id!r} for {track}")
    floors = {detect_known_corpus_floor(name) for name in
              (record.source_dataset, fields.get("extractor_version") or "", fields.get("corpus") or "")}
    if commercial and (fields.get("allow_commercial_redistribution", True) is not True or floors - {None}):
        raise ValueError(f"Commercial redistribution blocked for {record.clip_id}")
    if (license_id in PRIVATE_LICENSES or "private" in floors) and not (
        manifest_entry is not None or fields.get("allow_public_training") is True and (record.consent_note or "").strip()
    ):
        raise ValueError(f"Missing private training consent for {record.clip_id}")
    return track


def _captions(meta):
    if meta.get("caption_valid", True) is not True:
        return {}
    fields = ("text_yue", "text_zh_hant", "text_en", "gloss", "text_zh_hans", "text", "caption")
    if "provenance_digest_sha256" in meta:
        fields = fields[:4]  # Only these caption fields participate in the v2 sidecar digest.
    captions = {}
    for field in fields:
        value = meta.get(field)
        if field == "gloss" and isinstance(value, list) and all(isinstance(v, str) for v in value):
            value = " ".join(v.strip() for v in value if v.strip())
        if isinstance(value, str) and value.strip():
            captions[field] = value.strip()
    return captions


def _caption(meta):
    return next(iter(_captions(meta).values()), "")


def _caption_options(caption_mode, include_language_prefix, caption_sampling):
    if caption_sampling not in ("priority", "random_dual"):
        raise ValueError(f"Unknown caption_sampling {caption_sampling!r}")
    if caption_mode not in (None, "legacy", "language_prefix"):
        raise ValueError(f"Unknown caption_mode {caption_mode!r}")
    if caption_mode == "legacy" and include_language_prefix:
        raise ValueError("legacy caption_mode conflicts with include_language_prefix")
    return include_language_prefix or caption_mode == "language_prefix"


def index_clips(shard_paths: ShardPaths, split=None, release_track=None, sign_language=None,
                *, require_valid_caption: bool = False, manifest=None):
    if split not in (None, "train", "val", "test"):
        raise ValueError(f"Invalid split {split!r}")
    target = _release_track(release_track) if release_track is not None else None
    eligible = None
    if manifest is not None:
        from opendeaf_data.manifest import DatasetManifest
        if isinstance(manifest, (str, Path)):
            manifest = DatasetManifest.load_jsonl(manifest)
        # Track 1 checks each entry's own declared track and verifies its ancestry.
        checked = manifest.filter_for_policy("research", verify_shards=True, deduplicate_shards=False)
        eligible = {(Path(e.shard_path).resolve(), e.clip_id): e for e in checked.entries}
    records, seen = [], set()
    for path in _shards(shard_paths):
        seal = path.with_suffix(".manifest.json")
        if seal.is_file() and json.loads(seal.read_text()).get("shard_sha256") != compute_file_sha256(path):
            raise ValueError(f"Sealed shard digest mismatch for {path}")
        motions, metadata = {}, {}
        with tarfile.open(path, mode="r:") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name
                if name.endswith(".od3m.zst"):
                    key = name.removesuffix(".od3m.zst")
                    if key in motions:
                        raise ValueError(f"Duplicate motion {name} in {path}")
                    motions[key] = (member.offset_data, member.size)
                elif name.endswith(".json"):
                    key = name.removesuffix(".json")
                    if key in metadata:
                        raise ValueError(f"Duplicate sidecar {name} in {path}")
                    with tar.extractfile(member) as src:
                        metadata[key] = json.load(src)
        if motions.keys() != metadata.keys():
            raise ValueError(f"Unpaired shard members in {path}: {motions.keys() ^ metadata.keys()}")
        for key, meta in metadata.items():
            clip_id = meta["clip_id"]
            if not isinstance(clip_id, str) or not clip_id or clip_id in seen:
                raise ValueError(f"Invalid or duplicate clip_id {clip_id!r}")
            seen.add(clip_id)
            entry = None if eligible is None else eligible.get((path, clip_id))
            if eligible is not None and entry is None:
                raise ValueError(f"Clip {clip_id} lacks validated manifest provenance")
            track = _training_provenance(meta, path, entry)
            # The track argument selects compatible inputs. Each row has already
            # passed its own (potentially stricter) grant and fitter policy.
            if target and TRACK_ORDER[track] > TRACK_ORDER[target]:
                continue
            if (split is not None and meta.get("split") != split
                    or sign_language is not None and meta.get("sign_language") != sign_language):
                continue
            record = ClipRecord(path, *motions[key], meta, _caption(meta))
            if not require_valid_caption or record.caption_valid:
                records.append(record)
    return records


def _mask_word(values):
    # Convert unsigned words, then reinterpret their bits (including bit 63).
    return torch.tensor(values, dtype=torch.uint64).view(torch.int64)


def _pad_motion(value, key, length):
    if len(value) == length:
        return value
    pad = value.new_zeros((length - len(value), *value.shape[1:]))
    if key == "rot6d":
        pad[..., 0] = pad[..., 4] = 1
    return torch.cat((value, pad))


def _duration_metadata(meta, stored_length, start, length):
    # Coordinates are half-open in the original clip, even for pre-windowed shards.
    offset = meta.get("crop_start", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError(f"Invalid crop_start for {meta['clip_id']}")
    stored_end = meta.get("crop_end", offset + stored_length)
    full = meta.get("full_clip_frames", stored_end)
    if (type(stored_end) is not int or type(full) is not int
            or stored_end != offset + stored_length or stored_end > full):
        raise ValueError(f"Invalid crop bounds for {meta['clip_id']}")
    left, right = offset + start, offset + start + length
    explicit = meta.get("duration_censor_mode")
    if explicit is not None and (not isinstance(explicit, str) or explicit not in DURATION_CENSOR_CODES):
        raise ValueError(f"Invalid duration_censor_mode {explicit!r}")
    if left > 0:
        # A known full endpoint alone cannot establish onset. When the producer
        # explicitly supplies endpoint evidence, preserve it for that exact window.
        mode = "interior_uninformative"
        if start == 0 and right == stored_end == full and explicit is not None:
            mode = explicit
    elif right < full:
        mode = explicit if explicit in ("lower_bound_ge", "interior_uninformative") else "right_censored_gt"
    else:
        mode = explicit or "complete"
    duration = full if mode == "complete" else length
    return dict(full_clip_frames=full, crop_start=left, crop_end=right,
                duration_frames=torch.tensor(duration, dtype=torch.float32),
                duration_censor_mode=mode, duration_censor_code=DURATION_CENSOR_CODES[mode])


def _nmm_tags(meta):
    tags = meta.get("nmm_tags", [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError(f"Invalid nmm_tags for {meta['clip_id']}")
    return list(dict.fromkeys("[HEADSHAKE_NEG]" if tag.strip() == "[NEG_HEADSHAKE]" else tag.strip()
                              for tag in tags if tag.strip()))


class StatusCache:
    """Worker-safe read-only SQLite reader mapping clip_id -> 128D discourse_state + status_label + control_tags."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Status cache not found: {self.path}")
        self._local = threading.local()
        self.metadata: dict = {}
        try:
            db = self._connect()
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "metadata" in tables:
                row = db.execute("SELECT payload FROM metadata LIMIT 1").fetchone()
                if row is not None:
                    self.metadata = json.loads(row[0])
            if "clip_status" in tables:
                self._table = "clip_status"
            elif "status" in tables:
                self._table = "status"
            else:
                raise ValueError(f"Status cache {self.path} missing 'clip_status' table")
            cols = {row[1] for row in db.execute(f"PRAGMA table_info({self._table})")}
            self._id_col = "clip_id" if "clip_id" in cols else "id"
            if self._id_col not in cols or not {"discourse_state", "status_label", "control_tags"} <= cols:
                raise ValueError(f"Status cache {self.path} table {self._table!r} has incompatible columns {sorted(cols)}")
            self._has_dtype_col = "dtype" in cols
            self.discourse_dim = int(self.metadata.get("discourse_dim", 128))
            if self.discourse_dim < 1:
                raise ValueError(f"Invalid status cache discourse_dim {self.discourse_dim}")
            self._default_dtype = self.metadata.get("dtype")
            if self._default_dtype is not None and self._default_dtype not in _STATUS_BLOB_DTYPES:
                raise ValueError(f"Unsupported status cache dtype {self._default_dtype!r}")
        finally:
            self.close()

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "_local"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._local = threading.local()

    def _connect(self):
        if getattr(self._local, "pid", None) != os.getpid():
            self.close()
            self._local.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=5)
            self._local.pid = os.getpid()
        return self._local.db

    def close(self) -> None:
        if hasattr(self._local, "db"):
            self._local.db.close()
            del self._local.db, self._local.pid

    def get(self, clip_id: str) -> dict | None:
        cols = "discourse_state,status_label,control_tags" + (",dtype" if self._has_dtype_col else "")
        row = self._connect().execute(
            f"SELECT {cols} FROM {self._table} WHERE {self._id_col}=?",
            (clip_id,),
        ).fetchone()
        if row is None:
            return None
        blob, raw_label, raw_tags = row[:3]
        dtype_name = row[3] if self._has_dtype_col else self._default_dtype
        if dtype_name is None:
            if len(blob) == self.discourse_dim * 2:
                dtype_name = "float16"
            elif len(blob) == self.discourse_dim * 4:
                dtype_name = "float32"
            else:
                raise ValueError(f"Cannot infer discourse_state dtype for {clip_id} (bytes={len(blob)})")
        if dtype_name not in _STATUS_BLOB_DTYPES:
            raise ValueError(f"Unsupported discourse_state dtype {dtype_name!r} for {clip_id}")
        src_dtype = _STATUS_BLOB_DTYPES[dtype_name]
        if len(blob) != self.discourse_dim * src_dtype.itemsize:
            raise ValueError(
                f"Invalid discourse_state blob size for {clip_id}: expected "
                f"{self.discourse_dim * src_dtype.itemsize}, got {len(blob)}"
            )
        vec = torch.frombuffer(bytearray(blob), dtype=src_dtype).float().clone()
        if not torch.isfinite(vec).all():
            raise ValueError(f"Non-finite discourse_state for {clip_id}")
        status_label = int(raw_label)
        if not (-1 <= status_label <= 5):
            raise ValueError(f"Invalid status_label {status_label} for {clip_id}")
        parsed_tags = json.loads(raw_tags) if raw_tags else []
        if not isinstance(parsed_tags, list) or not all(isinstance(t, str) for t in parsed_tags):
            raise ValueError(f"Invalid control_tags JSON for {clip_id}")
        control_tags = list(dict.fromkeys(
            "[HEADSHAKE_NEG]" if tag.strip() == "[NEG_HEADSHAKE]" else tag.strip()
            for tag in parsed_tags if tag.strip()
        ))
        return {
            "discourse_state": vec,
            "status_label": status_label,
            "control_tags": control_tags,
        }


class OD3MShardDataset(Dataset):
    """One clip per row. True padding_mask entries are valid observations."""
    def __init__(self, shard_paths: ShardPaths, *, split=None, release_track=None,
                 sign_language=None, window_frames=None, max_frames=None, embedding_cache_path=None,
                 status_cache_path=None, require_valid_caption: bool = False, manifest=None,
                 caption_mode: CaptionMode | None = None, include_language_prefix: bool = False,
                 caption_sampling: CaptionSampling | None = None):
        if any(v is not None and v < 1 for v in (window_frames, max_frames)):
            raise ValueError("Frame limits must be positive")
        self.records = index_clips(shard_paths, split, release_track, sign_language,
                                   require_valid_caption=require_valid_caption or embedding_cache_path is not None,
                                   manifest=manifest)
        self.window_frames, self.max_frames, self.split = window_frames, max_frames, split
        self.cache = None
        if embedding_cache_path is not None:
            from .cache_embeddings import EmbeddingCache
            self.cache = EmbeddingCache(embedding_cache_path)
        self.status_cache = StatusCache(status_cache_path) if status_cache_path is not None else None
        # A Phase 2 cache explicitly opts its training reader into its caption policy.
        # Uncached/Phase 1C reads and implicit validation always use the priority track.
        policy = self.cache.metadata if self.cache is not None else {}
        if caption_sampling is None:
            caption_sampling = policy.get("caption_sampling", "priority") if split == "train" else "priority"
        self.caption_sampling = caption_sampling
        if caption_mode is None and policy.get("include_language_prefix"):
            caption_mode = "language_prefix"
        self.include_language_prefix = _caption_options(caption_mode, include_language_prefix, caption_sampling)
        if self.cache is not None and (
            self.include_language_prefix != policy.get("include_language_prefix", False)
            or caption_sampling == "random_dual" and policy.get("caption_sampling") != "random_dual"
        ):
            raise ValueError("Requested caption options do not match the embedding cache")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from opendeaf_pose import motion_v3 as wire
        from ._pipeline import frames_to_tensors, unpack_training_frames

        record = self.records[index]
        meta = record.meta
        with record.path.open("rb") as src:
            src.seek(record.offset)
            compressed = src.read(record.size)
        raw = decompress_zstd(compressed)
        for field, data in (("od3m_zst_sha256", compressed), ("od3m_sha256", raw)):
            if field in meta and hashlib.sha256(data).hexdigest() != meta[field]:
                raise ValueError(f"{field} mismatch for {meta['clip_id']}")
        frames = unpack_training_frames(raw)
        if not frames or len(frames) != meta.get("num_frames", len(frames)):
            raise ValueError(f"Invalid frame count for {meta['clip_id']}")
        for k, expected in (("rig_hash", wire.RIG_HASH), ("rig_id", wire.RIG_ID),
                            ("motion_schema_id", wire.SCHEMA_ID), ("fps", wire.FPS)):
            if meta.get(k, expected) != expected:
                raise ValueError(f"Incompatible {k} on {meta['clip_id']}")
        length = min(len(frames), self.max_frames or len(frames), self.window_frames or len(frames))
        start = 0
        if self.window_frames and self.split not in ("val", "test") and len(frames) > length:
            start = torch.randint(len(frames) - length + 1, ()).item()
        sample = {k: meta.get(k) for k in ("clip_id", "sign_language", "source_dataset",
                                             "source_broadcast_id", "signer_id", "release_track", "split", "register_tag")}
        choices = record.caption_choices(self.caption_sampling)
        pick = torch.randint(len(choices), ()).item() if len(choices) > 1 else 0
        field, text = choices[pick] if choices else (None, "")
        prompt = ""
        if text and (record.sign_language or self.include_language_prefix or self.cache is not None):
            prompt = conditioning_prompt(meta, text, include_language_prefix=self.include_language_prefix,
                                         caption_field=field)
        sample.update(
            text=text, caption_field=field, conditioning_prompt=prompt, all_captions=record.all_captions,
            caption_valid=record.caption_valid, nmm_tags=_nmm_tags(meta),
            has_3d=(meta.get("has_3d") is not False and meta.get("is_2d_only") is not True
                    and meta.get("2d_only") is not True),
            **_duration_metadata(meta, len(frames), start, length),
            **frames_to_tensors(frames[start:start + length]),
        )
        if self.window_frames:
            for k in MOTION_KEYS:
                sample[k] = _pad_motion(sample[k], k, self.window_frames)
        if self.cache is not None:
            sample.update(self.cache.get(meta["clip_id"], prompt=prompt))
        if self.status_cache is not None:
            st = self.status_cache.get(meta["clip_id"])
            if st is not None:
                sample["discourse_state"] = st["discourse_state"]
                sample["status_label"] = st["status_label"]
                if st["control_tags"]:
                    sample["nmm_tags"] = list(dict.fromkeys([*sample["nmm_tags"], *st["control_tags"]]))
            else:
                sample["discourse_state"] = torch.zeros(self.status_cache.discourse_dim, dtype=torch.float32)
                sample["status_label"] = -1
        return sample


def conditioning_prompt(meta, text, *, include_language_prefix: bool = False, caption_field=None):
    if include_language_prefix:
        register = (caption_field or "text").removeprefix("text_")
        language = meta.get("sign_language")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Phase 2 caption prefix requires an explicit sign_language")
        return f"[SL:{language.strip().lower()}] [REG:{register}] {text.strip()}"
    return f"[LANG={meta['sign_language']}] {text.strip()}"


def collate_od3m_batch(samples):
    if not samples:
        raise ValueError("Empty batch")
    size = max(len(s["padding_mask"]) for s in samples)
    batch = {k: torch.stack([_pad_motion(s[k], k, size) for s in samples]) for k in MOTION_KEYS}
    batch["duration_frames"] = torch.stack([s["duration_frames"] for s in samples])
    for k in ("full_clip_frames", "crop_start", "crop_end", "duration_censor_code"):
        batch[k] = torch.tensor([s[k] for s in samples], dtype=torch.long)
    batch["caption_valid"] = torch.tensor([s["caption_valid"] for s in samples], dtype=torch.bool)
    batch["has_3d"] = torch.tensor([s["has_3d"] for s in samples], dtype=torch.bool)
    for k in ("clip_id", "text", "sign_language", "source_dataset", "source_broadcast_id", "signer_id",
              "release_track", "split", "duration_censor_mode", "nmm_tags"):
        batch[k] = [s[k] for s in samples]
    for k in ("caption_field", "conditioning_prompt", "register_tag", "all_captions"):
        batch[k] = [s.get(k) for s in samples]
    if any("cond_tokens" in s for s in samples):
        for k in ("cond_tokens", "cond_mask"):
            batch[k] = pad_sequence([s[k] for s in samples], batch_first=True)
        batch["pooled_embeddings"] = torch.stack([s["pooled_embedding"] for s in samples])
    if any("discourse_state" in s for s in samples):
        dim = next(s["discourse_state"].shape[-1] for s in samples if "discourse_state" in s)
        batch["discourse_state"] = torch.stack([
            s["discourse_state"].float() if "discourse_state" in s else torch.zeros(dim, dtype=torch.float32)
            for s in samples
        ])
    if any("status_label" in s for s in samples):
        batch["status_label"] = torch.tensor([int(s.get("status_label", -1)) for s in samples], dtype=torch.long)
    return batch


def _caption_group_derangement(rows: list[int], texts: Sequence[str] | None, generator: torch.Generator | None) -> dict[int, int]:
    """Rotate shuffled caption groups over ``rows`` to maximize different-caption pairs."""
    perm = torch.randperm(len(rows), generator=generator).tolist()
    groups: dict[object, list[int]] = {}
    for p in perm:
        idx = rows[p]
        groups.setdefault(texts[idx] if texts is not None else idx, []).append(idx)
    ordered = [idx for bucket in groups.values() for idx in bucket]
    shift = min(max(map(len, groups.values())), len(ordered) - 1)
    rotated = ordered[shift:] + ordered[:shift]
    return dict(zip(ordered, rotated, strict=True))


def make_derangement_pair_indices(batch_size: int, texts: Sequence[str] | None = None,
                                  generator: torch.Generator | None = None,
                                  *, status_labels: Sequence[int] | torch.Tensor | None = None):
    """Rotate shuffled caption groups (or prioritize opposite-status pairs) into a fixed-point-free derangement."""
    if batch_size < 2 or (texts is not None and len(texts) != batch_size):
        raise ValueError("Derangement needs at least two rows and one caption per row")
    if status_labels is None:
        order = torch.randperm(batch_size, generator=generator)
        groups = {}
        for i in order.tolist():
            groups.setdefault(texts[i] if texts is not None else i, []).append(i)
        order = torch.tensor([i for rows in groups.values() for i in rows])
        shift = min(max(map(len, groups.values())), batch_size - 1)
        indices = torch.empty_like(order)
        indices[order] = order.roll(shift)
        return indices

    labels = status_labels.detach().cpu().tolist() if isinstance(status_labels, torch.Tensor) else list(status_labels)
    if len(labels) != batch_size:
        raise ValueError("status_labels length must equal batch_size")

    shuffled = torch.randperm(batch_size, generator=generator).tolist()
    buckets: dict[int, list[int]] = {}
    for idx in shuffled:
        lbl = int(labels[idx])
        if lbl >= 0:
            buckets.setdefault(lbl, []).append(idx)

    pairs: list[tuple[int, int]] = []
    matched: set[int] = set()
    for a, b in _CONTRASTIVE_STATUS_PAIRS:
        pool_a = buckets.get(a, [])
        pool_b = buckets.get(b, [])
        while pool_a and pool_b:
            i = pool_a.pop()
            pick = len(pool_b) - 1
            if texts is not None:
                for pos in range(len(pool_b) - 1, -1, -1):
                    if texts[pool_b[pos]] != texts[i]:
                        pick = pos
                        break
            j = pool_b.pop(pick)
            pairs.append((i, j))
            matched.add(i)
            matched.add(j)

    leftover = [idx for idx in shuffled if idx not in matched]
    if not pairs:
        mapping = _caption_group_derangement(list(range(batch_size)), texts, generator)
        return torch.tensor([mapping[i] for i in range(batch_size)], dtype=torch.long)

    indices = torch.empty(batch_size, dtype=torch.long)
    if len(leftover) == 1:
        k = leftover[0]
        u, v = pairs.pop()
        for a, b in pairs:
            indices[a] = b
            indices[b] = a
        # 3-cycle u -> v -> k -> u preserves opposite-status edge u -> v with zero fixed points.
        indices[u] = v
        indices[v] = k
        indices[k] = u
        return indices

    for a, b in pairs:
        indices[a] = b
        indices[b] = a
    if leftover:
        rem_map = _caption_group_derangement(leftover, texts, generator)
        for src, dst in rem_map.items():
            indices[src] = dst
    return indices
