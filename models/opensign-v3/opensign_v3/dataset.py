"""Random-access, worker-safe reader for uncompressed WebDataset tar containers."""
from __future__ import annotations

import glob
import hashlib
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

ShardPaths = str | Path | Iterable[str | Path]
CaptionSampling = Literal["priority", "random_dual"]
CaptionMode = Literal["legacy", "language_prefix"]
MOTION_KEYS = ("root_xyz", "rot6d", "face_weights", "contact_word", "bone_mask", "face_mask", "padding_mask")
DURATION_CENSOR_CODES = {"complete": 0, "right_censored_gt": 1, "lower_bound_ge": 2, "interior_uninformative": 3}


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
    from opendeaf_lift3d.shard import TRACK_ORDER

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
    from opendeaf_lift3d.shard import TRACK_ORDER, compute_file_sha256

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


class OD3MShardDataset(Dataset):
    """One clip per row. True padding_mask entries are valid observations."""
    def __init__(self, shard_paths: ShardPaths, *, split=None, release_track=None,
                 sign_language=None, window_frames=None, max_frames=None, embedding_cache_path=None,
                 require_valid_caption: bool = False, manifest=None, caption_mode: CaptionMode | None = None,
                 include_language_prefix: bool = False, caption_sampling: CaptionSampling | None = None):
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
        from opendeaf_lift3d.shard import decompress_zstd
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
    return batch


def make_derangement_pair_indices(batch_size: int, texts: Sequence[str] | None = None,
                                  generator: torch.Generator | None = None):
    """Rotate shuffled caption groups to maximize the number of different-caption pairs."""
    if batch_size < 2 or (texts is not None and len(texts) != batch_size):
        raise ValueError("Derangement needs at least two rows and one caption per row")
    order = torch.randperm(batch_size, generator=generator)
    groups = {}
    for i in order.tolist():
        groups.setdefault(texts[i] if texts is not None else i, []).append(i)
    order = torch.tensor([i for rows in groups.values() for i in rows])
    shift = min(max(map(len, groups.values())), batch_size - 1)
    indices = torch.empty_like(order)
    indices[order] = order.roll(shift)
    return indices
