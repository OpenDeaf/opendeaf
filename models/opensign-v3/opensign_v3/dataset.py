"""Random-access, worker-safe reader for uncompressed WebDataset tar containers."""
from __future__ import annotations

import glob
import hashlib
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

ShardPaths = str | Path | Iterable[str | Path]
MOTION_KEYS = ("root_xyz", "rot6d", "face_weights", "contact_word", "bone_mask", "face_mask", "padding_mask")


@dataclass
class ClipRecord:
    path: Path
    offset: int
    size: int
    meta: dict
    text: str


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


def index_clips(shard_paths: ShardPaths, split=None, release_track=None, sign_language=None):
    if split not in (None, "train", "val", "test"):
        raise ValueError(f"Invalid split {split!r}")
    records, seen = [], set()
    for path in _shards(shard_paths):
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
            if "provenance_digest_sha256" in meta:
                from opendeaf_lift3d.shard import ClipProvenanceSidecar
                # Factory provenance is checksummed independently of supplementary caption fields.
                sidecar = ClipProvenanceSidecar.model_validate(
                    {k: meta[k] for k in ClipProvenanceSidecar.model_fields if k in meta})
                sidecar.verify_digest()
            if any(v is not None and meta.get(k) != v for k, v in (
                ("split", split), ("release_track", release_track), ("sign_language", sign_language)
            )):
                continue
            caption = clip_id
            for field in ("text_yue", "text_zh_hant", "text_en", "gloss"):
                value = meta.get(field)
                if isinstance(value, list) and field == "gloss":
                    value = " ".join(value)
                if isinstance(value, str) and value.strip():
                    caption = value.strip()
                    break
            records.append(ClipRecord(path, *motions[key], meta, caption))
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


class OD3MShardDataset(Dataset):
    """One clip per row. True padding_mask entries are valid observations."""
    def __init__(self, shard_paths: ShardPaths, *, split=None, release_track=None,
                 sign_language=None, window_frames=None, max_frames=None, embedding_cache_path=None):
        if any(v is not None and v < 1 for v in (window_frames, max_frames)):
            raise ValueError("Frame limits must be positive")
        self.records = index_clips(shard_paths, split, release_track, sign_language)
        self.window_frames, self.max_frames, self.split = window_frames, max_frames, split
        self.cache = None
        if embedding_cache_path is not None:
            from .cache_embeddings import EmbeddingCache
            self.cache = EmbeddingCache(embedding_cache_path)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from opendeaf_lift3d.shard import decompress_zstd
        from opendeaf_pose import motion_v3 as wire

        record = self.records[index]
        meta = record.meta
        with record.path.open("rb") as src:
            src.seek(record.offset)
            compressed = src.read(record.size)
        raw = decompress_zstd(compressed)
        for field, data in (("od3m_zst_sha256", compressed), ("od3m_sha256", raw)):
            if field in meta and hashlib.sha256(data).hexdigest() != meta[field]:
                raise ValueError(f"{field} mismatch for {meta['clip_id']}")
        frames = wire.unpack_chunk(raw).frames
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
        frames = frames[start:start + length]
        sample = {k: meta.get(k) for k in ("clip_id", "sign_language", "source_dataset",
                                             "source_broadcast_id", "signer_id", "release_track", "split")}
        sample.update(
            text=record.text, duration_frames=torch.tensor(float(length), dtype=torch.float32),
            has_3d=(meta.get("has_3d") is not False and meta.get("is_2d_only") is not True
                    and meta.get("2d_only") is not True),
            root_xyz=torch.tensor([f.root for f in frames], dtype=torch.float32),
            rot6d=torch.tensor([f.rotations for f in frames], dtype=torch.float32),
            face_weights=torch.tensor([f.face for f in frames], dtype=torch.float32),
            contact_word=torch.tensor([f.contact_word for f in frames], dtype=torch.int64),
            bone_mask=_mask_word([f.bone_mask for f in frames]), face_mask=_mask_word([f.face_mask for f in frames]),
            padding_mask=torch.ones(length, dtype=torch.bool),
        )
        if self.window_frames:
            for k in MOTION_KEYS:
                sample[k] = _pad_motion(sample[k], k, self.window_frames)
        if self.cache is not None:
            sample.update(self.cache.get(meta["clip_id"], prompt=conditioning_prompt(meta, record.text)))
        return sample


def conditioning_prompt(meta, text):
    return f"[LANG={meta['sign_language']}] {text.strip()}"


def collate_od3m_batch(samples):
    if not samples:
        raise ValueError("Empty batch")
    size = max(len(s["padding_mask"]) for s in samples)
    batch = {k: torch.stack([_pad_motion(s[k], k, size) for s in samples]) for k in MOTION_KEYS}
    batch["duration_frames"] = torch.stack([s["duration_frames"] for s in samples])
    batch["has_3d"] = torch.tensor([s["has_3d"] for s in samples], dtype=torch.bool)
    for k in ("clip_id", "text", "sign_language", "source_dataset", "source_broadcast_id", "signer_id", "release_track", "split"):
        batch[k] = [s[k] for s in samples]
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
