"""Phase 1C training boundary regressions against real OD3M payloads and checkpoints."""
import hashlib
import io
import json
import pickle
import sqlite3
import struct
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import UUID

import pytest
import torch
from opendeaf_data.manifest import DatasetManifest, ManifestEntry
from opendeaf_lift3d.shard import ProvenanceMetadata, ResumableWebDatasetSharder, compress_zstd
from opendeaf_pose import motion_v3 as wire
from safetensors.torch import save_file

from opendeaf_motion._pipeline import (
    PrecisionFlowHead, UnscalingVAEDecoderWrapper, frames_to_tensors, load_cfm, load_safetensors_checkpoint,
    load_vae, motion_frames, resolve_checkpoint_dir, sanitize_motion_tensors, save_checkpoint,
)
from opendeaf_motion.cache_embeddings import DTYPES, CaptionEncoder, EmbeddingCache, build_embedding_cache
from opendeaf_motion.cfm import CFMConfig
from opendeaf_motion.dataset import OD3MShardDataset, collate_od3m_batch, index_clips
from opendeaf_motion.vae import MotionVAE, MotionVAEConfig


def _raw(length=8):
    frame = wire.MotionFrame(root=(1., 2., 3.), bone_mask=wire.BONE_MASK, face_mask=wire.FACE_MASK)
    return wire.pack_chunk(wire.MotionChunk(UUID(int=1), 0, 0, True, (frame,) * length))


def _tar(path, records, raw=None):
    raw = raw if raw is not None else _raw()
    compressed = compress_zstd(bytes(raw))
    with tarfile.open(path, "w") as tar:
        for i, fields in enumerate(records):
            meta = dict(clip_id=f"clip-{i}", release_track="research", source_dataset="studio",
                        source_broadcast_id="episode", signer_id="signer", sign_language="hksl", split="train",
                        fitter_lineage=["mediapipe"], license="mit", grant_status="cleared_open",
                        od3m_sha256=hashlib.sha256(raw).hexdigest())
            meta.update(fields)
            for suffix, data in (("od3m.zst", compressed), ("json", json.dumps(meta).encode())):
                member = tarfile.TarInfo(f"{i}.{suffix}")
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
    return path


@pytest.mark.parametrize("fields", [
    {"stream_kind": "generated_render"}, {"stream_kind": "diagnostic_sample"}, {"sample_fallback": True},
    {"provenance": {"stream_kind": "diagnostic_sample"}}, {"provenance": {"sample_fallback": True}},
    {"grant_status": "expired_blocked"}, {"grant_status": "grant_pending_blocked"},
    {"grant_status": "quarantined"}, {"quarantined": True}, {"grant_expires_at": "2001-01-01"},
    {"grant_expires_at": "invalid"}, {"allow_public_training": False},
    {"license": "research-expired-grant"}, {"grant_status": "grant_verified", "license": "unknown"},
    {"release_track": "commercial_apache", "fitter_lineage": ["sam_3d_body"]},
    {"release_track": "commercial_sam", "fitter_lineage": ["smpl-x"]},
    {"release_track": "commercial_apache", "grant_status": "research_public_nc"},
    {"release_track": "commercial_sam", "license": "cc-by-nc-4.0"},
    {"release_track": "commercial_sam", "source_dataset": "How2Sign"},
    {"release_track": "commercial_sam", "allow_commercial_redistribution": False},
    {"release_track": "commercial_apache", "license": "cc-by-4.0"},
    {"license": "research-written-permission", "grant_status": "grant_verified"},
    {"source_dataset": "TVB-HKSL-News", "grant_status": "grant_verified", "consent_note": "limited"},
    {"provenance": {"source": "How2Sign"}},
    {"allow_public_training": True, "license": "cc-by-nc-4.0"},
    {"license": "private-family"}, {"parent_artifact_hashes": ["f" * 64]},
])
def test_recheck_every_record_before_split_caption_or_track_filters(tmp_path, fields):
    # Both sidecars point to precisely the same capture bytes. The second record
    # is in a different split and has no caption, but must still pass the firewall.
    path = _tar(tmp_path / "train.tar", [{"text_en": "hello"}, {"split": "val", **fields}])
    with pytest.raises(ValueError):
        index_clips(path, split="train", release_track="research", require_valid_caption=True)


def test_downward_only_track_selection(tmp_path):
    tracks = ["commercial_apache", "commercial_sam", "research"]
    path = _tar(tmp_path / "tracks.tar", [{"release_track": t} for t in tracks])
    for i, target in enumerate(tracks):
        assert [r.meta["release_track"] for r in index_clips(path, release_track=target)] == tracks[:i+1]
    assert len(index_clips(path, release_track="research_only")) == 3
    with pytest.raises(ValueError, match="release_track"):
        index_clips(path, release_track="unknown")


def _factory_entry(directory, clip, track, parents=(), fitter="mediapipe"):
    meta = ProvenanceMetadata(clip_id=clip, source_dataset="studio", source_broadcast_id="episode",
                              signer_id="s", release_track=track, license="mit", grant_status="cleared_open",
                              fitter_lineage=[fitter], parent_artifact_hashes=list(parents))
    with ResumableWebDatasetSharder(directory) as writer:
        writer.write_clip([wire.MotionFrame()], meta)
        seal = writer.seal_current_shard()
    return ManifestEntry(clip_id=clip, dataset_name="studio", source_video_id="episode", signer_id="s",
                         sign_language="hksl", release_track=track, license="mit", num_frames=1, fps=30,
                         shard_path=seal.shard_path, shard_sha256=seal.shard_sha256,
                         allow_public_training=True, allow_commercial_redistribution=True,
                         parent_artifact_hashes=list(parents))


@pytest.mark.parametrize("parent,allowed", [("commercial_apache", True), ("research", False)])
def test_manifest_parent_digest_and_grant_checked_at_read(tmp_path, parent, allowed):
    upstream = _factory_entry(tmp_path / "parent", "upstream", parent)
    child = _factory_entry(tmp_path / "child", "derived", "commercial_sam", [upstream.shard_sha256])
    manifest = DatasetManifest([upstream, child])
    if allowed:
        records = index_clips(child.shard_path, manifest=manifest, release_track="research")
        assert len(records) == 1 and records[0].caption_valid is False and records[0].text == ""
        manifest.entries[0] = upstream.model_copy(update={"grant_expires_at": "2000-01-01"})
    with pytest.raises(ValueError, match="manifest"):
        index_clips(child.shard_path, manifest=manifest, release_track="research")


def test_signed_diagnostic_factory_data_excluded(tmp_path):
    diagnostic = _factory_entry(tmp_path, "diagnostic", "research", fitter="synthetic")
    with pytest.raises(ValueError, match="ineligible"):
        index_clips(diagnostic.shard_path)


def test_caption_filter_and_nmm_tags(tmp_path):
    path = _tar(tmp_path / "captions.tar", [
        {"text_yue": " ", "gloss": ["  ", ""]}, {"text_zh_hans": "  谢谢  "},
        {"gloss": [" SIGN ", "HERE"], "nmm_tags": ["[NEG_HEADSHAKE]", "[HEADSHAKE_NEG]", "[BROW_UP_YN_Q]"]},
        {"caption_valid": False, "text_en": "stale"}, {"caption": " hello "},
    ])
    ds = OD3MShardDataset(path)
    batch = collate_od3m_batch(list(ds))
    assert batch["text"] == ["", "谢谢", "SIGN HERE", "", "hello"]
    assert batch["caption_valid"].dtype == torch.bool
    assert batch["caption_valid"].tolist() == [False, True, True, False, True]
    assert batch["nmm_tags"] == [[], [], ["[HEADSHAKE_NEG]", "[BROW_UP_YN_Q]"], [], []]
    valid = OD3MShardDataset(path, require_valid_caption=True)
    assert [r.meta["clip_id"] for r in valid.records] == ["clip-1", "clip-2", "clip-4"]
    cache_path = tmp_path / "cache"
    assert build_embedding_cache(path, cache_path, backend="hashed_test", cond_dim=4)["count"] == 3
    assert len(OD3MShardDataset(path, embedding_cache_path=cache_path)) == 3
    cache = EmbeddingCache(cache_path)
    with pytest.raises(KeyError):
        cache.get("clip-0")
    cache.close()
    with pytest.raises(ValueError, match="No caption records"):
        build_embedding_cache(_tar(tmp_path / "empty.tar", [{}]), cache_path, backend="hashed_test")


@pytest.mark.parametrize("metadata,limit,start,expected", [
    ({}, None, 0, (8, 0, 8, 8, "complete", 0)),
    ({}, 5, 0, (8, 0, 5, 5, "right_censored_gt", 1)),
    ({"duration_censor_mode": "complete"}, 5, 0, (8, 0, 5, 5, "right_censored_gt", 1)),
    ({"duration_censor_mode": "lower_bound_ge"}, 5, 0, (8, 0, 5, 5, "lower_bound_ge", 2)),
    ({"duration_censor_mode": "right_censored_gt"}, None, 0, (8, 0, 8, 8, "right_censored_gt", 1)),
    ({}, 5, 2, (8, 2, 7, 5, "interior_uninformative", 3)),
    ({}, 5, 3, (8, 3, 8, 5, "interior_uninformative", 3)),
    ({"crop_start": 11, "crop_end": 19, "full_clip_frames": 24}, 5, 2,
     (24, 13, 18, 5, "interior_uninformative", 3)),
    ({"full_clip_frames": 22, "duration_censor_mode": "lower_bound_ge"}, None, 0,
     (22, 0, 8, 8, "lower_bound_ge", 2)),
])
def test_half_open_crops_and_exact_duration_evidence(tmp_path, monkeypatch, metadata, limit, start, expected):
    path = _tar(tmp_path / "crop.tar", [metadata])
    monkeypatch.setattr(torch, "randint", lambda *args: torch.tensor(start))
    sample = OD3MShardDataset(path, window_frames=limit)[0]
    keys = ("full_clip_frames", "crop_start", "crop_end", "duration_frames", "duration_censor_mode",
            "duration_censor_code")
    assert tuple(sample[k] for k in keys) == expected
    batch = collate_od3m_batch([sample, sample])
    for key, value in zip(keys, expected):
        if key == "duration_censor_mode":
            assert batch[key] == [value, value]
        else:
            assert batch[key].tolist() == [value, value]
            assert batch[key].dtype == (torch.float32 if key == "duration_frames" else torch.long)


def test_padding_never_changes_observed_duration(tmp_path):
    path = _tar(tmp_path / "short.tar", [{}])
    row = OD3MShardDataset(path, window_frames=11)[0]
    assert row["duration_censor_mode"] == "complete"
    assert row["duration_frames"] == row["full_clip_frames"] == row["crop_end"] == 8
    assert row["padding_mask"].tolist() == [True] * 8 + [False] * 3


@pytest.mark.parametrize("meta", [{"crop_start": "0"}, {"crop_end": 2}, {"full_clip_frames": 1},
                                  {"duration_censor_mode": "unknown"}])
def test_refuse_inconsistent_crop_metadata(tmp_path, meta):
    with pytest.raises(ValueError):
        OD3MShardDataset(_tar(tmp_path / "bad-crop.tar", [meta]))[0]


@pytest.mark.parametrize("root", [float("inf"), float("nan"), -10.1, 10.1])
def test_poisoned_root_rotation_and_face_on_unpack_and_export(tmp_path, root):
    raw = bytearray(_raw(2))
    offset = wire.HEADER.size
    wire.ROOT.pack_into(raw, offset, 1., root, 3.)
    struct.pack_into("<e", raw, offset + wire.ROOT.size + 5 * wire.ROTATION.size, float("nan"))
    struct.pack_into("<e", raw, offset + 672 + 2 * 51, float("inf"))
    row = OD3MShardDataset(_tar(tmp_path / "raw.tar", [{}], raw=raw))[0]
    assert row["padding_mask"].tolist() == [False, True]
    assert row["root_xyz"].tolist() == [[0., 0., 0.], [1., 2., 3.]]
    assert row["bone_mask"].tolist() == [wire.BONE_MASK ^ 1 ^ (1 << 5), wire.BONE_MASK]
    assert row["face_mask"].tolist() == [wire.FACE_MASK ^ (1 << 51), wire.FACE_MASK]
    assert row["rot6d"][0, 5].tolist() == list(wire.IDENTITY)
    assert torch.isfinite(row["face_weights"]).all() and row["face_weights"][0, 51] == 0

    # Same checks apply to supplied masks on the serialization path.
    row["root_xyz"][0, 1] = root
    row["rot6d"][0, 5, 0] = float("nan")
    row["face_weights"][0, 51] = float("inf")
    exported = motion_frames(row["root_xyz"], row["rot6d"], row["face_weights"],
                             bone_mask=row["bone_mask"].fill_(wire.BONE_MASK),
                             face_mask=row["face_mask"].fill_(wire.FACE_MASK))
    assert exported[0].bone_mask == wire.BONE_MASK ^ 1 ^ (1 << 5)
    assert exported[0].face_mask == wire.FACE_MASK ^ (1 << 51)
    assert exported[0].root == (0., 0., 0.)
    assert wire.decode_frame(wire.encode_frame(exported[0])) == exported[0]


@pytest.mark.parametrize("field,count", [("bone_mask", 55), ("face_mask", 52)])
@pytest.mark.parametrize("highest", [False, True])
def test_reject_reserved_bits_in_wire_and_tensor_paths(tmp_path, field, count, highest):
    word = 1 << (63 if highest else count)
    raw = bytearray(_raw(1))
    struct.pack_into("<Q", raw, wire.HEADER.size + (784 if field == "bone_mask" else 792), word)
    ds = OD3MShardDataset(_tar(tmp_path / "reserved.tar", [{}], raw=raw))
    with pytest.raises(ValueError, match=field):
        ds[0]
    with pytest.raises(ValueError, match=field):
        frames_to_tensors([wire.MotionFrame(**{field: word})])
    params = {field: torch.tensor([word], dtype=torch.uint64)}
    with pytest.raises(ValueError, match=field):
        motion_frames(torch.zeros(1, 3), torch.ones(1, 55, 6), torch.zeros(1, 52), **params)


def test_root_bound_inclusive_and_sanitization_with_only_face_mask():
    values = sanitize_motion_tensors(torch.tensor([[10., -10., 0.]]), torch.full((1, 55, 6), float("nan")),
                                     torch.full((1, 52), 2.), face_mask=torch.tensor([1]))
    assert values["padding_mask"].item() and values["root_xyz"].tolist() == [[10., -10., 0.]]
    assert values["bone_mask"].item() == 0 and torch.isfinite(values["rot6d"]).all()
    assert values["face_weights"].tolist() == [[1.] + [0.] * 51]


@pytest.mark.parametrize("dtype", list(DTYPES))
def test_versioned_embedding_dtype_roundtrip(tmp_path, dtype):
    path = _tar(tmp_path / "tokens.tar", [{"text_en": "small"}])
    out = tmp_path / "cache.sqlite"
    meta = build_embedding_cache(path, out, backend="hashed_test", dtype=dtype, cond_dim=7)
    cache = EmbeddingCache(out)
    assert meta["schema_version"] == 2 and meta["dtype"] == dtype
    encoder = CaptionEncoder("test", "hashed_test", max_text_len=64, device="cpu", dtype=dtype, cond_dim=7)
    expected, pooled = encoder.encode(["[LANG=hksl] small"])[0]
    row = cache.get("clip-0")
    assert row["cond_tokens"].dtype == DTYPES[dtype]
    assert torch.equal(row["cond_tokens"], expected) and torch.equal(row["pooled_embedding"], pooled)
    cache.close()
    with closing(sqlite3.connect(out)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("SELECT dtype,schema_version FROM clips").fetchone() == (dtype, 2)
        other = "bfloat16" if dtype == "float16" else "float16"
        db.execute("UPDATE clips SET dtype=?", (other,))
        db.commit()
    with pytest.raises(ValueError, match="dtype"):
        cache.get("clip-0")
    cache.close()


def test_cache_workers_have_independent_closable_connections(tmp_path):
    path = _tar(tmp_path / "tokens.tar", [{"text_en": "small"}])
    out = tmp_path / "cache.sqlite"
    build_embedding_cache(path, out, backend="hashed_test", cond_dim=7)
    cache = EmbeddingCache(out)
    barrier = threading.Barrier(4)

    def read(_):
        db = cache._connect()
        barrier.wait(timeout=10)
        row = cache.get("clip-0")
        timeout, = db.execute("PRAGMA busy_timeout").fetchone()
        cache.close()
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            db.execute("SELECT 1")
        return id(db), row["cond_tokens"], timeout

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read, range(4)))
    assert len({conn for conn, _, _ in results}) == 4
    assert all(torch.equal(row, results[0][1]) and timeout > 0 for _, row, timeout in results)
    copy = pickle.loads(pickle.dumps(cache))
    assert torch.equal(copy.get("clip-0")["cond_tokens"], results[0][1])
    copy.close()


def test_legacy_cache_uses_actual_storage_dtype(tmp_path):
    path = tmp_path / "v1.sqlite"
    tokens = torch.tensor([1.125, -0.25], dtype=torch.float16)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE metadata (payload TEXT)")
        db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(dict(version=1, cond_dim=2,
                                                                      dtype="float16", encoder_dtype="float32")),))
        db.execute("CREATE TABLE clips (id TEXT PRIMARY KEY, prompt TEXT, length INTEGER, tokens BLOB, pooled BLOB)")
        db.execute("INSERT INTO clips VALUES ('old','hello',1,?,?)",
                   (tokens.numpy().tobytes(), tokens.float().numpy().tobytes()))
        db.commit()
    cache = EmbeddingCache(path)
    assert torch.equal(cache.get("old")["cond_tokens"], tokens[None])
    shard = _tar(tmp_path / "new.tar", [{"clip_id": "old", "text_en": "hello"}])
    build_embedding_cache(shard, path, backend="hashed_test", cond_dim=2, dtype="bfloat16")
    with pytest.raises(ValueError, match="metadata changed"):
        cache.get("old")
    cache.close()
    rebuilt = EmbeddingCache(path)
    assert rebuilt.get("old")["cond_tokens"].dtype == torch.bfloat16
    rebuilt.close()


def test_corrupt_version_and_blob_size_are_rejected(tmp_path):
    path = tmp_path / "cache.sqlite"
    shard = _tar(tmp_path / "input.tar", [{"text_en": "hello"}])
    build_embedding_cache(shard, path, backend="hashed_test", dtype="float16", cond_dim=4)
    cache = EmbeddingCache(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE clips SET schema_version=42")
        db.commit()
        with pytest.raises(ValueError, match="schema_version"):
            cache.get("clip-0")
        db.execute("UPDATE clips SET schema_version=2, tokens=x'0000'")
        db.commit()
        with pytest.raises(ValueError, match="blob size"):
            cache.get("clip-0")
        meta = {**cache.metadata, "version": 1, "schema_version": 1}
        db.execute("UPDATE metadata SET payload=?", (json.dumps(meta),))
        db.commit()
    cache.close()
    with pytest.raises(ValueError, match="schema_version"):
        EmbeddingCache(path)


def _checkpoints(directory):
    vae = MotionVAE(MotionVAEConfig(d_model=8, d_ff=16, n_heads=2, num_enc_layers=1, num_dec_layers=1,
                                    body_latent_dim=2, lh_latent_dim=2, rh_latent_dim=2, face_latent_dim=2))
    head = PrecisionFlowHead(CFMConfig(latent_dim=8, cond_dim=8, discourse_dim=4, d_model=8, d_ff=16,
                                       n_heads=2, num_layers=1))
    vae_dir, flow_dir = directory / "vae", directory / "cfm"
    save_checkpoint(vae_dir, vae, "vae", {})
    save_checkpoint(flow_dir, head, "cfm", {}, stats={"latent_mean": torch.arange(8).float(),
                                                     "latent_std": torch.full((8,), 2.)})
    return vae_dir, flow_dir


def test_checkpoint_direct_file_directory_and_unscaling(tmp_path):
    vae_dir, cfm_dir = _checkpoints(tmp_path)
    states = load_safetensors_checkpoint(vae_dir)
    weights = vae_dir / "named.safetensors"
    (vae_dir / "model.safetensors").rename(weights)
    assert resolve_checkpoint_dir(weights) == vae_dir == resolve_checkpoint_dir(vae_dir)
    loaded = load_safetensors_checkpoint(weights)
    assert loaded.keys() == states.keys()
    assert all(torch.equal(value, loaded[key]) for key, value in states.items())
    vae = load_vae(weights, "cpu")
    flow_file = cfm_dir / "alternative.safetensors"
    (cfm_dir / "model.safetensors").rename(flow_file)
    head, decoder = load_cfm(flow_file, "cpu", vae=vae)
    assert not head.training and isinstance(decoder, UnscalingVAEDecoderWrapper)
    z = torch.arange(8).float().view(1, 1, 8)
    torch.testing.assert_close(decoder.normalize(z), torch.zeros_like(z))
    torch.testing.assert_close(decoder.decode(torch.zeros_like(z)).rot6d, vae.decode(z).rot6d)


@pytest.mark.parametrize("corruption", ["missing", "broken-file", "missing-key", "nan", "inf", "zero", "negative",
                                       "wrong-shape", "non-floating"])
def test_c1_requires_valid_stats_even_without_decoder(tmp_path, corruption):
    _, flow_dir = _checkpoints(tmp_path)
    path = flow_dir / "latent_stats.safetensors"
    stats = {"latent_mean": torch.zeros(8), "latent_std": torch.ones(8)}
    if corruption == "missing":
        path.unlink()
    elif corruption == "broken-file":
        path.write_bytes(b"broken")
    else:
        if corruption == "missing-key":
            del stats["latent_mean"]
        elif corruption == "wrong-shape":
            stats["latent_std"] = torch.ones(1, 8)
        elif corruption == "non-floating":
            stats["latent_mean"] = torch.ones(8, dtype=torch.long)
        else:
            stats["latent_std"][0] = {"nan": float("nan"), "inf": float("inf"), "zero": 0., "negative": -1.}[corruption]
        save_file(stats, str(path))
    with pytest.raises(ValueError, match="latent_stats"):
        load_cfm(flow_dir, "cpu")


def test_explicit_legacy_unstandardized_c1(tmp_path):
    vae_dir, flow_dir = _checkpoints(tmp_path)
    (flow_dir / "latent_stats.safetensors").unlink()
    config = flow_dir / "cfm_config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "standardized_latents": False}))
    vae = load_vae(vae_dir, "cpu")
    _, decoder = load_cfm(flow_dir, "cpu", vae=vae)
    assert decoder is vae
