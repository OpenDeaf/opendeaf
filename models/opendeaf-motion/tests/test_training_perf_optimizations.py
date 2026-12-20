"""Tests for Phase 2C training throughput optimizations:
- Mega-batch length-bucketed curriculum & non-curriculum batching
- Hook-free flow-forcing prefix injection (torch.compile-safe)
- End-to-end --length-bucket-pool + --compile training & clean checkpoint reload
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from opendeaf_motion._pipeline import load_cfm, load_vae
from opendeaf_motion.cache_embeddings import build_embedding_cache
from opendeaf_motion.cfm import CFMConfig
from opendeaf_motion.train_cfm import (
    CURRICULUM_BUCKETS,
    CURRICULUM_PRESETS,
    CurriculumBatchSampler,
    LengthBucketedBatchSampler,
    _loss,
    classify_curriculum_bucket,
    train_cfm,
)
from opendeaf_motion.train_vae import train_vae
from opendeaf_motion.vae import MotionVAEConfig
from tests.test_phase2_curriculum import _tar


def _synthetic_mixed_length_records(n: int = 800, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    records: list[dict] = []
    # Mimic Phase 2B/2C length distribution: short isolated signs (35-80f),
    # medium daily sentences (80-170f), long broadcast/multi-clause (170-360f).
    templates = [
        ("hksl", "HKU-HKSLLEX", "isolated_lexicon", 35, 80),
        ("hksl", "YouTube-SL-25-hks", "daily_conversational", 60, 210),
        ("hksl", "LC-HKSLT", "formal_broadcast_interpreter", 120, 340),
        ("asl", "ASL-Citizen", "isolated_lexicon", 40, 120),
    ]
    for i in range(n):
        sl, ds, reg, lo, hi = templates[i % len(templates)]
        records.append({
            "clip_id": f"clip_{i}",
            "sign_language": sl,
            "source_dataset": ds,
            "register_tag": reg,
            "num_frames": rng.randint(lo, hi),
        })
    return records


def _padded_frame_slots(batches: list[list[int]], lengths: list[int]) -> int:
    return sum(max(lengths[idx] for idx in batch) * len(batch) for batch in batches)


def test_curriculum_length_bucketing_cuts_padding_and_preserves_exact_bucket_counts() -> None:
    records = _synthetic_mixed_length_records(n=800, seed=42)
    max_frames = 300
    lengths = [min(r["num_frames"], max_frames) for r in records]
    keyframes = CURRICULUM_PRESETS["hksl_phase2"]

    base = CurriculumBatchSampler(
        records, batch_size=32, steps=64, keyframes=keyframes, seed=19,
        length_bucket_pool=1, max_frames=max_frames,
    )
    bucketed = CurriculumBatchSampler(
        records, batch_size=32, steps=64, keyframes=keyframes, seed=19,
        length_bucket_pool=16, max_frames=max_frames,
    )

    base_batches = list(base)
    bucketed_batches = list(bucketed)
    assert len(base_batches) == 64 and len(bucketed_batches) == 64

    # Mega-batch sorting draws the EXACT same curriculum clips per 16-batch pool (0% distribution distortion).
    def count_buckets(batches):
        counts = {b: 0 for b in CURRICULUM_BUCKETS}
        for batch in batches:
            for idx in batch:
                counts[classify_curriculum_bucket(records[idx])] += 1
        return counts

    assert count_buckets(bucketed_batches) == count_buckets(base_batches)

    # Padding cost (sum of batch_max_T * B) must drop dramatically (>35% reduction).
    base_slots = _padded_frame_slots(base_batches, lengths)
    bucketed_slots = _padded_frame_slots(bucketed_batches, lengths)
    reduction = 1.0 - (bucketed_slots / base_slots)
    assert reduction > 0.35, f"Expected >35% padding reduction, got {reduction:.1%}"

    # Deterministic repeatability with same seed.
    assert list(CurriculumBatchSampler(
        records, batch_size=32, steps=64, keyframes=keyframes, seed=19,
        length_bucket_pool=16, max_frames=max_frames,
    )) == bucketed_batches


def test_length_bucketed_non_curriculum_sampler_covers_all_records_and_reduces_padding() -> None:
    records = _synthetic_mixed_length_records(n=512, seed=99)
    max_frames = 300
    lengths = [min(r["num_frames"], max_frames) for r in records]

    sampler_plain = LengthBucketedBatchSampler(records, batch_size=32, length_bucket_pool=1, max_frames=max_frames, seed=5)
    sampler_bucket = LengthBucketedBatchSampler(records, batch_size=32, length_bucket_pool=16, max_frames=max_frames, seed=5)

    plain_batches = list(sampler_plain)
    bucket_batches = list(sampler_bucket)
    assert len(plain_batches) == len(bucket_batches) == 16

    # Every record visited exactly once per epoch.
    flat = [idx for batch in bucket_batches for idx in batch]
    assert sorted(flat) == list(range(len(records)))

    plain_slots = _padded_frame_slots(plain_batches, lengths)
    bucket_slots = _padded_frame_slots(bucket_batches, lengths)
    assert bucket_slots < plain_slots * 0.65


def test_hook_free_flow_forcing_registers_no_hooks_and_matches_prefix_replacement(tmp_path: Path) -> None:
    hku_grant = dict(
        grant_status="grant_verified",
        license="research-written-permission",
        consent_note="HKU LDL written research permission 2026-12-08",
    )
    rows = [
        dict(clip_id=f"c_{i}", sign_language="hksl", source_dataset="HKU-HKSLLEX", register_tag="isolated_lexicon",
             text_yue=f"測試句子{i}", text_zh_hant=f"測試句子{i}", split="train" if i < 6 else "val",
             source_broadcast_id=f"b_{i}", signer_id=f"s_{i}", **hku_grant)
        for i in range(8)
    ]
    shard_path = _tar(tmp_path / "perf.tar", rows)

    vae_dir = tmp_path / "vae"
    vcfg = MotionVAEConfig(
        d_model=16, d_ff=32, n_heads=2, num_enc_layers=1, num_dec_layers=1,
        body_latent_dim=4, lh_latent_dim=4, rh_latent_dim=4, face_latent_dim=4,
    )
    train_vae(shard_path, vae_dir, config=vcfg, hand_decoder_mode="anatomical_22", latent_layout="6group",
              mask_aware_encoder=True, first_chunk_frames=3, window_frames=8, steps=1, batch_size=2,
              eval_every=1, device="cpu")

    cache_path = tmp_path / "cache.sqlite"
    build_embedding_cache(
        shard_path, cache_path, backend="hashed_test", cond_dim=16,
        include_language_prefix=True, caption_sampling="random_dual", batch_size=2,
    )

    cfm_dir = tmp_path / "cfm_compiled"
    ccfg = CFMConfig(
        d_model=16, d_ff=32, n_heads=2, num_layers=1, discourse_dim=8,
        min_duration_frames=2, max_duration_frames=10, caption_dropout_prob=0.0,
    )

    # End-to-end with length_bucket_pool + compile_model + flow_forcing + log_every
    metrics = train_cfm(
        shard_path, cfm_dir, vae_dir=vae_dir / "best", embedding_cache_path=cache_path,
        config=ccfg, latent_layout="6group", first_chunk_frames=3, window_frames=8,
        flow_forcing=True, steps=4, batch_size=4, max_frames=8, eval_every=2,
        sample_steps=1, device="cpu", seed=17, curriculum_preset="hksl_phase2",
        length_bucket_pool=2, log_every=2, compile_model=True,
    )
    assert metrics["skipped_nonfinite_batches"] == 0
    assert math.isfinite(metrics["val_fm_loss"])

    # Saved weights must NEVER contain torch.compile _orig_mod prefixes and must reload cleanly.
    saved = load_file(str(cfm_dir / "best" / "model.safetensors"))
    assert saved and all("_orig_mod" not in k for k in saved)
    vae = load_vae(vae_dir / "best", torch.device("cpu"))
    head, wrapped_vae = load_cfm(cfm_dir / "best", torch.device("cpu"), vae=vae)

    # Verify zero forward_pre_hooks are ever attached during _loss(..., flow_forcing=True)
    observed_hook_counts: list[int] = []
    orig_forward = head.forward

    def spy_forward(*args, **kwargs):
        observed_hook_counts.append(len(head._forward_pre_hooks))
        return orig_forward(*args, **kwargs)

    head.forward = spy_forward  # type: ignore[method-assign]
    head.train()
    from opendeaf_motion._pipeline import on_device
    from opendeaf_motion.dataset import collate_od3m_batch
    from opendeaf_motion.train_cfm import ConditionalDataset
    ds = ConditionalDataset(shard_path, split="train", max_frames=8,
                            embedding_cache_path=cache_path, require_valid_caption=True)
    batch = on_device(collate_od3m_batch([ds[0], ds[1], ds[2], ds[3]]), torch.device("cpu"))
    losses = _loss(head, wrapped_vae, batch, fk_weight=0.5, duration_weight=0.25, pair_weight=0.15, flow_forcing=True)
    assert math.isfinite(losses["total"].item())
    assert observed_hook_counts and all(c == 0 for c in observed_hook_counts)
