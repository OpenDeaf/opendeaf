"""Unit & integration tests for Phase 2 CurriculumBatchSampler, --init-cfm-dir warm-start, and Phase 2 inference prefixes."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from opendeaf_motion.cache_embeddings import build_embedding_cache
from opendeaf_motion.cfm import CFMConfig
from opendeaf_motion.inference import OpenDeafMotionEngine, infer_caption_field
from opendeaf_motion.train_cfm import (
    CURRICULUM_BUCKETS,
    CURRICULUM_PRESETS,
    CurriculumBatchSampler,
    classify_curriculum_bucket,
    interpolate_curriculum_weights,
    load_curriculum_schedule,
    train_cfm,
)
from opendeaf_motion.train_vae import train_vae
from opendeaf_motion.vae import MotionVAEConfig
from opendeaf_motion.verify_accuracy import verify_checkpoint_accuracy
from test_phase1c_data_pipeline import _tar


def test_classify_curriculum_bucket_routes_all_four_buckets() -> None:
    # 1. HKSL isolated lexicon -> hksl_lexicon
    assert classify_curriculum_bucket(
        {"sign_language": "hksl", "register_tag": "isolated_lexicon", "source_dataset": "HKU-HKSLLEX"}
    ) == "hksl_lexicon"
    assert classify_curriculum_bucket(
        {"sign_language": "hksl", "register_tag": None, "source_dataset": "OpenDeaf-HKSL-Lex"}
    ) == "hksl_lexicon"

    # 2. HKSL daily / clean continuous Deaf signing (including HKU-HKSLLEX sentences) -> hksl_daily
    assert classify_curriculum_bucket(
        {"sign_language": "hksl", "register_tag": "continuous_sentence", "source_dataset": "HKU-HKSLLEX"}
    ) == "hksl_daily"
    assert classify_curriculum_bucket(
        {"sign_language": "hksl", "register_tag": None, "source_dataset": "YouTube-SL-25-hks"}
    ) == "hksl_daily"

    # 3. HKSL formal broadcast -> hksl_broadcast
    assert classify_curriculum_bucket(
        {"sign_language": "hksl", "register_tag": "formal_broadcast_interpreter", "source_dataset": "LC-HKSLT"}
    ) == "hksl_broadcast"
    assert classify_curriculum_bucket(
        {"sign_language": "hksl", "register_tag": None, "source_dataset": "LC-HKSLT"}
    ) == "hksl_broadcast"

    # 4. Non-HKSL (ASL, TSL, CSL) -> multilingual_aux
    for lang, ds in (("asl", "ASL-Citizen"), ("asl", "How2Sign"), ("tsl", "OpenDeaf-TSL-Lex"), ("csl", "CSL-Daily")):
        assert classify_curriculum_bucket(
            {"sign_language": lang, "register_tag": "isolated_lexicon", "source_dataset": ds}
        ) == "multilingual_aux"


def test_curriculum_interpolation_and_hard_lexicon_floor() -> None:
    kf = CURRICULUM_PRESETS["hksl_phase2"]

    w0 = interpolate_curriculum_weights(kf, 0.0)
    assert w0["hksl_lexicon"] == pytest.approx(0.35)
    assert w0["hksl_daily"] == pytest.approx(0.25)
    assert w0["hksl_broadcast"] == pytest.approx(0.15)
    assert w0["multilingual_aux"] == pytest.approx(0.25)

    # Smooth midpoint transition between Phase A (0.30) and Phase B (0.40)
    w_mid = interpolate_curriculum_weights(kf, 0.35)
    assert w_mid["hksl_lexicon"] == pytest.approx(0.30)
    assert w_mid["hksl_daily"] == pytest.approx(0.325)

    # Phase C tail must hold >= 25% isolated-lexicon replay floor across the entire schedule
    for p in (0.0, 0.15, 0.30, 0.50, 0.75, 0.90, 1.0):
        w = interpolate_curriculum_weights(kf, p)
        assert sum(w.values()) == pytest.approx(1.0)
        assert w["hksl_lexicon"] >= 0.25 - 1e-9


def test_curriculum_sampler_renormalization_tiny_bucket_guard_and_lag_downweight() -> None:
    kf = CURRICULUM_PRESETS["hksl_phase2"]

    # 1. Missing hksl_daily (Phase 2A without daily studio) renormalizes cleanly over remaining buckets
    recs_no_daily = [
        SimpleNamespace(meta={"sign_language": "hksl", "register_tag": "isolated_lexicon", "source_dataset": "HKU-HKSLLEX"}),
        SimpleNamespace(meta={"sign_language": "hksl", "register_tag": "formal_broadcast_interpreter", "source_dataset": "LC-HKSLT", "alignment_quality_score": 0.92}),
        SimpleNamespace(meta={"sign_language": "hksl", "register_tag": "formal_broadcast_interpreter", "source_dataset": "LC-HKSLT", "alignment_quality_score": 0.40, "tail_pad_risk_high": True}),
        SimpleNamespace(meta={"sign_language": "asl", "register_tag": "isolated_lexicon", "source_dataset": "ASL-Citizen"}),
    ]
    sampler = CurriculumBatchSampler(recs_no_daily, batch_size=8, steps=200, keyframes=kf, seed=7)
    w_end = sampler.effective_weights(1.0)
    assert w_end["hksl_daily"] == 0.0
    assert w_end["hksl_lexicon"] == pytest.approx(0.25 / 0.50)
    assert w_end["hksl_broadcast"] == pytest.approx(0.10 / 0.50)
    assert w_end["multilingual_aux"] == pytest.approx(0.15 / 0.50)

    # Verify broadcast clip with alignment_quality_score < 0.70 / tail_pad_risk_high is drawn ~0.25x as often
    good_draws = bad_draws = 0
    for batch in sampler:
        good_draws += batch.count(1)
        bad_draws += batch.count(2)
    assert good_draws > bad_draws * 2.5

    # 2. Large-corpus tiny-bucket guard: 30 daily clips out of 10,000 must NOT absorb 50% of all draws!
    large_recs = (
        [SimpleNamespace(meta={"sign_language": "hksl", "register_tag": "isolated_lexicon", "source_dataset": "HKU-HKSLLEX"})] * 3500
        + [SimpleNamespace(meta={"sign_language": "hksl", "register_tag": "continuous_sentence", "source_dataset": "HKU-HKSLLEX"})] * 30
        + [SimpleNamespace(meta={"sign_language": "hksl", "register_tag": "formal_broadcast_interpreter", "source_dataset": "LC-HKSLT"})] * 3500
        + [SimpleNamespace(meta={"sign_language": "asl", "register_tag": "isolated_lexicon", "source_dataset": "ASL-Citizen"})] * 2970
    )
    large_sampler = CurriculumBatchSampler(large_recs, batch_size=32, steps=100, keyframes=kf, seed=1)
    w_large_end = large_sampler.effective_weights(1.0)
    assert w_large_end["hksl_daily"] <= 0.051  # capped near 5% instead of 50%!
    assert w_large_end["hksl_lexicon"] > 0.50  # redistributed to HKSL buckets!
    assert sum(w_large_end.values()) == pytest.approx(1.0)


def test_load_curriculum_schedule_json_and_validation(tmp_path: Path) -> None:
    cfg_path = tmp_path / "custom_curriculum.json"
    cfg_path.write_text(
        json.dumps(
            {
                "keyframes": [
                    {"progress": 0.0, "weights": {"hksl_lexicon": 0.6, "hksl_broadcast": 0.2, "multilingual_aux": 0.2}},
                    {"progress": 1.0, "weights": {"hksl_lexicon": 0.3, "hksl_broadcast": 0.5, "multilingual_aux": 0.2}},
                ]
            }
        ),
        encoding="utf-8",
    )
    kf = load_curriculum_schedule(curriculum_json=cfg_path)
    assert kf is not None and len(kf) == 2
    assert interpolate_curriculum_weights(kf, 0.5)["hksl_lexicon"] == pytest.approx(0.45)

    with pytest.raises(ValueError, match="at most one"):
        load_curriculum_schedule(curriculum_preset="hksl_phase2", curriculum_json=cfg_path)
    with pytest.raises(ValueError, match="Unknown curriculum_preset"):
        load_curriculum_schedule(curriculum_preset="nonexistent")


def test_infer_caption_field_routes_yue_zh_hant_tsl_asl_and_overrides() -> None:
    # Colloquial Cantonese -> text_yue
    assert infer_caption_field("我聽日想返屋企食飯", "hksl") == "text_yue"
    assert infer_caption_field("唔該幫手搵醫生", "hksl") == "text_yue"
    assert infer_caption_field("你喺邊度", "hksl") == "text_yue"
    # Written Traditional Chinese without Cantonese markers -> text_zh_hant
    assert infer_caption_field("今天天氣很好，謝謝主席。", "hksl") == "text_zh_hant"
    # TSL strictly NEVER receives yue register even if a shared CJK char appears
    assert infer_caption_field("唔該你好", "tsl") == "text_zh_hant"
    # ASL & CSL
    assert infer_caption_field("Hello everyone", "asl") == "text_en"
    assert infer_caption_field("你好世界", "csl") == "text_zh_hans"
    # Explicit caller override
    assert infer_caption_field("飲茶", "hksl", caption_register="zh_hant") == "text_zh_hant"
    assert infer_caption_field("你好", "hksl", caption_register="yue") == "text_yue"


def test_phase2_dual_track_end_to_end_curriculum_warm_start_and_inference(tmp_path: Path, monkeypatch) -> None:
    # Build multi-bucket shards covering hksl_lexicon (dual yue/zh_hant), hksl_broadcast, and asl aux
    hku_grant = dict(
        grant_status="grant_verified",
        license="research-written-permission",
        consent_note="HKU LDL written research permission 2026-12-08",
    )
    rows = [
        dict(clip_id="lex_0", sign_language="hksl", source_dataset="HKU-HKSLLEX", register_tag="isolated_lexicon",
             text_yue="飲水", text_zh_hant="喝水", split="train", source_broadcast_id="hku_1", signer_id="fung", **hku_grant),
        dict(clip_id="lex_1", sign_language="hksl", source_dataset="HKU-HKSLLEX", register_tag="isolated_lexicon",
             text_yue="返屋企", text_zh_hant="回家", split="train", source_broadcast_id="hku_2", signer_id="kk", **hku_grant),
        dict(clip_id="bcast_0", sign_language="hksl", source_dataset="LC-HKSLT", register_tag="formal_broadcast_interpreter",
             text_zh_hant="今天議程開始", split="train", source_broadcast_id="lc_1", signer_id="lchkslt_unknown_signer"),
        dict(clip_id="asl_0", sign_language="asl", source_dataset="ASL-Citizen", register_tag="isolated_lexicon",
             text_en="water", split="train", source_broadcast_id="asl_1", signer_id="p1"),
        dict(clip_id="val_lex", sign_language="hksl", source_dataset="HKU-HKSLLEX", register_tag="isolated_lexicon",
             text_yue="倒瀉", text_zh_hant="倒瀉", split="val", source_broadcast_id="hku_v", signer_id="u1", **hku_grant),
        dict(clip_id="val_asl", sign_language="asl", source_dataset="ASL-Citizen", register_tag="isolated_lexicon",
             text_en="drink", split="val", source_broadcast_id="asl_v", signer_id="p9"),
    ]
    shard_path = _tar(tmp_path / "phase2.tar", rows)

    # Stage 1 VAE (shared)
    vae_dir = tmp_path / "vae"
    vcfg = MotionVAEConfig(
        d_model=16, d_ff=32, n_heads=2, num_enc_layers=1, num_dec_layers=1,
        body_latent_dim=4, lh_latent_dim=4, rh_latent_dim=4, face_latent_dim=4,
    )
    train_vae(shard_path, vae_dir, config=vcfg, hand_decoder_mode="anatomical_22", latent_layout="6group",
              mask_aware_encoder=True, first_chunk_frames=3, window_frames=8, steps=2, batch_size=2,
              eval_every=2, device="cpu")

    # Phase 2 paired dual-track cache ([SL:...][REG:...])
    cache_p2 = tmp_path / "phase2_cache.sqlite"
    meta_p2 = build_embedding_cache(
        shard_path, cache_p2, backend="hashed_test", cond_dim=16,
        include_language_prefix=True, caption_sampling="random_dual", batch_size=2,
    )
    assert meta_p2["schema_version"] == 3 and meta_p2["include_language_prefix"] is True

    # Train initial Phase 2 CFM with hksl_phase2 curriculum
    cfm_dir = tmp_path / "cfm_p2"
    ccfg = CFMConfig(
        d_model=16, d_ff=32, n_heads=2, num_layers=1, discourse_dim=8,
        min_duration_frames=2, max_duration_frames=10, caption_dropout_prob=0.0,
    )
    metrics = train_cfm(
        shard_path, cfm_dir, vae_dir=vae_dir / "best", embedding_cache_path=cache_p2,
        config=ccfg, latent_layout="6group", first_chunk_frames=3, window_frames=8,
        flow_forcing=True, steps=4, batch_size=4, max_frames=8, eval_every=2,
        sample_steps=1, device="cpu", seed=11, curriculum_preset="hksl_phase2",
    )
    assert metrics["skipped_nonfinite_batches"] == 0
    assert "curriculum_bucket_counts" in metrics
    assert sum(metrics["curriculum_bucket_counts"].values()) == 8  # 2 steps * bs=4
    assert metrics["curriculum_bucket_counts"]["hksl_lexicon"] > 0

    # Verify Phase 2 warm-start (--init-cfm-dir) works cleanly & rejects incompatible configs
    cfm_warm = tmp_path / "cfm_p2_warm"
    warm_metrics = train_cfm(
        shard_path, cfm_warm, vae_dir=vae_dir / "best", embedding_cache_path=cache_p2,
        init_cfm_dir=cfm_dir / "best", steps=2, batch_size=4, max_frames=8, eval_every=2,
        sample_steps=1, device="cpu", seed=12, curriculum_preset="hksl_phase2",
    )
    assert warm_metrics["skipped_nonfinite_batches"] == 0

    bad_cfg = CFMConfig(d_model=32, d_ff=64, n_heads=4, num_layers=1, discourse_dim=8)
    with pytest.raises(ValueError, match="Incompatible --init-cfm-dir"):
        train_cfm(
            shard_path, tmp_path / "cfm_bad_warm", vae_dir=vae_dir / "best", embedding_cache_path=cache_p2,
            config=bad_cfg, init_cfm_dir=cfm_dir / "best", steps=1, batch_size=2, max_frames=8,
            eval_every=1, sample_steps=1, device="cpu",
        )

    # Verify OpenDeafMotionEngine auto-reads Phase 2 include_language_prefix=True from text_encoder.json
    engine_p2 = OpenDeafMotionEngine.from_checkpoints(vae_dir / "best", cfm_warm / "best", device="cpu")
    assert engine_p2.info()["include_language_prefix"] is True

    seen_prompts: list[str] = []
    orig_encode = engine_p2.encoder.encode

    def spy_encode(prompts):
        seen_prompts.extend(prompts)
        return orig_encode(prompts)

    monkeypatch.setattr(engine_p2.encoder, "encode", spy_encode)

    engine_p2.synthesize("我想返屋企食飯", sign_language="hksl", duration_frames=4, num_steps=1, seed=1)
    engine_p2.synthesize("今天天氣很好", sign_language="hksl", duration_frames=4, num_steps=1, seed=2)
    engine_p2.synthesize("hello world", sign_language="asl", duration_frames=4, num_steps=1, seed=3)
    engine_p2.synthesize("今天天氣很好", sign_language="tsl", duration_frames=4, num_steps=1, seed=4)
    engine_p2.synthesize("你好", sign_language="hksl", caption_register="yue", duration_frames=4, num_steps=1, seed=5)
    assert seen_prompts == [
        "[SL:hksl] [REG:yue] 我想返屋企食飯",
        "[SL:hksl] [REG:zh_hant] 今天天氣很好",
        "[SL:asl] [REG:en] hello world",
        "[SL:tsl] [REG:zh_hant] 今天天氣很好",
        "[SL:hksl] [REG:yue] 你好",
    ]

    # Verify verify_accuracy works seamlessly with Phase 2 paired cache
    acc = verify_checkpoint_accuracy(
        shard_path, vae_dir=vae_dir / "best", cfm_dir=cfm_warm / "best",
        embedding_cache_path=cache_p2, split="val", max_clips=4, max_frames=8, num_steps=1, device="cpu",
    )
    assert acc["num_evaluated"] == 2
    assert acc["by_source"]["HKU-HKSLLEX"]["by_register"]["isolated_lexicon"]["count"] == 1

    # Verify legacy Phase 1C checkpoint remains 100% backward-compatible ([LANG=hksl] ...)
    cache_p1 = tmp_path / "phase1_cache.sqlite"
    build_embedding_cache(shard_path, cache_p1, backend="hashed_test", cond_dim=16, batch_size=2)
    cfm_p1 = tmp_path / "cfm_p1"
    train_cfm(
        shard_path, cfm_p1, vae_dir=vae_dir / "best", embedding_cache_path=cache_p1,
        config=ccfg, latent_layout="6group", first_chunk_frames=3, window_frames=8,
        steps=1, batch_size=2, max_frames=8, eval_every=1, sample_steps=1, device="cpu",
    )
    engine_p1 = OpenDeafMotionEngine.from_checkpoints(vae_dir / "best", cfm_p1 / "best", device="cpu")
    assert engine_p1.info()["include_language_prefix"] is False
    p1_prompts: list[str] = []
    orig_p1_encode = engine_p1.encoder.encode
    monkeypatch.setattr(engine_p1.encoder, "encode", lambda ps: (p1_prompts.extend(ps), orig_p1_encode(ps))[1])
    engine_p1.synthesize("我想返屋企食飯", sign_language="hksl", duration_frames=4, num_steps=1, seed=1)
    assert p1_prompts == ["[LANG=hksl] 我想返屋企食飯"]
