"""CPU regressions for real OD3M shards, frozen caption caches, training and serving."""
import io
import json
import math
import tarfile
from uuid import UUID

import pytest
import torch
from opendeaf_lift3d.shard import compress_zstd
from opendeaf_pose import motion_v3 as wire
from safetensors.torch import load_file

from opendeaf_motion import (CFMConfig, MotionVAEConfig, OD3MShardDataset, OpenDeafMotionEngine,
                         build_embedding_cache, collate_od3m_batch, make_derangement_pair_indices)
from opendeaf_motion._pipeline import UnscalingVAEDecoderWrapper, load_vae, motion_frames
from opendeaf_motion.cache_embeddings import CaptionEncoder, EmbeddingCache
from opendeaf_motion.dataset import _mask_word
from opendeaf_motion.train_cfm import train_cfm
from opendeaf_motion.train_vae import train_vae


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    base = tmp_path_factory.mktemp("pipeline")
    path = base / "motion.tar"
    with tarfile.open(path, "w") as tar:
        for i, (caption, length) in enumerate(zip(("飲水", "食飯", "閱讀", "打球", "早晨", "多謝", "再見"), (4, 8, 5, 10, 6, 9, 7))):
            split = "train" if i < 4 else "val" if i < 6 else "test"
            frames = []
            for j in range(length):
                angle = 0.1 * (i + j)
                rot = (math.cos(angle), math.sin(angle), 0., -math.sin(angle), math.cos(angle), 0.)
                frames.append(wire.MotionFrame((0.1 * i, j / 100, 0.), (rot,) * 55, (j / length,) * 52,
                                              0xff01, wire.BONE_MASK, wire.FACE_MASK))
            clip_id = f"c{i}"
            meta = dict(clip_id=clip_id, num_frames=length, sign_language="hksl", split=split,
                        release_track="research", text_yue=caption, text_zh_hant="其他", text_en="unused",
                        has_3d=i != 0, signer_id=str(i), source_dataset="fixture", source_broadcast_id=f"day{i}")
            chunk = wire.MotionChunk(UUID(int=i + 1), 0, 0, True, tuple(frames))
            payload = compress_zstd(wire.pack_chunk(chunk))
            members = [(f"{clip_id}.od3m.zst", payload), (f"{clip_id}.json", json.dumps(meta).encode())]
            for name, contents in (members if i % 2 else reversed(members)):
                info = tarfile.TarInfo(name)
                info.size = len(contents)
                tar.addfile(info, io.BytesIO(contents))
    cache = base / "embeddings.sqlite"
    meta = build_embedding_cache(path, cache, backend="hashed_test", cond_dim=24, batch_size=3)
    assert (meta["count"], meta["cond_dim"]) == (7, 24)
    return path, cache, base


def test_dataset_cache_and_padding(data):
    path, cache, _ = data
    ds = OD3MShardDataset(path.parent / "*.tar", split="train", window_frames=6,
                          release_track="research", sign_language="hksl", embedding_cache_path=cache)
    short = ds[0]
    assert short["duration_frames"].item() == 4 and short["has_3d"] is False
    assert short["text"] == "飲水" and short["source_broadcast_id"] == "day0"
    assert short["padding_mask"].tolist() == [True] * 4 + [False] * 2
    assert short["rot6d"].shape == (6, 55, 6)
    assert short["bone_mask"].tolist() == [wire.BONE_MASK] * 4 + [0] * 2
    assert short["cond_tokens"].dtype == torch.bfloat16
    assert short["cond_mask"].all()
    assert short["pooled_embedding"].dtype == torch.float32
    assert short["pooled_embedding"].norm().item() == pytest.approx(1.)
    enc = CaptionEncoder("unused", "hashed_test", max_text_len=64, cond_dim=24, device="cpu", dtype="bfloat16")
    assert torch.equal(enc.encode(["[LANG=hksl] 飲水"])[0][0], short["cond_tokens"])
    assert _mask_word([2**63, 2**64 - 1]).tolist() == [-(2**63), -1]
    variable = OD3MShardDataset(path.parent, split="val", max_frames=8, embedding_cache_path=cache)
    batch = collate_od3m_batch([variable[0], variable[1]])
    assert batch["duration_frames"].tolist() == [6, 8]
    assert batch["padding_mask"].sum(1).tolist() == [6, 8]
    assert batch["face_weights"].shape == (2, 8, 52)
    assert batch["pooled_embeddings"].shape == (2, 24)
    assert len(OD3MShardDataset(path, split="test", release_track="commercial_apache")) == 0
    with pytest.raises(ValueError, match="changed"):
        EmbeddingCache(cache).get("c0", prompt="updated caption")


@pytest.mark.parametrize("captions,expected_equal", [(["a", "a", "b", "b"], 0), (["a", "a", "a", "b"], 2),
                                                     (["a"] * 3, 3), (["a", "b"], 0)])
def test_derangements(captions, expected_equal):
    pairs = make_derangement_pair_indices(len(captions), captions, torch.Generator().manual_seed(29))
    assert sorted(pairs.tolist()) == list(range(len(captions)))
    assert all(i != j for i, j in enumerate(pairs.tolist()))
    assert sum(captions[i] == captions[j] for i, j in enumerate(pairs.tolist())) == expected_equal
    with pytest.raises(ValueError):
        make_derangement_pair_indices(1)


@pytest.fixture(scope="module")
def stage1(data):
    path, _, base = data
    dest = base / "stage1"
    config = MotionVAEConfig(d_model=16, d_ff=32, n_heads=2, num_enc_layers=1, num_dec_layers=1,
                             body_latent_dim=4, lh_latent_dim=4, rh_latent_dim=4, face_latent_dim=4)
    train_vae(path, dest, config=config, steps=3, window_frames=8, batch_size=2, device="cpu",
              eval_every=2, warmup_steps=1, kl_warmup_steps=2)
    return dest


def test_stage1_checkpoint_metrics_and_wire(data, stage1):
    rows = [json.loads(row) for row in (stage1 / "train_metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3]
    assert rows[0]["kl_weight"] < rows[1]["kl_weight"] == rows[2]["kl_weight"]
    for tag in ("best", "latest"):
        metrics = json.loads((stage1 / tag / "metrics.json").read_text())
        for key in ("val_body_mpjpe_mm", "val_hand_mpjpe_mm", "val_contact_f1", "val_penetration_mm", "val_rom_loss"):
            assert math.isfinite(metrics[key]) and metrics[key] >= 0
        assert (stage1 / tag / "vae_config.json").is_file()
        assert load_file(stage1 / tag / "model.safetensors")
    gt, recon = [wire.unpack_chunk((stage1 / "samples" / f"val_{name}_000.od3m").read_bytes())
                 for name in ("gt", "recon")]
    assert len(gt.frames) == len(recon.frames) == 6
    assert gt.frames[0].contact_word == 0xff01 and recon.frames[0].bone_mask == wire.BONE_MASK
    assert gt.frames[0].root[0] == pytest.approx(0.4)


@pytest.mark.parametrize("mode", ["euclidean_fk", "so3_tangent"])
def test_stage2_to_live_wire(data, stage1, mode):
    path, cache, base = data
    dest = base / mode
    config = CFMConfig(d_model=24, d_ff=48, n_heads=3, num_layers=1, discourse_dim=8,
                       min_duration_frames=2, max_duration_frames=10, caption_dropout_prob=0.)
    rows = train_cfm(path, dest, vae_dir=stage1 / "best", embedding_cache_path=cache, config=config,
                     mode=mode, steps=3, max_frames=9, batch_size=2, device="cpu", warmup_steps=1,
                     eval_every=2, sample_steps=2, pair_weight=0.2)
    for key in ("val_duration_mae_frames", "val_fm_loss", "nll_shift", "target_faithfulness_ratio",
                "mean_l2_separation", "phys_fk_total", "pair_loss"):
        assert math.isfinite(rows[key])
    assert rows["intervention_clips"] == 2 and rows["intervention_length_matched"]
    assert len((dest / "train_metrics.jsonl").read_text().splitlines()) == 3
    for tag in ("best", "latest"):
        assert (dest / tag / "model.safetensors").is_file()
        assert json.loads((dest / tag / "cfm_config.json").read_text())["mode"] == mode
        assert (dest / tag / "metrics.json").is_file()
    assert len(wire.unpack_chunk((dest / "samples" / "val_gen_000.od3m").read_bytes()).frames) == 6
    vae = load_vae(stage1 / "best", "cpu")
    ds = OD3MShardDataset(path, split="train", max_frames=9)
    with torch.no_grad():
        # Independent single-clip reference excludes padding and both held-out splits.
        mus = [vae.encode(*(s[k][None] for k in ("root_xyz", "rot6d", "face_weights")),
                          sample_posterior=False).mu[0] for s in ds]
        stats = load_file(dest / "best" / "latent_stats.safetensors")
        raw = torch.cat(mus)
        torch.testing.assert_close(stats["latent_mean"], raw.mean(0))
        torch.testing.assert_close(stats["latent_std"], raw.std(0, correction=0).clamp_min(1e-6))
        wrapper = UnscalingVAEDecoderWrapper(vae, **stats)
        expected = vae.decode(raw[None])
        actual = wrapper.decode(wrapper.normalize(raw[None]))
        torch.testing.assert_close(actual.rot6d, expected.rot6d)
    engine = OpenDeafMotionEngine.from_checkpoints(stage1 / "best", dest / "best", device="cpu")
    assert engine.info()["text_encoder"] == "hashed_test" and engine.info()["cfm_mode"] == mode
    assert engine.info()["dtype"] == "float32" and engine.info()["hand_decoder_mode"] == "anatomical_21"
    opts = dict(duration_frames=7, seed=81, num_steps=2, solver="midpoint")
    frames = engine.synthesize("早晨", **opts)
    assert len(frames) == 7
    rot = torch.tensor([f.rotations for f in frames]).view(7, 55, 2, 3)
    torch.testing.assert_close(rot @ rot.transpose(-1, -2), torch.eye(2).expand(7, 55, 2, 2), atol=1e-5, rtol=0)
    uid = UUID(int=42)
    start, chunks = engine.pack_stream("早晨", stream_id=uid, chunk_size=3, **opts)
    assert wire.CONTROL_MESSAGES.validate_json(json.dumps(start)).stream_id == str(uid)
    decoded = [wire.unpack_chunk(chunk) for chunk in chunks]
    assert [c.first_frame_index for c in decoded] == [0, 3, 6]
    assert [c.final for c in decoded] == [False, False, True]
    assert all(c.stream_id == uid and c.metadata_revision == start["metadata_revision"] for c in decoded)
    packed = wire.pack_chunk(wire.MotionChunk(uid, 0, 0, True, tuple(frames)))
    assert sum([list(c.frames) for c in decoded], []) == list(wire.unpack_chunk(packed).frames)
    assert 2 <= len(engine.synthesize("早晨", seed=7, num_steps=1)) <= 10


def test_degenerate_predictions_still_pack():
    rot = torch.zeros(1, 55, 6)
    rot[..., :3] = float("nan")
    frames = motion_frames(torch.tensor([[float("inf"), 0, 0]]), rot, torch.full((1, 52), 2.))
    assert wire.unpack_chunk(wire.pack_chunk(wire.MotionChunk(UUID(int=1), 0, 0, True, tuple(frames)))).frames
    assert frames[0].rotations == (wire.IDENTITY,) * 55 and frames[0].face == (1.,) * 52


def test_hf_local_qwen_cache(data, tmp_path, monkeypatch):
    """Exercise AutoTokenizer/AutoModel with real Qwen code and entirely local weights."""
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    path, _, _ = data
    checkpoint = tmp_path / "qwen"
    vocab = {key: i for i, key in enumerate(["[UNK]", "[PAD]", "[", "]", "LANG", "=", "hksl", "飲水", "食飯"])}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]")
    tokenizer.save_pretrained(checkpoint)
    config = transformers.Qwen3Config(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    transformers.Qwen3Model(config).save_pretrained(checkpoint)
    cache_path = tmp_path / "hf.sqlite"
    meta = build_embedding_cache(path, cache_path, model_name_or_path=checkpoint, backend="hf", device="cpu",
                                 dtype="float16", batch_size=3, local_files_only=True)
    assert meta["cond_dim"] == 16 and meta["count"] == 7
    row = EmbeddingCache(cache_path).get("c0")
    assert row["cond_tokens"].dtype == torch.float16
    prompt_ids = tokenizer("[LANG=hksl] 飲水", return_tensors="pt")
    reference = transformers.Qwen3Model.from_pretrained(checkpoint, local_files_only=True).eval()
    with torch.no_grad():
        expected = reference(input_ids=prompt_ids.input_ids, attention_mask=prompt_ids.attention_mask).last_hidden_state[0]
    torch.testing.assert_close(row["cond_tokens"], expected.half())
    torch.testing.assert_close(row["pooled_embedding"], torch.nn.functional.normalize(expected.mean(0), dim=0))


def test_factory_shard_without_embedded_caption(tmp_path):
    from opendeaf_lift3d.shard import ProvenanceMetadata, ResumableWebDatasetSharder

    clip = "news:segment/017"
    meta = ProvenanceMetadata(clip_id=clip, source_dataset="synthetic_fixture", release_track="research",
                              source_broadcast_id="day2", signer_id="s1", sign_language="hksl",
                              split="val", fitter_lineage=["mediapipe"])
    with ResumableWebDatasetSharder(tmp_path) as writer:
        writer.write_clip([wire.MotionFrame()], meta)
    ds = OD3MShardDataset(tmp_path, split="val")
    assert ds[0]["text"] == "" and ds[0]["caption_valid"] is False
    assert ds[0]["clip_id"] == clip and ds[0]["has_3d"]
    assert ds[0]["bone_mask"].item() == 0


def test_long_sentence_clause_splitting_retiming_and_so3_bridge():
    from opendeaf_motion.inference import (
        bridge_clauses_so3,
        estimate_readable_clause_frames,
        retime_and_smooth_clause,
        split_signing_clauses,
    )
    from opendeaf_motion.rig import matrix_to_rot6d, rot6d_to_matrix, so3_exp

    assert split_signing_clauses("飲水") == ["飲水"]
    long_zh = "爸爸，今日落雨記得帶遮，晏晝我會買餸返屋企煮飯，食完飯再一齊睇電視。"
    zh_clauses = split_signing_clauses(long_zh)
    assert len(zh_clauses) >= 2 and "".join(zh_clauses) == long_zh
    long_en = (
        "Hi dad, today is raining so please remember to bring your umbrella when you go out, "
        "and I will come home early tonight to cook dinner for the whole family."
    )
    en_clauses = split_signing_clauses(long_en)
    assert len(en_clauses) >= 3
    assert estimate_readable_clause_frames("你好") >= 56
    assert sum(estimate_readable_clause_frames(c) for c in en_clauses) >= 300

    torch.manual_seed(0)
    aa1 = 0.25 * torch.randn(30, 55, 3)
    aa2 = 0.25 * torch.randn(24, 55, 3)
    seg1 = retime_and_smooth_clause(
        torch.zeros(30, 3), matrix_to_rot6d(so3_exp(aa1)), torch.full((30, 52), 0.2),
        target_frames=48, smooth_sigma=1.1,
    )
    seg2 = retime_and_smooth_clause(
        torch.ones(24, 3) * 0.1, matrix_to_rot6d(so3_exp(aa2)), torch.full((24, 52), 0.5),
        target_frames=36, smooth_sigma=1.1,
    )
    assert seg1[0].shape == (48, 3) and seg1[1].shape == (48, 55, 6)
    root_all, rot_all, face_all = bridge_clauses_so3([seg1, seg2], bridge_frames=8)
    assert root_all.shape == (48 + 8 + 36, 3)
    assert face_all.min().item() >= 0.0 and face_all.max().item() <= 1.0
    mats = rot6d_to_matrix(rot_all)
    eye = torch.eye(3).expand_as(mats)
    torch.testing.assert_close(mats @ mats.transpose(-1, -2), eye, atol=1e-5, rtol=0)
    assert (torch.linalg.det(mats) > 0.99).all()


def test_duration_predictor_length_feature_roundtrip(data, stage1, tmp_path):
    path, cache, _ = data
    stage2 = tmp_path / "cfm_len"
    cfg = CFMConfig(d_model=24, d_ff=48, n_heads=3, num_layers=1, discourse_dim=8,
                    min_duration_frames=2, max_duration_frames=10, caption_dropout_prob=0.)
    train_cfm(path, stage2, vae_dir=stage1 / "best", embedding_cache_path=cache, config=cfg,
              steps=2, batch_size=2, max_frames=9, eval_every=2, sample_steps=2, device="cpu",
              warmup_steps=1, seed=2, duration_use_length_feature=True)
    engine = OpenDeafMotionEngine.from_checkpoints(stage1 / "best", stage2 / "best", device="cpu")
    assert engine.cfm.config.duration_use_length_feature is True
    assert engine.cfm.duration_predictor.use_length_feature is True
    frames = engine.synthesize("飲水", seed=3, num_steps=2)
    assert 2 <= len(frames) <= 10

    from opendeaf_motion.verify_accuracy import verify_checkpoint_accuracy
    acc = verify_checkpoint_accuracy(
        path, vae_dir=stage1 / "best", cfm_dir=stage2 / "best", embedding_cache_path=cache,
        split="val", max_clips=4, max_frames=9, num_steps=2, solver="midpoint", device="cpu",
    )
    assert acc["num_evaluated"] >= 1
    assert math.isfinite(acc["body_mpjpe_mm"]) and math.isfinite(acc["hand_mpjpe_mm"])
    assert 0.0 <= acc["retrieval_r1"] <= 1.0


def test_separation_loss_pushes_penetrating_fingertip_outward():
    """P1-1 regression: known separation must use signed distance, not abs(d)."""
    from opendeaf_motion.losses import body_penetration_and_contact_loss
    from opendeaf_motion.rig import (
        LEFT_DISTAL_INDICES, RIGHT_HAND_IDX, compute_hand_end_effectors,
        forward_kinematics, identity_rot6d,
    )

    root = torch.zeros(1, 1, 3)
    rot = identity_rot6d(1, 1)
    pos, wrot = forward_kinematics(root, rot, return_world_rotations=True)
    # Place left index fingertip directly inside right palm sphere (radius 25 mm -> signed d = -20 mm!)
    ee = compute_hand_end_effectors(pos, wrot)
    r_palm = ee["right_palm"][0, 0].detach()
    l_idx_distal = LEFT_DISTAL_INDICES[1]  # leftIndexDistal (30)
    tip_offset = (ee["left_fingertips"][0, 0, 1] - pos[0, 0, l_idx_distal]).detach()
    pos = pos.clone()
    pos[0, 0, l_idx_distal] = r_palm - tip_offset + torch.tensor([0.0, 0.005, 0.0])
    pos.requires_grad_(True)
    # Channel 2 = L_opp_palm known=1, contact=0 -> bit (1 << 10)
    contact_word = torch.tensor([[1 << 10]], dtype=torch.int64)
    out = body_penetration_and_contact_loss(positions=pos, world_rotations=wrot, contact_word=contact_word)
    assert out["separation"].item() > 0.01  # previously 0.0 when d <= -20mm!
    out["separation"].backward()
    # Gradient w.r.t. fingertip Y (away from palm center) must be negative so descent pushes OUTWARD!
    assert pos.grad[0, 0, l_idx_distal, 1].item() < 0.0


def test_cfm_per_sample_t2_weighting_suppresses_noisy_t0_gradients():
    """P1-2 regression: pure-noise t=0.01 must NOT overpower clean t=0.67 FK physics gradients."""
    from opendeaf_motion.cfm import CFMConfig, ChunkFlowMatchingHead
    from opendeaf_motion.rig import identity_rot6d
    from opendeaf_motion.vae import MotionVAE, MotionVAEConfig

    torch.manual_seed(0)
    vae_cfg = MotionVAEConfig(
        body_latent_dim=8, lh_latent_dim=8, rh_latent_dim=8, face_latent_dim=4,
        d_model=24, d_ff=48, n_heads=3, num_enc_layers=1, num_dec_layers=1,
    )
    vae = MotionVAE(vae_cfg).eval()
    cfg = CFMConfig(cond_dim=16, discourse_dim=8, d_model=24, d_ff=48, n_heads=3, num_layers=1,
                    latent_dim=vae.config.latent_dim, caption_dropout_prob=0.0)
    head = ChunkFlowMatchingHead(cfg)

    B, T = 2, 4
    z1 = torch.randn(B, T, vae.config.latent_dim)
    z0 = torch.randn_like(z1)
    t = torch.tensor([0.01, 0.67])
    z_t = (1.0 - t.view(B, 1, 1)) * z0 + t.view(B, 1, 1) * z1
    v_hat = torch.zeros_like(z1, requires_grad=True)
    z1_hat = z_t + (1.0 - t.view(B, 1, 1)) * v_hat
    dec = vae.decode(z1_hat)
    phys = head.motion_criterion(
        pred_root=dec.root_xyz, pred_rot=dec.rot6d,
        target_root=torch.zeros(B, T, 3), target_rot=identity_rot6d(B, T),
        sample_weight=t.pow(2).detach(),
    )
    phys["total"].backward()
    grad_t001 = v_hat.grad[0].abs().mean().item()
    grad_t067 = v_hat.grad[1].abs().mean().item()
    assert grad_t001 < grad_t067 * 0.05  # Previously 71x LARGER instead of ~1500x smaller!


def test_bf16_half_turn_so3_log_does_not_collapse_to_zero():
    """P1-8 regression: BF16 quantized 180-degree rotations must recover angle ~pi, never 0."""
    from opendeaf_motion.rig import so3_exp, so3_log

    u = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    u = u / u.norm(dim=-1, keepdim=True)
    R_bf16 = so3_exp(math.pi * u).bfloat16()
    w = so3_log(R_bf16).float()
    assert math.isclose(w.norm().item(), math.pi, abs_tol=0.15)


def test_retime_target_frames_one_returns_single_frame():
    """P2-3 regression: retime_and_smooth_clause(..., target_frames=1) must return 1 frame."""
    from opendeaf_motion.inference import retime_and_smooth_clause
    from opendeaf_motion.rig import identity_rot6d

    r, rot, f = retime_and_smooth_clause(
        torch.zeros(12, 3), identity_rot6d(12), torch.zeros(12, 52), target_frames=1
    )
    assert r.shape == (1, 3) and rot.shape == (1, 55, 6) and f.shape == (1, 52)
