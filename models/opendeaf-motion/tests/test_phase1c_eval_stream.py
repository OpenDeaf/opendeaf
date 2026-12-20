"""Stage 2 integration tests using local OD3M, hashed captions and real tiny checkpoints."""
import importlib
import io
import json
import shutil
import sys
import tarfile
from uuid import UUID

import pytest
import torch
from opendeaf_lift3d.shard import compress_zstd
from opendeaf_pose import motion_v3 as wire
from safetensors.torch import load_file

from opendeaf_motion import rig
from opendeaf_motion._pipeline import load_cfm, load_vae, on_device
from opendeaf_motion.cache_embeddings import build_embedding_cache
from opendeaf_motion.cfm import CFMConfig, HistoryKVCache, duration_nll, sample_flow_forcing_schedule
from opendeaf_motion.dataset import OD3MShardDataset, collate_od3m_batch
from opendeaf_motion.eval_collapse import main as eval_cli
from opendeaf_motion.inference import OpenDeafMotionEngine, retime_and_smooth_clause
from opendeaf_motion.train_cfm import _loss, compute_latent_stats, train_cfm
from opendeaf_motion.train_vae import train_vae
from opendeaf_motion.vae import MotionVAEConfig
from opendeaf_motion.verify_accuracy import _new_scores, _report, _score_motion, ancestor_support, verify_checkpoint_accuracy

CONTROL = "[HEADSHAKE_NEG]"


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    base = tmp_path_factory.mktemp("phase1c")
    path, cache = base / "motion.tar", base / "cache.sqlite"
    with tarfile.open(path, "w") as tar:
        for i, caption in enumerate(("rise", "fall", "open", "", "near", "away")):
            split = "train" if i < 4 else "val"
            length = (5, 12, 9, 6, 8, 10)[i]
            has_3d = i != 5
            clip = f"clip{i}"
            meta = dict(clip_id=clip, num_frames=length, split=split, sign_language="asl", text_en=caption,
                        nmm_tags=["[NEG_HEADSHAKE]"] if i in (0, 2) else [], release_track="research",
                        has_3d=has_3d, source_dataset="stereo" if has_3d else "mono", signer_id=clip,
                        source_broadcast_id=clip)
            # Missing lower arm invalidates the measured descendant finger rotations for FK.
            bm = wire.BONE_MASK if split == "train" else wire.BONE_MASK ^ (1 << 8)
            fm = wire.FACE_MASK ^ (1 << 51) if split == "train" else 0
            frames = tuple(wire.MotionFrame((0., j / 100., 0.), (wire.IDENTITY,) * 55, (j / length,) * 52,
                                            0, bm, fm) for j in range(length))
            motion = wire.pack_chunk(wire.MotionChunk(UUID(int=i + 1), 0, 0, True, frames))
            for name, data in ((f"{clip}.json", json.dumps(meta).encode()), (f"{clip}.od3m.zst", compress_zstd(motion))):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
    build_embedding_cache(path, cache, backend="hashed_test", cond_dim=16, device="cpu")
    return path, cache, base


def vae_config():
    return MotionVAEConfig(d_model=16, d_ff=32, n_heads=2, num_enc_layers=1, num_dec_layers=1,
                           body_latent_dim=4, lh_latent_dim=4, rh_latent_dim=4, face_latent_dim=4)


def cfm_config():
    return CFMConfig(d_model=16, d_ff=32, n_heads=2, num_layers=1, discourse_dim=8,
                     min_duration_frames=3, max_duration_frames=6, caption_dropout_prob=0.)


@pytest.fixture(scope="module")
def checkpoints(shards):
    path, cache, base = shards
    stage1, stage2 = base / "vae", base / "cfm"
    vae_metrics = train_vae(path, stage1, config=vae_config(), hand_decoder_mode="anatomical_22",
                            latent_layout="6group", mask_aware_encoder=True, first_chunk_frames=3,
                            window_frames=12, steps=2, batch_size=3, eval_every=2, device="cpu")
    cfm_metrics = train_cfm(path, stage2, vae_dir=stage1 / "latest" / "model.safetensors",
                            embedding_cache_path=cache, config=cfm_config(), latent_layout="6group",
                            first_chunk_frames=3, window_frames=12, flow_forcing=True,
                            supported_controls=[CONTROL], steps=2, batch_size=3, max_frames=8,
                            eval_every=2, sample_steps=1, device="cpu")
    assert vae_metrics["skipped_nonfinite_batches"] == cfm_metrics["skipped_nonfinite_batches"] == 0
    return stage1 / "latest", stage2 / "latest"


@pytest.fixture
def engine(checkpoints):
    return OpenDeafMotionEngine.from_checkpoints(*checkpoints, device="cpu")


def test_checkpoint_training_masked_statistics_and_duration(shards, checkpoints):
    path, cache, _ = shards
    vae_path, cfm_path = checkpoints
    vcfg = json.loads((vae_path / "vae_config.json").read_text())
    assert (vcfg["hand_decoder_mode"], vcfg["latent_layout"], vcfg["mask_aware_encoder"]) == ("anatomical_22", "6group", True)
    ccfg = json.loads((cfm_path / "cfm_config.json").read_text())
    assert ccfg["supported_controls"] == [CONTROL] and ccfg["standardized_latents"] is True
    assert ccfg["flow_forcing"] and (ccfg["first_chunk_frames"], ccfg["window_frames"]) == (3, 12)
    for p in checkpoints:
        stats = load_file(p / "latent_stats.safetensors")
        assert stats["latent_mean"][-1] == 0 and stats["latent_std"][-1] == 1
    vae = load_vae(vae_path, "cpu")
    head, decoder = load_cfm(cfm_path, "cpu", vae=vae)
    ds = OD3MShardDataset(path, split="train", max_frames=8, embedding_cache_path=cache)
    assert len(ds) == 3 and all(r.caption_valid for r in ds.records)
    b = on_device(collate_od3m_batch([ds[i] for i in range(len(ds))]), "cpu")
    assert b["duration_censor_code"].tolist() == [0, 1, 1]
    s1 = compute_latent_stats(vae, [b], "cpu")
    b["face_weights"][..., 51] = 9999
    s2 = compute_latent_stats(vae, [b], "cpu")
    for name in s1:
        torch.testing.assert_close(s1[name], s2[name], atol=0, rtol=0)
    b["caption_valid"][0] = False
    head.requires_grad_(True)
    losses = _loss(head, decoder, b, duration_weight=1.)
    pred = head.predict_duration(b["cond_tokens"], cond_mask=b["cond_mask"])
    required = duration_nll(pred.mu_log_d, pred.log_std_log_d, b["duration_frames"], b["duration_censor_code"],
                            valid_mask=b["caption_valid"])
    torch.testing.assert_close(losses["duration_loss"], required)
    losses["total"].backward()
    assert head.out_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("stage", ["vae", "cfm"])
def test_bad_batches_skip_updates_and_recover(stage, shards, checkpoints, tmp_path, monkeypatch):
    path, cache, _ = shards
    module = importlib.import_module(f"opendeaf_motion.train_{stage}")
    schedules = []
    original_factory = module.optimizer_schedule

    def capture(*args):
        optimizer, schedule = original_factory(*args)
        schedules.append(schedule)
        return optimizer, schedule

    monkeypatch.setattr(module, "optimizer_schedule", capture)
    failures = iter(("loss", "gradient", "good"))

    def inject(losses):
        kind = next(failures)
        if kind == "loss":
            losses["total"] = losses["total"] * float("nan")
        elif kind == "gradient":
            losses["total"].register_hook(lambda grad: torch.full_like(grad, float("inf")))
        return losses

    opts = dict(steps=3, batch_size=3, eval_every=3, device="cpu")
    if stage == "vae":
        from opendeaf_motion.losses import OpenDeafMotionLoss
        old = OpenDeafMotionLoss.forward

        def compute(self, *args, **kwargs):
            vals = old(self, *args, **kwargs)
            return inject(vals) if torch.is_grad_enabled() else vals

        monkeypatch.setattr(OpenDeafMotionLoss, "forward", compute)
        train_vae(path, tmp_path, config=vae_config(), window_frames=8, **opts)
    else:
        old = module._loss

        def compute(model, *args, **kwargs):
            vals = old(model, *args, **kwargs)
            return inject(vals) if torch.is_grad_enabled() else vals

        monkeypatch.setattr(module, "_loss", compute)
        train_cfm(path, tmp_path, vae_dir=checkpoints[0], config=cfm_config(), embedding_cache_path=cache,
                  max_frames=8, sample_steps=1, **opts)
    rows = [json.loads(line) for line in (tmp_path / "train_metrics.jsonl").read_text().splitlines()]
    assert [r["skip_reason"] for r in rows] == ["nonfinite_loss", "nonfinite_gradient", None]
    assert [r["skipped_nonfinite_batches"] for r in rows] == [1, 2, 2]
    assert schedules[0].last_epoch == 1
    assert all(torch.isfinite(t).all() for t in load_file(tmp_path / "latest/model.safetensors").values())


@pytest.mark.parametrize("use_rollout", [False, True])
def test_flow_forcing_supervises_suffix_and_attends_to_committed_prefix(shards, checkpoints, monkeypatch, use_rollout):
    mod = importlib.import_module("opendeaf_motion.train_cfm")
    vae = load_vae(checkpoints[0], "cpu")
    head, vae = load_cfm(checkpoints[1], "cpu", vae=vae)
    ds = OD3MShardDataset(shards[0], split="train", max_frames=8, embedding_cache_path=shards[1])
    b = on_device(collate_od3m_batch([ds[1]]), "cpu")
    def force_prefix(ids, batch_size):
        return sample_flow_forcing_schedule(ids, batch_size, probs=(0., 1., 0.), rollout_fraction=float(use_rollout))
    monkeypatch.setattr(mod, "sample_flow_forcing_schedule", force_prefix)
    obj = {}
    original_compute = head.compute_loss
    original_sample = head.sample_chunk_cached
    samples = []
    def compute(*args, **kw):
        obj["loss_mask"] = kw["padding_mask"].clone()
        obj["time"] = kw["t"].clone()
        return original_compute(*args, **kw)
    def sample(*args, **kw):
        assert not torch.is_grad_enabled()
        result = original_sample(*args, **kw)
        samples.append(result[0].latents)
        return result
    def record(module, args, kwargs):
        obj["input"] = args[0].detach()
        obj["attends"] = kwargs["padding_mask"].clone()
    monkeypatch.setattr(head, "compute_loss", compute)
    monkeypatch.setattr(head, "sample_chunk_cached", sample)
    # Observe the actual first block's inputs via the head's forward method (after pre-hooks).
    old_forward = head.forward
    def forward(*args, **kwargs):
        record(head, args, kwargs)
        return old_forward(*args, **kwargs)
    monkeypatch.setattr(head, "forward", forward)
    _loss(head, vae, b, flow_forcing=True)
    assert obj["loss_mask"].tolist() == [[False] * 3 + [True] * 5]
    assert obj["attends"].all() and (obj["time"][0, :3] == 1).all()
    expected = samples[0] if use_rollout else vae.normalize(mod.encode_batch(vae, b).mu)[:, :3]
    assert len(samples) == int(use_rollout)
    # Tongue has no direct support on these shards.
    torch.testing.assert_close(obj["input"][:, :3, :-1], expected[..., :-1])


def test_first_yield_is_lazy_and_future_clauses_cannot_change_it(engine, monkeypatch):
    calls, prompts = [], []
    original = engine.cfm.sample_chunk_cached
    encode = engine.encoder.encode

    def sample(*args, **kw):
        cache = kw["kv_cache"]
        assert isinstance(cache, HistoryKVCache)
        calls.append((cache.next_frame_offset, args[1], cache.num_cached_frames, id(cache)))
        return original(*args, **kw)

    def record(batch):
        prompts.extend(batch)
        return encode(batch)

    monkeypatch.setattr(engine.cfm, "sample_chunk_cached", sample)
    monkeypatch.setattr(engine.encoder, "encode", record)
    plan = [dict(text="first", duration_frames=3), dict(text="second", nmm_tags=[CONTROL])]
    opts = dict(duration_frames=16, first_chunk_frames=3, steady_chunk_frames=6, num_steps=1, seed=31, window_frames=7)
    stream = engine.stream_chunks("first, second", plan=plan, **opts)
    assert calls == prompts == []
    first = next(stream)
    assert len(first) == 3 and len(calls) == 1 and prompts == ["[LANG=hksl] first"]
    plan[1] = dict(text="changed", controls_requested=[])
    remaining = list(stream)
    assert [len(c) for c in remaining] == [6, 6, 1]
    assert [(o, n, k) for o, n, k, _ in calls] == [(0, 3, 0), (3, 6, 3), (9, 6, 6), (15, 1, 6)]
    assert len({c[-1] for c in calls}) == 1 and prompts[-1] == "[LANG=hksl] changed"
    plan[1] = dict(text="different future")
    stream2 = engine.stream_chunks("first, different future", plan=plan, **opts)
    assert first == next(stream2)
    assert next(stream2) != remaining[0]
    assert next(engine.stream_chunks("first, A", **opts)) == next(engine.stream_chunks("first, much longer B", **opts))


def test_stream_filters_contiguously_gates_tongue_and_filters_controls(engine, monkeypatch):
    called, counts = [], []
    original = rig.CausalLieOneEuroFilter.step
    def step(self, *args, **kw):
        called.append(self)
        counts.append(self._r_prev is None)
        return original(self, *args, **kw)
    monkeypatch.setattr(rig.CausalLieOneEuroFilter, "step", step)
    opts = dict(duration_frames=9, num_steps=1, seed=17)
    frames = [f for c in engine.stream_chunks("sign", rig_capability="legacy_54_welded_teeth", **opts) for f in c]
    assert all(f.face[51] == 0 for f in frames)
    assert len(set(called)) == 1 and counts == [True] + [False] * 8
    assert next(engine.stream_chunks("sign", rig_capability="legacy_54_welded_teeth", **opts)) == tuple(frames[:3])
    assert counts[9] and called[9] is not called[0]
    assert engine.controls_applied(["[UNKNOWN]", "[NEG_HEADSHAKE]", CONTROL]) == (CONTROL,)
    assert engine.info()["supported_controls"] == [CONTROL] and engine.info()["supports_incremental_streaming"] is True
    assert next(engine.stream_chunks("sign", nmm_tags=["unknown"], **opts)) == next(engine.stream_chunks("sign", **opts))
    assert next(engine.stream_chunks("sign", nmm_tags=[CONTROL], **opts)) != next(engine.stream_chunks("sign", **opts))


def test_articulated_tongue_uses_both_portals(engine, monkeypatch):
    original = engine.vae.decode
    settings = {"jaw": 1., "close": 1.}

    def decode(*args, **kwargs):
        result = original(*args, **kwargs)
        face = result.face_weights
        face[..., 24], face[..., 26] = settings["jaw"], settings["close"]
        face[..., 31], face[..., 37], face[..., 51] = 0., 0., 1.
        return result

    monkeypatch.setattr(engine.vae, "decode", decode)
    opts = dict(duration_frames=3, seed=3, num_steps=1)
    for jaw, close, expected in ((1., 1., 0.), (0., 0., 0.), (1., 0., 1.)):
        settings.update(jaw=jaw, close=close)
        frames = next(engine.stream_chunks("mouth", **opts))
        assert all(f.face[51] == expected and f.face[24] == jaw for f in frames)


def test_explicit_discontinuity_clears_history_and_filter(engine, monkeypatch):
    samples, fresh = [], []
    original = engine.cfm.sample_chunk_cached
    step = rig.CausalLieOneEuroFilter.step
    def sample(*args, **kw):
        samples.append((kw["frame_offset"], kw["kv_cache"].num_cached_frames))
        return original(*args, **kw)
    def filter_step(self, *args, **kwargs):
        fresh.append(self._r_prev is None)
        return step(self, *args, **kwargs)
    monkeypatch.setattr(engine.cfm, "sample_chunk_cached", sample)
    monkeypatch.setattr(rig.CausalLieOneEuroFilter, "step", filter_step)
    plan = [dict(text="A", duration_frames=3), dict(text="B", discontinuity=True)]
    list(engine.stream_chunks("two", plan=plan, duration_frames=9, num_steps=1))
    assert samples == [(0, 0), (3, 0)]
    assert fresh == [True, False, False, True, False, False, False, False, False]


def test_appending_clause_preserves_committed_first_chunk(engine):
    # A non-final clause may round its last commit up to steady_chunk_frames.
    # That rounding must never change the duration conditioning on chunk zero.
    opts = dict(num_steps=1, seed=9)
    one = [dict(text="first", duration_frames=5)]
    two = [*one, dict(text="future")]
    assert next(engine.stream_chunks("first", plan=one, **opts)) == next(engine.stream_chunks("first future", plan=two, **opts))


def test_c2_flow_forcing_and_incremental_sampling(shards, checkpoints, tmp_path, monkeypatch):
    mod = importlib.import_module("opendeaf_motion.train_cfm")
    monkeypatch.setattr(mod, "sample_flow_forcing_schedule",
                        lambda ids, n: sample_flow_forcing_schedule(ids, n, probs=(0., 1., 0.), rollout_fraction=1.))
    metrics = train_cfm(shards[0], tmp_path, vae_dir=checkpoints[0], embedding_cache_path=shards[1],
                        config=cfm_config(), mode="so3_tangent", first_chunk_frames=3, flow_forcing=True,
                        window_frames=7, max_frames=8, steps=1, batch_size=3, sample_steps=1, device="cpu")
    assert metrics["skipped_nonfinite_batches"] == 0
    c2 = OpenDeafMotionEngine.from_checkpoints(checkpoints[0], tmp_path/"latest", device="cpu")
    chunks = list(c2.stream_chunks("okay", duration_frames=10, num_steps=2, seed=13))
    assert [len(c) for c in chunks] == [3, 6, 1]
    assert all(wire.pack_chunk(wire.MotionChunk(UUID(int=3), 0, 0, True, c)) for c in chunks)


def test_checkpoints_require_stats_and_read_legacy_defaults(shards, checkpoints, tmp_path):
    path, cache, _ = shards
    vae_path, cfm_path = checkpoints
    broken = tmp_path / "no_stats"
    shutil.copytree(cfm_path, broken)
    (broken / "latent_stats.safetensors").unlink()
    with pytest.raises(ValueError, match="latent_stats"):
        OpenDeafMotionEngine.from_checkpoints(vae_path, broken / "model.safetensors", device="cpu")
    # Build genuine four-branch weights and remove fields absent in the v2.1 config format.
    v, h = tmp_path / "legacy_vae", tmp_path / "legacy_cfm"
    train_vae(path, v, config=vae_config(), window_frames=8, steps=1, device="cpu")
    train_cfm(path, h, vae_dir=v/"latest", embedding_cache_path=cache, config=cfm_config(),
              max_frames=8, steps=1, sample_steps=1, device="cpu")
    v, h = v/"latest", h/"latest"
    for file in (v/"vae_config.json", h/"cfm_config.json"):
        cfg = json.loads(file.read_text())
        for key in ("latent_layout", "supported_controls", "mask_aware_encoder", "first_chunk_frames", "window_frames",
                    "calibration_version", "flow_forcing", "standardized_latents", "hand_decoder_mode"):
            cfg.pop(key, None)
        file.write_text(json.dumps(cfg))
    engine = OpenDeafMotionEngine.from_checkpoints(v/"model.safetensors", h/"model.safetensors", device="cpu")
    info = engine.info()
    assert (info["hand_decoder_mode"], info["latent_layout"], info["supported_controls"]) == ("anatomical_21", "4group", [])
    assert info["calibration_version"] == wire.RIG_ID and engine.controls_applied([CONTROL]) == ()
    assert [len(x) for x in engine.stream_chunks("okay", duration_frames=8, num_steps=1)] == [3, 5]
    assert len(engine.synthesize("okay", duration_frames=4, num_steps=1)) == 4


def test_observability_survives_time_resampling():
    gt_len = 6
    r0, rot0, face0 = torch.zeros(gt_len, 3), rig.identity_rot6d(gt_len), torch.zeros(gt_len, 52)
    words = torch.full((gt_len,), wire.BONE_MASK ^ (1 << 8), dtype=torch.int64)
    words[0] = wire.BONE_MASK
    bones = ancestor_support(words, torch.ones(gt_len, dtype=torch.bool))
    faces = torch.zeros(gt_len, 52, dtype=torch.bool)
    gen = retime_and_smooth_clause(r0[:3], rot0[:3], face0[:3], target_frames=gt_len, smooth_sigma=0.)
    def scores(rot, face):
        group = _new_scores()
        _score_motion(group, gen, (r0, rot, face), bones, faces, True)
        return _report(group)
    baseline = scores(rot0, face0)
    altered = rot0.clone()
    altered[1:, 8] = rig.matrix_to_rot6d(rig.so3_exp(torch.tensor([1., 1., 0.])))
    assert scores(altered, face0 + 1000) == baseline
    left = baseline["metrics_3d"]["left_hand"]
    assert (left["observed_frames"], left["observed_joints"], left["value"]) == (1, 20, 0.)
    assert baseline["metrics_3d"]["right_hand"]["observed_frames"] == gt_len
    assert baseline["face"]["status"] == "unavailable"


def test_monocular_normalization_removes_unobservable_depth():
    root, face = torch.zeros(4, 3), torch.zeros(4, 52)
    rot = rig.identity_rot6d(4)
    gen_rot, gt_rot = rot.clone(), rot.clone()
    for rotations, angle in ((gen_rot, .7), (gt_rot, -.7)):
        rotations[:, 7] = rig.matrix_to_rot6d(rig.so3_exp(torch.tensor([0., angle, 0.])))
    bones, faces = torch.ones(4, 55, dtype=torch.bool), torch.zeros_like(face, dtype=torch.bool)
    groups = _new_scores()
    for has_3d in (True, False):
        _score_motion(groups, (root, gen_rot, face), (root, gt_rot, face), bones, faces, has_3d)
    report = _report(groups)
    assert report["metrics_3d"]["body"]["value"] > 5
    assert report["metrics_2d"]["body"]["value"] == pytest.approx(0., abs=1e-7)
    bones[:, 7] = False
    no_scale = _new_scores()
    _score_motion(no_scale, (root, gen_rot, face), (root, gt_rot, face), bones, faces, False)
    assert _report(no_scale)["metrics_2d"]["body"]["status"] == "unavailable"


def test_accuracy_two_duration_modes_dimension_routing_and_decoder(shards, checkpoints):
    report = verify_checkpoint_accuracy(shards[0], vae_dir=checkpoints[0]/"model.safetensors",
                                        cfm_dir=checkpoints[1]/"model.safetensors", embedding_cache_path=shards[1],
                                        split="val", max_frames=10, num_steps=1, device="cpu")
    json.dumps(report, allow_nan=False)
    assert (report["has_3d_count"], report["2d_only_count"]) == (1, 1)
    assert report["hand_decoder_mode"] == "anatomical_22" and report["latent_layout"] == "6group"
    for name in ("predicted_duration", "oracle_duration"):
        result = report[name]
        assert result["metrics_3d"]["body"]["observed_frames"] == 8
        assert result["metrics_2d"]["body"]["observed_frames"] == 10
        assert result["metrics_2d"]["body"]["unit"] == "shoulder_spans"
        assert report["by_source"]["mono"][name]["metrics_3d"]["body"]["value"] is None
        for metric in (result["face"], result["metrics_3d"]["left_hand"], result["metrics_2d"]["left_hand"]):
            assert metric["value"] is None and metric["status"] == "unavailable"
            assert metric["observed_frames"] == metric["observed_joints"] == 0
    assert report["oracle_duration"]["metrics_3d"]["fingertips"]["value"] != report["predicted_duration"]["metrics_3d"]["fingertips"]["value"]


@pytest.mark.parametrize("direct", [False, True])
def test_eval_collapse_exported_checkpoints(shards, checkpoints, tmp_path, monkeypatch, capsys, direct):
    vae_path, cfm_path = checkpoints
    head, vae = load_cfm(cfm_path, "cpu", vae=load_vae(vae_path, "cpu"))
    ds = OD3MShardDataset(shards[0], split="val", max_frames=8, embedding_cache_path=shards[1])
    b = on_device(collate_od3m_batch([ds[0], ds[1]]), "cpu")
    loss = _loss(head, vae, b, teacher=True)
    target = dict(duration_frames=b["duration_frames"], root_xyz=b["root_xyz"], rot6d=b["rot6d"], face_weights=b["face_weights"])
    batch = {k: loss[k] for k in ("state_t", "target_velocity", "t")}
    batch.update(cond_tokens=b["cond_tokens"], cond_mask=b["cond_mask"], target_motion=target)
    batch_path = tmp_path / "evaluation.pt"
    torch.save(batch, batch_path)
    if direct:
        vae_path, cfm_path = vae_path / "model.safetensors", cfm_path / "model.safetensors"
    monkeypatch.setattr(sys, "argv", ["eval_collapse", "--vae", str(vae_path), "--cfm", str(cfm_path),
                                      "--batch", str(batch_path), "--steps", "1"])
    eval_cli()
    assert json.loads(capsys.readouterr().out)["null_max_abs_diff"] == 0.


def test_fused_2b_cfg_sample_chunk_cached_matches_unfused():
    """Fused 2B CFG path in sample_chunk_cached must match separate cond/uncond passes in eval mode."""
    from opendeaf_motion.cfm import ChunkFlowMatchingHead

    torch.manual_seed(0)
    cfg = CFMConfig(d_model=24, d_ff=48, n_heads=3, num_layers=2, cond_dim=16, discourse_dim=8,
                    latent_dim=16, latent_part_dims=(4, 4, 4, 4), window_frames=12,
                    first_chunk_frames=3, chunk_size=6, dropout=0.0)
    head = ChunkFlowMatchingHead(cfg).eval()
    cond = torch.randn(2, 5, 16)
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    dur = torch.tensor([15.0, 18.0])

    # Run fused path (default when cache and cache.uncond match)
    g_fused = torch.Generator().manual_seed(11)
    cache_fused = HistoryKVCache(window_frames=12)
    out1, cache_fused = head.sample_chunk_cached(cond, 3, dur, cond_mask=mask, kv_cache=cache_fused,
                                                 num_steps=4, generator=g_fused)
    out2, cache_fused = head.sample_chunk_cached(cond, 6, dur, cond_mask=mask, kv_cache=cache_fused,
                                                 num_steps=4, generator=g_fused)

    # Compare against explicit manual sequential cond + uncond ODE integration with the same prior seed
    g_ref = torch.Generator().manual_seed(11)
    c_cond = HistoryKVCache(window_frames=12)
    c_uncond = HistoryKVCache(window_frames=12)
    zero_mask = torch.zeros_like(mask)
    scales = head._guidance_scales(cond, (1.6, 3.2, 3.2, 2.2), None)
    refs = []
    offset = 0
    for clen in (3, 6):
        z = torch.randn(2, clen, 16, generator=g_ref)
        pad = torch.arange(offset, offset + clen).unsqueeze(0) < torch.ceil(dur).long().unsqueeze(1)
        for s in range(4):
            t_val = s / 4.0
            t_vec = torch.full((2,), t_val)
            if not (0.08 - 1e-9 <= t_val <= 0.95 + 1e-9):
                v = head.forward_chunk_cached(z, t_vec, cond, dur, kv_cache=c_cond, cond_mask=mask,
                                              padding_mask=pad, frame_offset=offset, window_frames=12)
            else:
                vc = head.forward_chunk_cached(z, t_vec, cond, dur, kv_cache=c_cond, cond_mask=mask,
                                               padding_mask=pad, frame_offset=offset, window_frames=12)
                vu = head.forward_chunk_cached(z, t_vec, cond, dur, kv_cache=c_uncond, cond_mask=zero_mask,
                                               padding_mask=pad, frame_offset=offset, window_frames=12)
                v = vu + scales * (vc - vu)
            z = z + 0.25 * v
        head.encode_history_chunk(z, cond, dur, kv_cache=c_cond, cond_mask=mask,
                                  padding_mask=pad, frame_offset=offset, window_frames=12)
        head.encode_history_chunk(z, cond, dur, kv_cache=c_uncond, cond_mask=zero_mask,
                                  padding_mask=pad, frame_offset=offset, window_frames=12)
        refs.append(z)
        offset += clen

    torch.testing.assert_close(out1.latents, refs[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out2.latents, refs[1], atol=1e-5, rtol=1e-5)
    assert cache_fused.num_cached_frames == c_cond.num_cached_frames == 9
    assert cache_fused.uncond is not None and cache_fused.uncond.num_cached_frames == 9


def test_window_bounded_batched_flow_forcing_mixed_lengths(monkeypatch):
    """Batched _committed_inputs bounds rollout to <= ceil(W/C) chunks on long prefixes while keeping suffix untouched."""
    from opendeaf_motion.cfm import ChunkFlowMatchingHead
    from opendeaf_motion.train_cfm import _committed_inputs
    from opendeaf_motion.vae import MotionVAE, build_explicit_chunk_ids

    torch.manual_seed(3)
    W, C = 12, 6
    vae = MotionVAE(vae_config()).eval()
    cfg = CFMConfig(d_model=24, d_ff=48, n_heads=3, num_layers=1, cond_dim=16, discourse_dim=8,
                    latent_dim=16, latent_part_dims=(4, 4, 4, 4), window_frames=W,
                    first_chunk_frames=3, chunk_size=C, dropout=0.0)
    head = ChunkFlowMatchingHead(cfg).eval()
    B, T = 3, 33
    z = torch.randn(B, T, 16)
    ids = build_explicit_chunk_ids(T, C, z.device, first_chunk_frames=3)
    # Row 0: short prefix (3 <= W), Row 1: long prefix (27 > W), Row 2: non-rollout clean prefix (15)
    history = torch.zeros(B, T, dtype=torch.bool)
    history[0, :3] = True
    history[1, :27] = True
    history[2, :15] = True
    rollout = torch.tensor([True, True, False])
    batch = {
        "cond_tokens": torch.randn(B, 4, 16),
        "cond_mask": torch.ones(B, 4, dtype=torch.bool),
        "caption_valid": torch.ones(B, dtype=torch.bool),
        "duration_frames": torch.tensor([15.0, 33.0, 21.0]),
        "bone_mask": torch.full((B, T), wire.BONE_MASK, dtype=torch.int64),
        "face_mask": torch.full((B, T), wire.FACE_MASK, dtype=torch.int64),
    }

    calls = []
    orig_sample = head.sample_chunk_cached

    def tracked_sample(*args, **kwargs):
        calls.append((args[0].shape[0], args[1], kwargs.get("commit_to_cache")))
        return orig_sample(*args, **kwargs)

    monkeypatch.setattr(head, "sample_chunk_cached", tracked_sample)
    committed, replace_mask = _committed_inputs(head, vae, batch, z, ids, history, rollout)

    assert torch.isfinite(committed).all()
    # Window-bounded: W=12, C=6 => at most 2 batched calls (B_r=2), NOT 5+ serial calls!
    assert len(calls) == 2 and all(b_sz == 2 for b_sz, _, _ in calls)
    assert calls[-1][2] is False  # final chunk skips redundant cache commit
    # Non-rollout row 2 and all suffix frames stay identical to z
    torch.testing.assert_close(committed[2], z[2])
    torch.testing.assert_close(committed[0, 3:], z[0, 3:])
    torch.testing.assert_close(committed[1, 27:], z[1, 27:])
    # Pre-window frames of row 1 (0..14) remain clean GT; visible window [15..26] was rolled out
    torch.testing.assert_close(committed[1, :15], z[1, :15])
    assert not torch.allclose(committed[1, 15:27], z[1, 15:27])
    assert replace_mask.shape == z.shape
