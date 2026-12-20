"""Unit & integration tests for Pillar A Native Qwen3.5-4B + r30m17 OpenDeaf Motion CFM upgrades."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile
from uuid import UUID

import pytest
import torch
from opendeaf_pose import motion_v3 as wire
from safetensors.torch import load_file, save_file

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if _SCRIPTS_DIR.exists() and str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import distill_shortcut_cfm as distill
import pillar_a_status_prelabel as prelabel

from opendeaf_motion.dataset import compress_zstd

from opendeaf_motion import (
    CFMConfig,
    ChunkFlowMatchingHead,
    MotionVAEConfig,
    OD3MShardDataset,
    build_embedding_cache,
    build_explicit_chunk_ids,
    collate_od3m_batch,
    make_derangement_pair_indices,
)
from opendeaf_motion._pipeline import CFG_SCALES, load_cfm, optimizer_schedule
from opendeaf_motion.cache_embeddings import CaptionEncoder, EmbeddingCache
from opendeaf_motion.cfm import (
    DISCOURSE_LOCUS_SLOTS,
    DISCOURSE_RELATIONS,
    DiTLoRALinear,
    HKSL_NMM_CONTROL_TAGS,
    HKSL_NMM_FLAG_NAMES,
    PILLAR_A_CONTROLS,
    STATUS_CONTROL_TAGS,
    STATUS_TAGS,
    attach_dit_lora,
    encode_status_discourse_vector,
    has_dit_lora,
    init_discourse_zero,
    merge_dit_lora,
)
from opendeaf_motion.train_cfm import (
    apply_ridge_cond_proj_warm_start,
    configure_stage_freeze_mode,
    train_cfm,
)
from opendeaf_motion.train_vae import train_vae


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _build_fixture_shard(path: Path) -> Path:
    captions = [
        ("阿俊已經洗咗啲碗。", "train"),
        ("阿俊冇洗啲碗。", "train"),
        ("阿俊仲未洗啲碗。", "train"),
        ("阿俊唔准洗啲碗。", "train"),
        ("阿俊有冇洗啲碗呀？", "val"),
        ("阿俊唔使洗啲碗。", "val"),
    ]
    with tarfile.open(path, "w") as tar:
        for i, (text, split) in enumerate(captions):
            length = 6 + (i % 3)
            frames = []
            for j in range(length):
                angle = 0.08 * (i + j)
                rot = (math.cos(angle), math.sin(angle), 0.0, -math.sin(angle), math.cos(angle), 0.0)
                frames.append(
                    wire.MotionFrame(
                        (0.05 * i, j / 100.0, 0.0),
                        (rot,) * 55,
                        (j / float(length),) * 52,
                        0xFF01,
                        wire.BONE_MASK,
                        wire.FACE_MASK,
                    )
                )
            clip_id = f"clip_{i}"
            meta = dict(
                clip_id=clip_id,
                num_frames=length,
                sign_language="hksl",
                split=split,
                release_track="research",
                text_yue=text,
                text_zh_hant=text,
                has_3d=True,
                signer_id=f"s{i}",
                source_dataset="pillar_a_fixture",
                source_broadcast_id=f"day{i}",
            )
            chunk = wire.MotionChunk(UUID(int=100 + i), 0, 0, True, tuple(frames))
            payload = compress_zstd(wire.pack_chunk(chunk))
            for name, content in ((f"{clip_id}.od3m.zst", payload), (f"{clip_id}.json", json.dumps(meta).encode())):
                info = tarfile.TarInfo(name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return path


# ---------------------------------------------------------------------------
# (a) DiTLoRALinear attach + forward diff + merge_and_unload exact parity & 177/181 keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_shortcut,expected_tensors", [(False, 177), (True, 181)])
def test_dit_lora_attach_forward_diff_merge_parity_and_exact_schema(use_shortcut: bool, expected_tensors: int) -> None:
    torch.manual_seed(11)
    cfg = CFMConfig(
        cond_dim=2560,
        pair_embedding_dim=2560,
        use_shortcut_step_embed=use_shortcut,
    )
    model = ChunkFlowMatchingHead(cfg).eval()
    base_keys = list(model.state_dict().keys())
    assert len(base_keys) == expected_tensors
    assert not has_dit_lora(model)

    x_t = torch.randn(2, 6, cfg.latent_dim)
    t = torch.tensor([0.25, 0.75])
    cond = torch.randn(2, 4, cfg.cond_dim)
    dur = torch.tensor([6.0, 6.0])
    step_h = torch.tensor([0.25, 0.25]) if use_shortcut else None

    with torch.no_grad():
        base_out = model(x_t, t, cond, dur, step_size=step_h)

    attach_dit_lora(model, rank=16, alpha=32.0)
    assert has_dit_lora(model)

    # Verify exact target set (5 modules per block x 8 blocks = 40 DiTLoRALinear layers, 1,212,416 params)
    lora_modules = [m for m in model.modules() if isinstance(m, DiTLoRALinear)]
    assert len(lora_modules) == cfg.num_layers * 5
    lora_params = sum(p.numel() for n, p in model.named_parameters() if n.endswith((".lora_A", ".lora_B")))
    assert lora_params == 1_212_416
    assert all(m.scale == pytest.approx(2.0) and m.bias is not None for m in lora_modules)

    # At init (lora_B == 0), forward output must match base identically (0.0 drift)
    with torch.no_grad():
        init_lora_out = model(x_t, t, cond, dur, step_size=step_h)
    torch.testing.assert_close(init_lora_out, base_out, atol=1e-6, rtol=0.0)

    # Perturb lora_B -> forward must diverge cleanly from base
    with torch.no_grad():
        for m in lora_modules:
            m.lora_B.normal_(mean=0.0, std=0.05)
        adapted_out = model(x_t, t, cond, dur, step_size=step_h)
    assert (adapted_out - base_out).abs().max().item() > 1e-2

    # Non-mutating clone merge preserves live training LoRA while producing exact 177/181-tensor export
    merged_clone = merge_dit_lora(model, inplace=False).eval()
    assert has_dit_lora(model)
    assert not has_dit_lora(merged_clone)
    assert list(merged_clone.state_dict().keys()) == base_keys
    assert len(merged_clone.state_dict()) == expected_tensors

    with torch.no_grad():
        merged_clone_out = merged_clone(x_t, t, cond, dur, step_size=step_h)
    torch.testing.assert_close(merged_clone_out, adapted_out, atol=1e-5, rtol=1e-5)

    # In-place merge also yields exact parity and clean reload into plain ChunkFlowMatchingHead
    merge_dit_lora(model, inplace=True)
    assert not has_dit_lora(model)
    assert list(model.state_dict().keys()) == base_keys
    reloaded = ChunkFlowMatchingHead(cfg).eval()
    reloaded.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        reloaded_out = reloaded(x_t, t, cond, dur, step_size=step_h)
    torch.testing.assert_close(reloaded_out, adapted_out, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# (b) init_discourse_zero exact 0.0 forward delta at init and nonzero gradient flow
# ---------------------------------------------------------------------------


def test_init_discourse_zero_exact_zero_delta_and_nonzero_grad_flow() -> None:
    torch.manual_seed(23)
    cfg = CFMConfig.small()
    cfg.discourse_dim = 128
    model = ChunkFlowMatchingHead(cfg).train()
    # Simulate a warm-started Phase 3 checkpoint with nonzero trained AdaLN modulation weights
    with torch.no_grad():
        for blk in model.blocks:
            blk.adaLN_modulation[1].weight.normal_(0.0, 0.05)
        model.final_adaLN[1].weight.normal_(0.0, 0.05)

    B, T = 2, 6
    x_t = torch.randn(B, T, cfg.latent_dim)
    t = torch.tensor([0.3, 0.7])
    cond = torch.randn(B, 4, cfg.cond_dim)
    dur = torch.tensor([6.0, 6.0])
    disc = torch.stack([
        encode_status_discourse_vector("NEGATED", nmm_flags=["hksl_neg_backward_tilt"], actor_locus="SIGNER"),
        encode_status_discourse_vector("NOT_YET", nmm_flags=["hksl_neg_backward_tilt"], actor_locus="LOC_L", relation="CONTRAST"),
    ])

    # Before init_discourse_zero, random discourse_proj shifts velocity output
    with torch.no_grad():
        pre_none = model(x_t, t, cond, dur, discourse_state=None)
        pre_disc = model(x_t, t, cond, dur, discourse_state=disc)
    assert (pre_disc - pre_none).abs().max().item() > 1e-4

    # After init_discourse_zero, exact 0.0 forward delta at step 0 on BOTH velocity & duration
    init_discourse_zero(model)
    assert model.discourse_proj[2].weight.abs().max().item() == 0.0

    out_none = model(x_t, t, cond, dur, discourse_state=None)
    out_disc = model(x_t, t, cond, dur, discourse_state=disc)
    assert (out_disc - out_none).abs().max().item() == 0.0

    dur_none = model.predict_duration(cond, discourse_state=None).mean_frames
    dur_disc = model.predict_duration(cond, discourse_state=disc).mean_frames
    assert (dur_disc - dur_none).abs().max().item() == 0.0

    # Nonzero gradient flows into discourse_proj[2].weight directly through the DiT velocity head at step 0
    model.zero_grad(set_to_none=True)
    loss = (out_disc ** 2).mean()
    loss.backward()
    grad = model.discourse_proj[2].weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad.abs().max().item() > 0.0

    # After 1 update step, nonzero discourse_state shifts DiT velocity while all-zero dropped state still matches None
    with torch.no_grad():
        model.discourse_proj[2].weight.sub_(0.5 * grad)
        out_after_none = model(x_t, t, cond, dur, discourse_state=None)
        out_after_disc = model(x_t, t, cond, dur, discourse_state=disc)
        out_after_zero = model(x_t, t, cond, dur, discourse_state=torch.zeros_like(disc))
    assert (out_after_disc - out_after_none).abs().max().item() > 1e-6
    assert (out_after_zero - out_after_none).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# (c) encode_status_discourse_vector shapes, slot layout & bounds
# ---------------------------------------------------------------------------


def test_encode_status_discourse_vector_shapes_slots_and_bounds() -> None:
    assert STATUS_TAGS == ("ASSERTED", "NEGATED", "NOT_YET", "PROHIBITED", "UNSPECIFIED", "NOT_REQUIRED")
    assert len(STATUS_CONTROL_TAGS) == 6
    assert len(HKSL_NMM_CONTROL_TAGS) == 5
    assert len(PILLAR_A_CONTROLS) == 11
    assert PILLAR_A_CONTROLS == STATUS_CONTROL_TAGS + HKSL_NMM_CONTROL_TAGS
    assert len(DISCOURSE_LOCUS_SLOTS) == 7
    assert len(DISCOURSE_RELATIONS) == 8

    probs = [0.05, 0.10, 0.70, 0.05, 0.05, 0.05]
    vec = encode_status_discourse_vector(
        status="NOT_YET",
        status_probs=probs,
        nmm_flags=["hksl_neg_backward_tilt", "[HKSL_TOPIC_BROW_RAISE]"],
        actor_locus="LOC_L",
        recipient_locus="ADDRESSEE",
        role_shift_locus="LOC_R",
        relation="CONTRAST",
    )
    assert vec.shape == (128,)
    assert vec.dtype == torch.float32
    assert torch.isfinite(vec).all()
    assert vec.min().item() >= 0.0 and vec.max().item() <= 1.0

    # Slots 0:6 hard status one-hot (NOT_YET == 2)
    assert vec[0:6].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    # Slots 6:12 soft probabilities
    torch.testing.assert_close(vec[6:12], torch.tensor(probs, dtype=torch.float32))
    # Slots 12:17 NMM flags (indices 3=neg_backward_tilt and 4=topic_brow_raise)
    assert vec[12:17].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    # Slots 17:38 actor(17:24), recipient(24:31), role_shift(31:38)
    assert vec[17 + DISCOURSE_LOCUS_SLOTS.index("LOC_L")].item() == 1.0
    assert vec[17:24].sum().item() == 1.0
    assert vec[24 + DISCOURSE_LOCUS_SLOTS.index("ADDRESSEE")].item() == 1.0
    assert vec[24:31].sum().item() == 1.0
    assert vec[31 + DISCOURSE_LOCUS_SLOTS.index("LOC_R")].item() == 1.0
    assert vec[31:38].sum().item() == 1.0
    # Slots 38:46 relation one-hot (CONTRAST == 1)
    assert vec[38 + DISCOURSE_RELATIONS.index("CONTRAST")].item() == 1.0
    assert vec[38:46].sum().item() == 1.0
    # Slots 46:128 reserved zeros
    assert vec[46:128].abs().max().item() == 0.0

    # Numeric NMM list & mapping forms also work
    vec_num = encode_status_discourse_vector(
        status=1,
        nmm_flags=[0.2, 0.0, 0.5, 1.0, 0.0],
    )
    assert vec_num[0:6].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert vec_num[6:12].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    torch.testing.assert_close(vec_num[12:17], torch.tensor([0.2, 0.0, 0.5, 1.0, 0.0]))

    with pytest.raises(ValueError):
        encode_status_discourse_vector("BOGUS_STATUS")
    with pytest.raises(ValueError):
        encode_status_discourse_vector("ASSERTED", actor_locus="BOGUS_LOCUS")
    with pytest.raises(ValueError):
        encode_status_discourse_vector("ASSERTED", relation="BOGUS_REL")


# ---------------------------------------------------------------------------
# (d) Algebraic cond_proj ridge warm-start mathematical equivalence
# ---------------------------------------------------------------------------


def _fit_closed_form_ridge_map(
    x: torch.Tensor,
    y: torch.Tensor,
    proj: torch.Tensor,
    *,
    ridge_lambda: float = 0.03,
) -> dict[str, torch.Tensor]:
    """Closed-form multi-output ridge regression map matching Stage A0 warm-start schema."""
    xf = x.float()
    yf = y.float()
    xmean = xf.mean(0)
    iscale = xf.std(0, correction=0).clamp_min(1e-4).reciprocal()
    ymean = yf.mean(0)
    z = (xf - xmean) * iscale
    out = yf - ymean
    gram = (z.T @ z + (z.T @ z).T) * 0.5
    gram.diagonal().add_(ridge_lambda * len(z))
    linear = torch.cholesky_solve((z.T @ out).double(), torch.linalg.cholesky(gram.double())).float()
    right_inverse = torch.linalg.solve(proj.double() @ proj.double().T, proj.double()).float()
    return {
        "xmean": xmean.contiguous(),
        "iscale": iscale.contiguous(),
        "ymean": ymean.contiguous(),
        "linear": linear.contiguous(),
        "right_inverse": right_inverse.contiguous(),
    }


def test_algebraic_cond_proj_ridge_warm_start_equivalence(tmp_path: Path) -> None:
    torch.manual_seed(37)
    d_in, d_out = 32, 16
    cfg = CFMConfig(cond_dim=d_in, d_model=d_out, d_ff=32, n_heads=2, num_layers=1, pair_embedding_dim=d_in)
    old_model = ChunkFlowMatchingHead(cfg).eval()
    new_model = copy.deepcopy(old_model).eval()

    # Synthetic Stage A0 student/teacher caches -> closed-form ridge map
    n_toks = 40
    h_old = torch.randn(n_toks, d_in)
    w_old = old_model.cond_proj.weight.detach().float()
    y_teacher = torch.nn.functional.linear(h_old, w_old)  # [N, d_out]
    x_student = torch.randn(n_toks, d_in)

    map_path = tmp_path / "r30m17_map.safetensors"
    ridge_state = _fit_closed_form_ridge_map(x_student[:30], y_teacher[:30], w_old)
    save_file(ridge_state, str(map_path))

    old_pair_w = new_model.pair_projection.weight.detach().clone()
    apply_ridge_cond_proj_warm_start(new_model, map_path, reset_pair_projection=True)
    # pair_projection must be re-initialized for the new text embedding space
    assert not torch.equal(new_model.pair_projection.weight, old_pair_w)

    # Exact mathematical equivalence:
    #   new_model.cond_proj(x) == old_model.cond_proj((ymean + ((x - xmean) * iscale) @ linear) @ right_inverse)
    state = load_file(str(map_path), device="cpu")
    x_query = torch.randn(10, d_in)
    with torch.no_grad():
        direct = new_model.cond_proj(x_query)
        pred_y = state["ymean"] + ((x_query.float() - state["xmean"]) * state["iscale"]) @ state["linear"]
        lifted = pred_y @ state["right_inverse"]
        via_old_proj = old_model.cond_proj(lifted)
    torch.testing.assert_close(direct, via_old_proj, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# (e) OD3MShardDataset status_cache collation & backward compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage_dtype", ["float16", "float32"])
def test_dataset_status_cache_collation_and_backward_compat(tmp_path: Path, storage_dtype: str) -> None:
    shard = _build_fixture_shard(tmp_path / "fixture.tar")
    emb_cache = tmp_path / "emb.sqlite"
    build_embedding_cache(shard, emb_cache, backend="hashed_test", cond_dim=16, batch_size=3)

    # Backward compatibility when status_cache_path is None
    ds_plain = OD3MShardDataset(shard, split="train", embedding_cache_path=emb_cache)
    s0_plain = ds_plain[0]
    assert "discourse_state" not in s0_plain and "status_label" not in s0_plain
    batch_plain = collate_od3m_batch([ds_plain[0], ds_plain[1]])
    assert "discourse_state" not in batch_plain and "status_label" not in batch_plain

    # Populate status cache for 3 of 4 train clips (leaving clip_3 absent to verify zero-fallback)
    status_db = tmp_path / f"status_{storage_dtype}.sqlite"
    rows = []
    expected_vecs = {}
    for i, tag in enumerate(("ASSERTED", "NEGATED", "NOT_YET")):
        cid = f"clip_{i}"
        feats = prelabel.extract_deterministic_discourse_features(ds_plain.records[i].text, tag)
        vec = encode_status_discourse_vector(
            status=tag,
            nmm_flags=feats["nmm_flags"],
            actor_locus=feats["actor_locus"],
            recipient_locus=feats["recipient_locus"],
            role_shift_locus=feats["role_shift_locus"],
            relation=feats["relation"],
        )
        expected_vecs[cid] = vec
        rows.append({
            "clip_id": cid,
            "discourse_state": vec,
            "status_label": STATUS_TAGS.index(tag),
            "control_tags": feats["control_tags"],
        })
    prelabel.write_status_cache(status_db, rows, metadata={"source": "unit_test"}, dtype=storage_dtype)

    ds_status = OD3MShardDataset(shard, split="train", embedding_cache_path=emb_cache, status_cache_path=status_db)
    samples = [ds_status[i] for i in range(4)]
    assert samples[1]["status_label"] == STATUS_TAGS.index("NEGATED")
    assert "[STATUS_NEGATED]" in samples[1]["nmm_tags"]
    assert "[HKSL_NEG_BACKWARD_TILT]" in samples[1]["nmm_tags"]
    assert samples[2]["status_label"] == STATUS_TAGS.index("NOT_YET")
    assert "[STATUS_NOT_YET]" in samples[2]["nmm_tags"]
    # Missing clip falls back gracefully to zeros and -1
    assert samples[3]["status_label"] == -1
    assert samples[3]["discourse_state"].abs().max().item() == 0.0

    batch = collate_od3m_batch(samples)
    assert batch["discourse_state"].shape == (4, 128)
    assert batch["discourse_state"].dtype == torch.float32
    assert batch["status_label"].tolist() == [0, 1, 2, -1]
    tol = 1e-3 if storage_dtype == "float16" else 1e-6
    for i in range(3):
        torch.testing.assert_close(batch["discourse_state"][i], expected_vecs[f"clip_{i}"], atol=tol, rtol=0.0)


# ---------------------------------------------------------------------------
# (f) Status-aware derangement pairing NEGATED <-> NOT_YET
# ---------------------------------------------------------------------------


def test_status_aware_derangement_prioritizes_negated_not_yet() -> None:
    gen = torch.Generator().manual_seed(99)

    # Batch containing NEGATED(1), NOT_YET(2), ASSERTED(0), ASSERTED(0)
    labels = [0, 1, 2, 0]
    texts = ["食咗飯", "冇食飯", "仲未食飯", "已經去咗"]
    idx = make_derangement_pair_indices(4, texts, gen, status_labels=labels)
    assert sorted(idx.tolist()) == [0, 1, 2, 3]
    assert all(i != j for i, j in enumerate(idx.tolist()))
    assert idx[1].item() == 2 and idx[2].item() == 1  # Exact NEGATED <-> NOT_YET pairing!

    # All 6 statuses present: NEGATED(1)<->NOT_YET(2) and PROHIBITED(3)<->NOT_REQUIRED(5) paired
    labels6 = [0, 1, 2, 3, 4, 5]
    idx6 = make_derangement_pair_indices(6, [f"t{i}" for i in range(6)], gen, status_labels=labels6)
    assert sorted(idx6.tolist()) == list(range(6))
    assert all(i != j for i, j in enumerate(idx6.tolist()))
    assert idx6[1].item() == 2 and idx6[2].item() == 1
    assert idx6[3].item() == 5 and idx6[5].item() == 3

    # Odd batch size [NEGATED(1), NOT_YET(2), ASSERTED(0)]: valid 3-cycle with zero fixed points
    idx3 = make_derangement_pair_indices(3, ["a", "b", "c"], gen, status_labels=[1, 2, 0])
    assert sorted(idx3.tolist()) == [0, 1, 2]
    assert all(i != j for i, j in enumerate(idx3.tolist()))
    assert idx3[0].item() == 1  # NEGATED -> NOT_YET preserved!

    # All identical labels falls back cleanly to valid caption derangement
    idx_same = make_derangement_pair_indices(4, ["x", "x", "y", "y"], gen, status_labels=[0, 0, 0, 0])
    assert sorted(idx_same.tolist()) == [0, 1, 2, 3]
    assert all(i != j for i, j in enumerate(idx_same.tolist()))
    assert all(["x", "x", "y", "y"][i] != ["x", "x", "y", "y"][j] for i, j in enumerate(idx_same.tolist()))


# ---------------------------------------------------------------------------
# (g) Frozen duration_predictor in Shortcut distill + discourse_state forwarding
# ---------------------------------------------------------------------------


def test_shortcut_distill_freezes_duration_predictor_and_forwards_discourse(monkeypatch) -> None:
    torch.manual_seed(77)
    cfg = CFMConfig(
        mode="euclidean_fk",
        latent_dim=112,
        cond_dim=16,
        discourse_dim=128,
        d_model=32,
        d_ff=64,
        n_heads=2,
        num_layers=2,
        chunk_size=6,
        first_chunk_frames=3,
    )
    teacher = ChunkFlowMatchingHead(cfg).eval()
    teacher.requires_grad_(False)

    s_cfg = copy.deepcopy(cfg)
    s_cfg.use_shortcut_step_embed = True
    s_cfg.shortcut_distilled_cfg = True
    s_cfg.shortcut_default_steps = 4
    student = ChunkFlowMatchingHead(s_cfg).train()
    student.load_state_dict(teacher.state_dict(), strict=False)
    trainable = distill.freeze_student_duration_predictor(student)
    assert all(not p.requires_grad for p in student.duration_predictor.parameters())
    assert len(trainable) < len(list(student.parameters()))

    ema_student = copy.deepcopy(student).eval()
    ema_student.requires_grad_(False)

    dur_before = {k: v.detach().clone() for k, v in student.duration_predictor.state_dict().items()}
    ema_dur_before = {k: v.detach().clone() for k, v in ema_student.duration_predictor.state_dict().items()}
    step_mlp_before = student.step_size_mlp[2].weight.detach().clone()

    # Use aggressive weight_decay=0.1 to prove zero weight-decay drift on frozen duration_predictor!
    optimizer, scheduler = optimizer_schedule(trainable, lr=5e-3, weight_decay=0.1, steps=5, warmup_steps=1)

    B, T = 2, 9
    cond = torch.randn(B, 4, 16)
    cmask = torch.ones(B, 4, dtype=torch.bool)
    pad = torch.ones(B, T, dtype=torch.bool)
    dur = torch.tensor([9.0, 9.0])
    chunk_ids = build_explicit_chunk_ids(T, 6, torch.device("cpu"), first_chunk_frames=3)
    cfg_scales_vec = teacher._guidance_scales(torch.empty((1, 1, 1)), CFG_SCALES, None)
    disc = torch.stack([
        encode_status_discourse_vector("NEGATED"),
        encode_status_discourse_vector("NOT_YET"),
    ])

    seen_disc: list[tuple[str, torch.Tensor | None]] = []

    def _spy(name: str, mod: ChunkFlowMatchingHead) -> None:
        orig = mod.forward

        def _wrapped(*a, **kw):
            seen_disc.append((name, kw.get("discourse_state")))
            return orig(*a, **kw)

        monkeypatch.setattr(mod, "forward", _wrapped)

    _spy("teacher", teacher)
    _spy("student", student)
    _spy("ema", ema_student)

    gen = torch.Generator().manual_seed(13)
    for _ in range(5):
        z0 = torch.randn(B, T, 112, generator=gen)
        z1 = torch.randn(B, T, 112, generator=gen)
        t_rand = torch.rand((B,), generator=gen).clamp(0.1, 0.9)
        losses = distill.compute_distillation_step_losses(
            student=student,
            ema_student=ema_student,
            teacher=teacher,
            z0=z0,
            z1=z1,
            t_rand=t_rand,
            cond=cond,
            cmask=cmask,
            pad=pad,
            dur=dur,
            chunk_ids=chunk_ids,
            cfg_scales_vec=cfg_scales_vec,
            valid_mask=torch.ones(B, T, 112),
            anchor_mask=None,
            discourse_state=disc,
            supported_controls=PILLAR_A_CONTROLS,
            bootstrap_steps=(0.25, 0.5),
            generator=gen,
        )
        grad_norm, skip_reason = distill.apply_guarded_distill_step(
            losses["total"], student, ema_student, optimizer, scheduler, ema_decay=0.95
        )
        assert skip_reason is None and grad_norm is not None

    # Every teacher/student/ema call received the exact discourse_state tensor
    assert len(seen_disc) == 5 * 6
    assert all(d is disc for _, d in seen_disc)

    # Exact 0.000000 drift in student & ema_student duration_predictor despite weight_decay=0.1!
    for k, v0 in dur_before.items():
        assert torch.equal(student.duration_predictor.state_dict()[k], v0), f"student duration drift in {k}"
        assert torch.equal(ema_student.duration_predictor.state_dict()[k], ema_dur_before[k]), f"ema duration drift in {k}"
    # Meanwhile trainable student weights DID update
    assert not torch.equal(student.step_size_mlp[2].weight, step_mlp_before)


# ---------------------------------------------------------------------------
# (h) Qwen3.5-4B VL + od7_lora FP32 Adapt MLP LoRA + merge + strip_visual + metadata
# ---------------------------------------------------------------------------


def test_qwen35_vl_caption_encoder_lora_merge_strip_visual_and_metadata(tmp_path: Path, monkeypatch) -> None:
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip("Qwen3_5ForConditionalGeneration unavailable in transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    ckpt = tmp_path / "qwen35_tiny"
    vocab = {
        tok: i
        for i, tok in enumerate([
            "[UNK]", "[PAD]", "[EOS]", "A", "B", "C", "D", "E", "F",
            "[LANG=hksl]", "阿俊已經洗咗啲碗。", "阿俊冇洗啲碗。", "阿俊仲未洗啲碗。",
            "阿俊唔准洗啲碗。", "阿俊有冇洗啲碗呀？", "阿俊唔使洗啲碗。",
        ])
    }
    tok_obj = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok_obj.pre_tokenizer = Whitespace()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok_obj, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    )
    tok.save_pretrained(ckpt)

    hidden, inter, layers, rank = 16, 32, 2, 4
    tcfg = transformers.Qwen3_5TextConfig(
        vocab_size=len(vocab),
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
    )
    vcfg = transformers.Qwen3_5VisionConfig(
        depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=hidden
    )
    cfg = transformers.Qwen3_5Config(text_config=tcfg, vision_config=vcfg)
    transformers.Qwen3_5ForConditionalGeneration(cfg).save_pretrained(ckpt)

    # Create synthetic od7_lora adapter.safetensors + fit.json
    lora_dir = tmp_path / "r30m17"
    lora_dir.mkdir()
    torch.manual_seed(55)
    adapter_tensors = {}
    for i in range(layers):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            in_f = inter if proj == "down_proj" else hidden
            out_f = hidden if proj == "down_proj" else inter
            adapter_tensors[f"layers.{i}.mlp.{proj}.A"] = torch.randn(rank, in_f, dtype=torch.float32) * 0.2
            adapter_tensors[f"layers.{i}.mlp.{proj}.B"] = torch.randn(out_f, rank, dtype=torch.float32) * 0.2
    adapter_file = lora_dir / "adapter.safetensors"
    save_file(adapter_tensors, str(adapter_file))
    expected_sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    (lora_dir / "fit.json").write_text(json.dumps({"rank": rank, "scale": 2.0, "checkpoint": expected_sha}))

    enc_base = CaptionEncoder(
        ckpt, "hf", max_text_len=32, device="cpu", dtype="float32", local_files_only=True,
        backbone_type="auto", strip_visual=True,
    )
    assert enc_base.backbone_type == "qwen3_5_vl"
    assert enc_base.num_hidden_layers == layers
    assert enc_base.cond_dim == hidden
    assert not hasattr(enc_base.model, "visual")

    enc_unmerged = CaptionEncoder(
        ckpt, "hf", max_text_len=32, device="cpu", dtype="float32", local_files_only=True,
        backbone_type="qwen3_5_vl", lora_adapter_dir=lora_dir, merge_lora=False, strip_visual=True,
    )
    enc_merged = CaptionEncoder(
        ckpt, "hf", max_text_len=32, device="cpu", dtype="float32", local_files_only=True,
        backbone_type="qwen3_5_vl", lora_adapter_dir=lora_dir, merge_lora=True, strip_visual=True,
    )
    assert enc_unmerged.lora_sha256 == expected_sha
    assert enc_merged.lora_sha256 == expected_sha

    (t_base, _), = enc_base.encode(["[LANG=hksl] 阿俊仲未洗啲碗。"])
    (t_unm, p_unm), = enc_unmerged.encode(["[LANG=hksl] 阿俊仲未洗啲碗。"])
    (t_mrg, p_mrg), = enc_merged.encode(["[LANG=hksl] 阿俊仲未洗啲碗。"])
    assert (t_unm - t_base).abs().max().item() > 1e-3
    torch.testing.assert_close(t_mrg, t_unm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p_mrg, p_unm, atol=1e-5, rtol=1e-5)

    # Verify SQLite metadata & text_encoder.json persistence
    shard = _build_fixture_shard(tmp_path / "q35_fixture.tar")
    cache_path = tmp_path / "q35_cache.sqlite"
    te_json = tmp_path / "text_encoder.json"
    meta = build_embedding_cache(
        shard, cache_path, model_name_or_path=ckpt, backend="hf", device="cpu", dtype="float32",
        batch_size=2, local_files_only=True, backbone_type="qwen3_5_vl", lora_adapter_dir=lora_dir,
        merge_lora=True, strip_visual=True, text_encoder_json_path=te_json,
    )
    assert meta["backbone_type"] == "qwen3_5_vl"
    assert meta["lora_sha256"] == expected_sha
    assert meta["num_hidden_layers"] == layers
    assert meta["lora_adapter_dir"] == str(lora_dir)
    ec = EmbeddingCache(cache_path)
    assert ec.metadata["backbone_type"] == "qwen3_5_vl"
    assert ec.metadata["lora_sha256"] == expected_sha
    assert ec.metadata["num_hidden_layers"] == layers
    ec.close()
    te_loaded = json.loads(te_json.read_text(encoding="utf-8"))
    assert te_loaded["backbone_type"] == "qwen3_5_vl"
    assert te_loaded["lora_sha256"] == expected_sha

    # Verify pillar_a_status_prelabel batched 6-way scoring runs cleanly on tiny Qwen3.5 + LoRA
    enc_s, lm_head_w, _ = prelabel._load_vision_stripped_scorer(
        ckpt, backbone_type="qwen3_5_vl", lora_adapter_dir=lora_dir, merge_lora=True,
        device="cpu", dtype="float32", local_files_only=True,
    )
    scored = prelabel.score_status_items(
        enc_s.model, enc_s.tokenizer, lm_head_w,
        [("阿俊仲未洗啲碗。", "洗啲碗"), ("阿俊冇洗啲碗。", "洗啲碗")],
        batch_size=2, num_rotations=2, device="cpu",
    )
    assert len(scored) == 2
    for lbl, probs in scored:
        assert 0 <= lbl < 6
        assert len(probs) == 6 and sum(probs) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# (i) End-to-end train_cfm Pillar A stages: cond_warmup & dit_lora (merged export!)
# ---------------------------------------------------------------------------


def test_train_cfm_pillar_a_cond_warmup_and_dit_lora_merged_checkpoint(tmp_path: Path) -> None:
    shard = _build_fixture_shard(tmp_path / "train.tar")
    emb_cache = tmp_path / "emb.sqlite"
    build_embedding_cache(shard, emb_cache, backend="hashed_test", cond_dim=16, batch_size=3)

    # Train tiny Stage 1 VAE
    vae_dir = tmp_path / "vae"
    vae_cfg = MotionVAEConfig(
        d_model=16, d_ff=32, n_heads=2, num_enc_layers=1, num_dec_layers=1,
        body_latent_dim=4, lh_latent_dim=4, rh_latent_dim=4, face_latent_dim=4,
    )
    train_vae(shard, vae_dir, config=vae_cfg, steps=2, window_frames=8, batch_size=2, device="cpu",
              eval_every=2, warmup_steps=1, kl_warmup_steps=1)

    # Train base CFM checkpoint (for warm-start)
    base_cfm_dir = tmp_path / "cfm_base"
    base_cfg = CFMConfig(
        d_model=16, d_ff=32, n_heads=2, num_layers=2, discourse_dim=128,
        min_duration_frames=2, max_duration_frames=16, caption_dropout_prob=0.0,
    )
    train_cfm(
        shard, base_cfm_dir, vae_dir=vae_dir / "best", embedding_cache_path=emb_cache,
        config=base_cfg, steps=2, max_frames=10, batch_size=2, device="cpu",
        warmup_steps=1, eval_every=2, sample_steps=2, pair_weight=0.1,
    )
    base_state = load_file(str(base_cfm_dir / "best" / "model.safetensors"))

    # Create synthetic ridge map compatible with cond_dim=16 -> d_model=16
    map_path = tmp_path / "ridge_map.safetensors"
    save_file(
        {
            "xmean": torch.zeros(16),
            "iscale": torch.ones(16),
            "ymean": torch.zeros(16),
            "linear": torch.eye(16),
        },
        str(map_path),
    )

    # Stage A1a: cond_warmup (backbone frozen, cond_proj + cross + duration + pair trained)
    a1a_dir = tmp_path / "cfm_a1a"
    train_cfm(
        shard, a1a_dir, vae_dir=vae_dir / "best", embedding_cache_path=emb_cache,
        init_cfm_dir=base_cfm_dir / "best", init_cond_proj_ridge=map_path,
        stage_freeze_mode="cond_warmup", lr_cond=1e-3, steps=2, max_frames=10,
        batch_size=2, device="cpu", warmup_steps=1, eval_every=2, sample_steps=2, pair_weight=0.1,
    )
    a1a_state = load_file(str(a1a_dir / "best" / "model.safetensors"))
    # Base DiT self-attention & FFN stayed bit-for-bit frozen in cond_warmup!
    assert torch.equal(a1a_state["blocks.0.self_qkv.weight"], base_state["blocks.0.self_qkv.weight"])
    assert torch.equal(a1a_state["blocks.0.fc1.weight"], base_state["blocks.0.fc1.weight"])
    assert not torch.equal(a1a_state["cond_proj.weight"], base_state["cond_proj.weight"])

    # Build status cache for all 6 clips
    status_db = tmp_path / "status.sqlite"
    status_rows = []
    for i, tag in enumerate(STATUS_TAGS):
        vec = encode_status_discourse_vector(status=tag, nmm_flags=["hksl_neg_backward_tilt"] if i in (1, 2, 3, 5) else [])
        ctags = [f"[STATUS_{tag}]"] + (["[HKSL_NEG_BACKWARD_TILT]"] if i in (1, 2, 3, 5) else [])
        status_rows.append({"clip_id": f"clip_{i}", "discourse_state": vec, "status_label": i, "control_tags": ctags})
    prelabel.write_status_cache(status_db, status_rows, metadata={"source": "a1b_test"}, dtype="float16")

    # Stage A1b: dit_lora + 128D discourse_state + PILLAR_A_CONTROLS + status contrastive pairs + face_head_loss_scale
    a1b_dir = tmp_path / "cfm_a1b"
    metrics = train_cfm(
        shard, a1b_dir, vae_dir=vae_dir / "best", embedding_cache_path=emb_cache,
        init_cfm_dir=a1a_dir / "best", stage_freeze_mode="dit_lora", dit_lora_rank=4,
        lr_cond=1e-3, lr_backbone=5e-4, status_cache_path=status_db,
        discourse_dropout_prob=0.20, status_contrastive_pairs=True,
        face_head_loss_scale=2.0, supported_controls=["pillar_a"],
        steps=2, max_frames=10, batch_size=2, device="cpu",
        warmup_steps=1, eval_every=2, sample_steps=2, pair_weight=0.1,
    )
    assert math.isfinite(metrics["val_fm_loss"])

    # Saved best & latest checkpoints must be merged drop-in safetensors with exact base key schema!
    for tag in ("best", "latest"):
        saved = load_file(str(a1b_dir / tag / "model.safetensors"))
        assert set(saved.keys()) == set(base_state.keys())
        assert not any("lora_" in k for k in saved)
        cfg_saved = json.loads((a1b_dir / tag / "cfm_config.json").read_text(encoding="utf-8"))
        assert tuple(cfg_saved["supported_controls"]) == PILLAR_A_CONTROLS
        te_saved = json.loads((a1b_dir / tag / "text_encoder.json").read_text(encoding="utf-8"))
        assert "backbone_type" in te_saved and "lora_adapter_dir" in te_saved
        assert "lora_sha256" in te_saved and "num_hidden_layers" in te_saved
        # Must reload cleanly through production load_cfm with strict=True!
        head, _ = load_cfm(a1b_dir / tag, "cpu")
        assert head is not None
