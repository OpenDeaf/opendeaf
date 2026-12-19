"""Stage 2 caption-conditioned Euclidean latent and SO(3) tangent flow training."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Sampler

from . import eval_collapse
from ._pipeline import (CFG_SCALES, PrecisionFlowHead, UnscalingVAEDecoderWrapper, batches,
                        export_sample, json_metrics, load_safetensors_checkpoint, load_vae,
                        log_step, make_loader, motion_frames, on_device, optimizer_schedule,
                        resolve_checkpoint_dir, save_checkpoint, trainer_parser)
from .cache_embeddings import BackboneType, CaptionEncoder, resolve_device
from .cfm import (CFMConfig, CFMSampleOutput, HistoryKVCache, PILLAR_A_CONTROLS,
                  attach_dit_lora, compute_c1_channel_mask, has_dit_lora, init_discourse_zero,
                  merge_dit_lora, sample_flow_forcing_schedule)
from .dataset import OD3MShardDataset, collate_od3m_batch, make_derangement_pair_indices
from .inference import canonical_controls, condition_with_controls
from .rig import pack_flat_frame, unpack_bone_mask, unpack_face_mask
from .train_vae import compute_latent_stats, encode_batch, guarded_step
from .vae import build_explicit_chunk_ids

StageFreezeMode = Literal["none", "cond_warmup", "dit_lora"]


CURRICULUM_BUCKETS: tuple[str, ...] = (
    "hksl_lexicon",
    "hksl_daily",
    "hksl_broadcast",
    "multilingual_aux",
)

# Piecewise-linear keyframes (progress in [0, 1] -> bucket weight map)
# with a hard >= 25% isolated-lexicon replay floor.
CURRICULUM_PRESETS: dict[str, tuple[tuple[float, dict[str, float]], ...]] = {
    "hksl_phase2": (
        (0.00, {"hksl_lexicon": 0.35, "hksl_daily": 0.25, "hksl_broadcast": 0.15, "multilingual_aux": 0.25}),
        (0.30, {"hksl_lexicon": 0.35, "hksl_daily": 0.25, "hksl_broadcast": 0.15, "multilingual_aux": 0.25}),
        (0.40, {"hksl_lexicon": 0.25, "hksl_daily": 0.40, "hksl_broadcast": 0.15, "multilingual_aux": 0.20}),
        (0.75, {"hksl_lexicon": 0.25, "hksl_daily": 0.40, "hksl_broadcast": 0.15, "multilingual_aux": 0.20}),
        (0.85, {"hksl_lexicon": 0.25, "hksl_daily": 0.50, "hksl_broadcast": 0.10, "multilingual_aux": 0.15}),
        (1.00, {"hksl_lexicon": 0.25, "hksl_daily": 0.50, "hksl_broadcast": 0.10, "multilingual_aux": 0.15}),
    ),
}


def classify_curriculum_bucket(meta: Mapping[str, object]) -> str:
    """Classify one clip's sidecar metadata into one of the four Phase 2 curriculum buckets."""
    lang = str(meta.get("sign_language") or "").strip().lower()
    if lang != "hksl":
        return "multilingual_aux"
    reg = str(meta.get("register_tag") or "").strip().lower()
    src_raw = str(meta.get("source_dataset") or "").strip().lower()
    src_alnum = "".join(ch for ch in src_raw if ch.isalnum())
    if reg in {"isolated_lexicon", "isolated_deaf_signer"}:
        return "hksl_lexicon"
    if reg == "formal_broadcast_interpreter" or any(tok in src_alnum for tok in ("lchkslt", "tvb", "broadcast")):
        return "hksl_broadcast"
    if reg == "continuous_sentence":
        return "hksl_daily"
    if any(tok in src_alnum for tok in ("hkuhksllex", "hksllex")):
        return "hksl_lexicon"
    return "hksl_daily"


def load_curriculum_schedule(
    curriculum_preset: str | None = None,
    curriculum_json: str | Path | None = None,
) -> tuple[tuple[float, dict[str, float]], ...] | None:
    """Resolve an opt-in curriculum schedule from a named preset or JSON file."""
    if curriculum_preset and curriculum_json:
        raise ValueError("Pass at most one of curriculum_preset or curriculum_json")
    if not curriculum_preset and not curriculum_json:
        return None
    if curriculum_preset:
        if curriculum_preset not in CURRICULUM_PRESETS:
            raise ValueError(
                f"Unknown curriculum_preset {curriculum_preset!r}; expected one of {sorted(CURRICULUM_PRESETS)}"
            )
        return CURRICULUM_PRESETS[curriculum_preset]

    payload = json.loads(Path(curriculum_json).read_text(encoding="utf-8"))
    raw_frames = payload.get("keyframes", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError("curriculum_json must contain a non-empty list of keyframes")
    frames: list[tuple[float, dict[str, float]]] = []
    for item in raw_frames:
        if not isinstance(item, dict) or "progress" not in item or "weights" not in item:
            raise ValueError("Each curriculum keyframe must have 'progress' and 'weights'")
        prog = float(item["progress"])
        if not (0.0 <= prog <= 1.0):
            raise ValueError(f"Curriculum keyframe progress must be in [0, 1], got {prog}")
        raw_w = item["weights"]
        if not isinstance(raw_w, dict):
            raise ValueError("Curriculum keyframe 'weights' must be a dict")
        weights = {b: float(raw_w.get(b, 0.0)) for b in CURRICULUM_BUCKETS}
        unknown = set(raw_w.keys()) - set(CURRICULUM_BUCKETS)
        if unknown:
            raise ValueError(f"Unknown curriculum bucket(s): {sorted(unknown)}")
        if any(v < 0.0 for v in weights.values()) or sum(weights.values()) <= 0.0:
            raise ValueError(f"Invalid curriculum weights at progress={prog}: {weights}")
        frames.append((prog, weights))
    frames.sort(key=lambda kv: kv[0])
    return tuple(frames)


def interpolate_curriculum_weights(
    keyframes: Sequence[tuple[float, Mapping[str, float]]],
    progress: float,
) -> dict[str, float]:
    """Piecewise-linearly interpolate normalized bucket weights at ``progress`` in ``[0, 1]``."""
    p = min(1.0, max(0.0, float(progress)))
    if p <= keyframes[0][0]:
        raw = dict(keyframes[0][1])
    elif p >= keyframes[-1][0]:
        raw = dict(keyframes[-1][1])
    else:
        raw = dict(keyframes[-1][1])
        for (p0, w0), (p1, w1) in zip(keyframes, keyframes[1:]):
            if p0 <= p <= p1:
                alpha = 0.0 if p1 <= p0 else (p - p0) / (p1 - p0)
                raw = {
                    b: (1.0 - alpha) * float(w0.get(b, 0.0)) + alpha * float(w1.get(b, 0.0))
                    for b in CURRICULUM_BUCKETS
                }
                break
    total = sum(max(0.0, v) for v in raw.values())
    if total <= 0.0:
        raise ValueError("Interpolated curriculum weights sum to zero")
    return {b: max(0.0, float(raw.get(b, 0.0))) / total for b in CURRICULUM_BUCKETS}


def _effective_record_length(rec: object, max_frames: int | None = None) -> int:
    meta = rec.meta if hasattr(rec, "meta") else rec
    raw = meta.get("num_frames") if isinstance(meta, Mapping) else None
    if not isinstance(raw, (int, float)) or raw <= 0:
        raw = meta.get("full_clip_frames") if isinstance(meta, Mapping) else None
    length = int(raw) if isinstance(raw, (int, float)) and raw > 0 else 0
    if max_frames is not None and length > max_frames:
        length = int(max_frames)
    return length


class LengthBucketedBatchSampler(Sampler[list[int]]):
    """Mega-batch length-sorted sampler that minimizes right-padding without dropping clips."""

    def __init__(
        self,
        records: Sequence[object],
        *,
        batch_size: int,
        length_bucket_pool: int = 16,
        max_frames: int | None = None,
        seed: int = 0,
    ) -> None:
        if batch_size < 1 or length_bucket_pool < 1:
            raise ValueError("batch_size and length_bucket_pool must be positive")
        if not records:
            raise ValueError("Cannot build LengthBucketedBatchSampler on empty records")
        self.batch_size = int(batch_size)
        self.length_bucket_pool = int(length_bucket_pool)
        self.seed = int(seed)
        self._epoch = 0
        self.record_lengths = [_effective_record_length(r, max_frames=max_frames) for r in records]

    def __len__(self) -> int:
        return (len(self.record_lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        gen = torch.Generator()
        gen.manual_seed(self.seed + self._epoch)
        self._epoch += 1
        n = len(self.record_lengths)
        indices = torch.randperm(n, generator=gen).tolist()
        mega_size = self.batch_size * self.length_bucket_pool
        for start in range(0, n, mega_size):
            mega = indices[start:start + mega_size]
            tie = torch.rand(len(mega), generator=gen).tolist()
            order = sorted(range(len(mega)), key=lambda i: (self.record_lengths[mega[i]], tie[i]))
            sorted_mega = [mega[i] for i in order]
            chunks = [sorted_mega[j:j + self.batch_size] for j in range(0, len(sorted_mega), self.batch_size)]
            if len(chunks) > 1:
                perm = torch.randperm(len(chunks), generator=gen).tolist()
                chunks = [chunks[p] for p in perm]
            yield from chunks


class CurriculumBatchSampler(Sampler[list[int]]):
    """Deterministic step-aware curriculum batch sampler for Phase 2 Joint-Mix training.

    Classifies dataset clips into the 4 Phase 2 buckets, interpolates target bucket weights
    smoothly from step 1..steps, automatically renormalizes over non-empty buckets, guards
    tiny buckets against extreme oversampling on large corpora, and downweights lag-flagged
    broadcast clips (`alignment_quality_score < 0.70` or `tail_pad_risk_high=True`) by 0.25x.
    When ``length_bucket_pool > 1``, groups ``length_bucket_pool`` consecutive curriculum
    batches into a length-sorted mega-batch before slicing into tight length-matched
    mini-batches and shuffling their yield order — preserving the exact curriculum mix
    while eliminating >50% of right-padding FLOPs.
    """

    def __init__(
        self,
        records: Sequence[object],
        *,
        batch_size: int,
        steps: int,
        keyframes: Sequence[tuple[float, Mapping[str, float]]],
        seed: int = 0,
        broadcast_low_quality_weight: float = 0.25,
        length_bucket_pool: int = 1,
        max_frames: int | None = None,
    ) -> None:
        if batch_size < 1 or steps < 1 or length_bucket_pool < 1:
            raise ValueError("batch_size, steps, and length_bucket_pool must be positive")
        if not records:
            raise ValueError("Cannot build CurriculumBatchSampler on empty records")
        self.batch_size = int(batch_size)
        self.steps = int(steps)
        self.keyframes = tuple(keyframes)
        self.seed = int(seed)
        self.total_records = len(records)
        self.length_bucket_pool = int(length_bucket_pool)
        self.record_lengths: list[int] = [_effective_record_length(r, max_frames=max_frames) for r in records]

        self.bucket_indices: dict[str, list[int]] = {b: [] for b in CURRICULUM_BUCKETS}
        self.record_buckets: list[str] = []
        bucket_clip_weights: dict[str, list[float]] = {b: [] for b in CURRICULUM_BUCKETS}

        for idx, rec in enumerate(records):
            meta = rec.meta if hasattr(rec, "meta") else rec
            bucket = classify_curriculum_bucket(meta)
            self.bucket_indices[bucket].append(idx)
            self.record_buckets.append(bucket)
            w = 1.0
            if bucket == "hksl_broadcast":
                qual = meta.get("alignment_quality_score")
                high_risk = meta.get("tail_pad_risk_high") is True
                if high_risk or (isinstance(qual, (int, float)) and float(qual) < 0.70):
                    w = float(broadcast_low_quality_weight)
            bucket_clip_weights[bucket].append(w)

        self.bucket_counts: dict[str, int] = {b: len(idxs) for b, idxs in self.bucket_indices.items()}
        self._clip_probs: dict[str, torch.Tensor] = {}
        for b, weights in bucket_clip_weights.items():
            if weights:
                t = torch.tensor(weights, dtype=torch.float64)
                self._clip_probs[b] = t / t.sum()

    def effective_weights(self, progress: float) -> dict[str, float]:
        """Compute non-empty renormalized bucket probabilities at ``progress`` in ``[0, 1]``."""
        target = interpolate_curriculum_weights(self.keyframes, progress)
        present = [b for b in CURRICULUM_BUCKETS if self.bucket_counts[b] > 0]
        if not present:
            raise ValueError("No populated curriculum buckets")

        # Keep only populated buckets
        eff = {b: (target[b] if b in present else 0.0) for b in CURRICULUM_BUCKETS}
        if sum(eff.values()) <= 0.0:
            # Fallback to uniform over present buckets if schedule assigned 0 to all populated buckets
            for b in present:
                eff[b] = 1.0

        # Renormalize over populated buckets
        norm = sum(eff.values())
        eff = {b: eff[b] / norm for b in CURRICULUM_BUCKETS}

        # On large corpora (>= 500 clips), guard ultra-tiny buckets (< 1% of corpus, e.g. 34 HKU sentences
        # in Phase 2A before daily capture arrives) from extreme oversampling while keeping excess within HKSL.
        if self.total_records >= 500 and len(present) > 1:
            excess = 0.0
            uncapped: list[str] = []
            for b in present:
                frac = self.bucket_counts[b] / float(self.total_records)
                if frac < 0.01:
                    cap = max(0.05, 10.0 * frac)
                    if eff[b] > cap:
                        excess += eff[b] - cap
                        eff[b] = cap
                        continue
                uncapped.append(b)
            if excess > 0.0 and uncapped:
                hksl_uncapped = [b for b in uncapped if b.startswith("hksl_")]
                receivers = hksl_uncapped or uncapped
                rec_sum = sum(eff[b] for b in receivers)
                if rec_sum > 0.0:
                    for b in receivers:
                        eff[b] += excess * (eff[b] / rec_sum)
                else:
                    for b in receivers:
                        eff[b] += excess / len(receivers)

        total = sum(eff.values())
        return {b: eff[b] / total for b in CURRICULUM_BUCKETS}

    def batch_for_step(self, step: int, generator: torch.Generator) -> list[int]:
        progress = 0.0 if self.steps <= 1 else (step - 1) / float(self.steps - 1)
        weights = self.effective_weights(progress)
        probs = torch.tensor([weights[b] for b in CURRICULUM_BUCKETS], dtype=torch.float64)
        chosen_buckets = torch.multinomial(probs, self.batch_size, replacement=True, generator=generator).tolist()
        batch: list[int] = []
        for b_idx in chosen_buckets:
            bucket = CURRICULUM_BUCKETS[b_idx]
            pool = self.bucket_indices[bucket]
            clip_probs = self._clip_probs[bucket]
            pick = int(torch.multinomial(clip_probs, 1, replacement=True, generator=generator).item())
            batch.append(pool[pick])
        return batch

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        if self.length_bucket_pool <= 1:
            for step in range(1, self.steps + 1):
                yield self.batch_for_step(step, gen)
            return
        # Separate RNG for length tie-breaking & mini-batch order so the sampled clip
        # multiset matches length_bucket_pool=1 bit-for-bit across every mega-batch.
        sort_gen = torch.Generator()
        sort_gen.manual_seed(self.seed + 1_000_003)
        pool = self.length_bucket_pool
        for start in range(1, self.steps + 1, pool):
            end = min(self.steps, start + pool - 1)
            count = end - start + 1
            mega: list[int] = []
            for step in range(start, end + 1):
                mega.extend(self.batch_for_step(step, gen))
            if count == 1:
                yield mega
                continue
            tie = torch.rand(len(mega), generator=sort_gen).tolist()
            order = sorted(range(len(mega)), key=lambda i: (self.record_lengths[mega[i]], tie[i]))
            sorted_mega = [mega[i] for i in order]
            chunks = [sorted_mega[j * self.batch_size:(j + 1) * self.batch_size] for j in range(count)]
            perm = torch.randperm(count, generator=sort_gen).tolist()
            for p in perm:
                yield chunks[p]


def _load_warm_start_cfm(init_cfm_dir: str | Path, config: TrainingCFMConfig, vae_latent_dim: int):
    """Validate architecture compatibility and load warm-start weights (plus latent stats if present)."""
    directory = resolve_checkpoint_dir(init_cfm_dir)
    init_cfg_path = directory / "cfm_config.json"
    if not init_cfg_path.is_file():
        raise FileNotFoundError(f"Missing cfm_config.json in warm-start directory {directory}")
    init_data = json.loads(init_cfg_path.read_text(encoding="utf-8"))
    init_cfg = TrainingCFMConfig.from_dict(init_data)

    checked_fields = (
        "mode",
        "latent_layout",
        "latent_dim",
        "cond_dim",
        "d_model",
        "d_ff",
        "n_heads",
        "num_layers",
        "discourse_dim",
        "duration_use_length_feature",
    )
    mismatches = [
        f"{k}: init={getattr(init_cfg, k)!r} vs requested={getattr(config, k)!r}"
        for k in checked_fields
        if getattr(init_cfg, k) != getattr(config, k)
    ]
    if mismatches:
        raise ValueError(f"Incompatible --init-cfm-dir {directory}: " + "; ".join(mismatches))

    state = load_safetensors_checkpoint(init_cfm_dir, device="cpu")
    stats = None
    stats_path = directory / "latent_stats.safetensors"
    if stats_path.is_file():
        loaded_stats = load_file(str(stats_path))
        if (
            "latent_mean" in loaded_stats
            and "latent_std" in loaded_stats
            and loaded_stats["latent_mean"].shape == (vae_latent_dim,)
            and loaded_stats["latent_std"].shape == (vae_latent_dim,)
        ):
            stats = {
                "latent_mean": loaded_stats["latent_mean"].float(),
                "latent_std": loaded_stats["latent_std"].float(),
            }
    return state, stats


@torch.no_grad()
def apply_ridge_cond_proj_warm_start(
    model: torch.nn.Module,
    map_path: str | Path,
    *,
    reset_pair_projection: bool = True,
) -> dict[str, object]:
    """Algebraically warm-start ``cond_proj.{weight,bias}`` from Stage A0 ``map.safetensors``.

    Given Stage A0 ridge state ``(xmean, iscale, ymean, linear)`` fitted against
    ``y = h_old @ W_old.T``:
        ``y_hat = ymean + ((x - xmean) * iscale) @ linear``
    and preserving existing ``b_old = cond_proj.bias``, sets:
        ``W_new = (iscale[:, None] * linear).T``
        ``b_new = b_old + ymean - (xmean * iscale) @ linear``
    so ``cond_proj_new(x) == cond_proj_old(lift(predict_linear(x)))`` identically, while
    re-initializing ``pair_projection`` into the new backbone's pooled embedding space.
    """
    raw = getattr(model, "_orig_mod", model)
    path = Path(map_path)
    if path.is_dir():
        for cand in ("r30m17_map.safetensors", "map.safetensors"):
            if (path / cand).is_file():
                path = path / cand
                break
    if not path.is_file():
        raise FileNotFoundError(f"Missing ridge warm-start map: {path}")

    state = load_file(str(path), device="cpu")
    required = ("xmean", "iscale", "ymean", "linear")
    missing = [k for k in required if k not in state]
    if missing:
        raise ValueError(f"Ridge map {path} missing required tensors: {missing}")

    xmean = state["xmean"].double()
    iscale = state["iscale"].double()
    ymean = state["ymean"].double()
    linear = state["linear"].double()
    w_new = (iscale.unsqueeze(1) * linear).T  # [D_out, D_in]

    if w_new.shape != raw.cond_proj.weight.shape:
        raise ValueError(
            f"Ridge map weight shape {tuple(w_new.shape)} != cond_proj.weight {tuple(raw.cond_proj.weight.shape)}"
        )
    if raw.cond_proj.bias is not None:
        b_old = raw.cond_proj.bias.detach().cpu().double()
        if b_old.shape != ymean.shape:
            raise ValueError(f"Ridge ymean shape {tuple(ymean.shape)} != cond_proj.bias {tuple(b_old.shape)}")
    else:
        b_old = torch.zeros_like(ymean)
    b_new = b_old + ymean - (xmean * iscale) @ linear

    if not (torch.isfinite(w_new).all().item() and torch.isfinite(b_new).all().item()):
        raise ValueError(f"Non-finite ridge warm-start parameters computed from {path}")

    raw.cond_proj.weight.copy_(w_new.to(device=raw.cond_proj.weight.device, dtype=raw.cond_proj.weight.dtype))
    if raw.cond_proj.bias is not None:
        raw.cond_proj.bias.copy_(b_new.to(device=raw.cond_proj.bias.device, dtype=raw.cond_proj.bias.dtype))

    pair_reset = False
    if reset_pair_projection and getattr(raw, "pair_projection", None) is not None:
        raw.pair_projection.reset_parameters()
        pair_reset = True

    return {
        "map_path": str(path),
        "cond_proj_shape": list(w_new.shape),
        "pair_projection_reset": pair_reset,
    }


def _is_cond_pathway_param(name: str, *, include_discourse: bool = False) -> bool:
    prefixes = ("cond_proj.", "null_cond_token", "duration_predictor.", "pair_projection.")
    if include_discourse:
        prefixes = (*prefixes, "discourse_proj.", "null_discourse")
    if name.startswith(prefixes):
        return True
    return any(tok in name for tok in (".cond_norm.", ".cross_q.", ".cross_kv.", ".cross_proj."))


def configure_stage_freeze_mode(
    model: torch.nn.Module,
    stage_freeze_mode: StageFreezeMode,
    *,
    dit_lora_rank: int = 16,
    lr: float = 2e-4,
    lr_cond: float | None = None,
    lr_backbone: float | None = None,
) -> list[dict[str, object]]:
    """Apply Pillar A stage freeze policy & build AdamW parameter groups."""
    if stage_freeze_mode not in ("none", "cond_warmup", "dit_lora"):
        raise ValueError(f"Unknown stage_freeze_mode {stage_freeze_mode!r}")
    raw = getattr(model, "_orig_mod", model)

    if stage_freeze_mode == "cond_warmup":
        raw.requires_grad_(False)
        for name, param in raw.named_parameters():
            if _is_cond_pathway_param(name, include_discourse=False):
                param.requires_grad_(True)
        cond_params = [p for p in raw.parameters() if p.requires_grad]
        eff_lr = lr if lr_cond is None else float(lr_cond)
        return [{"params": cond_params, "lr": eff_lr, "name": "cond"}]

    if stage_freeze_mode == "dit_lora":
        raw.requires_grad_(False)
        attach_dit_lora(raw, rank=int(dit_lora_rank), alpha=float(2 * int(dit_lora_rank)))
        init_discourse_zero(raw)
        cond_params: list[torch.nn.Parameter] = []
        lora_params: list[torch.nn.Parameter] = []
        for name, param in raw.named_parameters():
            if name.endswith((".lora_A", ".lora_B")):
                param.requires_grad_(True)
                lora_params.append(param)
            elif _is_cond_pathway_param(name, include_discourse=True):
                param.requires_grad_(True)
                cond_params.append(param)
        groups: list[dict[str, object]] = []
        if cond_params:
            groups.append({"params": cond_params, "lr": lr if lr_cond is None else float(lr_cond), "name": "cond"})
        if lora_params:
            groups.append(
                {"params": lora_params, "lr": lr if lr_backbone is None else float(lr_backbone), "name": "backbone_lora"}
            )
        return groups

    # stage_freeze_mode == "none"
    if lr_cond is None and lr_backbone is None:
        return [{"params": [p for p in raw.parameters() if p.requires_grad], "lr": lr, "name": "all"}]
    cond_params = []
    backbone_params = []
    for name, param in raw.named_parameters():
        if not param.requires_grad:
            continue
        if _is_cond_pathway_param(name, include_discourse=True):
            cond_params.append(param)
        else:
            backbone_params.append(param)
    groups = []
    if cond_params:
        groups.append({"params": cond_params, "lr": lr if lr_cond is None else float(lr_cond), "name": "cond"})
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr if lr_backbone is None else float(lr_backbone), "name": "backbone"})
    return groups


def _build_optimizer_schedule(
    param_groups: list[dict[str, object]],
    lr: float,
    weight_decay: float,
    steps: int,
    warmup_steps: int,
):
    if steps < 1 or warmup_steps < 0:
        raise ValueError("steps must be positive and warmup_steps nonnegative")
    if len(param_groups) == 1 and param_groups[0].get("name") == "all":
        return optimizer_schedule(param_groups[0]["params"], lr, weight_decay, steps, warmup_steps)
    all_params = [p for g in param_groups for p in g["params"]]
    if not all_params:
        raise ValueError("No trainable parameters selected by stage_freeze_mode")
    use_fused = all(p.is_cuda for p in all_params)
    opt_groups = [{"params": g["params"], "lr": g["lr"]} for g in param_groups if g["params"]]
    try:
        optimizer = torch.optim.AdamW(opt_groups, lr=lr, weight_decay=weight_decay, fused=use_fused)
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(opt_groups, lr=lr, weight_decay=weight_decay)

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _save_cfm_checkpoint(directory, model, metrics, *, stats=None, encoder=None):
    """Save checkpoint, merging any attached DiT LoRA into a clone so safetensors stays 177/181-tensor."""
    to_save = merge_dit_lora(model, inplace=False) if has_dit_lora(model) else model
    save_checkpoint(directory, to_save, "cfm", metrics, stats=stats, encoder=encoder)


@dataclass
class TrainingCFMConfig(CFMConfig):
    supported_controls: tuple[str, ...] = ()
    standardized_latents: bool = True
    flow_forcing: bool = False


class ConditionalDataset(OD3MShardDataset):
    """Add the same frozen per-tag tokens used by the serving engine to cached captions."""
    control_vectors = None

    def condition(self, row, tags):
        if self.control_vectors:
            tokens = condition_with_controls(row["cond_tokens"], tags, self.control_vectors)
            if tokens is not row["cond_tokens"]:
                row = dict(row, cond_tokens=tokens, cond_mask=torch.ones(len(tokens), dtype=torch.bool),
                           pooled_embedding=torch.nn.functional.normalize(tokens.float().mean(0), dim=0))
        return row

    def __getitem__(self, index):
        row = super().__getitem__(index)
        return self.condition(row, row["nmm_tags"])


@torch.no_grad()
def _committed_inputs(model, vae, b, z, chunk_ids, history, rollout, *, discourse_state=None):
    """Build t=1 prefix states, replacing rollout rows with batched detached model samples.

    Batches all rollout rows together and, when ``window_frames`` is finite, seeds pre-window
    ground-truth context in one parallel pass before rolling out the full visible history window
    (at most ``ceil(window_frames / chunk_size)`` chunks) with exact per-row phase offsets.
    """
    if z is not None:
        state = z.clone()
        supported = compute_c1_channel_mask(b["bone_mask"], b["face_mask"], history.shape, history.device,
                                            torch.bool, vae=vae, latent_dim=z.shape[-1])
    else:
        state = pack_flat_frame(b["root_xyz"], b["rot6d"], b["face_weights"])
        hips = (b["bone_mask"] & 1).bool()
        root_mask = torch.stack((hips, hips, hips & b["has_3d"][:, None]), dim=-1)
        supported = torch.cat((root_mask, unpack_bone_mask(b["bone_mask"]).repeat_interleave(6, -1),
                               unpack_face_mask(b["face_mask"])), dim=-1).bool()

    rows_idx = rollout.nonzero().flatten()
    if rows_idx.numel() == 0:
        return state, supported & history[..., None]

    device = state.device
    sub_hist = history[rows_idx]  # [B_r, T]
    B_r, T = sub_hist.shape
    hist_lens = sub_hist.sum(dim=1)  # [B_r]
    pos_grid = torch.arange(T, device=device).unsqueeze(0)
    is_contiguous_prefix = bool((sub_hist == (pos_grid < hist_lens.unsqueeze(1))).all().item())

    if not is_contiguous_prefix:
        for row in rows_idx.tolist():
            cache = HistoryKVCache(window_frames=model.config.window_frames)
            prefix_ids = chunk_ids[history[row]]
            cids = prefix_ids.unique_consecutive().tolist()
            row_disc = None if discourse_state is None else discourse_state[row:row+1]
            for k, cid in enumerate(cids):
                idx = (chunk_ids == cid) & history[row]
                sample, cache = model.sample_chunk_cached(
                    b["cond_tokens"][row:row+1], int(idx.sum()), b["duration_frames"][row:row+1],
                    discourse_state=row_disc,
                    cond_mask=b["cond_mask"][row:row+1] & b["caption_valid"][row],
                    frame_offset=int(idx.nonzero()[0].item()), kv_cache=cache, num_steps=2,
                    commit_to_cache=(k < len(cids) - 1))
                state[row, idx] = (sample.latents if z is not None else
                                   pack_flat_frame(sample.root_xyz, sample.rot6d, sample.face_weights))[0]
        return state, supported & history[..., None]

    W = model.config.window_frames
    if W is not None and int(W) > 0:
        roll_start = (hist_lens - int(W)).clamp(min=0)
    else:
        roll_start = torch.zeros_like(hist_lens)
    max_roll_frames = int((hist_lens - roll_start).max().item())
    if max_roll_frames <= 0:
        return state, supported & history[..., None]

    cond_tokens = b["cond_tokens"][rows_idx]
    cond_mask = b["cond_mask"][rows_idx] & b["caption_valid"][rows_idx][:, None]
    dur = b["duration_frames"][rows_idx]
    sub_disc = None if discourse_state is None else discourse_state[rows_idx]
    cache = HistoryKVCache(window_frames=W)
    all_from_zero = bool((roll_start == 0).all().item())
    rel_offset = 0

    if not all_from_zero:
        assert W is not None
        max_seed = int(roll_start.clamp(max=int(W)).max().item())
        if max_seed > 0:
            seed_pos = torch.arange(-max_seed, 0, device=device).unsqueeze(0) + roll_start.unsqueeze(1)
            seed_valid = (seed_pos >= 0) & (seed_pos < roll_start.unsqueeze(1))
            z_seed = torch.where(
                seed_valid.unsqueeze(-1),
                state[rows_idx.unsqueeze(1), seed_pos.clamp(0, T - 1)],
                torch.zeros_like(state[rows_idx.unsqueeze(1), seed_pos.clamp(0, T - 1)]),
            )
            seed_cids = build_explicit_chunk_ids(max_seed, model.config.chunk_size, device)
            seed_phase_off = roll_start - max_seed
            # Populate both conditional and unconditional caches in lockstep so CFG fusion stays active.
            cache.uncond = HistoryKVCache(window_frames=W)
            model.encode_history_chunk(
                z_seed, cond_tokens, dur, kv_cache=cache, frame_offset=0,
                phase_frame_offset=seed_phase_off, chunk_ids=seed_cids,
                window_frames=W, discourse_state=sub_disc, cond_mask=cond_mask, padding_mask=seed_valid,
            )
            model.encode_history_chunk(
                z_seed, cond_tokens, dur, kv_cache=cache.uncond, frame_offset=0,
                phase_frame_offset=seed_phase_off, chunk_ids=seed_cids,
                window_frames=W, discourse_state=sub_disc, cond_mask=torch.zeros_like(cond_mask), padding_mask=seed_valid,
            )
            rel_offset = max_seed

    if all_from_zero:
        any_hist = sub_hist.any(dim=0)
        step_lens = [int(((chunk_ids == cid) & any_hist).sum().item())
                     for cid in chunk_ids[any_hist].unique_consecutive().tolist()]
    else:
        step_lens = []
        rem = max_roll_frames
        C = int(model.config.chunk_size)
        while rem > 0:
            step_lens.append(min(C, rem))
            rem -= step_lens[-1]

    cur_rel = 0
    for k, clen in enumerate(step_lens):
        abs_pos = roll_start.unsqueeze(1) + cur_rel + torch.arange(clen, device=device).unsqueeze(0)
        chunk_valid = abs_pos < hist_lens.unsqueeze(1)
        phase_off = (rel_offset + cur_rel) if all_from_zero else (roll_start + cur_rel)
        sample, cache = model.sample_chunk_cached(
            cond_tokens, clen, dur,
            discourse_state=sub_disc,
            cond_mask=cond_mask,
            frame_offset=rel_offset + cur_rel,
            phase_frame_offset=phase_off,
            padding_mask=chunk_valid,
            kv_cache=cache,
            num_steps=2,
            commit_to_cache=(k < len(step_lens) - 1),
        )
        sampled = (sample.latents if z is not None else
                   pack_flat_frame(sample.root_xyz, sample.rot6d, sample.face_weights))
        safe_pos = abs_pos.clamp(0, T - 1)
        cur_state = state[rows_idx.unsqueeze(1), safe_pos]
        state[rows_idx.unsqueeze(1), safe_pos] = torch.where(chunk_valid.unsqueeze(-1), sampled, cur_state)
        cur_rel += clen
    return state, supported & history[..., None]


def _prepare_flow_forcing(model, vae, b, z, ids, enabled, *, discourse_state=None):
    """Build explicit flow-forcing tensors without dynamic forward hooks (torch.compile-safe)."""
    valid = b["padding_mask"]
    if not enabled:
        return None, valid, None, None, None
    # Choose split points within each real clip, excluding right padding.
    last = torch.where(valid, torch.arange(len(ids), device=ids.device), 0).amax(1)
    schedules = [sample_flow_forcing_schedule(ids[:end + 1], 1) for end in last.tolist()]
    times = torch.ones_like(valid, dtype=torch.float32)
    supervised = valid.clone()
    for row, schedule in enumerate(schedules):
        n = schedule.t_frames.shape[1]
        times[row, :n] = schedule.t_frames[0]
        supervised[row, :n] &= schedule.loss_mask[0]
    history = valid & ~supervised
    if not history.any():
        return times, supervised, None, None, None
    rollout = torch.cat([s.use_rollout_history for s in schedules])
    committed, replace_mask = _committed_inputs(
        model, vae, b, z, ids, history, rollout, discourse_state=discourse_state
    )
    # compute_loss applies padding_mask to its reductions. Only attention needs
    # the larger mask and committed states, shared between true and foil passes.
    return times, supervised, committed, replace_mask, valid


def _sample_self_supervised_anchors(
    z: torch.Tensor,
    valid: torch.Tensor,
    *,
    anchor_prob: float = 0.65,
    noise_std: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct realistic self-supervised (anchor_latents, anchor_mask) matching HKSLLexiconBank.

    Mixes three patterns across anchored rows while leaving ``(1 - anchor_prob)`` completely
    unmasked so closed-book generation remains strong:
      - 50% full-word feathered anchor (matches isolated word lookup e.g. 食 / 飯 / 食飯)
      - 35% split-span with 6-14f unmasked co-articulation gap (teaches smooth word chaining!)
      - 15% partial prefix/suffix anchor (teaches known + unknown OOD word blending!)
    """
    B, T, _ = z.shape
    device = z.device
    mask = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
    lens = valid.sum(dim=1).tolist()

    for i, t_len_raw in enumerate(lens):
        t_len = int(t_len_raw)
        if t_len < 10 or float(torch.rand((), device="cpu").item()) >= anchor_prob:
            continue
        p = float(torch.rand((), device="cpu").item())
        m = torch.ones((t_len,), device=device, dtype=torch.float32)
        ramp = min(3, t_len // 4)
        if ramp > 0:
            edge = torch.linspace(0.25, 1.0, ramp + 1, device=device, dtype=torch.float32)[1:]
            m[:ramp] = edge
            m[-ramp:] = torch.flip(edge, dims=(0,))
        if p >= 0.50 and p < 0.85 and t_len >= 28:
            # Split-span co-articulation gaps: 1 gap for short phrases (28..74f),
            # and 2 interior gaps for multi-word sentences (>=75f) matching real LexiconBank chaining!
            if t_len >= 75 and float(torch.rand((), device="cpu").item()) < 0.55:
                gap1 = int(torch.randint(6, 13, ()).item())
                gap2 = int(torch.randint(6, 13, ()).item())
                c1 = max(10, t_len // 3 - gap1 // 2)
                c2 = min(t_len - gap2 - 10, (2 * t_len) // 3 - gap2 // 2)
                if c1 + gap1 + 8 < c2:
                    m[c1 : c1 + gap1] = 0.0
                    m[c2 : c2 + gap2] = 0.0
                else:
                    gap = int(torch.randint(6, min(15, max(7, t_len // 3)), ()).item())
                    lo = max(8, t_len // 5)
                    hi = max(lo + 1, t_len - gap - max(8, t_len // 5))
                    g0 = int(torch.randint(lo, hi, ()).item())
                    m[g0 : g0 + gap] = 0.0
            else:
                gap = int(torch.randint(6, min(15, max(7, t_len // 3)), ()).item())
                lo = max(8, t_len // 5)
                hi = max(lo + 1, t_len - gap - max(8, t_len // 5))
                g0 = int(torch.randint(lo, hi, ()).item())
                m[g0 : g0 + gap] = 0.0
        elif p >= 0.85 and t_len >= 24:
            # Partial prefix or suffix anchor (known word + unknown OOD tail/head)
            cut = int(torch.randint(t_len // 3, (2 * t_len) // 3, ()).item())
            if float(torch.rand(()).item()) < 0.5:
                m[cut:] = 0.0
            else:
                m[:cut] = 0.0
        mask[i, :t_len, 0] = m

    anchors = z.detach().float()
    if noise_std > 0.0:
        anchors = anchors + torch.randn_like(anchors) * float(noise_std)
    anchors = anchors * mask
    return anchors.to(z.dtype), mask.to(z.dtype)


def _loss(model, vae, b, *, fk_weight=0., duration_weight=0., pair_weight=0., teacher=False,
          flow_forcing=False, anchor_prob=0., anchor_noise_std=0.04,
          discourse_dropout_prob=0., status_contrastive_pairs=False, face_head_loss_scale=1.0):
    valid = b["padding_mask"]
    ids = build_explicit_chunk_ids(valid.shape[1], model.config.chunk_size, valid.device,
                                   first_chunk_frames=model.config.first_chunk_frames)
    z = vae.normalize(encode_batch(vae, b, chunk_ids=ids).mu) if model.config.mode == "euclidean_fk" else None
    discourse_state = b.get("discourse_state")
    if discourse_state is not None and model.training and discourse_dropout_prob > 0.0:
        keep_disc = (
            torch.rand((discourse_state.shape[0], 1), device=discourse_state.device) >= float(discourse_dropout_prob)
        )
        discourse_state = torch.where(keep_disc, discourse_state, torch.zeros_like(discourse_state))
    anchor_latents = anchor_mask = None
    use_anchor_step = False
    if anchor_prob > 0.0 and z is not None and float(torch.rand((), device="cpu").item()) < anchor_prob:
        anchor_latents, anchor_mask = _sample_self_supervised_anchors(
            z, valid, anchor_prob=1.0, noise_std=anchor_noise_std
        )
        use_anchor_step = True
    indices = None
    if pair_weight and not use_anchor_step and len(b["text"]) > 1:
        status_labels = b.get("status_label") if status_contrastive_pairs else None
        indices = make_derangement_pair_indices(len(b["text"]), texts=b["text"], status_labels=status_labels)
    times, supervised, committed, replace_mask, attn_pad = _prepare_flow_forcing(
        model, vae, b, z, ids, flow_forcing, discourse_state=discourse_state
    )
    return model.compute_loss(
        b["cond_tokens"], cond_mask=b["cond_mask"], padding_mask=supervised, t=times, chunk_ids=ids,
        duration_censor_type=b["duration_censor_code"], caption_valid=b["caption_valid"],
        discourse_state=discourse_state,
        target_latents=z, target_root_xyz=b["root_xyz"], target_rot=b["rot6d"],
        target_face_weights=b["face_weights"], target_duration_frames=b["duration_frames"],
        anchor_latents=anchor_latents, anchor_mask=anchor_mask,
        contact_word=b["contact_word"], bone_mask=b["bone_mask"], face_mask=b["face_mask"], has_3d=b["has_3d"],
        vae=vae, fk_loss_weight=fk_weight, duration_loss_weight=duration_weight, pair_weight=pair_weight,
        pair_indices=indices, pair_projection=model.pair_projection, pair_target_embeddings=b["pooled_embeddings"],
        return_teacher=teacher, committed_state=committed, committed_replace_mask=replace_mask,
        attention_padding_mask=attn_pad, face_head_loss_scale=face_head_loss_scale)


def _intervention_rows(val, max_pairs=16):
    """Collect disjoint length-matched caption pairs, interleaved across datasets & broadcasts."""
    by_source: dict[str, list[int]] = {}
    for i, rec in enumerate(val.records):
        src = str(rec.meta.get("source_dataset") or "unknown")
        by_source.setdefault(src, []).append(i)
    ordered_indices: list[int] = []
    source_lists = [by_source[k] for k in sorted(by_source)]
    pos = 0
    while True:
        added = False
        for lst in source_lists:
            if pos < len(lst):
                ordered_indices.append(lst[pos])
                added = True
        if not added:
            break
        pos += 1

    waiting, pairs = {}, []
    fallback = None
    first = None
    for i in ordered_indices:
        rec = val.records[i]
        row = val.cache.get(rec.meta["clip_id"])
        tags = list(rec.meta.get("nmm_tags", []))
        if getattr(val, "status_cache", None) is not None:
            st = val.status_cache.get(rec.meta["clip_id"])
            if st is not None and st["control_tags"]:
                tags = list(dict.fromkeys([*tags, *st["control_tags"]]))
        tokens = val.condition(row, tags)["cond_tokens"]
        if first is None:
            first = (i, rec.text, tokens)
        elif fallback is None and first[1] != rec.text and not torch.equal(first[2], tokens):
            fallback = [first[0], i]
        prev = waiting.get(len(tokens))
        if prev is None:
            waiting[len(tokens)] = (i, rec.text, tokens)
        elif prev[1] != rec.text and not torch.equal(prev[2], tokens):
            pairs.extend((prev[0], i))
            del waiting[len(tokens)]
            if len(pairs) >= max_pairs * 2:
                break
    return (pairs, True) if pairs else (fallback or [], False)


@torch.no_grad()
def validate_cfm(model, vae, loader, intervention, device, samples_dir, sample_steps, seed):
    model.eval()
    totals, supports = {}, {}
    duration_error, rows = 0., 0
    for i, batch in enumerate(loader):
        b = on_device(batch, device)
        disc = b.get("discourse_state")
        losses = _loss(model, vae, b)
        duration = model.predict_duration(b["cond_tokens"], discourse_state=disc, cond_mask=b["cond_mask"]).mean_frames
        complete = b["caption_valid"] & (b["duration_censor_code"] == 0)
        duration_error += (duration - b["duration_frames"]).abs()[complete].sum().item()
        rows += complete.sum().item()
        n = b["padding_mask"].sum().item()
        support = {"fm_loss": n}
        if model.config.mode == "so3_tangent":
            # The angular and facial terms have different observed-channel denominators.
            mask = b["padding_mask"][..., None]
            support = {"root_fm_loss": n, "so3_loss": (unpack_bone_mask(b["bone_mask"]) & mask).sum().item(),
                       "face_fm_loss": (unpack_face_mask(b["face_mask"]) & mask).sum().item()}
        for key, count in support.items():
            totals[key] = totals.get(key, 0.) + losses[key].item() * count
            supports[key] = supports.get(key, 0) + count
        if i == 0:
            result = model.sample(b["cond_tokens"][:1], cond_mask=b["cond_mask"][:1],
                                  discourse_state=None if disc is None else disc[:1],
                                  duration_frames=int(b["duration_frames"][0]), vae=vae, num_steps=sample_steps,
                                  cfg_scales=CFG_SCALES, generator=torch.Generator(device=device).manual_seed(seed))
            export_sample(samples_dir / "val_gen_000.od3m",
                          motion_frames(result.root_xyz[0], result.rot6d[0], result.face_weights[0]))
    indices, matched = intervention
    fm = sum(total / max(1, supports[k]) for k, total in totals.items())
    metrics = dict(val_fm_loss=fm, val_duration_mae_frames=duration_error / rows if rows else None,
                   intervention_clips=len(indices), intervention_length_matched=matched,
                   target_faithfulness_ratio=None, mean_l2_separation=None, nll_shift=None)
    if indices:
        b = on_device(collate_od3m_batch([loader.dataset[i] for i in indices]), device)
        obj = _loss(model, vae, b, teacher=True)
        target = CFMSampleOutput(duration_frames=b["duration_frames"], root_xyz=b["root_xyz"],
                                 rot6d=b["rot6d"], face_weights=b["face_weights"])
        foil = torch.arange(len(indices)).reshape(-1, 2).flip(1).flatten()
        obs_ch = None
        if model.config.mode == "euclidean_fk":
            obs_ch = compute_c1_channel_mask(
                b["bone_mask"], b["face_mask"], b["padding_mask"].shape, device,
                torch.float32, vae=vae, latent_dim=obj["state_t"].shape[-1],
            )
        metrics.update(eval_collapse.evaluate_caption_intervention(
            model, state_t=obj["state_t"], t=obj["t"], target_velocity=obj["target_velocity"],
            target_motion=target, cond_tokens=b["cond_tokens"], cond_mask=b["cond_mask"],
            padding_mask=b["padding_mask"], discourse_state=b.get("discourse_state"),
            foil_indices=foil, observed_channels=obs_ch,
            require_equal_length=matched, vae=vae, num_steps=sample_steps, seed=seed))
    return json_metrics(metrics)


def train_cfm(shard_paths, out_dir, *, vae_dir, embedding_cache_path, config=None, mode=None, steps=1000,
              batch_size=8, max_frames=300, lr=2e-4, weight_decay=0.01, warmup_steps=100, grad_clip_norm=1.,
              fk_loss_weight=0.5, duration_loss_weight=0.25, pair_weight=0.15, eval_every=100, sample_steps=8,
              workers=0, device="auto", seed=0, release_track=None, sign_language=None,
              duration_use_length_feature=False, first_chunk_frames=None, window_frames=None,
              latent_layout=None, flow_forcing=None, supported_controls=None,
              curriculum_preset=None, curriculum_json=None, init_cfm_dir=None, log_every=1,
              length_bucket_pool=1, compile_model=False, anchor_prob=0.0, anchor_noise_std=0.04,
              stage_freeze_mode: StageFreezeMode = "none", lr_cond: float | None = None,
              lr_backbone: float | None = None, dit_lora_rank: int = 16,
              init_cond_proj_ridge: str | Path | None = None, status_cache_path: str | Path | None = None,
              discourse_dropout_prob: float = 0.20, status_contrastive_pairs: bool = False,
              face_head_loss_scale: float = 1.0, lora_adapter_dir: str | Path | None = None,
              backbone_type: BackboneType = "auto"):
    if eval_every < 1 or sample_steps < 1:
        raise ValueError("eval_every and sample_steps must be positive")
    if length_bucket_pool < 1:
        raise ValueError("length_bucket_pool must be positive")
    if not (0.0 <= float(discourse_dropout_prob) <= 1.0):
        raise ValueError(f"discourse_dropout_prob must lie in [0, 1], got {discourse_dropout_prob}")
    if float(face_head_loss_scale) <= 0.0:
        raise ValueError(f"face_head_loss_scale must be positive, got {face_head_loss_scale}")
    torch.manual_seed(seed)
    device, out_dir = resolve_device(device), Path(out_dir)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = dict(release_track=release_track, sign_language=sign_language, max_frames=max_frames,
                embedding_cache_path=embedding_cache_path, status_cache_path=status_cache_path,
                require_valid_caption=True)
    train = ConditionalDataset(shard_paths, split="train", **opts)
    val = ConditionalDataset(shard_paths, split="val", **opts)
    if pair_weight and min(batch_size, len(train)) < 2:
        raise ValueError("Pair loss needs at least two training clips per batch")
    curriculum_keyframes = load_curriculum_schedule(curriculum_preset, curriculum_json)
    curriculum_sampler = None
    pin = device.type == "cuda"
    dl_kwargs = {"prefetch_factor": 4} if workers > 0 else {}
    if curriculum_keyframes is not None:
        if len(train) == 0:
            raise ValueError("Empty train split")
        curriculum_sampler = CurriculumBatchSampler(
            train.records, batch_size=batch_size, steps=steps, keyframes=curriculum_keyframes, seed=seed,
            length_bucket_pool=length_bucket_pool, max_frames=max_frames,
        )
        loader = DataLoader(train, batch_sampler=curriculum_sampler, num_workers=workers,
                            persistent_workers=workers > 0, pin_memory=pin,
                            collate_fn=collate_od3m_batch, **dl_kwargs)
    elif length_bucket_pool > 1:
        if len(train) == 0:
            raise ValueError("Empty train split")
        bucket_sampler = LengthBucketedBatchSampler(
            train.records, batch_size=batch_size, length_bucket_pool=length_bucket_pool,
            max_frames=max_frames, seed=seed,
        )
        loader = DataLoader(train, batch_sampler=bucket_sampler, num_workers=workers,
                            persistent_workers=workers > 0, pin_memory=pin,
                            collate_fn=collate_od3m_batch, **dl_kwargs)
    else:
        loader = make_loader(train, batch_size, shuffle=True, workers=workers, pin_memory=pin)
    val_loader = make_loader(val, batch_size, workers=workers, pin_memory=pin)
    vae = load_vae(vae_dir, device)
    encoder = dict(train.cache.metadata)
    eff_backbone_type = backbone_type if backbone_type != "auto" else encoder.get("backbone_type", "auto")
    eff_lora_adapter_dir = str(lora_adapter_dir) if lora_adapter_dir is not None else encoder.get("lora_adapter_dir")
    encoder["backbone_type"] = eff_backbone_type
    encoder["lora_adapter_dir"] = eff_lora_adapter_dir
    encoder.setdefault("lora_sha256", None)
    encoder.setdefault("num_hidden_layers", 0)
    if config is not None:
        config = TrainingCFMConfig.from_dict(config.to_dict())
    elif init_cfm_dir is not None:
        init_dir = resolve_checkpoint_dir(init_cfm_dir)
        config = TrainingCFMConfig.from_dict(json.loads((init_dir / "cfm_config.json").read_text(encoding="utf-8")))
    else:
        config = TrainingCFMConfig()
    layout = latent_layout or (config.latent_layout if config.latent_layout == "6group" else vae.config.latent_layout)
    if layout != vae.config.latent_layout:
        raise ValueError("CFM latent_layout must match its VAE")
    dims = tuple(part.stop - part.start for part in vae.config.latent_slices.values())
    raw_controls = config.supported_controls if supported_controls is None else supported_controls
    if isinstance(raw_controls, Sequence) and not isinstance(raw_controls, str) and list(raw_controls) == ["pillar_a"]:
        raw_controls = PILLAR_A_CONTROLS
    controls = canonical_controls(raw_controls)
    if controls:
        tag_encoder = CaptionEncoder(
            encoder["model_name"],
            encoder["backend"],
            device=device,
            max_text_len=encoder["max_text_len"],
            cond_dim=encoder["cond_dim"],
            dtype=encoder["encoder_dtype"],
            backbone_type=eff_backbone_type,
            lora_adapter_dir=eff_lora_adapter_dir,
        )
        train.control_vectors = val.control_vectors = {tag: pooled for tag, (_, pooled) in
                                                       zip(controls, tag_encoder.encode(controls), strict=True)}
        if encoder["backend"] == "hf":
            encoder["backbone_type"] = tag_encoder.backbone_type
            encoder["num_hidden_layers"] = tag_encoder.num_hidden_layers
            if tag_encoder.lora_sha256 is not None:
                encoder["lora_sha256"] = tag_encoder.lora_sha256
        del tag_encoder
    if first_chunk_frames is None:
        first_chunk_frames = config.first_chunk_frames or vae.config.first_chunk_frames
    if window_frames is None:
        window_frames = config.window_frames if config.window_frames is not None else vae.config.window_frames
    config = replace(config, mode=mode or config.mode, latent_dim=vae.config.latent_dim,
                     latent_layout=layout, supported_controls=controls, standardized_latents=True,
                     latent_part_dims=(*dims[:3], sum(dims[3:])),
                     latent_6group_dims=dims if layout == "6group" else config.latent_6group_dims,
                     flow_forcing=config.flow_forcing if flow_forcing is None else flow_forcing,
                     first_chunk_frames=first_chunk_frames, window_frames=window_frames,
                     cond_dim=encoder["cond_dim"], pair_embedding_dim=encoder["cond_dim"] if pair_weight else None,
                     anchor_dropout_prob=0.0 if anchor_prob > 0.0 else config.anchor_dropout_prob,
                     duration_use_length_feature=config.duration_use_length_feature or bool(duration_use_length_feature))
    warm_state, warm_stats = (
        _load_warm_start_cfm(init_cfm_dir, config, vae.config.latent_dim)
        if init_cfm_dir is not None else (None, None)
    )
    stats = warm_stats if warm_stats is not None else compute_latent_stats(vae, make_loader(train, batch_size, workers=workers), device)
    vae = UnscalingVAEDecoderWrapper(vae, **stats).to(device).eval()
    model = PrecisionFlowHead(config).to(device)
    if warm_state is not None:
        if stage_freeze_mode != "none" or init_cond_proj_ridge is not None:
            missing, unexpected = model.load_state_dict(warm_state, strict=False)
            allowed_missing = {"pair_projection.weight"}
            allowed_unexpected = {"pair_projection.weight"}
            bad_missing = [k for k in missing if k not in allowed_missing]
            bad_unexpected = [k for k in unexpected if k not in allowed_unexpected]
            if bad_missing or bad_unexpected:
                raise RuntimeError(
                    f"Incompatible warm-start state_dict: missing={bad_missing}, unexpected={bad_unexpected}"
                )
        else:
            model.load_state_dict(warm_state, strict=True)
    if init_cond_proj_ridge is not None:
        apply_ridge_cond_proj_warm_start(model, init_cond_proj_ridge, reset_pair_projection=True)
    param_groups = configure_stage_freeze_mode(
        model,
        stage_freeze_mode,
        dit_lora_rank=dit_lora_rank,
        lr=lr,
        lr_cond=lr_cond,
        lr_backbone=lr_backbone,
    )
    if compile_model and hasattr(torch, "compile"):
        for blk in model.blocks:
            blk.compile(dynamic=True)
        model.compile(dynamic=True)
    optimizer, schedule = _build_optimizer_schedule(param_groups, lr, weight_decay, steps, warmup_steps)
    intervention = _intervention_rows(val)
    it, best = (iter(loader) if curriculum_sampler is not None else batches(loader)), float("inf")
    skipped = 0
    window_bucket_counts = {b: 0 for b in CURRICULUM_BUCKETS}
    for step in range(1, steps + 1):
        model.train()
        b = on_device(next(it), device)
        if pair_weight and len(b["text"]) == 1:
            b = on_device(next(it), device)  # Reshuffled next epoch; no singleton foil.
        if curriculum_sampler is not None:
            for i in range(len(b["clip_id"])):
                meta_row = {
                    "sign_language": b["sign_language"][i],
                    "register_tag": b["register_tag"][i],
                    "source_dataset": b["source_dataset"][i],
                }
                window_bucket_counts[classify_curriculum_bucket(meta_row)] += 1
        optimizer.zero_grad(set_to_none=True)
        losses = _loss(model, vae, b, fk_weight=fk_loss_weight, duration_weight=duration_loss_weight,
                       pair_weight=pair_weight, flow_forcing=config.flow_forcing,
                       anchor_prob=anchor_prob, anchor_noise_std=anchor_noise_std,
                       discourse_dropout_prob=discourse_dropout_prob,
                       status_contrastive_pairs=status_contrastive_pairs,
                       face_head_loss_scale=face_head_loss_scale)
        lr_now = optimizer.param_groups[0]["lr"]
        norm, reason = guarded_step(losses["total"], model, optimizer, schedule, grad_clip_norm)
        skipped += int(reason is not None)
        is_eval = (step % eval_every == 0 or step == steps)
        should_log = is_eval or step == 1 or (log_every <= 1) or (step % log_every == 0)
        if should_log:
            metrics = json_metrics({"step": step, "grad_norm": norm, "lr": lr_now,
                                    "skip_reason": reason, "skipped_nonfinite_batches": skipped,
                                    **{k: v.item() for k, v in losses.items()}})
        if is_eval:
            if curriculum_sampler is not None:
                metrics["curriculum_bucket_counts"] = dict(window_bucket_counts)
                window_bucket_counts = {b_name: 0 for b_name in CURRICULUM_BUCKETS}
            # Fix validation priors across checkpoints without perturbing the training noise stream.
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
                metrics.update(validate_cfm(model, vae, val_loader, intervention, device, out_dir / "samples",
                                            sample_steps, seed))
            _save_cfm_checkpoint(out_dir / "latest", model, metrics, stats=stats, encoder=encoder)
            if metrics["val_fm_loss"] < best:
                best = metrics["val_fm_loss"]
                _save_cfm_checkpoint(out_dir / "best", model, metrics, stats=stats, encoder=encoder)
        if should_log:
            log_step(out_dir, metrics)
    return metrics


def main():
    parser = trainer_parser("cfm")
    parser.add_argument("--vae-dir", required=True)
    parser.add_argument("--embedding-cache", "--embedding-cache-path", dest="embedding_cache_path", required=True)
    parser.add_argument("--mode", choices=("euclidean_fk", "so3_tangent"))
    parser.add_argument("--first-chunk-frames", type=int)
    parser.add_argument("--window-frames", type=int)
    parser.add_argument("--latent-layout", choices=("4group", "6group"))
    parser.add_argument("--flow-forcing", action="store_true", default=None)
    parser.add_argument("--supported-controls", nargs="*")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--fk-loss-weight", type=float, default=0.5)
    parser.add_argument("--duration-loss-weight", type=float, default=0.25)
    parser.add_argument("--pair-weight", type=float, default=0.15)
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument("--duration-use-length-feature", action="store_true")
    parser.add_argument("--curriculum-preset", choices=tuple(sorted(CURRICULUM_PRESETS)))
    parser.add_argument("--curriculum-json", type=Path)
    parser.add_argument("--init-cfm-dir", type=Path)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--length-bucket-pool", type=int, default=1)
    parser.add_argument("--compile", dest="compile_model", action="store_true")
    parser.add_argument("--anchor-prob", type=float, default=0.0)
    parser.add_argument("--anchor-noise-std", type=float, default=0.04)
    parser.add_argument("--stage-freeze-mode", choices=("none", "cond_warmup", "dit_lora"), default="none")
    parser.add_argument("--lr-cond", type=float, default=None)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--dit-lora-rank", type=int, default=16)
    parser.add_argument("--init-cond-proj-ridge", type=Path, default=None)
    parser.add_argument("--status-cache-path", type=Path, default=None)
    parser.add_argument("--discourse-dropout-prob", type=float, default=0.20)
    parser.add_argument("--status-contrastive-pairs", action="store_true", default=False)
    parser.add_argument("--face-head-loss-scale", type=float, default=1.0)
    parser.add_argument("--lora-adapter-dir", type=Path, default=None)
    parser.add_argument("--backbone-type", choices=("auto", "qwen3", "qwen3_5_vl"), default="auto")
    args = vars(parser.parse_args())
    path = args.pop("model_config")
    config = TrainingCFMConfig.from_dict(json.loads(path.read_text())) if path else None
    print(json.dumps(train_cfm(args.pop("shards"), config=config, **args)))


if __name__ == "__main__":
    main()
