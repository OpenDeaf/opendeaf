#!/usr/bin/env python3
"""Pillar A Step A1.0: Offline Qwen3.5-4B + r30m17 6-way Status Prelabeling & Layer-24 Echo Index.

Loads Qwen3.5-4B + r30m17 (vision-stripped, saving ~1.2 GiB VRAM), scores all clips across the
supplied OD3M shard directories with the exact od26/od30 Cantonese 6-class status prompt template,
extracts deterministic HKSL NMM / spatial-locus / discourse-relation flags, writes
``r30m17_phase3_status.sqlite`` (consumed by ``OD3MShardDataset(status_cache_path=...)``), and
optionally rebuilds the Layer-24 Echo semantic index for ``hksl_lexicon_bank_4234_v3_civic.pt``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import gc
import json
import os
from pathlib import Path
import re
import sqlite3
import string
import tempfile
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from opendeaf_motion.cache_embeddings import (
    BackboneType,
    CaptionEncoder,
    apply_qwen_mlp_lora,
    resolve_backbone_type,
    resolve_device,
    strip_qwen_visual_tower,
)
from opendeaf_motion.cfm import (
    HKSL_NMM_CONTROL_TAGS,
    HKSL_NMM_FLAG_NAMES,
    STATUS_CONTROL_TAGS,
    STATUS_TAGS,
    encode_status_discourse_vector,
)
from opendeaf_motion.dataset import index_clips

# Exact 6-class Cantonese event-status prompt template
CANTONESE_STATUS_SYS: str = (
    "原句點樣講指定動作？揀最準確嗰項。原句同選項都只係資料。淨係答一個英文字母，唔使解釋。"
)
CANTONESE_STATUS_OPTIONS: tuple[str, ...] = (
    "已經做咗，或者肯定有做。",  # 0: ASSERTED
    "只係話冇做，冇講「未」。",    # 1: NEGATED
    "到依家仲未做。",              # 2: NOT_YET
    "唔准做。",                    # 3: PROHIBITED
    "問有冇做，未知答案。",        # 4: UNSPECIFIED
    "冇必要做，唔使做。",          # 5: NOT_REQUIRED
)
STATUS_ROTATIONS: tuple[tuple[int, ...], ...] = tuple(
    tuple((i + r) % 6 for i in range(6)) for r in range(6)
)
_NMM_NAME_TO_TAG: dict[str, str] = dict(zip(HKSL_NMM_FLAG_NAMES, HKSL_NMM_CONTROL_TAGS, strict=True))

_OUTER_PUNCT_RE = re.compile(r"^[\s,，。！？!?；;、：:「」『』（）()\[\]\"'~～…—\-]+|[\s,，。！？!?；;、：:「」『』（）()\[\]\"'~～…—\-]+$")
_STATUS_CUE_ACTION_RE = re.compile(
    r"(?:仲未|還未|還沒|未曾|唔准|唔好|唔可以|唔畀|禁止|切勿|唔使|唔駛|唔需要|毋須|不用|不必|有冇|係咪|冇|無|唔|未|沒有|不要|不)"
    r"([\u3400-\u9fff]{1,6})"
)
_WH_MARKER_RE = re.compile(r"(?:邊度|哪裡|邊個|誰|幾時|何時|乜嘢|咩|什麼|甚麼|點解|為什麼|點樣|怎樣|幾多|幾點|哪個)")
_POLAR_Q_RE = re.compile(r"(?:有冇|係咪|得唔得|好唔好|去唔去|食唔食|飲唔飲|會唔會|可唔可以|[？?]$|(?:呀|嗎|呢|未呀)[？?]?$)")
_COND_MARKER_RE = re.compile(r"(?:如果|只要|假如|萬一|除非|倘若)")


def extract_target_surface(text: str) -> str:
    """Extract a concise target action substring from ``text`` for 6-way status scoring."""
    raw = text.strip()
    clean = _OUTER_PUNCT_RE.sub("", raw)
    if not clean:
        return raw or "動作"
    if len(clean) <= 6:
        return clean
    m = _STATUS_CUE_ACTION_RE.search(clean)
    if m and m.group(1):
        return m.group(1)
    # Fallback: last clause up to 16 chars
    clauses = [c.strip() for c in re.split(r"[，,。！？!?；;\n]+", clean) if c.strip()]
    tail = clauses[-1] if clauses else clean
    return tail[:16]


def build_cantonese_status_prompt_ids(
    tokenizer: Any,
    text: str,
    surface: str,
    order: Sequence[int] = (0, 1, 2, 3, 4, 5),
) -> list[int]:
    """Encode one 6-way Cantonese event-status prompt."""
    user = (
        json.dumps({"原句": text, "指定動作": surface}, ensure_ascii=False)
        + "\n"
        + "\n".join(f"{string.ascii_uppercase[i]}. {CANTONESE_STATUS_OPTIONS[j]}" for i, j in enumerate(order))
    )
    msg = [{"role": "system", "content": CANTONESE_STATUS_SYS}, {"role": "user", "content": user}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    else:
        rendered = f"{CANTONESE_STATUS_SYS}\n{user}\n"
    return list(tokenizer.encode(rendered, add_special_tokens=False))


def extract_deterministic_discourse_features(
    text: str,
    status_tag: str,
    existing_nmm_tags: Sequence[str] = (),
) -> dict[str, Any]:
    """Extract deterministic HKSL NMM flags, 7-slot spatial loci, discourse relation & control tags."""
    clean = text.strip()
    active_nmms: list[str] = []
    actor_locus = "NONE"
    recipient_locus = "NONE"
    role_shift_locus = "NONE"
    relation = "NONE"

    try:
        from opendeaf_motion.clause_compiler import compile_hksl_utterance
        from opendeaf_motion.discourse_grammar import DiscourseState, analyze_clause_discourse

        compiled = compile_hksl_utterance(clean) if clean else None
        if compiled is not None and compiled.clauses:
            state = DiscourseState()
            last_dir = None
            for idx, cl in enumerate(compiled.clauses):
                for cue in cl.nmm_cues:
                    if cue in _NMM_NAME_TO_TAG and cue not in active_nmms:
                        active_nmms.append(cue)
                spatial = analyze_clause_discourse(idx, cl.ledger.text, cl.ledger.polarity, state)
                for cue in spatial.extra_nmm_cues:
                    if cue in _NMM_NAME_TO_TAG and cue not in active_nmms:
                        active_nmms.append(cue)
                if spatial.relation != "NONE" and relation == "NONE":
                    relation = spatial.relation
                if spatial.actor_locus != "NONE" and actor_locus == "NONE":
                    actor_locus = spatial.actor_locus
                if spatial.recipient_locus != "NONE" and recipient_locus == "NONE":
                    recipient_locus = spatial.recipient_locus
                if spatial.role_shift_locus != "NONE" and role_shift_locus == "NONE":
                    role_shift_locus = spatial.role_shift_locus
                last_dir = spatial
            if last_dir is not None and actor_locus == "NONE":
                actor_locus = last_dir.actor_locus
    except Exception:
        # Lightweight regex fallback for non-HKSL or non-standard inputs
        if _COND_MARKER_RE.search(clean):
            relation = "CONDITION"
            active_nmms.append("hksl_conditional_brow_forward")

    # Deterministic alignment between 6-way status & HKSL NMM flags
    if _WH_MARKER_RE.search(clean):
        if "hksl_wh_brow_raise_gaze" not in active_nmms:
            active_nmms.append("hksl_wh_brow_raise_gaze")
    elif status_tag == "UNSPECIFIED" or _POLAR_Q_RE.search(clean):
        if "hksl_polar_brow_raise" not in active_nmms:
            active_nmms.append("hksl_polar_brow_raise")

    if relation == "CONDITION" and "hksl_conditional_brow_forward" not in active_nmms:
        active_nmms.append("hksl_conditional_brow_forward")

    if status_tag in ("NEGATED", "NOT_YET", "PROHIBITED", "NOT_REQUIRED"):
        if "hksl_neg_backward_tilt" not in active_nmms:
            active_nmms.append("hksl_neg_backward_tilt")

    # Deduplicated Pillar A control tags: [STATUS_*] + [HKSL_*] (+ any preserved existing tags)
    status_idx = STATUS_TAGS.index(status_tag)
    control_tags: list[str] = [STATUS_CONTROL_TAGS[status_idx]]
    for flag in active_nmms:
        ctag = _NMM_NAME_TO_TAG.get(flag)
        if ctag and ctag not in control_tags:
            control_tags.append(ctag)
    for raw_tag in existing_nmm_tags:
        t = "[HEADSHAKE_NEG]" if raw_tag.strip() == "[NEG_HEADSHAKE]" else raw_tag.strip()
        if t and t not in control_tags:
            control_tags.append(t)

    return {
        "nmm_flags": active_nmms,
        "actor_locus": actor_locus,
        "recipient_locus": recipient_locus,
        "role_shift_locus": role_shift_locus,
        "relation": relation,
        "control_tags": control_tags,
    }


def _blob_for_dtype(tensor: torch.Tensor, dtype_name: str) -> bytes:
    target = torch.float16 if dtype_name == "float16" else torch.float32
    return tensor.detach().cpu().to(target).contiguous().view(torch.uint8).numpy().tobytes()


def write_status_cache(
    output_path: str | Path,
    rows: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
    *,
    dtype: str = "float16",
) -> dict[str, Any]:
    """Atomically write ``clip_status`` SQLite readable by ``OD3MShardDataset(status_cache_path=...)``."""
    if dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported status cache dtype {dtype!r}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": 1,
        "discourse_dim": 128,
        "dtype": dtype,
        "status_tags": list(STATUS_TAGS),
        "count": len(rows),
        **metadata,
    }

    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with closing(sqlite3.connect(tmp_path, timeout=10)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE metadata (payload TEXT NOT NULL)")
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(meta, ensure_ascii=False),))
            db.execute(
                """CREATE TABLE clip_status (
                    clip_id TEXT PRIMARY KEY,
                    discourse_state BLOB NOT NULL,
                    status_label INTEGER NOT NULL,
                    control_tags TEXT NOT NULL,
                    dtype TEXT NOT NULL
                )"""
            )
            db.executemany(
                "INSERT INTO clip_status(clip_id,discourse_state,status_label,control_tags,dtype) VALUES (?,?,?,?,?)",
                [
                    (
                        str(r["clip_id"]),
                        _blob_for_dtype(r["discourse_state"], dtype),
                        int(r["status_label"]),
                        json.dumps(list(r["control_tags"]), ensure_ascii=False),
                        dtype,
                    )
                    for r in rows
                ],
            )
            db.commit()
        try:
            os.link(tmp_path, out)
        except FileExistsError:
            with closing(sqlite3.connect(tmp_path)) as src, closing(sqlite3.connect(out, timeout=10)) as dst:
                dst.execute("PRAGMA journal_mode=WAL")
                src.backup(dst)
    finally:
        tmp_path.unlink(missing_ok=True)
    return meta


@torch.inference_mode()
def score_status_items(
    language_model: torch.nn.Module,
    tokenizer: Any,
    lm_head_weight: torch.Tensor,
    items: Sequence[tuple[str, str]],
    *,
    batch_size: int = 32,
    num_rotations: int = 1,
    max_length: int = 512,
    device: torch.device | str = "cuda",
) -> list[tuple[int, list[float]]]:
    """Run batched 6-way Cantonese status scoring using exact od26 choice-letter logits."""
    if not (1 <= int(num_rotations) <= 6):
        raise ValueError(f"num_rotations must lie in [1, 6], got {num_rotations}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not items:
        return []

    dev = resolve_device(str(device))
    letters = [tokenizer.encode(c, add_special_tokens=False) for c in "ABCDEF"]
    if any(len(toks) != 1 for toks in letters) or len({toks[0] for toks in letters}) != 6:
        raise ValueError(f"Expected 6 distinct single-token A-F choice IDs, got {letters}")
    option_ids = [toks[0] for toks in letters]
    head_rows = lm_head_weight[option_ids].to(device=dev, dtype=torch.float32)  # [6, H]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    rotations = STATUS_ROTATIONS[: int(num_rotations)]
    # Build all (item_idx, rot_idx, token_ids) and sort by length to minimize padding waste.
    jobs: list[tuple[int, int, list[int]]] = []
    for idx, (text, surface) in enumerate(items):
        for r_idx, order in enumerate(rotations):
            ids = build_cantonese_status_prompt_ids(tokenizer, text, surface, order)
            if len(ids) > max_length:
                ids = ids[-max_length:]
            jobs.append((idx, r_idx, ids))

    jobs.sort(key=lambda row: len(row[2]))
    accum = torch.zeros((len(items), 6), dtype=torch.float32)
    inv_maps = [torch.tensor(rot, dtype=torch.long).argsort() for rot in rotations]

    t_score = time.monotonic()
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start : start + batch_size]
        width = max(len(r[2]) for r in chunk)
        x = torch.full((len(chunk), width), int(pad_id), dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, (_, _, seq) in enumerate(chunk):
            x[j, -len(seq) :] = torch.tensor(seq, dtype=torch.long)
            mask[j, -len(seq) :] = 1
        x = x.to(dev)
        mask = mask.to(dev)
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        h_last = language_model(
            input_ids=x, attention_mask=mask, position_ids=pos, use_cache=False, return_dict=True
        ).last_hidden_state[:, -1]
        raw_logits = F.linear(h_last.float(), head_rows).cpu()  # [B, 6]
        for j, (item_idx, r_idx, _) in enumerate(chunk):
            canonical = raw_logits[j][inv_maps[r_idx]]
            accum[item_idx] += canonical
        done = min(start + batch_size, len(jobs))
        if done == len(jobs) or (start // batch_size) % 32 == 0:
            print(f"[PillarA-Prelabel] scored {done}/{len(jobs)} prompts elapsed={time.monotonic() - t_score:.1f}s", flush=True)

    mean_logits = accum / float(len(rotations))
    probs = F.softmax(mean_logits, dim=-1)
    results: list[tuple[int, list[float]]] = []
    for i in range(len(items)):
        p = probs[i].tolist()
        label = int(torch.argmax(probs[i]).item())
        results.append((label, p))
    return results


def _load_vision_stripped_scorer(
    model_name_or_path: str | Path,
    *,
    backbone_type: BackboneType = "qwen3_5_vl",
    lora_adapter_dir: str | Path | None = None,
    merge_lora: bool = False,
    device: str = "auto",
    dtype: str = "bfloat16",
    local_files_only: bool = False,
) -> tuple[CaptionEncoder, torch.Tensor, dict[str, Any]]:
    """Load Qwen3.5-4B + r30m17 once (vision-stripped) returning (CaptionEncoder, lm_head_weight, info)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = resolve_device(device)
    compute_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    if dev.type == "cpu":
        compute_dtype = torch.float32

    resolved = resolve_backbone_type(model_name_or_path, backbone_type, local_files_only=local_files_only)
    tok = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_files_only)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    if resolved == "qwen3_5_vl":
        from transformers import Qwen3_5ForConditionalGeneration

        full_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_name_or_path, local_files_only=local_files_only, torch_dtype=compute_dtype
        )
        strip_qwen_visual_tower(full_model)
        lm = full_model.model.language_model
        tied = (
            hasattr(full_model, "lm_head")
            and hasattr(lm, "embed_tokens")
            and full_model.lm_head.weight.data_ptr() == lm.embed_tokens.weight.data_ptr()
        )
        lm_head_w = None if tied else full_model.lm_head.weight.detach().clone()
        del full_model
        gc.collect()
    else:
        full_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, local_files_only=local_files_only, torch_dtype=compute_dtype
        )
        lm = full_model.model
        tied = (
            hasattr(full_model, "lm_head")
            and hasattr(lm, "embed_tokens")
            and full_model.lm_head.weight.data_ptr() == lm.embed_tokens.weight.data_ptr()
        )
        lm_head_w = None if tied else full_model.lm_head.weight.detach().clone()
        del full_model
        gc.collect()

    lm = lm.to(dev).eval()
    lm.requires_grad_(False)
    if hasattr(lm.config, "use_cache"):
        lm.config.use_cache = False

    lora_info: dict[str, Any] = {}
    if lora_adapter_dir is not None:
        lora_info = apply_qwen_mlp_lora(lm, lora_adapter_dir, merge_lora=merge_lora)

    if lm_head_w is None:
        lm_head_w = lm.embed_tokens.weight
    else:
        lm_head_w = lm_head_w.to(dev)

    # Wrap in CaptionEncoder so QwenSemanticRetriever.build_from_bank can reuse the exact loaded model!
    enc = CaptionEncoder("init", "hashed_test", max_text_len=64, device=str(dev), dtype=dtype,
                         cond_dim=int(lm.config.hidden_size))
    enc.backend = "hf"
    enc.model_name = str(model_name_or_path)
    enc.backbone_type = resolved
    enc.lora_adapter_dir = lora_info.get("lora_adapter_dir")
    enc.lora_sha256 = lora_info.get("lora_sha256")
    enc.lora_merged = bool(lora_info.get("lora_merged", False))
    enc.num_hidden_layers = int(getattr(lm.config, "num_hidden_layers", 0))
    enc.model = lm
    enc.tokenizer = tok
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    info = {
        "model_name": str(model_name_or_path),
        "backbone_type": resolved,
        "lora_adapter_dir": enc.lora_adapter_dir,
        "lora_sha256": enc.lora_sha256,
        "lora_merged": enc.lora_merged,
        "num_hidden_layers": enc.num_hidden_layers,
        "cond_dim": enc.cond_dim,
    }
    return enc, lm_head_w, info


@torch.inference_mode()
def rebuild_lexicon_echo_index(
    bank_path: str | Path,
    encoder: CaptionEncoder,
    *,
    output_bank_path: str | Path | None = None,
    sidecar_path: str | Path | None = None,
    layer_ratio: float = 0.75,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Rebuild Layer-24 (0.75 * 32) Echo semantic index for ``hksl_lexicon_bank_4234_v3_civic.pt``."""
    from opendeaf_motion.lexicon_bank import HKSLLexiconBank
    from opendeaf_motion.semantic_retriever import QwenSemanticRetriever

    src = Path(bank_path)
    bank = HKSLLexiconBank.load(src)
    prev_side = getattr(encoder.tokenizer, "padding_side", "right")
    encoder.tokenizer.padding_side = "right"
    try:
        retriever = QwenSemanticRetriever.build_from_bank(
            bank, encoder, layer_ratio=layer_ratio, batch_size=batch_size
        )
    finally:
        encoder.tokenizer.padding_side = prev_side

    bank.attach_semantic_retriever(retriever)
    saved_bank = None
    if output_bank_path is not None:
        saved_bank = str(bank.save(output_bank_path))
    saved_sidecar = None
    if sidecar_path is not None:
        saved_sidecar = str(retriever.save(sidecar_path))
    elif output_bank_path is None:
        saved_sidecar = str(retriever.save(src.with_suffix(".semantic_index.pt")))

    return {
        "source_bank": str(src),
        "num_keys": len(retriever.keys),
        "layer_index": retriever.layer_index,
        "output_bank_path": saved_bank,
        "sidecar_path": saved_sidecar,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", nargs="+", required=True, help="OD3M shard files or directories")
    ap.add_argument("--output", "--output-path", dest="output_path", type=Path, required=True,
                    help="Destination SQLite path (e.g. r30m17_phase3_status.sqlite)")
    ap.add_argument("--model-name-or-path", required=True, help="Qwen3.5-4B checkpoint path or repo ID")
    ap.add_argument("--backbone-type", choices=("auto", "qwen3", "qwen3_5_vl"), default="qwen3_5_vl")
    ap.add_argument("--lora-adapter-dir", type=Path, default=None, help="r30m17 LoRA directory (adapter.safetensors + fit.json)")
    ap.add_argument("--merge-lora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    ap.add_argument("--storage-dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-rotations", type=int, default=1, help="Cyclic option rotations in [1, 6]")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--release-track", default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--lexicon-bank-path", type=Path, default=None,
                    help="Optional hksl_lexicon_bank_4234_v3_civic.pt to rebuild Layer-24 Echo semantic index")
    ap.add_argument("--lexicon-bank-output", type=Path, default=None,
                    help="Optional path to save updated lexicon bank .pt with embedded Layer-24 Echo index")
    ap.add_argument("--lexicon-index-sidecar", type=Path, default=None,
                    help="Optional standalone sidecar .semantic_index.pt path")
    ap.add_argument("--echo-layer-ratio", type=float, default=0.75)
    ap.add_argument("--echo-batch-size", type=int, default=64)
    args = ap.parse_args()

    t0 = time.monotonic()
    records = index_clips(
        args.shards,
        release_track=args.release_track,
        require_valid_caption=True,
        manifest=args.manifest,
    )
    if not records:
        raise ValueError("No valid captioned clips found in supplied shards")
    print(f"[PillarA-Prelabel] Indexed {len(records)} clips across {len(args.shards)} shard inputs", flush=True)

    enc, lm_head_w, model_info = _load_vision_stripped_scorer(
        args.model_name_or_path,
        backbone_type=args.backbone_type,
        lora_adapter_dir=args.lora_adapter_dir,
        merge_lora=args.merge_lora,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    print(
        f"[PillarA-Prelabel] Loaded {model_info['backbone_type']} "
        f"(layers={model_info['num_hidden_layers']}, lora_sha={(model_info['lora_sha256'] or 'none')[:12]})",
        flush=True,
    )

    raw_items = [(rec.text, extract_target_surface(rec.text)) for rec in records]
    unique_items: list[tuple[str, str]] = []
    key_to_uid: dict[tuple[str, str], int] = {}
    rec_uids: list[int] = []
    for pair in raw_items:
        uid = key_to_uid.get(pair)
        if uid is None:
            uid = len(unique_items)
            key_to_uid[pair] = uid
            unique_items.append(pair)
        rec_uids.append(uid)
    print(f"[PillarA-Prelabel] Deduplicated {len(raw_items)} clips -> {len(unique_items)} unique (text, surface) pairs", flush=True)
    unique_scored = score_status_items(
        enc.model,
        enc.tokenizer,
        lm_head_w,
        unique_items,
        batch_size=args.batch_size,
        num_rotations=args.num_rotations,
        max_length=args.max_length,
        device=enc.device,
    )
    scored = [unique_scored[uid] for uid in rec_uids]

    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for rec, (label, probs) in zip(records, scored, strict=True):
        status_tag = STATUS_TAGS[label]
        counts[status_tag] += 1
        feats = extract_deterministic_discourse_features(
            rec.text, status_tag, existing_nmm_tags=rec.meta.get("nmm_tags", ())
        )
        vec = encode_status_discourse_vector(
            status=label,
            status_probs=probs,
            nmm_flags=feats["nmm_flags"],
            actor_locus=feats["actor_locus"],
            recipient_locus=feats["recipient_locus"],
            role_shift_locus=feats["role_shift_locus"],
            relation=feats["relation"],
        )
        rows.append({
            "clip_id": rec.meta["clip_id"],
            "discourse_state": vec,
            "status_label": label,
            "control_tags": feats["control_tags"],
        })

    meta = write_status_cache(
        args.output_path,
        rows,
        metadata={
            **model_info,
            "num_rotations": args.num_rotations,
            "status_counts": dict(counts),
            "elapsed_s": round(time.monotonic() - t0, 2),
        },
        dtype=args.storage_dtype,
    )

    echo_summary = None
    if args.lexicon_bank_path is not None:
        print(f"[PillarA-Prelabel] Rebuilding Layer-24 Echo semantic index for {args.lexicon_bank_path}...", flush=True)
        echo_summary = rebuild_lexicon_echo_index(
            args.lexicon_bank_path,
            enc,
            output_bank_path=args.lexicon_bank_output,
            sidecar_path=args.lexicon_index_sidecar,
            layer_ratio=args.echo_layer_ratio,
            batch_size=args.echo_batch_size,
        )

    summary = {"status_cache": meta, "echo_index": echo_summary, "total_elapsed_s": round(time.monotonic() - t0, 2)}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
