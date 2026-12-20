#!/usr/bin/env python3
"""Track 4 Quantitative 4,234-Sign Domain Gap Audit & 250-Clip Compositional HKSL Pilot Generator.

Audits:
  1. Real ``hksl_lexicon_bank_4234_v3_civic.pt`` (4,234/4,235 clips, 3,500 keys) across 10
     real-world HKSL domains (400 canonical probes), reporting direct + alias-resolved coverage,
     missing studio capture targets, signer/source/length stats, and stratified PoseQCGate health.
  2. Existing prepared motion & Pillar-A evaluation artifacts under `OPENDEAF_TRAINING_ROOT`
     (read-only) + clean-room ``MotionSourceRegistry`` commercial firewall audit.

Generates (under `<training-root>/motion-scaleup-v1/`):
  - ``scaleup_audit_report.json``
  - ``compositional_pilot_250.pt``
  - ``compositional_pilot_250_receipt.json``
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from safetensors.torch import load_file
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent.parent
_OPENDEAF_MOTION_ROOT = _REPO_ROOT / "models" / "opendeaf-motion"
for _p in (str(_REPO_ROOT), str(_OPENDEAF_MOTION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.data_engine.license_guard import BuildMode
from scripts.data_engine.pose_qc_gate import PoseClipInput, PoseQCGate, QCDecision
from scripts.data_engine.motion_scaleup.hksl_motion_augmenter import (
    ARKIT_BROW_DOWN_L,
    ARKIT_BROW_DOWN_R,
    ARKIT_BROW_INNER_UP,
    ARKIT_EYE_SQUINT_L,
    ARKIT_EYE_SQUINT_R,
    ARKIT_EYE_WIDE_L,
    ARKIT_EYE_WIDE_R,
    HEAD_IDX,
    STATUS_TAGS,
    SignSegment,
    compute_self_penetration_mm,
    forward_kinematics,
    prepare_sign_clip,
    rot6d_to_matrix,
    so3_log,
    synthesize_compositional_clip,
)
from scripts.data_engine.motion_scaleup.source_catalog import (
    DEFAULT_HK_CONFIG_PATH,
    build_default_hksl_motion_catalog,
    load_capture_protocol,
)

DEFAULT_TRAINING_ROOT = Path(os.environ.get("OPENDEAF_TRAINING_ROOT", "./artifacts/training"))
DEFAULT_LEXICON_PATH = DEFAULT_TRAINING_ROOT / "edge-assets/lexicon/hksl_lexicon_bank_4234_v3_civic.pt"
DEFAULT_VAE_DIR = DEFAULT_TRAINING_ROOT / "edge-assets/vae_10m"
DEFAULT_OUTPUT_DIR = DEFAULT_TRAINING_ROOT / "motion-scaleup-v1"

# Canonical Hong Kong Cantonese -> HKSL lexicon bank aliases (mirrors lexicon_bank.py)
CANONICAL_HKSL_ALIASES: dict[str, tuple[str, ...]] = {
    "佢": ("他",),
    "她": ("他",),
    "阿爸": ("爸爸",),
    "阿媽": ("媽媽",),
    "尋日": ("昨天",),
    "琴日": ("昨天",),
    "而家": ("現在",),
    "朝早": ("早上",),
    "下晝": ("下午",),
    "夜晚": ("晚上",),
    "明天": ("聽日", "明天"),
    "今天": ("今日", "今天"),
    "唔": ("不",),
    "冇": ("沒有",),
    "未": ("尚未",),
    "仲未": ("尚未",),
    "唔可以": ("不可以",),
    "唔准": ("不可以",),
    "唔使": ("不需要", "唔需要"),
    "唔駛": ("不需要", "唔需要"),
    "不用": ("不需要", "唔需要"),
    "不必": ("不需要", "唔需要"),
    "無須": ("不需要", "唔需要"),
    "唔知": ("不知道",),
    "唔識": ("不知道",),
    "邊個": ("誰",),
    "幾時": ("何時",),
    "乜嘢": ("什麼", "甚麼"),
    "咩": ("什麼", "甚麼"),
    "地鐵": ("港鐵",),
    "落雨": ("雨",),
    "生病": ("病",),
    "吃藥": ("食藥", "吃藥"),
    "食咗飯": ("食飯",),
    "吃": ("食",),
    "喝": ("飲",),
    "瞓覺": ("睡覺",),
    "行路": ("行", "走路"),
    "返工": ("工作",),
    "上班": ("工作",),
    "返學": ("返學", "上學"),
    "多謝": ("謝謝",),
    "俾": ("俾", "給"),
    "睇": ("睇", "看"),
    "入面": ("裡面", "入面"),
    "隔離": ("旁邊", "隔離"),
}

# Exact 10 Real-World HKSL Domains (40 canonical Hong Kong probe concepts each = 400 total)
DOMAIN_PROBES_10: dict[str, tuple[str, ...]] = {
    "daily_family": (
        "爸爸", "媽媽", "屋企", "屋企人", "朋友", "食飯", "飲", "水",
        "茶", "睡覺", "沖涼", "走路", "去", "來", "買", "菜",
        "水果", "今日", "聽日", "昨天", "早上", "晚上", "開心", "累",
        "冷", "雨", "家", "家人", "哥哥", "弟弟", "姐姐", "妹妹",
        "婆婆", "公公", "小朋友", "老人家", "工作", "休息", "電話", "電視",
    ),
    "medical_hospital": (
        "醫生", "醫院", "護士", "病人", "病", "食藥", "吃藥", "藥",
        "痛", "發燒", "頭痛", "肚痛", "感冒", "咳嗽", "手術", "檢查",
        "診所", "急症室", "覆診", "打針", "血", "心臟", "肺", "牙醫",
        "中醫", "西醫", "健康", "唔舒服", "受傷", "暈", "過敏", "處方",
        "藥房", "輪椅", "保健", "疫苗", "醫管局", "病房", "急救", "體溫",
    ),
    "civic_government_pdf": (
        "政府", "香港", "立法會", "特首", "市民", "申請", "表格", "文件",
        "證明", "身分證", "身份證", "護照", "津貼", "福利", "醫療券", "長者",
        "投票", "法律", "權利", "責任", "投訴", "查詢", "免費", "規定",
        "政策", "公屋", "居屋", "社會", "社區", "服務", "中心", "部門",
        "通知", "報告", "簽名", "地址", "登記", "批准", "資格", "補貼",
    ),
    "numerals_hkd_currency": (
        "零", "一", "二", "三", "四", "五", "六", "七",
        "八", "九", "十", "十一", "十二", "二十", "一百", "一千",
        "一萬", "元", "蚊", "港幣", "港元", "錢", "百", "千",
        "萬", "億", "半", "第一", "第二", "點", "分", "秒",
        "年", "月", "日", "星期", "小時", "分鐘", "幾多", "價錢",
    ),
    "negation_aspect": (
        "沒有", "冇", "尚未", "仲未", "未", "不", "唔", "不是",
        "唔係", "不可以", "唔准", "不能", "不會", "不需要", "唔使", "不要",
        "唔好", "唔明", "不明白", "不知道", "唔知", "不喜歡", "不鍾意", "不開心",
        "不怕", "有", "已經", "完成", "禁止", "必須", "應該", "可以",
        "需要", "可能", "點解", "邊個", "邊度", "什麼", "何時", "誰",
    ),
    "emergency": (
        "救命", "幫助", "幫忙", "幫手", "警察", "消防", "消防員", "火",
        "火災", "危險", "小心", "安全", "意外", "地震", "颱風", "打風",
        "黑雨", "洪水", "逃生", "出口", "報警", "救護車", "醫院", "急",
        "緊急", "停", "不要動", "受傷", "流血", "痛", "暈", "失蹤",
        "迷路", "求救", "警告", "警報", "疏散", "庇護", "風球", "暴雨",
    ),
    "transport_mtr": (
        "港鐵", "地鐵", "巴士", "的士", "電車", "渡輪", "船", "火車",
        "高鐵", "機場", "飛機", "車站", "月台", "出口", "轉車", "乘搭",
        "坐車", "開車", "司機", "八達通", "車費", "票", "塞車", "慢",
        "快", "左", "右", "前", "後", "直行", "過馬路", "紅綠燈",
        "斑馬線", "隧道", "橋", "停車場", "單車", "步行", "方向", "地圖",
    ),
    "finance_banking": (
        "銀行", "錢", "戶口", "帳戶", "存款", "提款", "轉帳", "過數",
        "信用卡", "支票", "利息", "貸款", "按揭", "稅", "薪金", "人工",
        "工資", "保險", "投資", "股票", "基金", "匯率", "收據", "發票",
        "帳單", "交費", "付款", "找續", "便宜", "貴", "慳錢", "騙案",
        "詐騙", "密碼", "櫃員機", "破產", "退休", "強積金", "財富", "預算",
    ),
    "education": (
        "學校", "老師", "學生", "校長", "課室", "班", "功課", "考試",
        "測驗", "成績", "畢業", "大學", "中學", "小學", "幼稚園", "讀書",
        "學習", "返學", "上學", "放學", "書", "筆", "紙", "圖書館",
        "問題", "答案", "明白", "教", "練習", "獎學金", "學費", "課程",
        "中文", "英文", "數學", "科學", "歷史", "體育", "電腦", "手語",
    ),
    "pronouns_loci": (
        "我", "你", "他", "佢", "我們", "你們", "他們", "自己",
        "大家", "別人", "誰", "邊個", "這", "那", "這裡", "那裡",
        "邊度", "上面", "下面", "裡面", "入面", "外面", "前面", "後面",
        "旁邊", "隔離", "中間", "左邊", "右邊", "給", "俾", "幫手",
        "問", "告訴", "通知", "教", "看", "睇", "等", "支持",
    ),
}


@dataclass(frozen=True)
class PilotSentenceSpec:
    """Specification for one continuous compositional HKSL sentence in the 250-clip pilot."""

    clip_id: str
    group: str
    domain: str
    pair_id: str | None
    text_yue: str
    text_zh_hant: str
    glosses: tuple[str, ...]
    status: str
    extra_nmm_flags: tuple[str, ...] = ()
    role_shift_locus: str = "NONE"
    actor_locus: str = "NONE"
    recipient_locus: str = "NONE"
    relation: str = "NONE"


def audit_lexicon_bank_domains(bank: Mapping[str, Any]) -> dict[str, Any]:
    """Audit ``hksl_lexicon_bank_4234_v3_civic.pt`` inventory and exact 10-domain coverage."""
    entries: Mapping[str, list[dict[str, Any]]] = bank["entries"]
    latents_by_clip: Mapping[str, torch.Tensor] = bank["latents_by_clip"]
    keys = set(entries.keys())

    seen_cids: set[str] = set()
    sources = Counter()
    splits = Counter()
    signers = Counter()
    lengths: list[int] = []
    trimmed_double_demos = 0

    for ents in entries.values():
        for e in ents:
            cid = str(e["clip_id"])
            if cid in seen_cids:
                continue
            seen_cids.add(cid)
            sources[str(e.get("source_dataset", "unknown"))] += 1
            splits[str(e.get("split", "unknown"))] += 1
            signers[str(e.get("signer_id", "unknown"))] += 1
            lengths.append(int(e.get("num_frames", 0)))
            if e.get("trimmed_double_demo"):
                trimmed_double_demos += 1

    lengths_sorted = sorted(lengths) if lengths else [0]

    def _pct(p: float) -> int:
        idx = min(len(lengths_sorted) - 1, max(0, int(round(p * (len(lengths_sorted) - 1)))))
        return int(lengths_sorted[idx])

    domain_reports: dict[str, Any] = {}
    total_probes = 0
    total_direct = 0
    total_alias_resolved = 0
    total_capture_clips_needed = 0

    for domain, probes in DOMAIN_PROBES_10.items():
        direct_hits: list[str] = []
        alias_only_hits: list[dict[str, str]] = []
        missing: list[str] = []

        for term in probes:
            if term in keys:
                direct_hits.append(term)
            else:
                alias_hit = next((a for a in CANONICAL_HKSL_ALIASES.get(term, ()) if a in keys), None)
                if alias_hit is not None:
                    alias_only_hits.append({"surface": term, "resolved_key": alias_hit})
                else:
                    missing.append(term)

        n = len(probes)
        direct_pct = round(100.0 * len(direct_hits) / max(1, n), 1)
        resolved_cnt = len(direct_hits) + len(alias_only_hits)
        resolved_pct = round(100.0 * resolved_cnt / max(1, n), 1)

        # Studio expansion budget: 15 multi-signer continuous + isolated clips per missing concept
        # plus continuous sentence coverage for domains under 80%
        est_clips_needed = len(missing) * 18 + (120 if resolved_pct < 75.0 else 60)
        est_hours_needed = round(est_clips_needed * 3.8 / 3600.0, 2)
        priority = "P0_CRITICAL" if resolved_pct < 55.0 else ("P1_HIGH" if resolved_pct < 75.0 else "P2_STANDARD")

        total_probes += n
        total_direct += len(direct_hits)
        total_alias_resolved += resolved_cnt
        total_capture_clips_needed += est_clips_needed

        domain_reports[domain] = {
            "probe_count": n,
            "direct_matched": len(direct_hits),
            "direct_coverage_pct": direct_pct,
            "alias_resolved_matched": resolved_cnt,
            "alias_resolved_coverage_pct": resolved_pct,
            "missing_count": len(missing),
            "priority": priority,
            "direct_examples": direct_hits[:10],
            "alias_only_matches": alias_only_hits,
            "missing_high_priority_terms": missing,
            "recommended_tier_a_capture_clips": est_clips_needed,
            "recommended_tier_a_capture_hours": est_hours_needed,
        }

    # Sort domains from lowest resolved coverage to highest for capture prioritization
    gap_ranking = [
        {
            "domain": dom,
            "direct_coverage_pct": rep["direct_coverage_pct"],
            "alias_resolved_coverage_pct": rep["alias_resolved_coverage_pct"],
            "missing_count": rep["missing_count"],
            "priority": rep["priority"],
        }
        for dom, rep in sorted(
            domain_reports.items(), key=lambda kv: (kv[1]["alias_resolved_coverage_pct"], kv[1]["direct_coverage_pct"])
        )
    ]

    return {
        "lexicon_inventory": {
            "total_latent_clips": len(latents_by_clip),
            "total_indexed_unique_clips": len(seen_cids),
            "total_unique_keys": len(keys),
            "latent_dim": int(bank.get("latent_dim", 112)),
            "double_demos_trimmed": trimmed_double_demos,
            "source_dataset_counts": dict(sources),
            "split_counts": dict(splits),
            "unique_signers": len(signers),
            "top_signers": signers.most_common(10),
            "frame_length_stats": {
                "min": int(lengths_sorted[0]),
                "p25": _pct(0.25),
                "p50": _pct(0.50),
                "p75": _pct(0.75),
                "p90": _pct(0.90),
                "max": int(lengths_sorted[-1]),
            },
            "license_status_note": (
                "Current 4,235-clip bank consists of HKU-HKSLLEX (3,665), CUHK-SLCO-Consented (569), "
                "and OpenDeaf-Civic-Primitives (1). Commercial open-weights release requires Tier-A "
                "CC-BY-4.0 / CC0 studio capture or executed CC-BY de-identified 3D pose MOUs."
            ),
        },
        "domain_coverage_summary": {
            "num_domains": len(DOMAIN_PROBES_10),
            "total_probes": total_probes,
            "total_direct_matched": total_direct,
            "overall_direct_coverage_pct": round(100.0 * total_direct / max(1, total_probes), 1),
            "total_alias_resolved_matched": total_alias_resolved,
            "overall_alias_resolved_coverage_pct": round(100.0 * total_alias_resolved / max(1, total_probes), 1),
            "total_recommended_tier_a_capture_clips": total_capture_clips_needed,
            "total_recommended_tier_a_capture_hours": round(total_capture_clips_needed * 3.8 / 3600.0, 2),
        },
        "gap_priority_ranking": gap_ranking,
        "domains": domain_reports,
    }


def audit_existing_motion_inventory(training_root: Path = DEFAULT_TRAINING_ROOT) -> dict[str, Any]:
    """Read-only audit of existing prepared motion shards, VAE/CFM checkpoints & Pillar-A eval baselines."""
    inv: dict[str, Any] = {"training_root": str(training_root)}

    # 1. prepared/signverse_micro/manifest.jsonl
    sv_manifest = training_root / "prepared/signverse_micro/manifest.jsonl"
    if sv_manifest.is_file():
        rows = [json.loads(line) for line in sv_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        langs = Counter(r.get("sign_language", "unknown") for r in rows)
        lics = Counter(r.get("license", "unknown") for r in rows)
        inv["prepared_signverse_micro"] = {
            "path": str(sv_manifest),
            "clip_count": len(rows),
            "sign_languages": dict(langs),
            "licenses": dict(lics),
            "has_3d_count": sum(1 for r in rows if r.get("has_3d")),
            "commercial_tier_a_eligible": False,
            "reason": "CC-BY-NC-4.0 non-commercial 2D keypoints; blocked by LicenseFirewall(OPEN_WEIGHTS_COMMERCIAL).",
        }

    # 2. tvb-hksl-research-20261215 demo inventory
    tvb_inv = training_root / "tvb-hksl-research-20261215/reports/tvb-demo-inventory.json"
    if tvb_inv.is_file():
        tvb_rows = json.loads(tvb_inv.read_text(encoding="utf-8"))
        inv["tvb_hksl_research_demo"] = {
            "path": str(tvb_inv),
            "clip_count": len(tvb_rows),
            "resolutions": sorted({f"{r['streams'][0]['width']}x{r['streams'][0]['height']}" for r in tvb_rows if r.get("streams")}),
            "commercial_tier_a_eligible": False,
            "reason": "ACADEMIC-RESEARCH-ONLY Tier C broadcast corpus; blocked in commercial builds.",
        }

    # 3. Frozen MotionVAE vae_10m metrics
    vae_metrics = training_root / "edge-assets/vae_10m/metrics.json"
    if vae_metrics.is_file():
        vm = json.loads(vae_metrics.read_text(encoding="utf-8"))
        inv["motion_vae_10m"] = {
            "path": str(vae_metrics),
            "step": vm.get("step"),
            "val_body_mpjpe_mm": round(float(vm.get("val_body_mpjpe_mm", 0.0)), 3),
            "val_hand_mpjpe_mm": round(float(vm.get("val_hand_mpjpe_mm", 0.0)), 3),
            "val_penetration_mm": float(vm.get("val_penetration_mm", 0.0)),
            "val_contact_f1": round(float(vm.get("val_contact_f1", 0.0)), 4),
        }

    # 4. Pillar A evaluation baseline (PILLAR_A_GATES_REPORT.json)
    pillar_report = training_root / "pillar_a_r30m17_v1/PILLAR_A_GATES_REPORT.json"
    if pillar_report.is_file():
        pr = json.loads(pillar_report.read_text(encoding="utf-8"))
        g1 = pr.get("g1_verify_accuracy", {})
        stages_summary: dict[str, Any] = {}
        for stage_k, stage_v in g1.items():
            if isinstance(stage_v, dict):
                stages_summary[stage_k] = {
                    "body_mpjpe_mm": round(float(stage_v.get("body_mpjpe_mm", 0.0)), 2),
                    "hand_mpjpe_mm": round(float(stage_v.get("hand_mpjpe_mm", 0.0)), 2),
                    "retrieval_r1_pct": round(float(stage_v.get("retrieval_r1", 0.0)) * 100.0, 2),
                    "retrieval_r5_pct": round(float(stage_v.get("retrieval_r5", 0.0)) * 100.0, 2),
                    "penetration_mm": float(stage_v.get("penetration_mm", 0.0)),
                    "unique_signers": stage_v.get("unique_signers"),
                }
        inv["pillar_a_baseline_gates"] = {
            "path": str(pillar_report),
            "stages": stages_summary,
            "target_roadmap_goal": {
                "target_mpjpe_mm": "<50.0",
                "target_retrieval_r1_pct": ">70.0",
                "current_best_val96_body_mpjpe_mm": stages_summary.get("stage_a2_shortcut_4step", {}).get("body_mpjpe_mm"),
                "current_roadmap_reported_mpjpe_mm": 84.11,
                "current_roadmap_reported_r1_pct": 42.3,
            },
        }

    # 5. Source catalog commercial firewall & capture protocol check
    registry = build_default_hksl_motion_catalog(build_mode=BuildMode.OPEN_WEIGHTS_COMMERCIAL)
    inv["tier_a_source_catalog_audit"] = registry.audit_catalog(
        build_mode=BuildMode.OPEN_WEIGHTS_COMMERCIAL, raise_on_violation=False
    )
    protocol = load_capture_protocol()
    inv["capture_protocol_summary"] = {
        "schema_version": protocol["schema_version"],
        "protocol_id": protocol["protocol_id"],
        "capture_fps": protocol["frame_rate_and_shutter"]["capture_fps"],
        "canonical_fps": protocol["frame_rate_and_shutter"]["canonical_fps"],
        "max_self_penetration_mm": protocol["pose_extraction_and_lifting_qc"]["lifting_and_retargeting"]["kinematic_invariants"]["max_self_penetration_mm"],
    }
    return inv


def audit_lexicon_kinematic_health(
    bank: Mapping[str, Any],
    vae: Any,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    qc: PoseQCGate,
    *,
    sample_size: int = 240,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Audit raw vs boundary-cleaned PoseQCGate health across a stratified sample of real lexicon clips."""
    rng = random.Random(seed)
    all_cids = sorted(bank["latents_by_clip"].keys())
    pick = rng.sample(all_cids, min(sample_size, len(all_cids)))

    raw_counts = Counter()
    cleaned_counts = Counter()
    raw_pen_nonzero = 0
    cleaned_pen_nonzero = 0
    tail_glitch_recovered = 0
    raw_max_steps: list[float] = []
    cleaned_max_steps: list[float] = []
    cleaned_max_gimbals: list[float] = []

    with torch.no_grad():
        for cid in pick:
            z_std = bank["latents_by_clip"][cid].float()
            z_raw = (z_std * latent_std + latent_mean).unsqueeze(0)
            dec = vae.decode(z_raw)
            r = dec.root_xyz[0].float()
            q = dec.rot6d[0].float()
            f = dec.face_weights[0].float()

            j_raw = forward_kinematics(r, q)
            res_raw = qc.evaluate(
                PoseClipInput(clip_id=cid, width=1280, height=720, fps=30.0, joints_3d=j_raw.numpy(), wrist_rotations=q.numpy())
            )
            raw_counts[res_raw.decision.value] += 1
            raw_max_steps.append(float(res_raw.metrics.get("wrist_max_step_m") or 0.0))
            if compute_self_penetration_mm(r, q).max_penetration_mm > 0.0:
                raw_pen_nonzero += 1

            seg_clean = prepare_sign_clip(SignSegment(cid, r, q, f, clip_id=cid))
            j_cl = forward_kinematics(seg_clean.root_xyz, seg_clean.rot6d)
            res_cl = qc.evaluate(
                PoseClipInput(
                    clip_id=cid,
                    width=1280,
                    height=720,
                    fps=30.0,
                    joints_3d=j_cl.numpy(),
                    wrist_rotations=seg_clean.rot6d.numpy(),
                )
            )
            cleaned_counts[res_cl.decision.value] += 1
            cleaned_max_steps.append(float(res_cl.metrics.get("wrist_max_step_m") or 0.0))
            cleaned_max_gimbals.append(float(res_cl.metrics.get("wrist_max_gimbal_deg") or 0.0))
            if compute_self_penetration_mm(seg_clean.root_xyz, seg_clean.rot6d).max_penetration_mm > 0.0:
                cleaned_pen_nonzero += 1
            if res_raw.decision is not QCDecision.KEEP and res_cl.decision is QCDecision.KEEP:
                tail_glitch_recovered += 1

    return {
        "sampled_clips": len(pick),
        "raw_qc_counts": dict(raw_counts),
        "raw_keep_rate_pct": round(100.0 * raw_counts["Keep"] / max(1, len(pick)), 2),
        "cleaned_qc_counts": dict(cleaned_counts),
        "cleaned_keep_rate_pct": round(100.0 * cleaned_counts["Keep"] / max(1, len(pick)), 2),
        "tail_glitch_recovered_clips": tail_glitch_recovered,
        "raw_penetration_nonzero_clips": raw_pen_nonzero,
        "cleaned_penetration_nonzero_clips": cleaned_pen_nonzero,
        "raw_wrist_max_step_p95_m": round(float(np.percentile(raw_max_steps, 95)), 4) if raw_max_steps else 0.0,
        "cleaned_wrist_max_step_p95_m": round(float(np.percentile(cleaned_max_steps, 95)), 4) if cleaned_max_steps else 0.0,
        "cleaned_wrist_gimbal_p95_deg": round(float(np.percentile(cleaned_max_gimbals, 95)), 2) if cleaned_max_gimbals else 0.0,
    }


def build_pilot_sentence_specs(available_keys: set[str]) -> list[PilotSentenceSpec]:
    """Construct 250 distinct, linguistically authentic HKSL compositional sentence specifications.

    Distribution (total = 250 clips):
      1. 80 clips (40 minimal contrast pairs): ``冇`` (NEGATED) vs ``仲未`` (NOT_YET)
      2. 40 clips (20 minimal contrast pairs): ``唔准/唔可以`` (PROHIBITED) vs ``唔使/不需要`` (NOT_REQUIRED)
      3. 30 clips: ``UNSPECIFIED`` polar questions (``有冇…？`` / ``係咪…？``)
      4. 40 clips: Multi-clause daily/family with DiscoSign spatial loci (``L1/R1/L2/R2``) & directional verbs
      5. 60 clips: Civic/government, medical/hospital, numerals & HKD currency, MTR/transport, finance, education, emergency
    """
    specs: list[PilotSentenceSpec] = []

    def _assert_keys(glosses: Sequence[str]) -> tuple[str, ...]:
        missing = [g for g in glosses if g not in available_keys]
        if missing:
            raise KeyError(f"Gloss(es) not found in lexicon bank: {missing}")
        return tuple(glosses)

    # ------------------------------------------------------------------
    # Group 1 (80 clips = 40 minimal pairs): 冇 (NEGATED) vs 仲未 (NOT_YET)
    # ------------------------------------------------------------------
    neg_notyet_templates: list[tuple[str, str, str, str, tuple[str, ...]]] = [
        ("daily_family", "我", "今日", "食早餐", ("今日", "我", "早餐")),
        ("daily_family", "爸爸", "今日", "飲茶", ("今日", "爸爸", "飲", "茶")),
        ("daily_family", "媽媽", "今日", "食午餐", ("今日", "媽媽", "午餐")),
        ("daily_family", "哥哥", "昨晚", "沖涼", ("昨天", "哥哥", "沖涼")),
        ("daily_family", "姐姐", "今晚", "食晚餐", ("今日", "晚上", "姐姐", "晚餐")),
        ("daily_family", "弟弟", "今日", "睡覺", ("今日", "弟弟", "睡覺")),
        ("daily_family", "妹妹", "早上", "飲水", ("早上", "妹妹", "飲", "水")),
        ("daily_family", "朋友", "今日", "飲咖啡", ("今日", "朋友", "飲", "咖啡")),
        ("daily_family", "同事", "下午", "休息", ("下午", "同事", "休息")),
        ("daily_family", "婆婆", "今日", "去公園", ("今日", "婆婆", "去", "公園")),
        ("medical_hospital", "病人", "早上", "食藥", ("早上", "病人", "食藥")),
        ("medical_hospital", "婆婆", "今日", "去醫院", ("今日", "婆婆", "去", "醫院")),
        ("medical_hospital", "公公", "今日", "打針", ("今日", "公公", "打針")),
        ("medical_hospital", "病人", "下午", "檢查", ("下午", "病人", "檢查")),
        ("medical_hospital", "醫生", "今日", "做手術", ("今日", "醫生", "手術")),
        ("medical_hospital", "護士", "早上", "睇病人", ("早上", "護士", "睇", "病人")),
        ("medical_hospital", "爸爸", "今日", "吃藥", ("今日", "爸爸", "吃藥")),
        ("medical_hospital", "媽媽", "昨日", "去醫院", ("昨天", "媽媽", "去", "醫院")),
        ("education", "學生", "今日", "返學", ("今日", "學生", "返學")),
        ("education", "學生", "今日", "考試", ("今日", "學生", "考試")),
        ("education", "弟弟", "今日", "寫功課", ("今日", "弟弟", "寫", "功課")),
        ("education", "妹妹", "下午", "去圖書館", ("下午", "妹妹", "去", "圖書館")),
        ("education", "老師", "今日", "去學校", ("今日", "老師", "去", "學校")),
        ("education", "姐姐", "今年", "畢業", ("年", "姐姐", "畢業")),
        ("education", "朋友", "今日", "學習", ("今日", "朋友", "學習")),
        ("civic_government_pdf", "佢", "今日", "登記", ("今日", "他", "登記")),
        ("civic_government_pdf", "婆婆", "今日", "寫表格", ("今日", "婆婆", "寫", "表格")),
        ("civic_government_pdf", "爸爸", "今日", "投票", ("今日", "爸爸", "投票")),
        ("civic_government_pdf", "媽媽", "今日", "簽名", ("今日", "媽媽", "簽名")),
        ("civic_government_pdf", "同事", "今日", "睇文件", ("今日", "同事", "睇", "文件")),
        ("transport_mtr", "我", "今日", "搭港鐵", ("今日", "我", "乘搭", "港鐵")),
        ("transport_mtr", "爸爸", "早上", "搭巴士", ("早上", "爸爸", "乘搭", "巴士")),
        ("transport_mtr", "朋友", "今日", "去機場", ("今日", "朋友", "去", "機場")),
        ("transport_mtr", "姐姐", "下午", "搭渡輪", ("下午", "姐姐", "乘搭", "渡輪")),
        ("transport_mtr", "哥哥", "今日", "搭的士", ("今日", "哥哥", "乘搭", "的士")),
        ("finance_banking", "我", "今日", "去銀行", ("今日", "我", "去", "銀行")),
        ("finance_banking", "爸爸", "今日", "買保險", ("今日", "爸爸", "保險")),
        ("finance_banking", "同事", "今日", "投資", ("今日", "同事", "投資")),
        ("daily_family", "我們", "今日", "做運動", ("今日", "我們", "運動")),
        ("daily_family", "佢哋", "下午", "去餐廳", ("下午", "他們", "去", "餐廳")),
    ]
    assert len(neg_notyet_templates) == 40
    for idx, (dom, subj, time_w, act_txt, base_glosses) in enumerate(neg_notyet_templates, start=1):
        pair_id = f"pair_neg_notyet_{idx:02d}"
        specs.append(
            PilotSentenceSpec(
                clip_id=f"pilot_neg_{idx:03d}",
                group="neg_vs_notyet_minimal_pairs",
                domain=dom,
                pair_id=pair_id,
                text_yue=f"{subj}{time_w}冇{act_txt}。",
                text_zh_hant=f"{subj}{time_w}沒有{act_txt}。",
                glosses=_assert_keys((*base_glosses, "沒有")),
                status="NEGATED",
            )
        )
        specs.append(
            PilotSentenceSpec(
                clip_id=f"pilot_notyet_{idx:03d}",
                group="neg_vs_notyet_minimal_pairs",
                domain=dom,
                pair_id=pair_id,
                text_yue=f"{subj}{time_w}仲未{act_txt}。",
                text_zh_hant=f"{subj}{time_w}尚未{act_txt}。",
                glosses=_assert_keys((*base_glosses, "尚未")),
                status="NOT_YET",
            )
        )

    # ------------------------------------------------------------------
    # Group 2 (40 clips = 20 minimal pairs): PROHIBITED vs NOT_REQUIRED
    # ------------------------------------------------------------------
    proh_notreq_templates: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("medical_hospital", "病人", "飲咖啡", ("病人", "飲", "咖啡")),
        ("medical_hospital", "病人", "做運動", ("病人", "運動")),
        ("medical_hospital", "病人", "食藥", ("病人", "食藥")),
        ("medical_hospital", "你", "去醫院", ("你", "去", "醫院")),
        ("medical_hospital", "佢", "打針", ("他", "打針")),
        ("education", "學生", "考試", ("學生", "考試")),
        ("education", "學生", "寫功課", ("學生", "寫", "功課")),
        ("education", "你", "去圖書館", ("你", "去", "圖書館")),
        ("education", "學生", "返學", ("學生", "返學")),
        ("transport_mtr", "你", "搭港鐵", ("你", "乘搭", "港鐵")),
        ("transport_mtr", "司機", "快", ("司機", "快")),
        ("transport_mtr", "你", "踩單車", ("你", "單車")),
        ("transport_mtr", "你", "去機場", ("你", "去", "機場")),
        ("civic_government_pdf", "你", "登記", ("你", "登記")),
        ("civic_government_pdf", "你", "寫表格", ("你", "寫", "表格")),
        ("civic_government_pdf", "你", "簽名", ("你", "簽名")),
        ("finance_banking", "你", "去銀行", ("你", "去", "銀行")),
        ("finance_banking", "你", "用信用卡", ("你", "信用卡")),
        ("daily_family", "你", "工作", ("你", "工作")),
        ("emergency", "大家", "去危險地方", ("危險", "去")),
    ]
    assert len(proh_notreq_templates) == 20
    for idx, (dom, subj, act_txt, base_glosses) in enumerate(proh_notreq_templates, start=1):
        pair_id = f"pair_proh_notreq_{idx:02d}"
        specs.append(
            PilotSentenceSpec(
                clip_id=f"pilot_proh_{idx:03d}",
                group="prohibited_vs_notrequired_minimal_pairs",
                domain=dom,
                pair_id=pair_id,
                text_yue=f"{subj}唔可以{act_txt}。",
                text_zh_hant=f"{subj}不可以{act_txt}。",
                glosses=_assert_keys((*base_glosses, "不可以")),
                status="PROHIBITED",
            )
        )
        specs.append(
            PilotSentenceSpec(
                clip_id=f"pilot_notreq_{idx:03d}",
                group="prohibited_vs_notrequired_minimal_pairs",
                domain=dom,
                pair_id=pair_id,
                text_yue=f"{subj}唔使{act_txt}。",
                text_zh_hant=f"{subj}不需要{act_txt}。",
                glosses=_assert_keys((*base_glosses, "不需要")),
                status="NOT_REQUIRED",
            )
        )

    # ------------------------------------------------------------------
    # Group 3 (30 clips): UNSPECIFIED Polar Questions (有冇…？/係咪…？)
    # ------------------------------------------------------------------
    polar_templates: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("daily_family", "你今日有冇食早餐呀？", "你今天有沒有吃早餐？", ("今日", "你", "早餐", "有", "沒有")),
        ("daily_family", "爸爸而家喺屋企係咪呀？", "爸爸現在在家嗎？", ("現在", "爸爸", "屋企", "唔係")),
        ("daily_family", "媽媽飲咗茶未呀？", "媽媽喝茶了嗎？", ("媽媽", "飲", "茶", "尚未")),
        ("daily_family", "你聽日去唔去公園呀？", "你明天去不去公園？", ("聽日", "你", "去", "公園", "不")),
        ("daily_family", "朋友今日開心唔開心呀？", "朋友今天開心嗎？", ("今日", "朋友", "不開心")),
        ("daily_family", "弟弟沖咗涼未呀？", "弟弟洗澡了嗎？", ("弟弟", "沖涼", "尚未")),
        ("medical_hospital", "你今日有冇食藥呀？", "你今天有沒有吃藥？", ("今日", "你", "食藥", "有", "沒有")),
        ("medical_hospital", "病人而家有冇發燒呀？", "病人現在有沒有發燒？", ("現在", "病人", "發燒", "有", "沒有")),
        ("medical_hospital", "婆婆頭痛好啲未呀？", "外婆頭痛好點了嗎？", ("婆婆", "頭痛", "健康")),
        ("medical_hospital", "醫生檢查咗未呀？", "醫生檢查了嗎？", ("醫生", "檢查", "尚未")),
        ("medical_hospital", "你今日有冇唔舒服呀？", "你今天有沒有不舒服？", ("今日", "你", "唔舒服", "有", "沒有")),
        ("medical_hospital", "公公去咗醫院未呀？", "外公去醫院了嗎？", ("公公", "去", "醫院", "尚未")),
        ("civic_government_pdf", "你填咗政府表格未呀？", "你填了政府表格嗎？", ("你", "政府", "表格", "寫", "尚未")),
        ("civic_government_pdf", "婆婆有冇帶護照呀？", "外婆有沒有帶護照？", ("婆婆", "護照", "有", "沒有")),
        ("civic_government_pdf", "你今日有冇登記呀？", "你今天有沒有登記？", ("今日", "你", "登記", "有", "沒有")),
        ("civic_government_pdf", "市民有冇津貼呀？", "市民有沒有津貼？", ("香港", "津貼", "有", "沒有")),
        ("civic_government_pdf", "文件有冇簽名呀？", "文件有沒有簽名？", ("文件", "簽名", "有", "沒有")),
        ("transport_mtr", "你搭港鐵定巴士呀？", "你乘搭港鐵還是巴士？", ("你", "乘搭", "港鐵", "巴士")),
        ("transport_mtr", "今日港鐵快唔快呀？", "今天港鐵快不快？", ("今日", "港鐵", "快", "慢")),
        ("transport_mtr", "司機去唔去機場呀？", "司機去不去機場？", ("司機", "去", "機場", "不")),
        ("transport_mtr", "呢度去渡輪遠唔遠呀？", "這裡去渡輪嗎？", ("去", "渡輪", "邊度")),
        ("finance_banking", "銀行今日開唔開呀？", "銀行今天開嗎？", ("今日", "銀行", "服務")),
        ("finance_banking", "你用唔用信用卡呀？", "你用不用信用卡？", ("你", "信用卡", "不")),
        ("finance_banking", "呢個價錢貴唔貴呀？", "這個價錢貴不貴？", ("錢", "貴", "便宜")),
        ("finance_banking", "佢有冇買保險呀？", "他有沒有買保險？", ("他", "保險", "有", "沒有")),
        ("education", "你明白老師講咩嗎？", "你明白老師說什麼嗎？", ("老師", "什麼", "唔明")),
        ("education", "學生今日有冇考試呀？", "學生今天有沒有考試？", ("今日", "學生", "考試", "有", "沒有")),
        ("education", "妹妹去咗學校未呀？", "妹妹去學校了嗎？", ("妹妹", "去", "學校", "尚未")),
        ("emergency", "大家而家安全未呀？", "大家現在安全了嗎？", ("現在", "安全", "尚未")),
        ("emergency", "救護車嚟咗未呀？", "救護車來了嗎？", ("救護車", "來", "尚未")),
    ]
    assert len(polar_templates) == 30
    for idx, (dom, yue, zh, gls) in enumerate(polar_templates, start=1):
        specs.append(
            PilotSentenceSpec(
                clip_id=f"pilot_polar_{idx:03d}",
                group="polar_questions_unspecified",
                domain=dom,
                pair_id=None,
                text_yue=yue,
                text_zh_hant=zh,
                glosses=_assert_keys(gls),
                status="UNSPECIFIED",
                extra_nmm_flags=("hksl_polar_brow_raise",),
            )
        )

    # ------------------------------------------------------------------
    # Group 4 (40 clips): Multi-clause Daily/Family + DiscoSign Loci (L1/R1/L2/R2)
    # ------------------------------------------------------------------
    spatial_templates: list[tuple[str, str, str, tuple[str, ...], str, str, str, str, tuple[str, ...]]] = [
        ("pronouns_loci", "我俾錢爸爸。", "我給錢爸爸。", ("我", "錢", "爸爸", "俾"), "NONE", "SIGNER", "L1", "NONE", ()),
        ("pronouns_loci", "爸爸俾水我。", "爸爸給我水。", ("爸爸", "水", "我", "俾"), "NONE", "L1", "SIGNER", "NONE", ()),
        ("pronouns_loci", "老師教學生學習。", "老師教學生學習。", ("老師", "學生", "教", "學習"), "L1", "L1", "R1", "NONE", ()),
        ("pronouns_loci", "醫生幫手睇病人。", "醫生幫忙看病人。", ("醫生", "病人", "幫手", "睇"), "L1", "L1", "R1", "NONE", ()),
        ("pronouns_loci", "護士通知醫生。", "護士通知醫生。", ("護士", "醫生", "通知"), "R1", "R1", "L1", "NONE", ()),
        ("pronouns_loci", "朋友問老師問題。", "朋友問老師。", ("朋友", "老師", "問"), "L1", "L1", "R1", "NONE", ()),
        ("pronouns_loci", "媽媽告訴哥哥聽日去醫院。", "媽媽告訴哥哥明天去醫院。", ("聽日", "媽媽", "哥哥", "告訴", "去", "醫院"), "L1", "L1", "R1", "SEQUENCE", ()),
        ("pronouns_loci", "我支持朋友，爸爸反對。", "我支持朋友，爸爸反對。", ("我", "朋友", "支持", "爸爸", "反對"), "R1", "SIGNER", "L1", "CONTRAST", ()),
        ("pronouns_loci", "哥哥借錢俾朋友。", "哥哥借錢給朋友。", ("哥哥", "錢", "朋友", "借", "俾"), "L1", "L1", "R1", "NONE", ()),
        ("pronouns_loci", "校長幫助學生。", "校長幫助學生。", ("校長", "學生", "幫助"), "L2", "L2", "R2", "NONE", ()),
        ("pronouns_loci", "消防員保護市民安全。", "消防員保護安全。", ("消防員", "保護", "安全"), "L1", "L1", "R1", "NONE", ()),
        ("pronouns_loci", "警察幫手搵朋友。", "警察幫忙朋友。", ("警察", "朋友", "幫手"), "R1", "R1", "L1", "NONE", ()),
        ("daily_family", "今日早上我飲茶，下午去工作。", "今天早上我喝茶，下午去工作。", ("今日", "早上", "我", "飲", "茶", "下午", "工作"), "NONE", "SIGNER", "NONE", "SEQUENCE", ()),
        ("daily_family", "昨日哥哥去游泳，今日休息。", "昨天哥哥去游泳，今天休息。", ("昨天", "哥哥", "游泳", "今日", "休息"), "L1", "L1", "NONE", "CONTRAST", ()),
        ("daily_family", "姐姐鍾意唱歌，妹妹鍾意跳舞。", "姐姐喜歡唱歌，妹妹喜歡跳舞。", ("姐姐", "唱歌", "妹妹", "跳舞"), "L1", "L1", "R1", "CONTRAST", ()),
        ("daily_family", "爸爸去公園跑步，媽媽喺屋企休息。", "爸爸去公園跑步，媽媽在家休息。", ("爸爸", "公園", "跑步", "媽媽", "屋企", "休息"), "R1", "L1", "R1", "CONTRAST", ()),
        ("daily_family", "今日落雨，我們喺屋企睇電視。", "今天下雨，我們在家看電視。", ("今日", "我們", "屋企", "睇"), "NONE", "SIGNER", "NONE", "RESULT", ("hksl_topic_brow_raise",)),
        ("daily_family", "朋友等我喺餐廳前面。", "朋友在餐廳前面等我。", ("餐廳", "前面", "朋友", "我", "等"), "L1", "L1", "SIGNER", "NONE", ("hksl_topic_brow_raise",)),
        ("daily_family", "婆婆坐喺旁邊飲水。", "外婆坐在旁邊喝水。", ("旁邊", "婆婆", "飲", "水"), "L2", "L2", "NONE", "NONE", ()),
        ("daily_family", "公公喺公園中間散步。", "外公在公園中間走路。", ("公園", "中間", "公公", "健康"), "R2", "R2", "NONE", "NONE", ()),
        ("daily_family", "今日晚上我們一家食晚餐。", "今天晚上我們一起吃晚餐。", ("今日", "晚上", "我們", "屋企", "晚餐"), "NONE", "SIGNER", "NONE", "NONE", ()),
        ("daily_family", "聽日早上哥哥去機場，我等佢。", "明天早上哥哥去機場，我等他。", ("聽日", "早上", "哥哥", "去", "機場", "我", "等"), "L1", "SIGNER", "L1", "SEQUENCE", ()),
        ("daily_family", "同事俾文件我睇。", "同事給我文件看。", ("同事", "文件", "我", "俾", "睇"), "R1", "R1", "SIGNER", "NONE", ()),
        ("daily_family", "老闆通知同事今日開會工作。", "老闆通知同事今天工作。", ("今日", "老闆", "同事", "通知", "工作"), "L2", "L2", "R2", "NONE", ()),
        ("daily_family", "我等朋友喺圖書館外面。", "我在圖書館外面等朋友。", ("圖書館", "外面", "我", "朋友", "等"), "R1", "SIGNER", "R1", "NONE", ("hksl_topic_brow_raise",)),
        ("daily_family", "媽媽叫弟弟先沖涼再睡覺。", "媽媽叫弟弟先洗澡再睡覺。", ("媽媽", "弟弟", "沖涼", "睡覺"), "L1", "L1", "R1", "SEQUENCE", ()),
        ("daily_family", "姐姐教妹妹寫字學習。", "姐姐教妹妹寫字學習。", ("姐姐", "妹妹", "教", "寫", "學習"), "L1", "L1", "R1", "NONE", ()),
        ("daily_family", "爸爸去餐廳買咖啡俾媽媽。", "爸爸去餐廳給媽媽咖啡。", ("爸爸", "餐廳", "咖啡", "媽媽", "俾"), "R1", "L1", "R1", "PURPOSE", ()),
        ("daily_family", "如果今日有時間，我們去公園運動。", "如果今天有時間，我們去公園運動。", ("今日", "我們", "去", "公園", "運動"), "NONE", "SIGNER", "NONE", "CONDITION", ("hksl_conditional_brow_forward",)),
        ("daily_family", "如果病人發燒，醫生幫手檢查。", "如果病人發燒，醫生幫忙檢查。", ("病人", "發燒", "醫生", "幫手", "檢查"), "R1", "R1", "L1", "CONDITION", ("hksl_conditional_brow_forward",)),
        ("pronouns_loci", "老師告訴學生聽日考試。", "老師告訴學生明天考試。", ("聽日", "老師", "學生", "告訴", "考試"), "L1", "L1", "R1", "NONE", ()),
        ("pronouns_loci", "學生問老師點解。", "學生問老師為什麼。", ("學生", "老師", "問", "點解"), "R1", "R1", "L1", "NONE", ("hksl_wh_brow_raise_gaze",)),
        ("pronouns_loci", "朋友問我邊度搭港鐵。", "朋友問我在哪裡搭港鐵。", ("朋友", "我", "問", "港鐵", "邊度"), "L1", "L1", "SIGNER", "NONE", ("hksl_wh_brow_raise_gaze",)),
        ("pronouns_loci", "醫生告訴病人必須食藥休息。", "醫生告訴病人必須吃藥休息。", ("醫生", "病人", "告訴", "必須", "食藥", "休息"), "L2", "L2", "R2", "NONE", ()),
        ("pronouns_loci", "護士俾藥婆婆食。", "護士給外婆藥吃。", ("護士", "藥", "婆婆", "俾"), "R2", "R2", "L2", "NONE", ()),
        ("pronouns_loci", "朋友支持我，同事都支持我。", "朋友支持我，同事也支持我。", ("朋友", "我", "支持", "同事", "支持"), "L1", "L1", "SIGNER", "NONE", ()),
        ("pronouns_loci", "司機幫手婆婆上巴士。", "司機幫助外婆乘搭巴士。", ("司機", "婆婆", "幫手", "乘搭", "巴士"), "L1", "L1", "R1", "NONE", ()),
        ("pronouns_loci", "政府通知市民新政策福利。", "政府通知新政策福利。", ("政府", "通知", "政策", "福利"), "L2", "L2", "ADDRESSEE", "NONE", ("hksl_topic_brow_raise",)),
        ("pronouns_loci", "銀行通知大家小心詐騙。", "銀行通知大家小心詐騙。", ("銀行", "通知", "小心", "詐騙"), "R2", "R2", "ADDRESSEE", "NONE", ("hksl_topic_brow_raise",)),
        ("pronouns_loci", "校長告訴老師學生畢業。", "校長告訴老師學生畢業。", ("校長", "老師", "告訴", "學生", "畢業"), "L1", "L1", "R1", "NONE", ()),
    ]
    assert len(spatial_templates) == 40
    for idx, (dom, yue, zh, gls, rs, act, rec, rel, extra) in enumerate(spatial_templates, start=1):
        specs.append(
            PilotSentenceSpec(
                clip_id=f"pilot_spatial_{idx:03d}",
                group="multi_clause_daily_spatial",
                domain=dom,
                pair_id=None,
                text_yue=yue,
                text_zh_hant=zh,
                glosses=_assert_keys(gls),
                status="ASSERTED",
                extra_nmm_flags=extra,
                role_shift_locus=rs,
                actor_locus=act,
                recipient_locus=rec,
                relation=rel,
            )
        )

    # ------------------------------------------------------------------
    # Group 5 (60 clips): Civic, Medical, Numerals/HKD, Transport, Finance, Education, Emergency
    # ------------------------------------------------------------------
    domain_templates: list[tuple[str, str, str, tuple[str, ...], str, tuple[str, ...]]] = [
        # Numerals & HKD Currency (15 clips)
        ("numerals_hkd_currency", "呢樣嘢一百蚊。", "這個一百元。", ("一百", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "車費五蚊。", "車費五元。", ("票", "五", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "早餐三十五蚊。", "早餐三十五元。", ("早餐", "三", "十", "五", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "午餐五十六蚊。", "午餐五十六元。", ("午餐", "五", "十", "六", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "晚餐六十五蚊。", "晚餐六十五元。", ("晚餐", "六", "十", "五", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "茶餐廳咖啡二十八蚊。", "咖啡二十八元。", ("餐廳", "咖啡", "二", "十", "八", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "巴士票十蚊。", "巴士票十元。", ("巴士", "票", "十", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "港鐵票十一蚊。", "港鐵票十一元。", ("港鐵", "票", "十一", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "醫院檢查一百四十蚊。", "醫院檢查一百四十元。", ("醫院", "檢查", "一百", "四", "十", "錢"), "ASSERTED", ()),
        ("numerals_hkd_currency", "每日食兩粒藥。", "每天吃兩次藥。", ("日", "二", "食藥"), "ASSERTED", ()),
        ("numerals_hkd_currency", "聽日九點去醫院。", "明天九點去醫院。", ("聽日", "九", "去", "醫院"), "ASSERTED", ()),
        ("numerals_hkd_currency", "下午三點半去銀行。", "下午三點去銀行。", ("下午", "三", "去", "銀行"), "ASSERTED", ()),
        ("numerals_hkd_currency", "等十五分鐘。", "等十五分鐘。", ("等", "十", "五", "分鐘"), "ASSERTED", ()),
        ("numerals_hkd_currency", "搭七號巴士去機場。", "乘搭七號巴士去機場。", ("乘搭", "七", "巴士", "去", "機場"), "ASSERTED", ()),
        ("numerals_hkd_currency", "呢個幾多錢呀？", "這個多少錢？", ("幾多", "錢"), "UNSPECIFIED", ("hksl_wh_brow_raise_gaze",)),
        # Medical & Hospital (10 clips)
        ("medical_hospital", "病人發燒同頭痛。", "病人發燒和頭痛。", ("病人", "發燒", "頭痛"), "ASSERTED", ()),
        ("medical_hospital", "今日感冒咳嗽唔舒服。", "今天感冒咳嗽不舒服。", ("今日", "感冒", "咳嗽", "唔舒服"), "ASSERTED", ()),
        ("medical_hospital", "醫生叫病人每日食藥。", "醫生讓病人每天吃藥。", ("醫生", "病人", "日", "食藥"), "ASSERTED", ()),
        ("medical_hospital", "婆婆今日去醫院打針檢查。", "外婆今天去醫院打針檢查。", ("今日", "婆婆", "去", "醫院", "打針", "檢查"), "ASSERTED", ()),
        ("medical_hospital", "病人受傷流血需要去醫院。", "病人受傷流血需要去醫院。", ("病人", "受傷", "血", "需要", "去", "醫院"), "ASSERTED", ()),
        ("medical_hospital", "手術之後需要休息三天。", "手術之後需要休息三天。", ("手術", "需要", "休息", "三", "日"), "ASSERTED", ("hksl_topic_brow_raise",)),
        ("medical_hospital", "身體健康好重要。", "身體健康很重要。", ("健康", "需要", "運動"), "ASSERTED", ()),
        ("medical_hospital", "護士照顧病人休息。", "護士幫助病人休息。", ("護士", "幫助", "病人", "休息"), "ASSERTED", ()),
        ("medical_hospital", "每日早晚食藥一次。", "每天早晚吃藥一次。", ("早上", "晚上", "一", "食藥"), "ASSERTED", ()),
        ("medical_hospital", "病人痛需要睇醫生。", "病人痛需要看醫生。", ("病人", "痛", "需要", "睇", "醫生"), "ASSERTED", ()),
        # Civic & Government PDF (10 clips)
        ("civic_government_pdf", "香港政府新福利津貼政策。", "香港政府新福利津貼政策。", ("香港", "政府", "福利", "津貼", "政策"), "ASSERTED", ("hksl_topic_brow_raise",)),
        ("civic_government_pdf", "市民需要填表格同簽名。", "需要填寫表格和簽名。", ("需要", "寫", "表格", "簽名"), "ASSERTED", ()),
        ("civic_government_pdf", "登記必須帶護照同地址證明。", "登記必須帶護照和地址證明。", ("登記", "必須", "護照", "地址", "證明"), "ASSERTED", ("hksl_topic_brow_raise",)),
        ("civic_government_pdf", "社區服務幫助香港市民。", "社區服務幫助香港。", ("社區", "服務", "幫助", "香港"), "ASSERTED", ()),
        ("civic_government_pdf", "香港法律保護大家安全。", "香港法律保護安全。", ("香港", "法律", "保護", "安全"), "ASSERTED", ()),
        ("civic_government_pdf", "今日去投票，人人有責任。", "今天去投票。", ("今日", "去", "投票"), "ASSERTED", ()),
        ("civic_government_pdf", "政府通知市民檢查文件。", "政府通知檢查文件。", ("政府", "通知", "檢查", "文件"), "ASSERTED", ()),
        ("civic_government_pdf", "表格上面需要寫地址。", "表格上面需要寫地址。", ("表格", "上面", "需要", "寫", "地址"), "ASSERTED", ()),
        ("civic_government_pdf", "福利津貼幫助婆婆公公。", "福利津貼幫助長者。", ("福利", "津貼", "幫助", "婆婆", "公公"), "ASSERTED", ()),
        ("civic_government_pdf", "護照文件必須小心保護。", "護照文件必須小心保護。", ("護照", "文件", "必須", "小心", "保護"), "ASSERTED", ()),
        # Transport & MTR (9 clips)
        ("transport_mtr", "早上搭港鐵去工作好快。", "早上乘搭港鐵去工作很快。", ("早上", "乘搭", "港鐵", "工作", "快"), "ASSERTED", ()),
        ("transport_mtr", "今日搭巴士去醫院好慢。", "今天乘搭巴士去醫院很慢。", ("今日", "乘搭", "巴士", "醫院", "慢"), "ASSERTED", ()),
        ("transport_mtr", "過橋之後向左轉。", "過橋之後向左。", ("橋", "左"), "ASSERTED", ()),
        ("transport_mtr", "前面向右行去港鐵。", "前面向右去港鐵。", ("前面", "右", "去", "港鐵"), "ASSERTED", ()),
        ("transport_mtr", "今日搭電車去銀行。", "今天乘搭電車去銀行。", ("今日", "乘搭", "電車", "去", "銀行"), "ASSERTED", ()),
        ("transport_mtr", "搭渡輪過海好便宜。", "乘搭渡輪很便宜。", ("乘搭", "渡輪", "便宜"), "ASSERTED", ()),
        ("transport_mtr", "搭的士去機場比較貴。", "乘搭的士去機場比較貴。", ("乘搭", "的士", "去", "機場", "貴"), "ASSERTED", ()),
        ("transport_mtr", "聽日搭火車再轉飛機。", "明天乘搭火車和飛機。", ("聽日", "乘搭", "火車", "飛機"), "ASSERTED", ()),
        ("transport_mtr", "公園旁邊可以踩單車。", "公園旁邊可以騎單車。", ("公園", "旁邊", "可以", "單車"), "ASSERTED", ()),
        # Finance & Banking (8 clips)
        ("finance_banking", "銀行提醒大家小心詐騙。", "銀行提醒小心詐騙。", ("銀行", "小心", "詐騙"), "ASSERTED", ("hksl_topic_brow_raise",)),
        ("finance_banking", "投資有風險需要小心。", "投資需要小心。", ("投資", "危險", "需要", "小心"), "ASSERTED", ()),
        ("finance_banking", "退休之前應該買保險。", "退休之前應該保險。", ("退休", "應該", "保險"), "ASSERTED", ()),
        ("finance_banking", "去銀行帶護照同證明。", "去銀行帶護照和證明。", ("去", "銀行", "護照", "證明"), "ASSERTED", ()),
        ("finance_banking", "信用卡必須小心保護。", "信用卡必須小心保護。", ("信用卡", "必須", "小心", "保護"), "ASSERTED", ()),
        ("finance_banking", "呢間銀行服務好快。", "這間銀行服務很快。", ("銀行", "服務", "快"), "ASSERTED", ()),
        ("finance_banking", "今日物價貴，應該慳啲錢。", "今天貴，應該注意錢。", ("今日", "貴", "應該", "小心", "錢"), "ASSERTED", ()),
        ("finance_banking", "銀行櫃位登記需要簽名。", "銀行登記需要簽名。", ("銀行", "登記", "需要", "簽名"), "ASSERTED", ()),
        # Emergency & Education (8 clips)
        ("emergency", "火警危險，必須立即停低小心。", "火災危險，必須停下小心。", ("火", "危險", "必須", "停", "小心"), "ASSERTED", ()),
        ("emergency", "發生意外需要叫救護車同警察。", "意外需要救護車和警察。", ("意外", "需要", "救護車", "警察"), "ASSERTED", ()),
        ("emergency", "消防員同警察保護市民安全。", "消防員和警察保護安全。", ("消防員", "警察", "保護", "安全"), "ASSERTED", ()),
        ("emergency", "地震危險必須小心安全。", "地震危險必須小心安全。", ("地震", "危險", "必須", "小心", "安全"), "ASSERTED", ()),
        ("education", "學生每日返學學習寫功課。", "學生每天上學學習功課。", ("學生", "日", "返學", "學習", "功課"), "ASSERTED", ()),
        ("education", "老師喺學校教學生準備考試。", "老師在學校教學生考試。", ("老師", "學校", "教", "學生", "考試"), "ASSERTED", ()),
        ("education", "今日去圖書館學習兩小時。", "今天去圖書館學習兩小時。", ("今日", "去", "圖書館", "學習", "二", "小時"), "ASSERTED", ()),
        ("education", "朋友今年大學畢業好開心。", "朋友今年畢業很開心。", ("年", "朋友", "畢業"), "ASSERTED", ()),
    ]
    assert len(domain_templates) == 60
    for idx, (dom, yue, zh, gls, st, extra) in enumerate(domain_templates, start=1):
        specs.append(
            PilotSentenceSpec(
                clip_id=f"pilot_domain_{idx:03d}",
                group="civic_medical_numeral_domain",
                domain=dom,
                pair_id=None,
                text_yue=yue,
                text_zh_hant=zh,
                glosses=_assert_keys(gls),
                status=st,
                extra_nmm_flags=extra,
            )
        )

    assert len(specs) == 250, f"Expected 250 pilot specs, got {len(specs)}"
    return specs


def _check_zero_eval_overlap(specs: Sequence[PilotSentenceSpec]) -> dict[str, Any]:
    """Check zero exact utterance overlap against frozen eval benchmarks (status-26, app-24, spoken-20, transfer-18)."""
    try:
        from scripts.data_engine.counterfactual_negation_gen import ZeroOverlapGuard, plain_normalize

        guard = ZeroOverlapGuard()
        overlaps: dict[str, int] = {k: 0 for k in guard.by_eval}
        for sp in specs:
            fp = plain_normalize(sp.text_yue)
            for ev_name, fps in guard.by_eval.items():
                if fp in fps:
                    overlaps[ev_name] += 1
        return {
            "eval_sets_checked": sorted(guard.by_eval.keys()),
            "exact_overlap_counts": overlaps,
            "zero_overlap_passed": all(v == 0 for v in overlaps.values()),
        }
    except Exception as exc:
        return {"eval_sets_checked": [], "zero_overlap_passed": False, "error": str(exc)}


def generate_compositional_pilot_pack(
    bank: Mapping[str, Any],
    vae: Any,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    qc: PoseQCGate,
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Generate and verify the 250-clip compositional continuous HKSL pilot pack from real 3D signs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = build_pilot_sentence_specs(set(bank["entries"].keys()))
    rng = random.Random(seed)

    # Decode & cache each unique gloss ONCE from real hksl_lexicon_bank_4234_v3_civic.pt via vae_10m
    needed_glosses = sorted({g for sp in specs for g in sp.glosses})
    decoded_cache: dict[str, SignSegment] = {}
    with torch.no_grad():
        for g in needed_glosses:
            # Prefer highest-priority entry that decodes cleanly
            chosen_seg: SignSegment | None = None
            for entry in bank["entries"][g]:
                cid = str(entry["clip_id"])
                z_std = bank["latents_by_clip"][cid].float()
                dec = vae.decode((z_std * latent_std + latent_mean).unsqueeze(0))
                raw_seg = SignSegment(
                    gloss=g,
                    root_xyz=dec.root_xyz[0].float(),
                    rot6d=dec.rot6d[0].float(),
                    face_weights=dec.face_weights[0].float(),
                    clip_id=cid,
                    source_dataset=str(entry.get("source_dataset", "HKSL-Lexicon")),
                )
                clean_seg = prepare_sign_clip(raw_seg, min_frames=18, max_frames=40)
                j_cl = forward_kinematics(clean_seg.root_xyz, clean_seg.rot6d)
                res = qc.evaluate(
                    PoseClipInput(
                        clip_id=cid,
                        width=1280,
                        height=720,
                        fps=30.0,
                        joints_3d=j_cl.numpy(),
                        wrist_rotations=clean_seg.rot6d.numpy(),
                    )
                )
                chosen_seg = clean_seg
                if res.decision is QCDecision.KEEP:
                    break
            assert chosen_seg is not None
            decoded_cache[g] = chosen_seg

    clips_storage: list[dict[str, Any]] = []
    qc_decisions = Counter()
    group_counts = Counter()
    domain_counts = Counter()
    status_counts = Counter()
    pair_samples: dict[str, dict[str, dict[str, Any]]] = {}

    nan_clips = 0
    max_pen_mm_overall = 0.0
    max_wrist_step_overall = 0.0
    max_wrist_gimbal_overall = 0.0
    max_bone_cv_overall = 0.0
    total_frames_all = 0
    asl_headshake_violations = 0
    failed_qc_ids: list[str] = []

    for sp in specs:
        segs = [decoded_cache[g] for g in sp.glosses]
        # Deterministic small speed & gap variation within linguistically valid range
        # Minimal pairs share identical speed_factor and gap_frames for pure contrast!
        pair_rng = random.Random(f"{seed}:{sp.pair_id or sp.clip_id}")
        speed_f = round(pair_rng.uniform(0.92, 1.08), 3)
        gap_f = pair_rng.randint(7, 10)

        clip = synthesize_compositional_clip(
            clip_id=sp.clip_id,
            segments=segs,
            text_yue=sp.text_yue,
            text_zh_hant=sp.text_zh_hant,
            status=sp.status,
            extra_nmm_flags=sp.extra_nmm_flags,
            role_shift_locus=sp.role_shift_locus,
            actor_locus=sp.actor_locus,
            recipient_locus=sp.recipient_locus,
            relation=sp.relation,
            gap_frames=gap_f,
            speed_factor=speed_f,
            prepare_segments=False,  # already cleaned in decoded_cache
            strict_zero_penetration=True,
            extra_meta={"pilot_group": sp.group, "domain": sp.domain, "pair_id": sp.pair_id},
        )

        # Full PoseQCGate & finite / penetration / NMM verification
        r_t, q_t, f_t = clip["root_xyz"], clip["rot6d"], clip["face_weights"]
        if not (torch.isfinite(r_t).all() and torch.isfinite(q_t).all() and torch.isfinite(f_t).all() and torch.isfinite(clip["discourse_state"]).all()):
            nan_clips += 1
        j_t = forward_kinematics(r_t, q_t)
        qc_rec = qc.evaluate(
            PoseClipInput(
                clip_id=sp.clip_id,
                width=1280,
                height=720,
                fps=30.0,
                joints_3d=j_t.numpy(),
                wrist_rotations=q_t.numpy(),
            )
        )
        pen = compute_self_penetration_mm(r_t, q_t)

        qc_decisions[qc_rec.decision.value] += 1
        if qc_rec.decision is not QCDecision.KEEP:
            failed_qc_ids.append(sp.clip_id)

        max_pen_mm_overall = max(max_pen_mm_overall, pen.max_penetration_mm)
        max_wrist_step_overall = max(max_wrist_step_overall, float(qc_rec.metrics.get("wrist_max_step_m") or 0.0))
        max_wrist_gimbal_overall = max(max_wrist_gimbal_overall, float(qc_rec.metrics.get("wrist_max_gimbal_deg") or 0.0))
        max_bone_cv_overall = max(max_bone_cv_overall, float(qc_rec.metrics.get("bone_length_cv") or 0.0))
        total_frames_all += int(r_t.shape[0])

        if clip["meta"]["nmm_profile"].get("asl_headshake_injected", False):
            asl_headshake_violations += 1

        group_counts[sp.group] += 1
        domain_counts[sp.domain] += 1
        status_counts[sp.status] += 1

        if sp.pair_id is not None:
            pair_samples.setdefault(sp.pair_id, {})[sp.status] = {
                "face_mean": f_t.mean(dim=0),
                "brow_down_max": float(f_t[:, [ARKIT_BROW_DOWN_L, ARKIT_BROW_DOWN_R]].max().item()),
                "eye_squint_max": float(f_t[:, [ARKIT_EYE_SQUINT_L, ARKIT_EYE_SQUINT_R]].max().item()),
                "eye_wide_max": float(f_t[:, [ARKIT_EYE_WIDE_L, ARKIT_EYE_WIDE_R]].max().item()),
                "head_pitch_peak_rad": float(clip["meta"]["nmm_profile"]["head_pitch_peak_rad"]),
                "discourse_state": clip["discourse_state"],
            }

        # Store compact FP16 motion tensors + exact FP32 discourse_state for train_cfm.py
        stored = dict(clip)
        stored["root_xyz"] = r_t.to(torch.float16)
        stored["rot6d"] = q_t.to(torch.float16)
        stored["face_weights"] = f_t.to(torch.float16)
        stored["qc_decision"] = qc_rec.decision.value
        stored["qc_metrics"] = qc_rec.metrics
        clips_storage.append(stored)

    # Verify collate_od3m_batch compatibility on sample batch
    from opendeaf_motion.dataset import collate_od3m_batch

    test_batch = collate_od3m_batch(
        [
            {
                **c,
                "root_xyz": c["root_xyz"].float(),
                "rot6d": c["rot6d"].float(),
                "face_weights": c["face_weights"].float(),
            }
            for c in clips_storage[:8]
        ]
    )
    collate_verified = (
        tuple(test_batch["discourse_state"].shape) == (8, 128)
        and tuple(test_batch["status_label"].shape) == (8,)
        and test_batch["rot6d"].shape[0] == 8
        and test_batch["rot6d"].shape[2:] == (55, 6)
    )

    # Measure minimal-pair Sze (2022) NMM contrast separation (NEGATED vs NOT_YET, PROHIBITED vs NOT_REQUIRED)
    neg_ny_face_l2: list[float] = []
    neg_ny_brow_delta: list[float] = []
    neg_ny_squint_delta: list[float] = []
    neg_ny_pitch_delta: list[float] = []
    proh_nr_eye_wide_delta: list[float] = []
    for pid, pmap in pair_samples.items():
        if "NEGATED" in pmap and "NOT_YET" in pmap:
            a, b = pmap["NEGATED"], pmap["NOT_YET"]
            neg_ny_face_l2.append(float(torch.linalg.norm(b["face_mean"] - a["face_mean"]).item()))
            neg_ny_brow_delta.append(b["brow_down_max"] - a["brow_down_max"])
            neg_ny_squint_delta.append(b["eye_squint_max"] - a["eye_squint_max"])
            neg_ny_pitch_delta.append(b["head_pitch_peak_rad"] - a["head_pitch_peak_rad"])
        if "PROHIBITED" in pmap and "NOT_REQUIRED" in pmap:
            a, b = pmap["PROHIBITED"], pmap["NOT_REQUIRED"]
            proh_nr_eye_wide_delta.append(a["eye_wide_max"] - b["eye_wide_max"])

    eval_overlap = _check_zero_eval_overlap(specs)

    pilot_pt_path = output_dir / "compositional_pilot_250.pt"
    payload = {
        "schema_version": "opendeaf.motion_scaleup.pilot.v1",
        "rig_id": "opendeaf.vrm55.v1",
        "motion_schema_id": "opendeaf.motion.v3",
        "fps": 30,
        "discourse_dim": 128,
        "status_tags": list(STATUS_TAGS),
        "num_clips": len(clips_storage),
        "unique_source_glosses": len(needed_glosses),
        "clips": clips_storage,
    }
    torch.save(payload, pilot_pt_path)
    pt_sha256 = hashlib.sha256(pilot_pt_path.read_bytes()).hexdigest()
    pt_size_mb = round(pilot_pt_path.stat().st_size / (1024.0 * 1024.0), 2)

    receipt: dict[str, Any] = {
        "schema_version": "opendeaf.motion_scaleup.pilot_receipt.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_path": str(pilot_pt_path),
        "artifact_sha256": pt_sha256,
        "artifact_size_mb": pt_size_mb,
        "num_clips": len(clips_storage),
        "unique_source_glosses_used": len(needed_glosses),
        "total_frames": total_frames_all,
        "total_duration_minutes": round(total_frames_all / (30.0 * 60.0), 2),
        "mean_clip_frames": round(total_frames_all / max(1, len(clips_storage)), 1),
        "group_counts": dict(group_counts),
        "domain_counts": dict(domain_counts),
        "status_counts": dict(status_counts),
        "qc_summary": {
            "pose_qc_decisions": dict(qc_decisions),
            "pose_qc_keep_rate_pct": round(100.0 * qc_decisions["Keep"] / max(1, len(clips_storage)), 2),
            "failed_qc_clip_ids": failed_qc_ids,
            "nan_or_inf_clips": nan_clips,
            "max_penetration_mm": round(max_pen_mm_overall, 4),
            "zero_penetration_invariant_passed": max_pen_mm_overall == 0.0,
            "max_wrist_step_m": round(max_wrist_step_overall, 5),
            "max_wrist_gimbal_deg": round(max_wrist_gimbal_overall, 3),
            "max_bone_length_cv": round(max_bone_cv_overall, 6),
            "asl_headshake_default_violations": asl_headshake_violations,
            "collate_od3m_batch_verified": collate_verified,
        },
        "sze2022_minimal_pair_separation": {
            "neg_vs_notyet_pairs": len(neg_ny_face_l2),
            "neg_vs_notyet_mean_face_l2": round(float(np.mean(neg_ny_face_l2)), 4) if neg_ny_face_l2 else 0.0,
            "neg_vs_notyet_mean_brow_down_delta": round(float(np.mean(neg_ny_brow_delta)), 4) if neg_ny_brow_delta else 0.0,
            "neg_vs_notyet_mean_eye_squint_delta": round(float(np.mean(neg_ny_squint_delta)), 4) if neg_ny_squint_delta else 0.0,
            "neg_vs_notyet_mean_head_pitch_delta_rad": round(float(np.mean(neg_ny_pitch_delta)), 5) if neg_ny_pitch_delta else 0.0,
            "prohibited_vs_notrequired_pairs": len(proh_nr_eye_wide_delta),
            "prohibited_vs_notrequired_mean_eye_wide_delta": round(float(np.mean(proh_nr_eye_wide_delta)), 4) if proh_nr_eye_wide_delta else 0.0,
        },
        "eval_zero_overlap_check": eval_overlap,
        "all_gates_passed": (
            len(clips_storage) == 250
            and qc_decisions["Keep"] == 250
            and nan_clips == 0
            and max_pen_mm_overall == 0.0
            and asl_headshake_violations == 0
            and collate_verified
            and bool(eval_overlap.get("zero_overlap_passed", False))
        ),
    }

    receipt_path = output_dir / "compositional_pilot_250_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return receipt


def run_full_scaleup_audit(
    *,
    lexicon_path: Path = DEFAULT_LEXICON_PATH,
    vae_dir: Path = DEFAULT_VAE_DIR,
    training_root: Path = DEFAULT_TRAINING_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    health_sample_size: int = 240,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Run the complete Track 4 audit + 250-clip pilot pack generation and write all outputs to SSD."""
    from opendeaf_motion._pipeline import load_vae

    t0 = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)

    bank = torch.load(lexicon_path, map_location="cpu", weights_only=False)
    vae = load_vae(vae_dir, device="cpu")
    stats = load_file(str(vae_dir / "latent_stats.safetensors"))
    latent_mean = stats["latent_mean"].float()
    latent_std = stats["latent_std"].float()
    qc = PoseQCGate.from_yaml(DEFAULT_HK_CONFIG_PATH)

    domain_audit = audit_lexicon_bank_domains(bank)
    existing_inventory = audit_existing_motion_inventory(training_root)
    kinematic_health = audit_lexicon_kinematic_health(
        bank, vae, latent_mean, latent_std, qc, sample_size=health_sample_size, seed=seed
    )
    pilot_receipt = generate_compositional_pilot_pack(
        bank, vae, latent_mean, latent_std, qc, output_dir=output_dir, seed=seed
    )

    elapsed_s = round(time.monotonic() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": "opendeaf.motion_scaleup.audit_report.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_s,
        "lexicon_path": str(lexicon_path),
        "vae_dir": str(vae_dir),
        "output_dir": str(output_dir),
        **domain_audit,
        "lexicon_kinematic_qc_health": kinematic_health,
        "existing_motion_inventory": existing_inventory,
        "compositional_pilot_250_receipt": pilot_receipt,
    }

    report_path = output_dir / "scaleup_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenDeaf Track 4 HKSL 3D Motion Scale-Up Audit & 250-Clip Pilot Generator")
    parser.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON_PATH)
    parser.add_argument("--vae-dir", type=Path, default=DEFAULT_VAE_DIR)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--health-sample-size", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()

    report = run_full_scaleup_audit(
        lexicon_path=args.lexicon,
        vae_dir=args.vae_dir,
        training_root=args.training_root,
        output_dir=args.out_dir,
        health_sample_size=args.health_sample_size,
        seed=args.seed,
    )
    summary = {
        "elapsed_seconds": report["elapsed_seconds"],
        "lexicon_clips": report["lexicon_inventory"]["total_latent_clips"],
        "lexicon_keys": report["lexicon_inventory"]["total_unique_keys"],
        "domain_coverage": report["domain_coverage_summary"],
        "gap_priority_ranking": report["gap_priority_ranking"],
        "kinematic_health": report["lexicon_kinematic_qc_health"],
        "pilot_qc": report["compositional_pilot_250_receipt"]["qc_summary"],
        "pilot_nmm": report["compositional_pilot_250_receipt"]["sze2022_minimal_pair_separation"],
        "pilot_all_gates_passed": report["compositional_pilot_250_receipt"]["all_gates_passed"],
        "pilot_size_mb": report["compositional_pilot_250_receipt"]["artifact_size_mb"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
