#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export the 4,235-clip standardized 112D HKSL lexicon bank into a zero-dependency
Swift/iOS memory-mapped binary (`hksl_lexicon_v3.bin` + `hksl_lexicon_v3.json`).

Format:
  - `hksl_lexicon_v3.bin`: contiguous little-endian IEEE 754 float16 `[total_frames, 112]`
  - `hksl_lexicon_v3.json`: exact canonical key -> clip_id map, clip offsets/lengths,
    plus Spark's verified `HKSL_CANONICAL_ALIASES`, `HKSL_MULTI_GLOSS_EXPANSIONS`,
    `skip_particles`, and HKSL grammar reordering sets (`time_keys`, `negation_keys`,
    `wh_keys`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OPENDEAF_MOTION_DIR = _REPO_ROOT / "models" / "opendeaf-motion"
if str(_OPENDEAF_MOTION_DIR) not in sys.path:
    sys.path.insert(0, str(_OPENDEAF_MOTION_DIR))

from opendeaf_motion.lexicon_bank import (  # noqa: E402
    HKSL_CANONICAL_ALIASES,
    HKSL_MULTI_GLOSS_EXPANSIONS,
    _HKSL_NEGATION_KEYS,
    _HKSL_TIME_KEYS,
    _HKSL_WH_KEYS,
    _SKIP_PARTICLES,
)

DEFAULT_PT_PATH = Path(
    os.environ.get(
        "OPENDEAF_LEXICON_PT",
        "./artifacts/edge-assets/lexicon/hksl_lexicon_bank_v3.pt",
    )
)
DEFAULT_OUT_DIR = Path(
    os.environ.get(
        "OPENDEAF_LEXICON_OUT_DIR",
        "./artifacts/releases/OpenDeaf1-0.8B/lexicon",
    )
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_best_entry(items: list[dict]) -> dict:
    """Select the highest-priority clean citation clip for a lexicon key."""
    # Higher `priority` (2 = HKU-HKSLLEX clean studio, 1 = CUHK-SLCO trimmed) first,
    # then prefer moderate natural duration (~45-65 frames) so signing stays calm & clear.
    def _score(e: dict) -> tuple[int, int, str]:
        prio = int(e.get("priority", 0))
        nf = int(e.get("num_frames", 50))
        dist = abs(nf - 52)
        return (-prio, dist, str(e.get("clip_id", "")))

    return sorted(items, key=_score)[0]


def export_swift_lexicon(pt_path: Path, out_dir: Path, *, update_bundle_manifest: bool = True) -> dict:
    bank = torch.load(pt_path, map_location="cpu", weights_only=False)
    entries_raw: dict[str, list[dict]] = bank["entries"]
    latents_by_clip: dict[str, torch.Tensor] = bank["latents_by_clip"]
    latent_dim = int(bank.get("latent_dim", 112))

    selected_entries: dict[str, str] = {}
    needed_clip_ids: dict[str, dict] = {}

    for key in sorted(entries_raw.keys()):
        items = [e for e in entries_raw[key] if e.get("clip_id") in latents_by_clip]
        if not items:
            continue
        best = pick_best_entry(items)
        cid = str(best["clip_id"])
        selected_entries[key] = cid
        if cid not in needed_clip_ids:
            needed_clip_ids[cid] = {
                "source_dataset": str(best.get("source_dataset", "")),
                "signer_id": str(best.get("signer_id", "")),
            }

    # Pack all referenced clips contiguously as little-endian float16 [total_frames, 112]
    chunks: list[np.ndarray] = []
    clips_meta: dict[str, dict] = {}
    cursor = 0
    for cid in sorted(needed_clip_ids.keys()):
        z = latents_by_clip[cid].detach().cpu().to(torch.float32).numpy()
        if z.ndim != 2 or z.shape[1] != latent_dim:
            raise ValueError(f"Unexpected latent shape {z.shape} for {cid}")
        if not np.isfinite(z).all():
            z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        z16 = np.ascontiguousarray(z.astype("<f2"))
        nf = int(z16.shape[0])
        clips_meta[cid] = {
            "offset_frames": cursor,
            "num_frames": nf,
            "source_dataset": needed_clip_ids[cid]["source_dataset"],
        }
        chunks.append(z16)
        cursor += nf

    packed = np.concatenate(chunks, axis=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "hksl_lexicon_v3.bin"
    json_path = out_dir / "hksl_lexicon_v3.json"

    bin_path.write_bytes(packed.tobytes())

    # Include extra common Cantonese spoken/document compounds mapped cleanly onto verified keys
    aliases = {k: list(v) for k, v in HKSL_CANONICAL_ALIASES.items()}
    aliases.update(
        {
            "仲未": ["尚未"],
            "還未": ["尚未"],
            "還沒": ["尚未"],
            "唔准": ["不可以"],
            "不准": ["不可以"],
            "禁止": ["不可以"],
            "唔需要": ["不需要", "唔需要"],
            "複診": ["覆診", "醫院"],
            "睇病": ["睇", "醫生"],
            "打電話": ["電話"],
            "電話嚟": ["電話", "來"],
            "接你": ["接", "你"],
            "落樓": ["下", "樓"],
        }
    )
    multi = {k: list(v) for k, v in HKSL_MULTI_GLOSS_EXPANSIONS.items()}
    multi.update(
        {
            "落樓接你": ["下", "樓", "接", "你"],
            "食午飯": ["食飯"],
            "吃午飯": ["食飯"],
            "打電話": ["打", "電話"],
            "不斷進步": ["繼續", "進步"],
        }
    )

    index_payload = {
        "schema": "opendeaf.swift_lexicon.v1",
        "latent_dim": latent_dim,
        "dtype": "float16",
        "total_frames": cursor,
        "num_clips": len(clips_meta),
        "num_entries": len(selected_entries),
        "bin_file": bin_path.name,
        "bin_sha256": sha256_file(bin_path),
        "entries": selected_entries,
        "clips": clips_meta,
        "aliases": aliases,
        "multi_expansions": multi,
        "skip_particles": "".join(sorted(_SKIP_PARTICLES)),
        "time_keys": sorted(_HKSL_TIME_KEYS),
        "negation_keys": sorted(_HKSL_NEGATION_KEYS | {"不需要", "唔需要"}),
        "wh_keys": sorted(_HKSL_WH_KEYS),
    }
    json_path.write_text(
        json.dumps(index_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # Refresh bundle MANIFEST.sha256 if exporting inside an `.opendeaf` bundle
    bundle_root = out_dir.parent
    manifest_sha = bundle_root / "MANIFEST.sha256"
    if update_bundle_manifest and manifest_sha.is_file():
        lines: list[str] = []
        for fpath in sorted(bundle_root.rglob("*")):
            if not fpath.is_file() or fpath.name == "MANIFEST.sha256":
                continue
            rel = str(fpath.relative_to(bundle_root))
            lines.append(f"{sha256_file(fpath)}  {rel}")
        manifest_sha.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "bin_path": str(bin_path),
        "bin_mb": round(bin_path.stat().st_size / (1024 * 1024), 2),
        "json_path": str(json_path),
        "json_kb": round(json_path.stat().st_size / 1024, 1),
        "num_entries": len(selected_entries),
        "num_clips": len(clips_meta),
        "total_frames": cursor,
        "mean_frames_per_clip": round(cursor / max(1, len(clips_meta)), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Export Swift-native FP16 HKSL lexicon bank.")
    ap.add_argument("--pt", type=Path, default=DEFAULT_PT_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--no-manifest-update", action="store_true")
    args = ap.parse_args()
    summary = export_swift_lexicon(
        args.pt, args.out_dir, update_bundle_manifest=not args.no_manifest_update
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
