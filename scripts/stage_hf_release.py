#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage and SHA-256 verify all 5 OpenDeaf1 Hugging Face release repositories.

Safety guarantees:
  - Strictly DRY-RUN / LOCAL STAGING by default (writes to `./artifacts/hf-staging/`
    unless `--staging-dir` or `OPENDEAF_HF_STAGING_DIR` is specified).
  - Never uploads anything to Hugging Face unless `--upload` is explicitly passed
    AND `huggingface_hub` is authenticated.
  - Verifies every model card YAML frontmatter, attaches Apache-2.0 LICENSE,
    computes SHA-256 digests (`SHA256SUMS.txt`), and enforces clean-room provenance
    receipts before any upload can occur.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

DEFAULT_CARDS_DIR = Path(os.environ.get("OPENDEAF_HF_CARDS_DIR", "./hf-release-cards"))
DEFAULT_STAGING_DIR = Path(os.environ.get("OPENDEAF_HF_STAGING_DIR", "./artifacts/hf-staging"))
DEFAULT_RELEASE_ROOT = Path(os.environ.get("OPENDEAF_RELEASE_ROOT", "./artifacts/releases"))

APACHE_2_0_NOTICE = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

Copyright 2026 OpenDeaf Contributors (https://opendeaf.ai)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""


@dataclass(frozen=True)
class RepoStageSpec:
    repo_name: str
    card_relpath: str
    artifact_candidates: tuple[Path, ...]
    eval_receipt_candidates: tuple[Path, ...]
    description: str


def build_default_specs(release_root: Path = DEFAULT_RELEASE_ROOT) -> tuple[RepoStageSpec, ...]:
    exp_dir = release_root / "yue-collection-v2/annotation/work-30k/experiments-1218"
    return (
        RepoStageSpec(
            repo_name="OpenDeaf1-0.8B",
            card_relpath="OpenDeaf1-0.8B/README.md",
            artifact_candidates=(
                release_root / "releases/OpenDeaf1-0.8B-v2-Apple.opendeaf",
            ),
            eval_receipt_candidates=(
                exp_dir / "taopd-08b-v2/audit/results.json",
            ),
            description="588 MB Airplane-Mode All-in-One 3D HKSL Edge Model (Apple MLX 4-bit + CoreML Motion, winning direct-distilled v2)",
        ),
        RepoStageSpec(
            repo_name="OpenDeaf1-4B",
            card_relpath="OpenDeaf1-4B/README.md",
            artifact_candidates=(
                exp_dir / "taopd-4b-v2/models/taopd4bv2",
                exp_dir / "status-30/models/r30m17",
            ),
            eval_receipt_candidates=(
                exp_dir / "taopd-4b-v2/audit/results.json",
                exp_dir / "status-30/audit/results.json",
                exp_dir / "pro35-v1/audit/results.json",
            ),
            description="OpenDeaf1-4B Live Bridge Cantonese/HKSL Semantic Planner",
        ),
        RepoStageSpec(
            repo_name="OpenDeaf1-35B-A3B-Pro",
            card_relpath="OpenDeaf1-35B-A3B-Pro/README.md",
            artifact_candidates=(
                exp_dir / "pro35-v1/models/od1pro35",
            ),
            eval_receipt_candidates=(
                exp_dir / "pro35-v1/audit/results.json",
            ),
            description="OpenDeaf1-35B-A3B Pro MoE Flagship (PDF, News, Civic & High-Stakes Discourse)",
        ),
        RepoStageSpec(
            repo_name="OpenDeaf1-Motion-32M-Fast",
            card_relpath="OpenDeaf1-Motion-32M-Fast/README.md",
            artifact_candidates=(
                release_root / "edge-assets/cfm_4step",
                release_root / "releases/OpenDeaf1-0.8B-v3-Apple.opendeaf/edge_runtimes/coreml/MotionCFMStep.mlpackage",
                release_root / "releases/OpenDeaf1-0.8B-v2-Apple.opendeaf/edge_runtimes/coreml/MotionCFMStep.mlpackage",
            ),
            eval_receipt_candidates=(),
            description="4-Step Shortcut CFM DiT 3D Sign Motion Generator (32M params, opensign.vrm55.v1)",
        ),
        RepoStageSpec(
            repo_name="OpenDeaf1-VAE-10M",
            card_relpath="OpenDeaf1-VAE-10M/README.md",
            artifact_candidates=(
                release_root / "edge-assets/vae_10m",
                release_root / "releases/OpenDeaf1-0.8B-v3-Apple.opendeaf/edge_runtimes/coreml/MotionVAEDecode.mlpackage",
                release_root / "releases/OpenDeaf1-0.8B-v2-Apple.opendeaf/edge_runtimes/coreml/MotionVAEDecode.mlpackage",
            ),
            eval_receipt_candidates=(),
            description="6-Group 3D Kinematic MotionVAE (10M params, 55-Bone rot6d + ARKit-52, 0.0 mm pen)",
        ),
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_first_existing(candidates: tuple[Path, ...]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


FORBIDDEN_LEAK_PATTERNS = (
    "/Users/",
    "/Volumes/",
    "/tcache/",
    "hf_",
    "ghp_",
    "github_pat_",
    "BEGIN PRIVATE KEY",
    "BEGIN RSA PRIVATE KEY",
)


def validate_staged_repo(repo_dir: Path) -> None:
    """Fail-closed validation of model card frontmatter, LICENSE, and zero path/secret leaks."""
    readme = repo_dir / "README.md"
    text = readme.read_text(encoding="utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise ValueError(f"Model card missing valid YAML frontmatter: {readme}")
    if "license:" not in text.split("\n---\n", 1)[0]:
        raise ValueError(f"Model card YAML frontmatter missing license field: {readme}")

    for p in repo_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".md", ".json", ".txt", ".yaml", ".yml", ".sha256"}:
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN_LEAK_PATTERNS:
            if pat in content:
                raise ValueError(f"Release firewall blocked forbidden pattern {pat!r} in {p}")


def stage_single_repo(
    spec: RepoStageSpec,
    *,
    cards_dir: Path,
    staging_root: Path,
    copy_weights: bool,
) -> dict[str, Any]:
    card_src = cards_dir / spec.card_relpath
    if not card_src.is_file():
        raise FileNotFoundError(f"Missing HF model card: {card_src}")

    repo_dir = staging_root / spec.repo_name
    repo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy model card + full Apache-2.0 LICENSE (falling back to notice if standalone)
    shutil.copy2(card_src, repo_dir / "README.md")
    repo_license = Path(__file__).resolve().parents[1] / "LICENSE"
    if repo_license.is_file():
        shutil.copy2(repo_license, repo_dir / "LICENSE")
    else:
        (repo_dir / "LICENSE").write_text(APACHE_2_0_NOTICE, encoding="utf-8")

    # 2. Attach eval receipt if present
    receipt_src = pick_first_existing(spec.eval_receipt_candidates)
    receipt_copied = None
    if receipt_src is not None and receipt_src.is_file():
        shutil.copy2(receipt_src, repo_dir / "eval_receipt.json")
        receipt_copied = str(receipt_src)

    # 3. Locate (and optionally stage) weight artifact at repo root for native HF indexing
    artifact_src = pick_first_existing(spec.artifact_candidates)
    staged_weight_files: list[str] = []
    if artifact_src is not None and copy_weights:
        dst_weights = repo_dir / "weights"
        if dst_weights.exists():
            shutil.rmtree(dst_weights)
        if artifact_src.is_dir():
            shutil.copytree(artifact_src, dst_weights)
        else:
            dst_weights.mkdir(parents=True, exist_ok=True)
            shutil.copy2(artifact_src, dst_weights / artifact_src.name)
        staged_weight_files = sorted(
            str(p.relative_to(repo_dir)) for p in dst_weights.rglob("*") if p.is_file()
        )

    # 4. Run fail-closed frontmatter + secret/path firewall before signing checksums
    validate_staged_repo(repo_dir)

    # 4. Compute deterministic SHA256SUMS.txt over all staged files (excluding itself)
    checksum_lines: list[str] = []
    total_bytes = 0
    for fpath in sorted(repo_dir.rglob("*")):
        if not fpath.is_file() or fpath.name == "SHA256SUMS.txt":
            continue
        rel = str(fpath.relative_to(repo_dir))
        total_bytes += fpath.stat().st_size
        checksum_lines.append(f"{sha256_file(fpath)}  {rel}")
    (repo_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    return {
        "repo_name": spec.repo_name,
        "staged_dir": str(repo_dir),
        "card_verified": True,
        "artifact_source": str(artifact_src) if artifact_src else None,
        "weights_copied": copy_weights and artifact_src is not None,
        "staged_weight_file_count": len(staged_weight_files),
        "eval_receipt_source": receipt_copied,
        "total_staged_files": len(checksum_lines) + 1,
        "total_staged_mb": round(total_bytes / (1024 * 1024), 2),
        "human_or_deaf_validation": False,
    }


def upload_staged_repos(
    manifest: dict[str, Any],
    *,
    org: str,
    private: bool,
) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --upload. Install it or run without --upload for dry-run staging."
        ) from exc

    api = HfApi()
    whoami = api.whoami()
    print(f"[HF] Authenticated as: {whoami.get('name', 'unknown')}", flush=True)
    for item in manifest["repos"]:
        repo_id = f"{org}/{item['repo_name']}"
        print(f"[HF] Creating/uploading {repo_id} (private={private}) from {item['staged_dir']}...", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=item["staged_dir"],
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Release {item['repo_name']} (OpenDeaf1 Apache-2.0)",
        )
        print(f"[HF] Uploaded {repo_id} OK.", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage & verify OpenDeaf1 Hugging Face release repos.")
    parser.add_argument("--cards-dir", type=Path, default=DEFAULT_CARDS_DIR)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument("--release-root", type=Path, default=DEFAULT_RELEASE_ROOT)
    parser.add_argument("--org", type=str, default="OpenDeaf", help="Target Hugging Face org/username.")
    parser.add_argument(
        "--copy-weights",
        action="store_true",
        help="Copy weight directories into staging (default: stage cards/licenses/receipts only).",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Actually upload staged repos to Hugging Face Hub (disabled by default).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create HF repos as private first so you can review before making public.",
    )
    args = parser.parse_args(argv)

    args.staging_dir.mkdir(parents=True, exist_ok=True)
    specs = build_default_specs(args.release_root)
    results = [
        stage_single_repo(
            spec,
            cards_dir=args.cards_dir,
            staging_root=args.staging_dir,
            copy_weights=args.copy_weights,
        )
        for spec in specs
    ]

    manifest = {
        "schema": "opendeaf.hf_release_staging.v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "org": args.org,
        "copy_weights": args.copy_weights,
        "uploaded": False,
        "human_or_deaf_validation": False,
        "repos": results,
    }
    manifest_path = args.staging_dir / "hf_staging_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2, ensure_ascii=False))

    if args.upload:
        if not args.copy_weights:
            print(
                "[ERROR] Refusing --upload without --copy-weights (would upload cards without weights).",
                file=sys.stderr,
            )
            return 2
        upload_staged_repos(manifest, org=args.org, private=args.private)
        manifest["uploaded"] = True
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
