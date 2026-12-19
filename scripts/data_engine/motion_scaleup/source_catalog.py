"""Commercial-Safe Tier-A/B 3D Sign Motion Source Registry & Capture Protocol Validator.

Wired directly to ``LicenseFirewall(BuildMode.OPEN_WEIGHTS_COMMERCIAL)`` from
``scripts/data_engine/license_guard.py`` with fail-closed enforcement of:
  1. Tier-A open commercial licenses only (CC0-1.0, CC-BY-4.0, MIT, Apache-2.0, BSD, ODC-By,
     HKSAR Open Data) in ``OPEN_WEIGHTS_COMMERCIAL`` builds.
  2. Strict rejection of CC-BY-NC*, academic/MOU-only corpora, unverified broadcast scrapes,
     and all Tier-D unlicensed/unknown sources.
  3. Strict commercial-safe 3D rig allowlist when ``contains_pose_mesh=True``:
     ONLY ``opensign.vrm55.v1``, ``Meta MHR``, ``NAVER Anny``, and ``VRM 1.0`` are permitted;
     ``SMPL-X``, ``SMPL``, ``MANO``, ``WiLoR``, and any unknown/unverified mesh rig fail closed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import yaml

# Support running both as package import and standalone script
_DATA_ENGINE_DIR = Path(__file__).resolve().parent.parent
if str(_DATA_ENGINE_DIR.parent.parent) not in sys.path:
    sys.path.insert(0, str(_DATA_ENGINE_DIR.parent.parent))

from scripts.data_engine.license_guard import (
    AuditDecision,
    BuildMode,
    DatasetRecord,
    LicenseFirewall,
    LicenseTier,
    LicenseViolationError,
    ManifestAuditReport,
)

DEFAULT_HK_CONFIG_PATH: Path = _DATA_ENGINE_DIR / "configs" / "hk_hksl.yaml"
DEFAULT_CAPTURE_PROTOCOL_PATH: Path = Path(__file__).resolve().parent / "capture_protocol.yaml"

# Exact allowlist of commercial-safe 3D human/avatar rig formats (Apache-2.0 / MIT)
COMMERCIAL_SAFE_RIGS: frozenset[str] = frozenset(
    {
        "OPENSIGN.VRM55.V1",
        "META MHR",
        "NAVER ANNY",
        "VRM 1.0",
    }
)

# Canonical display names mapped from normalized prefix tokens
_ALLOWED_RIG_PREFIXES: tuple[str, ...] = (
    "OPENSIGN.VRM55.V1",
    "META MHR",
    "NAVER ANNY",
    "VRM 1.0",
)

FORBIDDEN_MESH_RIG_TOKENS: frozenset[str] = frozenset(
    {"SMPL-X", "SMPLX", "SMPL", "MANO", "WILOR", "FLAME-NC"}
)


def is_commercial_safe_rig(rig_backend: str | None) -> bool:
    """Return True iff ``rig_backend`` strictly matches the commercial-safe rig allowlist."""
    if not rig_backend or not str(rig_backend).strip():
        return False
    norm = " ".join(str(rig_backend).strip().upper().split())
    for bad in FORBIDDEN_MESH_RIG_TOKENS:
        if bad in norm:
            return False
    return any(norm == pref or norm.startswith(pref + " ") or norm.startswith(pref + "(") for pref in _ALLOWED_RIG_PREFIXES)


@dataclass(frozen=True)
class MotionSourceSpec:
    """Declarative clean-room metadata for a candidate 3D sign motion or video source."""

    dataset_id: str
    name: str
    license_spdx: str
    declared_tier: LicenseTier | str
    source_url: str
    attribution: str
    kind: str = "sign_3d_motion"
    sign_language: str = "hks"
    contains_pose_mesh: bool = True
    rig_backend: str | None = "opensign.vrm55.v1"
    rig_license_spdx: str = "Apache-2.0"
    canonical_fps: float = 30.0
    estimated_clips: int = 0
    estimated_hours: float = 0.0
    domain_tags: tuple[str, ...] = field(default_factory=tuple)
    consent_verified: bool = False
    is_continuous_signing: bool = False
    has_arkit52_nmm: bool = False
    mou_signed: bool = False
    notes: str = ""

    def to_dataset_record(self) -> DatasetRecord:
        return DatasetRecord(
            dataset_id=self.dataset_id,
            name=self.name,
            license_spdx=self.license_spdx,
            declared_tier=self.declared_tier,
            source_url=self.source_url,
            attribution=self.attribution,
            kind=self.kind,
            contains_pose_mesh=self.contains_pose_mesh,
            rig_backend=self.rig_backend,
            mou_signed=self.mou_signed,
            notes=self.notes,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if isinstance(self.declared_tier, LicenseTier):
            payload["declared_tier"] = self.declared_tier.value
        payload["domain_tags"] = list(self.domain_tags)
        return payload


class MotionSourceRegistry:
    """Fail-closed 3D motion source registry backed by ``LicenseFirewall``."""

    def __init__(
        self,
        sources: Iterable[MotionSourceSpec] | None = None,
        *,
        build_mode: BuildMode = BuildMode.OPEN_WEIGHTS_COMMERCIAL,
        firewall: LicenseFirewall | None = None,
        config_path: str | Path | None = DEFAULT_HK_CONFIG_PATH,
    ) -> None:
        self.build_mode = build_mode if isinstance(build_mode, BuildMode) else BuildMode(build_mode)
        if firewall is not None:
            self.firewall = firewall
        elif config_path is not None and Path(config_path).is_file():
            self.firewall = LicenseFirewall.from_yaml(config_path)
        else:
            self.firewall = LicenseFirewall()
        self._sources: dict[str, MotionSourceSpec] = {}
        if sources is not None:
            for src in sources:
                self.register(src)

    def register(self, source: MotionSourceSpec) -> None:
        if not source.dataset_id.strip():
            raise ValueError("MotionSourceSpec.dataset_id must be non-empty")
        self._sources[source.dataset_id] = source

    def get(self, dataset_id: str) -> MotionSourceSpec:
        return self._sources[dataset_id]

    @property
    def sources(self) -> tuple[MotionSourceSpec, ...]:
        return tuple(self._sources.values())

    def check_source(
        self,
        source: MotionSourceSpec,
        *,
        build_mode: BuildMode | str | None = None,
        raise_on_violation: bool = True,
    ) -> AuditDecision:
        """Evaluate one motion source against ``LicenseFirewall`` + commercial-safe rig allowlist."""
        mode = (
            self.build_mode
            if build_mode is None
            else (build_mode if isinstance(build_mode, BuildMode) else BuildMode(build_mode))
        )
        rec = source.to_dataset_record()
        decision = self.firewall.check_dataset(rec, build_mode=mode, raise_on_violation=False)

        # Fail-closed commercial rig allowlist on top of LicenseFirewall
        if decision.allowed and mode in (
            BuildMode.OPEN_WEIGHTS_COMMERCIAL,
            BuildMode.OPEN_WEIGHTS_SHAREALIKE,
        ):
            if source.contains_pose_mesh and not is_commercial_safe_rig(source.rig_backend):
                reason = (
                    f"Rig backend {source.rig_backend!r} on {source.dataset_id!r} is NOT in the "
                    f"commercial-safe rig allowlist {sorted(COMMERCIAL_SAFE_RIGS)} "
                    f"(fail-closed block in {mode.value})."
                )
                eff = (
                    LicenseTier.C
                    if decision.effective_tier.severity < LicenseTier.C.severity
                    else decision.effective_tier
                )
                decision = AuditDecision(
                    dataset_id=source.dataset_id,
                    allowed=False,
                    declared_tier=decision.declared_tier,
                    effective_tier=eff,
                    license_spdx=source.license_spdx,
                    build_mode=mode,
                    reason=reason,
                    rig_backend=source.rig_backend,
                )
            elif (
                source.kind in ("hksl_studio_capture", "hksl_community_capture")
                and not source.consent_verified
            ):
                reason = (
                    f"Human capture dataset {source.dataset_id!r} lacks verified Deaf signer "
                    f"consent/release metadata (fail-closed block in {mode.value})."
                )
                decision = AuditDecision(
                    dataset_id=source.dataset_id,
                    allowed=False,
                    declared_tier=decision.declared_tier,
                    effective_tier=LicenseTier.D,
                    license_spdx=source.license_spdx,
                    build_mode=mode,
                    reason=reason,
                    rig_backend=source.rig_backend,
                )

        if not decision.allowed and raise_on_violation:
            raise LicenseViolationError(
                decision.reason,
                dataset_id=decision.dataset_id,
                tier=decision.effective_tier,
                license_spdx=decision.license_spdx,
                build_mode=mode,
                reason=decision.reason,
            )
        return decision

    def filter_sources(
        self,
        *,
        build_mode: BuildMode | str | None = None,
    ) -> tuple[list[MotionSourceSpec], list[AuditDecision]]:
        """Partition registered sources into (allowed_sources, blocked_decisions)."""
        mode = (
            self.build_mode
            if build_mode is None
            else (build_mode if isinstance(build_mode, BuildMode) else BuildMode(build_mode))
        )
        allowed: list[MotionSourceSpec] = []
        blocked: list[AuditDecision] = []
        for src in self._sources.values():
            dec = self.check_source(src, build_mode=mode, raise_on_violation=False)
            if dec.allowed:
                allowed.append(src)
            else:
                blocked.append(dec)
        return allowed, blocked

    def get_commercial_safe_sources(self) -> list[MotionSourceSpec]:
        """Return ONLY Tier-A sources verified safe under ``BuildMode.OPEN_WEIGHTS_COMMERCIAL``."""
        allowed, _ = self.filter_sources(build_mode=BuildMode.OPEN_WEIGHTS_COMMERCIAL)
        return allowed

    def audit_catalog(
        self,
        *,
        build_mode: BuildMode | str | None = None,
        raise_on_violation: bool = False,
    ) -> dict[str, Any]:
        """Run full clean-room audit across all registered motion sources."""
        mode = (
            self.build_mode
            if build_mode is None
            else (build_mode if isinstance(build_mode, BuildMode) else BuildMode(build_mode))
        )
        # Also compute the raw LicenseFirewall manifest audit for traceability
        fw_report: ManifestAuditReport = self.firewall.validate_manifest(
            [s.to_dataset_record() for s in self._sources.values()],
            build_mode=mode,
            raise_on_violation=False,
        )

        decisions: list[AuditDecision] = []
        allowed_sources: list[MotionSourceSpec] = []
        violations: list[dict[str, Any]] = []
        tier_counts: dict[str, int] = {t.value: 0 for t in LicenseTier}

        for src in self._sources.values():
            dec = self.check_source(src, build_mode=mode, raise_on_violation=False)
            decisions.append(dec)
            tier_counts[dec.effective_tier.value] += 1
            if dec.allowed:
                allowed_sources.append(src)
            else:
                violations.append(dec.to_dict())

        digest = hashlib.sha256(
            json.dumps(
                {
                    "build_mode": mode.value,
                    "decisions": [d.to_dict() for d in decisions],
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        if violations and raise_on_violation:
            first = next(d for d in decisions if not d.allowed)
            raise LicenseViolationError(
                f"MotionSourceRegistry audit failed in {mode.value} with {len(violations)} violation(s): {first.reason}",
                dataset_id=first.dataset_id,
                tier=first.effective_tier,
                license_spdx=first.license_spdx,
                build_mode=mode,
                reason=first.reason,
                violations=violations,
            )

        return {
            "build_mode": mode.value,
            "passed_strict_all": len(violations) == 0,
            "total_sources": len(decisions),
            "allowed_count": len(allowed_sources),
            "blocked_count": len(violations),
            "allowed_ids": [s.dataset_id for s in allowed_sources],
            "blocked_ids": [d.dataset_id for d in decisions if not d.allowed],
            "allowed_estimated_clips": sum(s.estimated_clips for s in allowed_sources),
            "allowed_estimated_hours": round(sum(s.estimated_hours for s in allowed_sources), 2),
            "tier_counts": tier_counts,
            "commercial_safe_rigs": sorted(COMMERCIAL_SAFE_RIGS),
            "firewall_manifest_sha256": fw_report.manifest_sha256,
            "registry_audit_sha256": digest,
            "decisions": [d.to_dict() for d in decisions],
            "violations": violations,
        }


def build_default_hksl_motion_catalog(
    *,
    build_mode: BuildMode = BuildMode.OPEN_WEIGHTS_COMMERCIAL,
    config_path: str | Path | None = DEFAULT_HK_CONFIG_PATH,
) -> MotionSourceRegistry:
    """Build the canonical OpenDeaf1 Track 4 HKSL 3D motion source registry (Tiers A/B/C/D)."""
    specs: tuple[MotionSourceSpec, ...] = (
        # ---------------- TIER A: Commercial-Safe Open-Weights Sources ----------------
        MotionSourceSpec(
            dataset_id="opendeaf_hksl_studio_ccby4_v1",
            name="OpenDeaf HKSL Native Deaf Studio Continuous 3D Capture (v1)",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,
            source_url="https://opendeaf.org/datasets/hksl-studio-v1",
            attribution="OpenDeaf Hong Kong Deaf Signer Studio Collective (CC BY 4.0)",
            kind="hksl_studio_capture",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            rig_license_spdx="Apache-2.0",
            canonical_fps=30.0,
            estimated_clips=12000,
            estimated_hours=24.0,
            domain_tags=(
                "daily_family",
                "medical_hospital",
                "civic_government_pdf",
                "numerals_hkd_currency",
                "negation_aspect",
                "emergency",
                "transport_mtr",
                "finance_banking",
                "education",
                "pronouns_loci",
            ),
            consent_verified=True,
            is_continuous_signing=True,
            has_arkit52_nmm=True,
            notes="60 FPS capture -> 30 FPS sharpness-decimated, RTMW-133 + commercial-safe 3D lifting, Deaf-led QA.",
        ),
        MotionSourceSpec(
            dataset_id="opendeaf_hksl_community_cc0_v1",
            name="OpenDeaf HKSL Community Consented Everyday & Civic Capture (CC0)",
            license_spdx="CC0-1.0",
            declared_tier=LicenseTier.A,
            source_url="https://opendeaf.org/datasets/hksl-community-cc0",
            attribution="OpenDeaf HKSL Community Contributors (CC0-1.0 Public Domain)",
            kind="hksl_community_capture",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            rig_license_spdx="Apache-2.0",
            canonical_fps=30.0,
            estimated_clips=6000,
            estimated_hours=10.0,
            domain_tags=("daily_family", "transport_mtr", "emergency", "medical_hospital", "negation_aspect"),
            consent_verified=True,
            is_continuous_signing=True,
            has_arkit52_nmm=True,
            notes="De-identified rot6d + ARKit-52 cleared under CC0-1.0 with revocable raw RGB video policy.",
        ),
        MotionSourceSpec(
            dataset_id="opendeaf_hksl_mhr_civic_numerals_v1",
            name="OpenDeaf HKSL Civic, Banking & HKD Numeral Multi-View Mocap (Meta MHR)",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,
            source_url="https://opendeaf.org/datasets/hksl-mhr-civic-v1",
            attribution="OpenDeaf Hong Kong Civic Accessibility Lab (CC BY 4.0; Meta MHR Apache-2.0)",
            kind="hksl_studio_capture",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="Meta MHR",
            rig_license_spdx="Apache-2.0",
            canonical_fps=30.0,
            estimated_clips=4000,
            estimated_hours=6.5,
            domain_tags=("civic_government_pdf", "finance_banking", "numerals_hkd_currency", "medical_hospital"),
            consent_verified=True,
            is_continuous_signing=True,
            has_arkit52_nmm=True,
            notes="Specifically targets top gap domains (finance/banking, HKD currency, civic leaflets, medical triage).",
        ),
        MotionSourceSpec(
            dataset_id="opendeaf_hksl_anny_handshape_v1",
            name="OpenDeaf HKSL Fine-Grained Handshape & Fingerspelling Mocap (NAVER Anny)",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,
            source_url="https://opendeaf.org/datasets/hksl-anny-handshape-v1",
            attribution="OpenDeaf HKSL Phonology Capture Group (CC BY 4.0; NAVER Anny Apache-2.0)",
            kind="hksl_studio_capture",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="NAVER Anny",
            rig_license_spdx="Apache-2.0",
            canonical_fps=30.0,
            estimated_clips=3500,
            estimated_hours=4.5,
            domain_tags=("numerals_hkd_currency", "education", "pronouns_loci"),
            consent_verified=True,
            is_continuous_signing=False,
            has_arkit52_nmm=True,
            notes="Dual-angle 60 FPS capture retargeted from NAVER Anny (Apache-2.0) to opensign.vrm55.v1.",
        ),
        MotionSourceSpec(
            dataset_id="opendeaf_vrm1_retarget_calibration_cc0",
            name="OpenDeaf VRM 1.0 Humanoid Signing-Space Calibration & Rest Primitives",
            license_spdx="CC0-1.0",
            declared_tier=LicenseTier.A,
            source_url="https://opendeaf.org/datasets/vrm1-calibration-cc0",
            attribution="OpenDeaf Rig Engineering (CC0-1.0; VRM 1.0 MIT)",
            kind="rig_calibration_mocap",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="VRM 1.0",
            rig_license_spdx="MIT",
            canonical_fps=30.0,
            estimated_clips=500,
            estimated_hours=0.8,
            domain_tags=("pronouns_loci", "daily_family"),
            consent_verified=True,
            is_continuous_signing=False,
            has_arkit52_nmm=True,
            notes="Zero-penetration contact & signing-envelope calibration clips on VRM 1.0 (MIT).",
        ),
        MotionSourceSpec(
            dataset_id="popsign_asl_transfer_vrm55",
            name="PopSign ASL Isolated Sign Transfer Corpus (Retargeted opensign.vrm55.v1)",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,
            source_url="https://www.popsign.org/",
            attribution="Georgia Tech PopSign ASL (CC BY 4.0) retargeted via RTMW-133 -> opensign.vrm55.v1",
            kind="sign_video_pose",
            sign_language="ase",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            rig_license_spdx="Apache-2.0",
            canonical_fps=30.0,
            estimated_clips=210000,
            estimated_hours=115.0,
            domain_tags=("daily_family", "education"),
            consent_verified=True,
            is_continuous_signing=False,
            has_arkit52_nmm=False,
            notes="Commercial-safe cross-lingual kinematic pretraining prior (ASL -> HKSL transfer).",
        ),
        MotionSourceSpec(
            dataset_id="global_signbank_lexical_metadata",
            name="Global Signbank Lexical & Phonological Metadata",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,
            source_url="https://signbank.cls.ru.nl/",
            attribution="Global Signbank Consortium (CC BY 4.0 / BSD)",
            kind="sign_lexicon",
            sign_language="multi",
            contains_pose_mesh=False,
            rig_backend=None,
            rig_license_spdx="",
            canonical_fps=30.0,
            estimated_clips=0,
            estimated_hours=0.0,
            domain_tags=("daily_family", "education", "pronouns_loci"),
            consent_verified=True,
            is_continuous_signing=False,
            has_arkit52_nmm=False,
            notes="Gloss / phonological taxonomy reference without restricted meshes.",
        ),
        # ---------------- TIER B: Share-Alike (Blocked in strict Tier-A commercial) ----------------
        MotionSourceSpec(
            dataset_id="wikimedia_commons_hksl_ccbysa",
            name="Wikimedia Commons HKSL Community Sign Clips (CC-BY-SA-4.0)",
            license_spdx="CC-BY-SA-4.0",
            declared_tier=LicenseTier.B,
            source_url="https://commons.wikimedia.org/wiki/Category:Hong_Kong_Sign_Language",
            attribution="Wikimedia Commons HKSL Contributors (CC BY-SA 4.0)",
            kind="sign_video_pose",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            rig_license_spdx="Apache-2.0",
            canonical_fps=30.0,
            estimated_clips=450,
            estimated_hours=0.5,
            domain_tags=("daily_family", "education"),
            consent_verified=True,
            is_continuous_signing=False,
            has_arkit52_nmm=False,
            notes="Excluded from strict Tier-A commercial builds due to Share-Alike copyleft.",
        ),
        # ---------------- TIER C: Research / Eval / MOU / NC / Non-Commercial Rigs ----------------
        MotionSourceSpec(
            dataset_id="signverse_2m_ccbync",
            name="SignerX/SignVerse-2M Multilingual Sign Pose Corpus",
            license_spdx="CC-BY-NC-4.0",
            declared_tier=LicenseTier.C,
            source_url="https://huggingface.co/datasets/SignerX/SignVerse-2M",
            attribution="SignerX/SignVerse-2M (CC BY-NC 4.0, non-commercial research only)",
            kind="sign_video_pose",
            sign_language="multi",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=24.0,
            estimated_clips=40,
            estimated_hours=0.13,
            consent_verified=False,
            is_continuous_signing=True,
            notes="Present in prepared/signverse_micro/; strictly blocked in commercial builds (CC-BY-NC-4.0).",
        ),
        MotionSourceSpec(
            dataset_id="tvb_hksl_news_research",
            name="TVB-HKSL-News Broadcast Research Corpus",
            license_spdx="ACADEMIC-RESEARCH-ONLY",
            declared_tier=LicenseTier.C,
            source_url="mou://hk-broadcast-tvb-hksl",
            attribution="TVB-HKSL-News Research Corpus (Academic-Only; MOU required for commercial)",
            kind="sign_video_pose",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=25.0,
            estimated_clips=6,
            estimated_hours=0.01,
            consent_verified=False,
            is_continuous_signing=True,
            notes="Strictly eval/research only; blocked in OPEN_WEIGHTS_COMMERCIAL.",
        ),
        MotionSourceSpec(
            dataset_id="cuhk_slco_hksl_nc",
            name="CUHK CSLDS / SLCO HKSL Dictionary Bank (Non-Commercial / MOU)",
            license_spdx="CC-BY-NC-4.0",
            declared_tier=LicenseTier.C,
            source_url="mou://cuhk-slco-hksl",
            attribution="CUHK CSLDS & SLCO Hong Kong (Non-Commercial Research / Eval Only)",
            kind="sign_lexicon",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=30.0,
            estimated_clips=569,
            estimated_hours=0.35,
            consent_verified=False,
            is_continuous_signing=False,
            notes="Consented for research/pilot prototyping; blocked from commercial open-weights release without CC-BY MOU.",
        ),
        # ---------------- TIER C (Permission-Pending External Corpora — Blocked Until Written Consent) ----------------
        MotionSourceSpec(
            dataset_id="hkslbta_hksl_bible_pending",
            name="Hong Kong Sign Language Bible (HKSLBTA Studio Continuous HKSL)",
            license_spdx="PERMISSION-PENDING",
            declared_tier=LicenseTier.C,
            source_url="https://www.hkslbta.org/",
            attribution="Hong Kong Sign Language Bible Translation Association (Written Permission Required)",
            kind="sign_video_pose",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=30.0,
            estimated_clips=3000,
            estimated_hours=25.0,
            domain_tags=("daily_family", "pronouns_loci", "negation_aspect"),
            consent_verified=False,
            is_continuous_signing=True,
            has_arkit52_nmm=True,
            mou_signed=False,
            notes="External HKSL corpus pending written permission: studio-lit front-facing continuous HKSL verse-aligned to Traditional Chinese; blocked until written permission.",
        ),
        MotionSourceSpec(
            dataset_id="hksar_isd_sign_news_pending",
            name="HKSAR ISD Sign-Interpreted News Shorts (新聞短片手語版)",
            license_spdx="PERMISSION-PENDING",
            declared_tier=LicenseTier.C,
            source_url="https://www.isd.gov.hk/",
            attribution="Information Services Department, HKSAR Government (Written Permission Required)",
            kind="sign_video_pose",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=30.0,
            estimated_clips=1200,
            estimated_hours=15.0,
            domain_tags=("civic_government_pdf", "medical_hospital", "emergency", "finance_banking", "numerals_hkd_currency"),
            consent_verified=False,
            is_continuous_signing=True,
            has_arkit52_nmm=True,
            mou_signed=False,
            notes="External HKSL civic news corpus aligned with info.gov.hk scripts. Blocked until written permission.",
        ),
        MotionSourceSpec(
            dataset_id="rthk_hksl_programs_pending",
            name="RTHK HKSL Programs & Interpreted Briefings (手語隨想曲 / 港台直播)",
            license_spdx="PERMISSION-PENDING",
            declared_tier=LicenseTier.C,
            source_url="https://www.rthk.hk/",
            attribution="Radio Television Hong Kong (Written Permission Required)",
            kind="sign_video_pose",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=30.0,
            estimated_clips=800,
            estimated_hours=12.0,
            domain_tags=("civic_government_pdf", "medical_hospital", "daily_family", "emergency"),
            consent_verified=False,
            is_continuous_signing=True,
            has_arkit52_nmm=True,
            mou_signed=False,
            notes="External broadcast HKSL programs and public health briefings. Blocked until written permission.",
        ),
        MotionSourceSpec(
            dataset_id="hksfd_sign_direct_pending",
            name="HKSFD Sign Direct & Online HKSL Dictionary (香港聾人福利促進會 手語直擊)",
            license_spdx="PERMISSION-PENDING",
            declared_tier=LicenseTier.C,
            source_url="https://www.deaf.org.hk/",
            attribution="The Hong Kong Society for the Deaf (Written Permission Required)",
            kind="sign_video_pose",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=30.0,
            estimated_clips=600,
            estimated_hours=8.0,
            domain_tags=("civic_government_pdf", "daily_family", "finance_banking", "transport_mtr"),
            consent_verified=False,
            is_continuous_signing=True,
            has_arkit52_nmm=True,
            mou_signed=False,
            notes="External NGO HKSL livelihood policy explainers (electricity subsidy, WEEE, civic services). Blocked until written permission.",
        ),
        MotionSourceSpec(
            dataset_id="hksl_from_deaf_star_pending",
            name="HKSL From Deaf Star & Native HK Deaf Creators (手語來自聾星 / 龍耳 / CODA HK)",
            license_spdx="PERMISSION-PENDING",
            declared_tier=LicenseTier.C,
            source_url="https://www.youtube.com/",
            attribution="HKSL Native Deaf Community Creators (Written Permission Required)",
            kind="sign_video_pose",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=30.0,
            estimated_clips=500,
            estimated_hours=6.0,
            domain_tags=("daily_family", "transport_mtr", "emergency", "pronouns_loci"),
            consent_verified=False,
            is_continuous_signing=True,
            has_arkit52_nmm=True,
            mou_signed=False,
            notes="External Deaf community HKSL videos. Blocked until written creator consent.",
        ),
        MotionSourceSpec(
            dataset_id="sign_aip_multiview_hksl_pending",
            name="Sign-AIP Multi-Angle HKSL Visual Dictionary (路德會啟聾學校 啟聾手語視像字典)",
            license_spdx="PERMISSION-PENDING",
            declared_tier=LicenseTier.C,
            source_url="https://www.sign-aip.net/",
            attribution="Lutheran School for the Deaf & Partner HK Universities (Written Permission Required)",
            kind="sign_lexicon",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=30.0,
            estimated_clips=1800,
            estimated_hours=3.0,
            domain_tags=("education", "daily_family", "medical_hospital", "numerals_hkd_currency"),
            consent_verified=False,
            is_continuous_signing=False,
            has_arkit52_nmm=True,
            mou_signed=False,
            notes="External multi-angle HKSL visual dictionary. Blocked until written permission.",
        ),
        MotionSourceSpec(
            dataset_id="macau_ias_macslbank_pending",
            name="Macau Sign Language Glossary Bank (澳門社工局 × 中大 澳門手語詞庫)",
            license_spdx="PERMISSION-PENDING",
            declared_tier=LicenseTier.C,
            source_url="https://macslbank.ias.gov.mo/tc/",
            attribution="Macau IAS & CUHK CSLDS (Written Permission Required)",
            kind="sign_lexicon",
            sign_language="mzs",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            canonical_fps=30.0,
            estimated_clips=1500,
            estimated_hours=2.5,
            domain_tags=("daily_family", "civic_government_pdf", "medical_hospital", "education"),
            consent_verified=False,
            is_continuous_signing=False,
            has_arkit52_nmm=True,
            mou_signed=False,
            notes="External regional Macau Sign Language glossary bank. Blocked until written permission.",
        ),
        MotionSourceSpec(
            dataset_id="smplx_lifted_sign_corpus_blocked",
            name="SMPL-X Fitted Sign Motion Corpus (Non-Commercial Rig)",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,  # Deliberately misdeclared Tier A to verify fail-closed rig block!
            source_url="https://example.org/smplx-sign-corpus",
            attribution="Example SMPL-X Sign Lab (CC BY 4.0 text, SMPL-X mesh NC)",
            kind="sign_3d_motion",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="SMPL-X",
            rig_license_spdx="SMPL-X-NC",
            notes="Must be fail-closed blocked in commercial mode despite CC-BY-4.0 label because SMPL-X is non-commercial.",
        ),
        MotionSourceSpec(
            dataset_id="mano_hand_pose_corpus_blocked",
            name="MANO Hand-Mesh Lifted Sign Corpus (Non-Commercial Rig)",
            license_spdx="CC-BY-4.0",
            declared_tier=LicenseTier.A,
            source_url="https://example.org/mano-hands",
            attribution="Example MANO Hand Capture",
            kind="sign_3d_motion",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="MANO",
            rig_license_spdx="MANO-NC",
            notes="Must be fail-closed blocked because MANO mesh weights/model are non-commercial.",
        ),
        MotionSourceSpec(
            dataset_id="wilor_lifted_hands_blocked",
            name="WiLoR 3D Hand Lift Output (Non-Commercial Rig Lineage)",
            license_spdx="MIT",
            declared_tier=LicenseTier.A,
            source_url="https://example.org/wilor-lift",
            attribution="Example WiLoR Lift",
            kind="sign_3d_motion",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="WiLoR",
            rig_license_spdx="WiLoR-NC",
            notes="Must be fail-closed blocked in commercial builds because WiLoR is MANO-derived NC.",
        ),
        # ---------------- TIER D: Red-Line Unconditionally Blocked ----------------
        MotionSourceSpec(
            dataset_id="unverified_tv_broadcast_scrape",
            name="Unverified Hong Kong TV Broadcast Sign Window Scrape",
            license_spdx="SCRAPED-UNLICENSED",
            declared_tier=LicenseTier.D,
            source_url="blocked://unverified-broadcast-scrape",
            attribution="BLOCKED",
            kind="blocked_scrape",
            sign_language="hks",
            contains_pose_mesh=True,
            rig_backend="opensign.vrm55.v1",
            notes="Unconditionally blocked in all modes (Tier D red-line).",
        ),
    )
    return MotionSourceRegistry(specs, build_mode=build_mode, config_path=config_path)


def load_capture_protocol(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate ``capture_protocol.yaml``."""
    target = Path(path) if path is not None else DEFAULT_CAPTURE_PROTOCOL_PATH
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in capture protocol {target}")
    validate_capture_protocol(raw)
    return raw


def validate_capture_protocol(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate mandatory HKSL capture protocol invariants (fail-closed)."""
    required_top = (
        "schema_version",
        "protocol_id",
        "sign_language",
        "camera_framing",
        "frame_rate_and_shutter",
        "pose_extraction_and_lifting_qc",
        "consent_release_metadata_schema",
        "deaf_signer_compensation_and_review",
    )
    missing = [k for k in required_top if k not in spec]
    if missing:
        raise ValueError(f"Capture protocol missing required sections: {missing}")

    fps_cfg = spec["frame_rate_and_shutter"]
    if float(fps_cfg.get("capture_fps", 0)) < 60.0:
        raise ValueError("HKSL capture protocol requires capture_fps >= 60.0")
    if float(fps_cfg.get("canonical_fps", 0)) != 30.0:
        raise ValueError("HKSL capture protocol requires canonical_fps == 30.0")

    blur_cfg = fps_cfg.get("laplacian_blur_rules", {})
    if float(blur_cfg.get("variance_threshold", 0)) < 50.0:
        raise ValueError("Laplacian blur variance_threshold must be >= 50.0")

    qc_cfg = spec["pose_extraction_and_lifting_qc"]
    det_cfg = qc_cfg.get("keypoint_detector_2d", {})
    if int(det_cfg.get("num_keypoints", 0)) != 133:
        raise ValueError("RTMW-WholeBody 2D detector must specify 133 keypoints")
    if float(det_cfg.get("min_torso_conf_keep", 0)) < 0.65:
        raise ValueError("min_torso_conf_keep must be >= 0.65")
    if float(det_cfg.get("min_hand_conf_keep", 0)) < 0.50:
        raise ValueError("min_hand_conf_keep must be >= 0.50")

    lift_cfg = qc_cfg.get("lifting_and_retargeting", {})
    allowed_rigs = [r.get("rig_id") for r in lift_cfg.get("allowed_commercial_rigs", [])]
    if not allowed_rigs or not all(is_commercial_safe_rig(r) for r in allowed_rigs):
        raise ValueError(f"Capture protocol contains non-commercial rig in allowed_commercial_rigs: {allowed_rigs}")

    forbidden = {str(r).strip().upper() for r in lift_cfg.get("forbidden_rigs_hard_block", [])}
    for req_block in ("SMPL-X", "MANO", "WILOR"):
        if req_block not in forbidden:
            raise ValueError(f"Capture protocol must hard-block {req_block}")

    kin = lift_cfg.get("kinematic_invariants", {})
    if float(kin.get("max_self_penetration_mm", 1.0)) != 0.0:
        raise ValueError("Capture protocol must enforce 0.0 mm max_self_penetration_mm invariant")

    consent = spec["consent_release_metadata_schema"]
    if not set(consent.get("allowed_release_licenses_tier_a", ())) <= {"CC0-1.0", "CC-BY-4.0"}:
        raise ValueError("Consent schema Tier-A release licenses must be subset of {CC0-1.0, CC-BY-4.0}")
    req_fields = consent.get("required_fields", {})
    for f_name in (
        "signer_pseudonym_id",
        "release_license_spdx",
        "commercial_open_weights_granted",
        "pii_redacted",
        "consent_sha256",
    ):
        if f_name not in req_fields:
            raise ValueError(f"Consent schema missing required field {f_name!r}")

    review = spec["deaf_signer_compensation_and_review"]
    comp = review.get("compensation_policy", {})
    if float(comp.get("native_deaf_signer_studio_hourly_hkd_min", 0)) <= 0:
        raise ValueError("Deaf signer compensation must specify positive hourly HKD rate")
    checklist_ids = {item.get("id") for item in review.get("linguistic_review_checklist", [])}
    for req_id in ("sze2022_nmm_negation_authenticity", "four_way_negation_modality_contrast"):
        if req_id not in checklist_ids:
            raise ValueError(f"Deaf linguistic review checklist missing {req_id!r}")

    return {
        "valid": True,
        "schema_version": spec["schema_version"],
        "protocol_id": spec["protocol_id"],
        "allowed_commercial_rigs": allowed_rigs,
        "forbidden_rigs_hard_block": sorted(forbidden),
        "checklist_count": len(checklist_ids),
    }


__all__ = [
    "COMMERCIAL_SAFE_RIGS",
    "DEFAULT_CAPTURE_PROTOCOL_PATH",
    "DEFAULT_HK_CONFIG_PATH",
    "FORBIDDEN_MESH_RIG_TOKENS",
    "MotionSourceRegistry",
    "MotionSourceSpec",
    "build_default_hksl_motion_catalog",
    "is_commercial_safe_rig",
    "load_capture_protocol",
    "validate_capture_protocol",
]
