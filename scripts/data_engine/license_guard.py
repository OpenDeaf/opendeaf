"""Clean-Room Licensing Firewall (Tier A/B/C/D) for OpenDeaf National Data Engine.

Enforces strict separation between:
  - Tier A: Commercial-safe open licenses (CC0, CC-BY, MIT, Apache-2.0, BSD, ODC-By, HKSAR Open Data).
  - Tier B: Share-alike / copyleft licenses (CC-BY-SA, ODbL, GPL/AGPL) — blocked in strict Tier-A builds.
  - Tier C: Research / eval-only / MOU-required / NC licenses (CC-BY-NC*, SMPL-X/MANO/WiLoR, TVB-HKSL,
            CUHK CSLDS, SLCO, HA Smart Patient) — strictly rejected from ANY commercial training manifest.
  - Tier D: Red-line blocked (scraped/unlicensed, all-rights-reserved, proprietary, unredacted PII, unknown)
            — unconditionally rejected across ALL build modes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

import yaml


class LicenseTier(str, Enum):
    """Four-tier clean-room data licensing classification."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"

    @property
    def severity(self) -> int:
        return _TIER_SEVERITY[self]


_TIER_SEVERITY: dict[LicenseTier, int] = {
    LicenseTier.A: 0,
    LicenseTier.B: 1,
    LicenseTier.C: 2,
    LicenseTier.D: 3,
}


class BuildMode(str, Enum):
    """Target artifact build profile controlling which license tiers may enter training."""

    OPEN_WEIGHTS_COMMERCIAL = "open_weights_commercial"
    OPEN_WEIGHTS_SHAREALIKE = "open_weights_sharealike"
    RESEARCH_EVAL_ONLY = "research_eval_only"


class LicenseViolationError(ValueError):
    """Typed exception raised when a dataset or manifest breaches the clean-room firewall."""

    def __init__(
        self,
        message: str,
        *,
        dataset_id: str,
        tier: LicenseTier,
        license_spdx: str,
        build_mode: BuildMode,
        reason: str,
        violations: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.dataset_id = dataset_id
        self.tier = tier
        self.license_spdx = license_spdx
        self.build_mode = build_mode
        self.reason = reason
        self.violations = list(violations) if violations is not None else [
            {
                "dataset_id": dataset_id,
                "effective_tier": tier.value,
                "license_spdx": license_spdx,
                "build_mode": build_mode.value,
                "reason": reason,
            }
        ]


@dataclass(frozen=True)
class DatasetRecord:
    """Declarative provenance & licensing descriptor for a candidate data source."""

    dataset_id: str
    name: str
    license_spdx: str
    declared_tier: LicenseTier | str
    source_url: str = ""
    attribution: str = ""
    kind: str = "generic"
    contains_pose_mesh: bool = False
    rig_backend: str | None = None
    mou_signed: bool = False
    notes: str = ""

    def normalized_declared_tier(self) -> LicenseTier:
        if isinstance(self.declared_tier, LicenseTier):
            return self.declared_tier
        cleaned = str(self.declared_tier).strip().upper()
        if cleaned.startswith("TIER_"):
            cleaned = cleaned[5:]
        elif cleaned.startswith("TIER "):
            cleaned = cleaned[5:]
        if cleaned not in {"A", "B", "C", "D"}:
            return LicenseTier.D
        return LicenseTier(cleaned)


@dataclass(frozen=True)
class AuditDecision:
    """Single-dataset firewall verdict."""

    dataset_id: str
    allowed: bool
    declared_tier: LicenseTier
    effective_tier: LicenseTier
    license_spdx: str
    build_mode: BuildMode
    reason: str
    rig_backend: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["declared_tier"] = self.declared_tier.value
        payload["effective_tier"] = self.effective_tier.value
        payload["build_mode"] = self.build_mode.value
        return payload


@dataclass(frozen=True)
class ManifestAuditReport:
    """Complete clean-room audit certificate for a training/evaluation manifest."""

    build_mode: BuildMode
    passed: bool
    total_datasets: int
    allowed_ids: tuple[str, ...]
    blocked_ids: tuple[str, ...]
    tier_counts: dict[str, int]
    decisions: tuple[AuditDecision, ...]
    manifest_sha256: str
    violations: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "build_mode": self.build_mode.value,
            "passed": self.passed,
            "total_datasets": self.total_datasets,
            "allowed_ids": list(self.allowed_ids),
            "blocked_ids": list(self.blocked_ids),
            "tier_counts": dict(self.tier_counts),
            "decisions": [d.to_dict() for d in self.decisions],
            "manifest_sha256": self.manifest_sha256,
            "violations": list(self.violations),
        }


DEFAULT_TIER_LICENSES: dict[LicenseTier, frozenset[str]] = {
    LicenseTier.A: frozenset(
        {
            "CC0-1.0",
            "CC-BY-4.0",
            "CC-BY-3.0",
            "MIT",
            "APACHE-2.0",
            "BSD-2-CLAUSE",
            "BSD-3-CLAUSE",
            "ODC-BY-1.0",
            "HKSAR-OPEN-DATA-TERMS",
            "OGL-HK",
            "OGL-UK-3.0",
            "PUBLIC-DOMAIN",
        }
    ),
    LicenseTier.B: frozenset(
        {
            "CC-BY-SA-4.0",
            "CC-BY-SA-3.0",
            "ODBL-1.0",
            "GPL-3.0",
            "AGPL-3.0",
        }
    ),
    LicenseTier.C: frozenset(
        {
            "CC-BY-NC-4.0",
            "CC-BY-NC-SA-4.0",
            "CC-BY-NC-ND-4.0",
            "ACADEMIC-RESEARCH-ONLY",
            "MOU-REQUIRED",
            "SMPL-X-NC",
            "MANO-NC",
            "WILOR-NC",
        }
    ),
    LicenseTier.D: frozenset(
        {
            "SCRAPED-UNLICENSED",
            "ALL-RIGHTS-RESERVED",
            "PROPRIETARY-CONFIDENTIAL",
            "PII-UNREDACTED",
            "UNKNOWN",
        }
    ),
}

DEFAULT_FORBIDDEN_COMMERCIAL_RIGS: frozenset[str] = frozenset(
    {"SMPL-X", "SMPL", "MANO", "WILOR"}
)

DEFAULT_ALLOWED_TIERS_BY_MODE: dict[BuildMode, frozenset[LicenseTier]] = {
    BuildMode.OPEN_WEIGHTS_COMMERCIAL: frozenset({LicenseTier.A}),
    BuildMode.OPEN_WEIGHTS_SHAREALIKE: frozenset({LicenseTier.A, LicenseTier.B}),
    BuildMode.RESEARCH_EVAL_ONLY: frozenset({LicenseTier.A, LicenseTier.B, LicenseTier.C}),
}

_TIER_D_PATTERN = re.compile(
    r"(SCRAPED|UNLICENSED|ALL[-_ ]RIGHTS[-_ ]RESERVED|PROPRIETARY|CONFIDENTIAL|PII[-_ ]UNREDACTED|^UNKNOWN$|^NONE$)",
    re.IGNORECASE,
)
_TIER_C_PATTERN = re.compile(
    r"((?:^|[-_ ])NC(?:$|[-_ ])|NON[-_ ]?COMMERCIAL|RESEARCH[-_ ]ONLY|ACADEMIC[-_ ]ONLY|MOU[-_ ]REQUIRED|SMPL[-_]?X|MANO|WILOR)",
    re.IGNORECASE,
)
_TIER_B_PATTERN = re.compile(
    r"((?:^|[-_ ])SA(?:$|[-_ ])|SHARE[-_ ]?ALIKE|GPL|AGPL|ODBL)",
    re.IGNORECASE,
)


def load_country_config(config_path: str | Path) -> dict[str, Any]:
    """Load and lightly validate a country YAML configuration file."""
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in country config {path}")
    for key in ("schema_version", "profile_id", "licensing", "pose_format", "pose_qc"):
        if key not in raw:
            raise ValueError(f"Missing required top-level key {key!r} in {path}")
    return raw


def records_from_config(config: Mapping[str, Any]) -> list[DatasetRecord]:
    """Convert the ``sources`` section of a country YAML config into DatasetRecords."""
    records: list[DatasetRecord] = []
    for src in config.get("sources", []):
        records.append(
            DatasetRecord(
                dataset_id=str(src["dataset_id"]),
                name=str(src.get("name", src["dataset_id"])),
                license_spdx=str(src.get("license_spdx", "UNKNOWN")),
                declared_tier=str(src.get("declared_tier", "D")),
                source_url=str(src.get("endpoint", "")),
                attribution=str(src.get("attribution", "")),
                kind=str(src.get("kind", "generic")),
                contains_pose_mesh=bool(src.get("contains_pose_mesh", False)),
                rig_backend=src.get("rig_backend"),
                mou_signed=bool(src.get("mou_signed", False)),
                notes=str(src.get("notes", "")),
            )
        )
    return records


class LicenseFirewall:
    """Deterministic Clean-Room Licensing Firewall enforcing Tier A/B/C/D rules."""

    def __init__(
        self,
        *,
        tier_licenses: Mapping[LicenseTier, Iterable[str]] | None = None,
        allowed_tiers_by_mode: Mapping[BuildMode, Iterable[LicenseTier]] | None = None,
        forbidden_commercial_rigs: Iterable[str] | None = None,
        require_attribution_in_commercial: bool = True,
    ) -> None:
        if tier_licenses is None:
            self.tier_licenses = dict(DEFAULT_TIER_LICENSES)
        else:
            self.tier_licenses = {
                tier: frozenset(str(lic).strip().upper() for lic in lics)
                for tier, lics in tier_licenses.items()
            }

        if allowed_tiers_by_mode is None:
            self.allowed_tiers_by_mode = dict(DEFAULT_ALLOWED_TIERS_BY_MODE)
        else:
            self.allowed_tiers_by_mode = {
                mode: frozenset(tiers) for mode, tiers in allowed_tiers_by_mode.items()
            }

        self.forbidden_commercial_rigs = frozenset(
            str(r).strip().upper()
            for r in (
                DEFAULT_FORBIDDEN_COMMERCIAL_RIGS
                if forbidden_commercial_rigs is None
                else forbidden_commercial_rigs
            )
        )
        self.require_attribution_in_commercial = require_attribution_in_commercial

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> LicenseFirewall:
        """Build a LicenseFirewall directly from a country YAML config."""
        cfg = load_country_config(config_path)
        lic_cfg = cfg["licensing"]

        tier_licenses: dict[LicenseTier, set[str]] = {t: set() for t in LicenseTier}
        for tier_key, tier_body in lic_cfg.get("tiers", {}).items():
            tier = LicenseTier(str(tier_key).strip().upper())
            for spdx in tier_body.get("spdx_licenses", []):
                tier_licenses[tier].add(str(spdx).strip().upper())

        allowed_by_mode: dict[BuildMode, set[LicenseTier]] = {}
        require_attr = True
        for mode_name, profile in lic_cfg.get("build_profiles", {}).items():
            mode = BuildMode(mode_name)
            allowed_by_mode[mode] = {
                LicenseTier(str(t).strip().upper())
                for t in profile.get("allowed_tiers", [])
            }
            if mode is BuildMode.OPEN_WEIGHTS_COMMERCIAL:
                require_attr = bool(profile.get("require_attribution", True))

        forbidden_rigs = lic_cfg.get(
            "forbidden_rigs_in_commercial", DEFAULT_FORBIDDEN_COMMERCIAL_RIGS
        )

        return cls(
            tier_licenses=tier_licenses,
            allowed_tiers_by_mode=allowed_by_mode,
            forbidden_commercial_rigs=forbidden_rigs,
            require_attribution_in_commercial=require_attr,
        )

    def _is_forbidden_rig(self, rig_backend: str | None) -> bool:
        if not rig_backend:
            return False
        norm = rig_backend.strip().upper()
        for bad in self.forbidden_commercial_rigs:
            if norm == bad or bad in norm:
                return True
        return False

    def classify_license(
        self,
        license_spdx: str,
        *,
        rig_backend: str | None = None,
    ) -> LicenseTier:
        """Deterministically classify a license string (+ optional 3D rig backend) into Tier A/B/C/D.

        Fail-closed: unknown or empty licenses classify as Tier D.
        """
        norm = str(license_spdx or "").strip().upper()
        if not norm:
            return LicenseTier.D

        # Check explicit tables from most restrictive to least restrictive.
        for tier in (LicenseTier.D, LicenseTier.C, LicenseTier.B, LicenseTier.A):
            if norm in self.tier_licenses.get(tier, frozenset()):
                classified = tier
                break
        else:
            # Pattern-based fail-closed fallback
            if _TIER_D_PATTERN.search(norm):
                classified = LicenseTier.D
            elif _TIER_C_PATTERN.search(norm):
                classified = LicenseTier.C
            elif _TIER_B_PATTERN.search(norm):
                classified = LicenseTier.B
            else:
                classified = LicenseTier.D

        # NC pose/mesh rigs (SMPL-X / MANO / WiLoR) can never be more permissive than Tier C.
        if self._is_forbidden_rig(rig_backend) and classified.severity < LicenseTier.C.severity:
            classified = LicenseTier.C

        return classified

    def effective_tier(self, record: DatasetRecord) -> LicenseTier:
        """Return the strictest tier between declared_tier, license_spdx, and rig_backend."""
        declared = record.normalized_declared_tier()
        inferred = self.classify_license(
            record.license_spdx, rig_backend=record.rig_backend
        )
        return declared if declared.severity >= inferred.severity else inferred

    def check_dataset(
        self,
        record: DatasetRecord,
        build_mode: BuildMode | str = BuildMode.OPEN_WEIGHTS_COMMERCIAL,
        *,
        raise_on_violation: bool = True,
    ) -> AuditDecision:
        """Evaluate a single dataset against the clean-room firewall."""
        mode = build_mode if isinstance(build_mode, BuildMode) else BuildMode(build_mode)
        declared = record.normalized_declared_tier()
        eff = self.effective_tier(record)
        allowed_tiers = self.allowed_tiers_by_mode[mode]

        reason = "allowed"
        allowed = True

        # Tier D is unconditionally red-line blocked in EVERY build mode.
        if eff is LicenseTier.D:
            allowed = False
            reason = (
                f"Red-line Tier D dataset {record.dataset_id!r} "
                f"(license={record.license_spdx!r}) is unconditionally blocked in all modes."
            )
        elif mode in (BuildMode.OPEN_WEIGHTS_COMMERCIAL, BuildMode.OPEN_WEIGHTS_SHAREALIKE) and self._is_forbidden_rig(record.rig_backend):
            allowed = False
            reason = (
                f"Non-commercial 3D rig backend {record.rig_backend!r} on {record.dataset_id!r} "
                f"is forbidden in {mode.value} builds (use rot6d+ARKit-52 with Meta MHR/Anny/VRM)."
            )
        elif eff not in allowed_tiers:
            allowed = False
            reason = (
                f"Dataset {record.dataset_id!r} has effective Tier {eff.value} "
                f"(declared={declared.value}, license={record.license_spdx!r}), "
                f"which is rejected by {mode.value} "
                f"(allowed tiers: {sorted(t.value for t in allowed_tiers)})."
            )
        elif (
            self.require_attribution_in_commercial
            and mode in (BuildMode.OPEN_WEIGHTS_COMMERCIAL, BuildMode.OPEN_WEIGHTS_SHAREALIKE)
            and not record.attribution.strip()
        ):
            allowed = False
            reason = (
                f"Dataset {record.dataset_id!r} is missing mandatory attribution metadata "
                f"for {mode.value} builds."
            )

        decision = AuditDecision(
            dataset_id=record.dataset_id,
            allowed=allowed,
            declared_tier=declared,
            effective_tier=eff,
            license_spdx=record.license_spdx,
            build_mode=mode,
            reason=reason,
            rig_backend=record.rig_backend,
        )

        if not allowed and raise_on_violation:
            raise LicenseViolationError(
                reason,
                dataset_id=record.dataset_id,
                tier=eff,
                license_spdx=record.license_spdx,
                build_mode=mode,
                reason=reason,
            )
        return decision

    def validate_manifest(
        self,
        records: Iterable[DatasetRecord],
        build_mode: BuildMode | str = BuildMode.OPEN_WEIGHTS_COMMERCIAL,
        *,
        raise_on_violation: bool = True,
    ) -> ManifestAuditReport:
        """Validate an entire training/evaluation dataset manifest."""
        mode = build_mode if isinstance(build_mode, BuildMode) else BuildMode(build_mode)
        record_list = list(records)
        decisions: list[AuditDecision] = []
        violations: list[dict[str, Any]] = []
        tier_counts: dict[str, int] = {t.value: 0 for t in LicenseTier}

        for rec in record_list:
            dec = self.check_dataset(rec, mode, raise_on_violation=False)
            decisions.append(dec)
            tier_counts[dec.effective_tier.value] += 1
            if not dec.allowed:
                violations.append(dec.to_dict())

        allowed_ids = tuple(d.dataset_id for d in decisions if d.allowed)
        blocked_ids = tuple(d.dataset_id for d in decisions if not d.allowed)

        digest_payload = json.dumps(
            {
                "build_mode": mode.value,
                "decisions": [d.to_dict() for d in decisions],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        manifest_sha = hashlib.sha256(digest_payload).hexdigest()

        report = ManifestAuditReport(
            build_mode=mode,
            passed=len(violations) == 0,
            total_datasets=len(record_list),
            allowed_ids=allowed_ids,
            blocked_ids=blocked_ids,
            tier_counts=tier_counts,
            decisions=tuple(decisions),
            manifest_sha256=manifest_sha,
            violations=tuple(violations),
        )

        if violations and raise_on_violation:
            first = next(d for d in decisions if not d.allowed)
            summary = (
                f"Manifest failed {mode.value} clean-room license firewall with "
                f"{len(violations)} violation(s): blocked={list(blocked_ids)}. "
                f"First violation: {first.reason}"
            )
            raise LicenseViolationError(
                summary,
                dataset_id=first.dataset_id,
                tier=first.effective_tier,
                license_spdx=first.license_spdx,
                build_mode=mode,
                reason=first.reason,
                violations=violations,
            )

        return report

    def filter_manifest(
        self,
        records: Iterable[DatasetRecord],
        build_mode: BuildMode | str = BuildMode.OPEN_WEIGHTS_COMMERCIAL,
    ) -> tuple[list[DatasetRecord], list[AuditDecision]]:
        """Partition candidate datasets into (allowed_records, blocked_decisions) without raising."""
        mode = build_mode if isinstance(build_mode, BuildMode) else BuildMode(build_mode)
        allowed_records: list[DatasetRecord] = []
        blocked_decisions: list[AuditDecision] = []
        for rec in records:
            dec = self.check_dataset(rec, mode, raise_on_violation=False)
            if dec.allowed:
                allowed_records.append(rec)
            else:
                blocked_decisions.append(dec)
        return allowed_records, blocked_decisions
