"""Track 4: Tier-A Clean-Room HKSL 3D Motion Data Engine & Scale-Up Pipeline.

Isolated motion scale-up modules for OpenDeaf1:
  - ``source_catalog``: Commercial-safe Tier-A/B 3D motion source registry wired to
    ``LicenseFirewall(BuildMode.OPEN_WEIGHTS_COMMERCIAL)`` + ``capture_protocol.yaml`` validator.
  - ``hksl_motion_augmenter``: Pure PyTorch/NumPy ``opensign.vrm55.v1`` SO(3) geodesic
    stitcher, Sze (2022) HKSL non-manual grammar conditioner, spatial locus retargeter,
    speed warper, 0.0 mm self-penetration gate, and OD3M + 128-D ``discourse_state`` emitter.
  - ``run_scaleup_audit``: Real 4,234-sign lexicon 10-domain gap audit + 250-clip verified
    compositional continuous HKSL pilot pack generator.
"""

from __future__ import annotations

from .source_catalog import (
    COMMERCIAL_SAFE_RIGS,
    MotionSourceRegistry,
    MotionSourceSpec,
    build_default_hksl_motion_catalog,
    load_capture_protocol,
    validate_capture_protocol,
)

__all__ = [
    "COMMERCIAL_SAFE_RIGS",
    "MotionSourceRegistry",
    "MotionSourceSpec",
    "build_default_hksl_motion_catalog",
    "load_capture_protocol",
    "validate_capture_protocol",
]
