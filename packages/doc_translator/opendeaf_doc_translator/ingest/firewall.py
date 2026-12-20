# SPDX-License-Identifier: Apache-2.0
"""Track C Clean-Room MIT/Apache-2.0 License Firewall for Document Backends.

Blocks AGPL, GPL, and Non-Commercial (NC) ingestion/OCR/layout backends
(e.g., ``mineru``, ``ultralytics``, ``pymupdf``/``fitz``, ``marker``, ``nougat``)
at runtime so Pillar B remains 100% commercial-safe under Apache-2.0 / MIT.
"""

from __future__ import annotations

import sys
from typing import Iterable


class LicensePolicyError(RuntimeError):
    """Raised when a prohibited AGPL/GPL/NC or unapproved backend is requested."""


PROHIBITED_BACKENDS: dict[str, str] = {
    "mineru": "AGPL-3.0 (prohibited under OpenDeaf Track A/C clean-room policy)",
    "magic_pdf": "AGPL-3.0 (MinerU package; prohibited under OpenDeaf clean-room policy)",
    "ultralytics": "AGPL-3.0 / commercial license required (prohibited)",
    "pymupdf": "AGPL-3.0 / Artifex commercial license (prohibited)",
    "fitz": "AGPL-3.0 (PyMuPDF module alias; prohibited)",
    "mupdf": "AGPL-3.0 (prohibited)",
    "marker": "GPL-3.0 (prohibited)",
    "surya": "GPL-3.0 (prohibited)",
    "nougat": "CC-BY-NC-4.0 weights / non-commercial restriction (prohibited)",
    "smplx": "Non-commercial research license (prohibited)",
    "mano": "Non-commercial research license (prohibited)",
    "wilor": "Non-commercial MANO dependency (prohibited)",
}

ALLOWED_BACKENDS: dict[str, str] = {
    "auto": "Clean-room permissive auto-selector (Docling MIT -> pypdf BSD -> stdlib)",
    "docling": "MIT",
    "docling_dom": "MIT/Apache-2.0",
    "docling_dom_adapter": "MIT/Apache-2.0",
    "pypdf": "BSD-3-Clause",
    "pdfplumber": "MIT",
    "pdfminer": "MIT",
    "pdfminer_six": "MIT",
    "stdlib": "PSF-2.0",
    "stdlib_pdf": "PSF-2.0",
    "zipfile_xml": "PSF-2.0",
    "markdown_stdlib": "PSF-2.0",
    "html_stdlib": "PSF-2.0",
    "txt_stdlib": "PSF-2.0",
    "asr_stream": "Apache-2.0",
    "pypdfium2": "Apache-2.0/BSD-3-Clause",
    "tesseract": "Apache-2.0",
    "vlm": "Apache-2.0 HTTP adapter",
    "asr_endpoint": "Apache-2.0 HTTP adapter",
    "faster_whisper": "MIT",
    "whisper": "MIT",
}


def normalize_backend_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(".", "_")


def assert_backend_allowed(backend_name: str, *, allow_unknown: bool = False) -> str:
    """Validate ``backend_name`` against the clean-room MIT/Apache-2.0 license policy.

    Raises :class:`LicensePolicyError` on any prohibited AGPL/GPL/NC backend, or on
    unregistered backends unless ``allow_unknown=True``.
    """
    norm = normalize_backend_name(backend_name)
    if not norm:
        raise LicensePolicyError("Empty backend name is not allowed")

    for prohibited, reason in PROHIBITED_BACKENDS.items():
        if norm == prohibited or norm.startswith(prohibited + "_") or prohibited in norm.split("_"):
            raise LicensePolicyError(
                f"Backend {backend_name!r} is blocked by Track C License Firewall: {reason}"
            )

    if not allow_unknown and norm not in ALLOWED_BACKENDS:
        raise LicensePolicyError(
            f"Backend {backend_name!r} is not in the verified MIT/Apache-2.0/BSD/PSF allowlist: "
            f"{sorted(ALLOWED_BACKENDS)}"
        )

    return norm


def audit_imported_modules(
    module_names: Iterable[str] | None = None,
    *,
    strict: bool = False,
) -> list[str]:
    """Scan ``sys.modules`` (or given module names) for prohibited AGPL/NC packages."""
    names = list(sys.modules.keys()) if module_names is None else list(module_names)
    offending: list[str] = []
    for mod in names:
        top = normalize_backend_name(mod.split(".", 1)[0])
        if top in PROHIBITED_BACKENDS:
            offending.append(mod)
    offending = sorted(set(offending))
    if strict and offending:
        reasons = "; ".join(
            f"{m} ({PROHIBITED_BACKENDS[normalize_backend_name(m.split('.', 1)[0])]})"
            for m in offending
        )
        raise LicensePolicyError(f"Prohibited AGPL/NC modules detected: {reasons}")
    return offending


__all__ = [
    "ALLOWED_BACKENDS",
    "LicensePolicyError",
    "PROHIBITED_BACKENDS",
    "assert_backend_allowed",
    "audit_imported_modules",
    "normalize_backend_name",
]
