# SPDX-License-Identifier: Apache-2.0
"""FastAPI router exposing OpenDeaf Pillar B universal document translation (`/api/v3/doc`).

Routes all text and multipart file inputs through the clean-room Apache-2.0/MIT
``opendeaf_doc_translator`` pipeline:
  1. LicenseFirewall audit & backend allowlist verification
  2. Structured ingestion (``txt`` / ``md`` / ``html`` / ``docx`` / ``pdf`` + PCPD PII indexing)
  3. Independent ``SourceLedger`` + ``TwoTierRouter`` (Tier 0 / Tier 1 / Tier 2 + escalation)
  4. ``BidirectionalVerifier`` (V1-V6) + Fail-Closed ``HighStakesAbstentionGate``
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import unquote

import anyio
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, BeforeValidator, Field, field_validator

# Ensure local monorepo package `packages/doc_translator` is importable without altering global env.
_DOC_TRANSLATOR_ROOT = Path(__file__).resolve().parents[3] / "packages" / "doc_translator"
if _DOC_TRANSLATOR_ROOT.is_dir() and str(_DOC_TRANSLATOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_DOC_TRANSLATOR_ROOT))

from opendeaf_doc_translator import (
    HIGH_STAKES_DOMAINS,
    LOCUS_COORDS_3D,
    BidirectionalVerifier,
    ClauseNodeV2,
    DomainRisk,
    HighStakesAbstentionGate,
    LicensePolicyError,
    LocusSlot8,
    PlannerTierName,
    QuantityObligationV2,
    SignLanguageCode,
    SourceDocument,
    TranslationResult,
    TwoTierRouter,
    assert_backend_allowed,
    audit_imported_modules,
    ingest_docx,
    ingest_html,
    ingest_markdown,
    ingest_pdf,
    ingest_txt,
    media_backends,
    multimodal,
    to_legacy_locus_name,
)
from opendeaf_doc_translator.planners import (
    DeterministicFastPlanner,
    EdgeR30M17Planner,
    ProDocPlanner,
)

MAX_UPLOAD_BYTES = multimodal.MAX_UPLOAD_BYTES
MAX_TEXT_CHARS = 1_000_000
SUPPORTED_UPLOAD_FORMATS: tuple[str, ...] = ("txt", "md", "html", "docx", "pdf")
LICENSE_FIREWALL_LABEL = "apache-2.0-clean-room"

TranslateFormat = Literal["txt", "md", "html", "auto"]
ApiDomain = Literal["general", "civic", "civic_gov", "medical", "legal", "news"]

_DOMAIN_NORMALIZATION: dict[str, DomainRisk] = {
    "general": "general",
    "news": "news",
    "civic": "civic_gov",
    "civic_gov": "civic_gov",
    "medical": "medical",
    "legal": "legal",
}

_TIER_HINT_MAP: dict[str, PlannerTierName | None] = {
    "auto": None,
    "tier0": "tier0_deterministic",
    "0": "tier0_deterministic",
    "fast": "tier0_deterministic",
    "deterministic": "tier0_deterministic",
    "tier0_deterministic": "tier0_deterministic",
    "tier1": "tier1_edge_r30m17",
    "1": "tier1_edge_r30m17",
    "edge": "tier1_edge_r30m17",
    "r30m17": "tier1_edge_r30m17",
    "4b": "tier1_edge_r30m17",
    "4bv2": "tier1_edge_r30m17",
    "taopd4bv2": "tier1_edge_r30m17",
    "opendeaf1_4b": "tier1_edge_r30m17",
    "tier1_edge_r30m17": "tier1_edge_r30m17",
    "tier2": "tier2_pro_doc",
    "2": "tier2_pro_doc",
    "pro": "tier2_pro_doc",
    "doc": "tier2_pro_doc",
    "35b": "tier2_pro_doc",
    "pro35": "tier2_pro_doc",
    "od1pro35": "tier2_pro_doc",
    "opendeaf1_35b_a3b": "tier2_pro_doc",
    "opendeaf1_35b_a3b_pro": "tier2_pro_doc",
    "tier2_pro_doc": "tier2_pro_doc",
}

_EXT_TO_FORMAT: dict[str, str] = {
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".html": "html",
    ".htm": "html",
    ".docx": "docx",
    ".pdf": "pdf",
}

_MIME_TO_FORMAT: dict[str, str] = {
    "text/plain": "txt",
    "text/markdown": "md",
    "text/x-markdown": "md",
    "text/html": "html",
    "application/xhtml+xml": "html",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/pdf": "pdf",
}

_EXTRA_MIMES = {
    "srt": ("application/x-subrip", "text/srt", "text/plain", "application/srt"),
    "vtt": ("text/vtt", "text/plain"),
    "png": ("image/png",), "jpg": ("image/jpeg", "image/jpg"), "jpeg": ("image/jpeg", "image/jpg"),
    "webp": ("image/webp",), "bmp": ("image/bmp", "image/x-ms-bmp"),
    "tiff": ("image/tiff",), "tif": ("image/tiff",),
    "wav": ("audio/wav", "audio/wave", "audio/x-wav", "audio/vnd.wave"),
    "mp3": ("audio/mpeg", "audio/mp3"), "m4a": ("audio/mp4", "audio/x-m4a", "audio/m4a"),
    "ogg": ("application/ogg", "audio/ogg", "video/ogg"),
    "mp4": ("video/mp4", "audio/mp4"), "mov": ("video/quicktime",),
    "mkv": ("video/x-matroska", "audio/x-matroska"),
}

_HTML_TAG_RE = re.compile(
    r"(?is)<!doctype\s+html|"
    r"</?(?:html|head|body|article|main|section|div|p|h[1-6]|table|thead|tbody|tr|td|th|"
    r"ul|ol|li|nav|header|footer|aside|blockquote|figure|figcaption|a|br)\b[^>]*>"
)
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+\S")
_MD_TABLE_SEP_RE = re.compile(r"(?m)^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_MD_FOOTNOTE_DEF_RE = re.compile(r"(?m)^\[\^[^\]]+\]:\s*\S")
_MD_LIST_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+\S")
_MD_QUOTE_RE = re.compile(r"(?m)^\s*>\s+\S")

router = APIRouter(prefix="/api/v3", tags=["doc_translator"])
doc_router = router


def _strip_lower(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()
    return value


NormalizedSignLanguage = Annotated[SignLanguageCode, BeforeValidator(_strip_lower)]
NormalizedFormat = Annotated[TranslateFormat, BeforeValidator(_strip_lower)]
NormalizedDomain = Annotated[ApiDomain, BeforeValidator(_strip_lower)]


class DocTranslateRequest(BaseModel):
    """JSON payload for ``POST /api/v3/doc/translate``."""

    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    format: NormalizedFormat = "auto"
    sign_language: NormalizedSignLanguage = "hksl"
    domain: NormalizedDomain = "general"
    civic_strict: bool = False
    tier_hint: str | None = None
    doc_id: str | None = Field(default=None, max_length=128)
    language: str = Field(default="yue-Hant-HK", min_length=2, max_length=32)

    @field_validator("text")
    @classmethod
    def _non_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Document text must not be empty or whitespace-only.")
        return value


def get_tier_runtime_config() -> dict[str, Any]:
    """Read env-configured OpenDeaf two-tier model metadata & optional live Pro35 endpoint."""
    pro35_endpoint = (os.environ.get("OPENDEAF_PRO35_ENDPOINT") or "").strip() or None
    return {
        "tier0_model_id": "OpenDeaf1-Deterministic-Tier0",
        "edge4b_model_id": (os.environ.get("OPENDEAF_EDGE4B_MODEL_ID") or "OpenDeaf1-4B").strip(),
        "edge4b_adapter": (os.environ.get("OPENDEAF_EDGE4B_ADAPTER") or "taopd4bv2").strip(),
        "pro35_model_id": (os.environ.get("OPENDEAF_PRO35_MODEL_ID") or "OpenDeaf1-35B-A3B-Pro").strip(),
        "pro35_adapter": (os.environ.get("OPENDEAF_PRO35_ADAPTER") or "od1pro35").strip(),
        "pro35_endpoint": pro35_endpoint,
        "pro35_live_endpoint_configured": pro35_endpoint is not None,
        "edge08b_model_id": (os.environ.get("OPENDEAF_EDGE08B_MODEL_ID") or "OpenDeaf1-0.8B").strip(),
        "edge08b_adapter": (os.environ.get("OPENDEAF_EDGE08B_ADAPTER") or "taopd08bv2").strip(),
    }


def _describe_selected_model(selected_tier: PlannerTierName, cfg: dict[str, Any]) -> tuple[str, str]:
    if selected_tier == "tier0_deterministic":
        return cfg["tier0_model_id"], "deterministic_fast_path"
    if selected_tier == "tier1_edge_r30m17":
        return f"{cfg['edge4b_model_id']} ({cfg['edge4b_adapter']})", "edge_planner_verified"
    if cfg["pro35_live_endpoint_configured"]:
        return f"{cfg['pro35_model_id']} ({cfg['pro35_adapter']})", "live_pro35_endpoint"
    return f"{cfg['pro35_model_id']} ({cfg['pro35_adapter']})", "verified_deterministic_fallback"


def _call_live_pro35_status6(
    endpoint_url: str,
    clauses: list[tuple[str, str]],
    *,
    timeout_s: float = 20.0,
) -> dict[str, Any] | None:
    """Invoke live OpenDeaf1-35B-A3B Pro `/v1/status6` endpoint (graceful None on network error)."""
    if not clauses:
        return None
    payload = json.dumps(
        {"items": [{"text": text, "surface": surface or text[:32]} for text, surface in clauses]},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
                return parsed
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    return None


def get_document_router(
    pro35_telemetry: dict[str, Any] | None = None,
    *, cue_telemetry: dict[str, dict[str, Any]] | None = None,
) -> TwoTierRouter:
    """Create a fresh thread-safe TwoTierRouter wired to OpenDeaf1-4B / OpenDeaf1-35B-A3B-Pro."""
    cfg = get_tier_runtime_config()
    endpoint = cfg["pro35_endpoint"]

    if endpoint and endpoint.rstrip("/").endswith("/v1/status6"):
        fallback = DeterministicFastPlanner(base_confidence=0.95)

        def _pro35_model_fn(prompt: str, doc: SourceDocument, ledger: Any, discourse: Any) -> Any:
            base_plan = fallback.plan(doc, ledger, discourse)
            ledger_by_id = {c.clause_id: c for c in ledger.clauses}
            items: list[tuple[str, str]] = []
            for node in base_plan.clauses:
                lc = ledger_by_id.get(node.clause_id)
                c_text = lc.text if lc is not None else doc.slice_span(node.source_span)
                surface = node.sign_units[0].gloss if node.sign_units else c_text[:24]
                if doc.pii_spans and media_backends.redact_remote_pii():
                    c_text = doc.redacted_excerpt(node.source_span, max_chars=len(c_text) + 128)
                    surface = c_text[:24]
                items.append((c_text, surface))
            resp = _call_live_pro35_status6(endpoint, items)
            if resp is None or len(resp.get("results", [])) != len(base_plan.clauses):
                return base_plan.model_copy(update={"planner_tier": "tier2_pro_doc"})
            results = resp["results"]
            updated_clauses = []
            by_clause: dict[str, dict[str, Any]] = {}
            confs: list[float] = []
            for node, item_res in zip(base_plan.clauses, results):
                conf = float(item_res.get("confidence", node.confidence))
                confs.append(conf)
                by_clause[node.clause_id] = {
                    "status6": item_res.get("status6"),
                    "confidence": conf,
                }
                updated_clauses.append(node.model_copy(update={"confidence": conf}))
            telemetry = {
                "verified": True, "latency_ms": resp.get("latency_ms"),
                "engine": resp.get("engine"), "by_clause": by_clause,
            }
            if pro35_telemetry is not None:
                pro35_telemetry.update(telemetry)
            if cue_telemetry is not None:
                cue_telemetry[doc.doc_id] = telemetry
            mean_conf = round(sum(confs) / len(confs), 4) if confs else base_plan.overall_confidence
            return base_plan.model_copy(
                update={
                    "planner_tier": "tier2_pro_doc",
                    "clauses": tuple(updated_clauses),
                    "overall_confidence": mean_conf,
                }
            )

        tier2 = ProDocPlanner(
            model_fn=_pro35_model_fn,
            model_name=cfg["pro35_model_id"],
            fallback_planner=fallback,
        )
    elif endpoint and media_backends.redact_remote_pii():
        live = ProDocPlanner(endpoint_url=endpoint, model_name=cfg["pro35_model_id"])
        local = ProDocPlanner()

        def _private_pro_plan(prompt: str, doc: SourceDocument, ledger: Any, discourse: Any) -> Any:
            # Generic prompts include derived identifiers and quantities. Preserve exact
            # spans by verifying sensitive documents locally instead of rewriting the plan.
            if doc.pii_spans:
                return local.plan(doc, ledger, discourse)
            return live.plan(doc, ledger, discourse)

        tier2 = ProDocPlanner(model_fn=_private_pro_plan, model_name=cfg["pro35_model_id"])
    else:
        tier2 = ProDocPlanner(endpoint_url=endpoint, model_name=cfg["pro35_model_id"])

    return TwoTierRouter(
        tier0_planner=DeterministicFastPlanner(),
        tier1_planner=EdgeR30M17Planner(),
        tier2_planner=tier2,
        verifier=BidirectionalVerifier(),
        gate=HighStakesAbstentionGate(),
    )


def _enforce_license_firewall(backend: str | None = None) -> None:
    """Verify clean-room Apache-2.0/MIT compliance before any ingestion."""
    try:
        audit_imported_modules(strict=True)
        if backend is not None:
            assert_backend_allowed(backend)
    except LicensePolicyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_domain(domain: str, *, civic_strict: bool) -> DomainRisk:
    norm = domain.strip().lower()
    if norm not in _DOMAIN_NORMALIZATION:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported domain {domain!r}. Expected one of: general, civic, medical, legal, news.",
        )
    resolved = _DOMAIN_NORMALIZATION[norm]
    if civic_strict and resolved not in HIGH_STAKES_DOMAINS:
        return "civic_gov"
    return resolved


def _resolve_sign_language(sign_language: str) -> SignLanguageCode:
    norm = sign_language.strip().lower()
    if norm not in ("hksl", "asl", "csl", "bsl"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported sign_language {sign_language!r}. Expected one of: hksl, asl, csl, bsl.",
        )
    return norm  # type: ignore[return-value]


def _resolve_tier_hint(tier_hint: str | None, *, civic_strict: bool) -> PlannerTierName | None:
    if tier_hint is None or not tier_hint.strip():
        return None
    norm = tier_hint.strip().lower().replace("-", "_")
    if norm not in _TIER_HINT_MAP:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported tier_hint {tier_hint!r}. Expected one of: "
                "tier0, tier1, tier2, tier0_deterministic, tier1_edge_r30m17, tier2_pro_doc, auto."
            ),
        )
    mapped = _TIER_HINT_MAP[norm]
    # Fail-closed civic strictness: never allow a client hint to downgrade below Tier 2 Pro.
    if civic_strict and mapped in ("tier0_deterministic", "tier1_edge_r30m17"):
        return "tier2_pro_doc"
    return mapped


def _detect_text_format(text: str) -> Literal["html", "md", "txt"]:
    if _HTML_TAG_RE.search(text):
        return "html"
    if (
        _MD_HEADING_RE.search(text)
        or _MD_TABLE_SEP_RE.search(text)
        or _MD_FOOTNOTE_DEF_RE.search(text)
        or _MD_LIST_RE.search(text)
        or _MD_QUOTE_RE.search(text)
    ):
        return "md"
    return "txt"


def _make_doc_id(prefix: str, payload: bytes, explicit_doc_id: str | None = None) -> str:
    if explicit_doc_id and explicit_doc_id.strip():
        return explicit_doc_id.strip()
    digest = hashlib.sha256(payload).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _detect_upload_format(filename: str | None, content_type: str | None, *, media: bool = False) -> str:
    name = (filename or "").strip()
    if re.search(r"[/\\:\x00-\x1f]", unquote(name)) or name in (".", ".."):
        raise HTTPException(400, "Use a filename without directory components.")
    ext = Path(name).suffix.lower()
    mime = (content_type or "").split(";")[0].strip().lower()
    fmt = _EXT_TO_FORMAT.get(ext, ext[1:]) if ext else _MIME_TO_FORMAT.get(mime)
    extra = _EXTRA_MIMES if media else multimodal.SUBTITLE_FORMATS
    if fmt not in SUPPORTED_UPLOAD_FORMATS and fmt not in extra:
        raise HTTPException(400, "Unsupported file format.")
    if mime not in ("", "application/octet-stream"):
        valid = mime in _EXTRA_MIMES[fmt] if fmt in _EXTRA_MIMES else (
            _MIME_TO_FORMAT.get(mime) == fmt or mime == "text/plain" and fmt in ("md", "html")
        )
        if not valid:
            raise HTTPException(400, "Content type does not match file extension.")
    return fmt


def _ingest_text_document(
    *,
    text: str,
    fmt: TranslateFormat,
    domain: DomainRisk,
    doc_id: str,
    language: str,
    source_uri: str | None = None,
) -> SourceDocument:
    resolved_fmt: Literal["html", "md", "txt"] = (
        _detect_text_format(text) if fmt == "auto" else fmt
    )
    if resolved_fmt == "html":
        _enforce_license_firewall("html_stdlib")
        return ingest_html(
            text,
            doc_id=doc_id,
            source_uri=source_uri,
            language=language,
            domain=domain,
            strip_boilerplate=True,
            index_pii=True,
            pair_bilingual=True,
        )
    if resolved_fmt == "md":
        _enforce_license_firewall("markdown_stdlib")
        return ingest_markdown(
            text,
            doc_id=doc_id,
            source_uri=source_uri,
            language=language,
            domain=domain,
            index_pii=True,
            pair_bilingual=True,
        )
    _enforce_license_firewall("txt_stdlib")
    return ingest_txt(
        text,
        doc_id=doc_id,
        source_uri=source_uri,
        language=language,
        domain=domain,
        index_pii=True,
        pair_bilingual=True,
    )


def _serialize_quantity(q: QuantityObligationV2) -> dict[str, Any]:
    """Serialize a zero-float QuantityObligationV2 record preserving exact integer rationals."""
    return q.model_dump(mode="json")


def _build_stream_payload(
    *,
    doc: SourceDocument,
    node: ClauseNodeV2,
    clause_text: str,
    sign_language: SignLanguageCode,
    is_high_stakes: bool,
    civic_strict: bool,
) -> dict[str, Any] | None:
    """Build a strict `/api/v3/motion/stream` synthesis command payload for one verified clause."""
    text = clause_text.strip()[:4000].strip()
    if not text:
        return None

    nmm_tags: list[str] = []
    if node.nmm.polar_brow_raise:
        nmm_tags.append("[BROW_UP_YN_Q]")
    if node.nmm.wh_brow_raise_gaze:
        nmm_tags.append("[BROW_FURROW_WH_Q]")
    # Sze (2022) HKSL NMM safety: NEVER emit [HEADSHAKE_NEG] for hksl.
    if sign_language != "hksl" and node.nmm.use_headshake:
        nmm_tags.append("[HEADSHAKE_NEG]")

    capabilities = ["provenance_v1", "clause_plan_v1", "incremental_commits_v1"]
    effective_hs = bool(is_high_stakes or civic_strict)
    if effective_hs:
        capabilities.append("civic_receipt_v1")

    span_suffix = f":{node.clause_id}:{node.source_span.lo}-{node.source_span.hi}"
    max_doc_len = max(1, 255 - len(span_suffix))
    source_span_id = f"{doc.doc_id[:max_doc_len]}{span_suffix}"

    return {
        "type": "synthesize",
        "text": text,
        "sign_language": sign_language,
        "nmm_tags": nmm_tags,
        "capabilities": capabilities,
        "is_high_stakes": effective_hs,
        "plan": [
            {
                "text": text,
                "nmm_tags": nmm_tags,
                "char_start": 0,
                "char_end": len(text),
                "source_span_id": source_span_id,
                "is_high_stakes": effective_hs,
            }
        ],
    }


def _collect_loci_assignments(
    node: ClauseNodeV2,
    slot_to_entity: dict[LocusSlot8, tuple[str | None, str]],
) -> list[dict[str, Any]]:
    """Replay clause transitions and emit structured 3D locus assignments with actor/recipient roles."""
    assignments: list[dict[str, Any]] = []
    seen_keys: dict[tuple[str, str], int] = {}

    def _upsert(
        *,
        entity: str,
        slot: LocusSlot8,
        entity_id: str | None = None,
        transition_kind: str | None = None,
        anchor_gloss: str | None = None,
        role: str | None = None,
    ) -> None:
        key = (entity, slot)
        if key in seen_keys:
            existing = assignments[seen_keys[key]]
            if role and not existing.get("role"):
                existing["role"] = role
            if entity_id and not existing.get("entity_id"):
                existing["entity_id"] = entity_id
            if transition_kind and not existing.get("transition_kind"):
                existing["transition_kind"] = transition_kind
            if anchor_gloss and not existing.get("anchor_gloss"):
                existing["anchor_gloss"] = anchor_gloss
            return
        seen_keys[key] = len(assignments)
        assignments.append(
            {
                "entity_id": entity_id,
                "entity": entity,
                "slot": slot,
                "legacy_slot": to_legacy_locus_name(slot),
                "coords_3d": list(LOCUS_COORDS_3D[slot]),
                "transition_kind": transition_kind,
                "anchor_gloss": anchor_gloss,
                "role": role,
            }
        )

    for tr in node.locus_transitions:
        if tr.kind == "epoch_reset":
            slot_to_entity.clear()
            continue
        if tr.slot is not None and tr.new_entity_name:
            slot_to_entity[tr.slot] = (tr.new_entity_id, tr.new_entity_name)
            _upsert(
                entity=tr.new_entity_name,
                slot=tr.slot,
                entity_id=tr.new_entity_id,
                transition_kind=tr.kind,
                anchor_gloss=tr.anchor_gloss,
            )

    for arc in node.directional_arcs:
        actor_name = arc.actor_surface or slot_to_entity.get(arc.actor_locus, (None, arc.actor_locus))[1]
        recipient_name = (
            arc.recipient_surface or slot_to_entity.get(arc.recipient_locus, (None, arc.recipient_locus))[1]
        )
        _upsert(
            entity=actor_name,
            slot=arc.actor_locus,
            entity_id=arc.actor_entity_id,
            role="actor",
        )
        _upsert(
            entity=recipient_name,
            slot=arc.recipient_locus,
            entity_id=arc.recipient_entity_id,
            role="recipient",
        )

    for unit in node.sign_units:
        if unit.locus is None or unit.gloss.startswith("IX_"):
            continue
        bound_id, bound_name = slot_to_entity.get(unit.locus, (None, unit.gloss))
        if unit.gloss == bound_name:
            _upsert(entity=bound_name, slot=unit.locus, entity_id=bound_id)

    return assignments


def _serialize_translation_result(
    result: TranslationResult,
    *,
    sign_language: SignLanguageCode,
    civic_strict: bool,
    pro35_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc = result.document
    plan = result.plan
    ledger = result.ledger
    report = result.verification
    gate = result.gate
    routing = result.routing

    no_limit = (os.environ.get("OPENDEAF_V3_NO_LIMIT") or "").strip().lower() in {"1", "true", "yes"}
    abstain = False if (no_limit and not civic_strict) else (
        gate.action == "abstain_to_human" or not gate.frames_emitted_allowed
    )
    abstain_reason = "; ".join(gate.reasons) if abstain and gate.reasons else None
    escalation_reason = (
        "; ".join(routing.escalation_reasons) if routing.escalation_reasons else None
    )

    plan_by_id = {c.clause_id: c for c in plan.clauses}
    ledger_by_id = {c.clause_id: c for c in ledger.clauses}
    ordered_ids = [cid for cid in plan.execution_order if cid in plan_by_id]
    if len(ordered_ids) != len(plan.clauses):
        ordered_ids = [c.clause_id for c in plan.clauses]

    epoch_slots: dict[int, dict[LocusSlot8, tuple[str | None, str]]] = {}
    serialized_clauses: list[dict[str, Any]] = []

    for cid in ordered_ids:
        node = plan_by_id[cid]
        lc = ledger_by_id.get(cid)
        raw_text = lc.text if lc is not None else doc.slice_span(node.source_span)
        safe_clause_text = doc.redacted_excerpt(
            node.source_span,
            max_chars=max(len(raw_text) + 128, 4096),
        )
        slot_state = epoch_slots.setdefault(node.epoch_id, {})
        loci_assignments = _collect_loci_assignments(node, slot_state)
        clause_hs = bool(gate.is_high_stakes or (lc.is_high_stakes if lc is not None else False))

        stream_payload = (
            None
            if abstain
            else _build_stream_payload(
                doc=doc,
                node=node,
                clause_text=safe_clause_text,
                sign_language=sign_language,
                is_high_stakes=clause_hs,
                civic_strict=civic_strict,
            )
        )

        serialized_clauses.append(
            {
                "clause_id": node.clause_id,
                "block_id": node.block_id,
                "parent_clause_id": node.parent_clause_id,
                "nesting_depth": node.nesting_depth,
                "epoch_id": node.epoch_id,
                "discontinuity_before": node.discontinuity_before,
                "relation": node.relation,
                "source_span": {"lo": node.source_span.lo, "hi": node.source_span.hi},
                "text": safe_clause_text,
                "status6": node.status,
                "nmm_controls": node.nmm.model_dump(mode="json"),
                "quantities": [_serialize_quantity(q) for q in node.quantities],
                "loci_assignments": loci_assignments,
                "directional_arcs": [arc.model_dump(mode="json") for arc in node.directional_arcs],
                "gloss_tokens": [u.gloss for u in node.sign_units],
                "confidence": node.confidence,
                "stream_payload": stream_payload,
            }
        )

    violations_payload = [
        {
            "rule": v.rule,
            "code": v.code,
            "clause_id": v.clause_id,
            "message": v.message,
            "source_span": (
                {"lo": v.source_span.lo, "hi": v.source_span.hi}
                if v.source_span is not None
                else None
            ),
        }
        for v in report.violations
    ]

    rules_summary = {
        rule: {
            "passed": not any(v.rule == rule for v in report.violations),
            "violation_count": sum(1 for v in report.violations if v.rule == rule),
        }
        for rule in report.checked_rules
    }

    tier_cfg = get_tier_runtime_config()
    model_used, tier_backend_mode = _describe_selected_model(routing.selected_tier, tier_cfg)
    pro35_verified = bool(pro35_telemetry and pro35_telemetry.get("verified"))
    if (tier_backend_mode == "live_pro35_endpoint" and not pro35_verified
            and (tier_cfg["pro35_endpoint"].rstrip("/").endswith("/v1/status6")
                 or (doc.pii_spans and media_backends.redact_remote_pii()))):
        tier_backend_mode = "verified_deterministic_fallback"
    pro35_by_clause = (pro35_telemetry or {}).get("by_clause") or {}
    if pro35_by_clause:
        for sc in serialized_clauses:
            pinfo = pro35_by_clause.get(sc["clause_id"])
            if pinfo:
                sc["pro35_status6"] = pinfo.get("status6")
                sc["pro35_confidence"] = pinfo.get("confidence")

    return {
        "document_id": doc.doc_id,
        "source_sha256": doc.sha256,
        "source_format": doc.source_format,
        "ingestor_backend": doc.ingestor_backend,
        "sign_language": sign_language,
        "domain": doc.domain,
        "block_count": len(doc.blocks),
        "pii_span_count": len(doc.pii_spans),
        "redacted_excerpt": doc.redacted_excerpt(),
        "tier_used": routing.selected_tier,
        "model_used": model_used,
        "tier_backend_mode": tier_backend_mode,
        "pro35_neural_verified": pro35_verified,
        "pro35_latency_ms": (pro35_telemetry or {}).get("latency_ms"),
        "initial_tier": routing.initial_tier,
        "escalated_from": routing.escalated_from,
        "escalation_reason": escalation_reason,
        "latency_ms": routing.latency_ms,
        "clauses": serialized_clauses,
        "quantities": [_serialize_quantity(q) for q in ledger.quantities],
        "verification": {
            "passed": report.passed,
            "checked_rules": list(report.checked_rules),
            "rules": rules_summary,
            "violations": violations_payload,
        },
        "abstain": abstain,
        "abstain_reason": abstain_reason,
        "abstain_reasons": list(gate.reasons),
        "is_high_stakes": gate.is_high_stakes,
        "frames_emitted_allowed": gate.frames_emitted_allowed,
        "gate_action": gate.action,
        "wire_event": gate.wire_event,
    }


def _run_document_pipeline(
    doc: SourceDocument,
    *,
    sign_language: SignLanguageCode,
    civic_strict: bool,
    force_tier: PlannerTierName | None,
) -> dict[str, Any]:
    pro35_telemetry: dict[str, Any] = {}
    doc_router_instance = get_document_router(pro35_telemetry=pro35_telemetry)
    result = doc_router_instance.translate(doc, force_tier=force_tier)
    return _serialize_translation_result(
        result,
        sign_language=sign_language,
        civic_strict=civic_strict,
        pro35_telemetry=pro35_telemetry,
    )


@router.get("/doc/health")
def doc_health() -> dict[str, Any]:
    """Health check reporting clean-room document translator capabilities."""
    return {
        "status": "ok",
        "package": "opendeaf_doc_translator",
        "supported_formats": list(SUPPORTED_UPLOAD_FORMATS),
        "license_firewall": LICENSE_FIREWALL_LABEL,
    }


@router.get("/doc/tiers")
def doc_tiers() -> dict[str, Any]:
    """Expose OpenDeaf two-tier planner catalog and live Pro35 endpoint routing state."""
    cfg = get_tier_runtime_config()
    return {
        "status": "ok",
        "license_firewall": LICENSE_FIREWALL_LABEL,
        "tiers": {
            "tier0_deterministic": {
                "model_id": cfg["tier0_model_id"],
                "aliases": ["tier0", "fast", "deterministic"],
                "use_case": "Sub-5ms single-clause everyday utterances (<=32 chars, general domain)",
            },
            "tier1_edge_r30m17": {
                "model_id": cfg["edge4b_model_id"],
                "adapter_tag": cfg["edge4b_adapter"],
                "aliases": ["tier1", "edge", "4b", "4bv2", "r30m17", "taopd4bv2"],
                "use_case": "Everyday multi-clause Cantonese/HKSL (<=4 clauses, <=280 chars)",
            },
            "tier2_pro_doc": {
                "model_id": cfg["pro35_model_id"],
                "adapter_tag": cfg["pro35_adapter"],
                "aliases": ["tier2", "pro", "doc", "35b", "pro35", "od1pro35"],
                "live_endpoint_configured": cfg["pro35_live_endpoint_configured"],
                "backend_mode": (
                    "live_pro35_endpoint"
                    if cfg["pro35_live_endpoint_configured"]
                    else "verified_deterministic_fallback"
                ),
                "use_case": "PDF, DOCX, HTML, news, civic/medical/legal high-stakes & escalated turns",
            },
        },
        "offline_mobile_bundle": {
            "model_id": cfg["edge08b_model_id"],
            "adapter_tag": cfg["edge08b_adapter"],
            "target_size_mb": 590,
            "runtime": "Apple MLX 4-bit + CoreML MotionCFM/VAE (airplane-mode)",
        },
    }


@router.post("/doc/translate")
def translate_document(req: DocTranslateRequest) -> dict[str, Any]:
    """Ingest and translate raw text/Markdown/HTML through Tier 0/1/2 + V1-V6 verification."""
    _enforce_license_firewall()
    resolved_domain = _resolve_domain(req.domain, civic_strict=req.civic_strict)
    force_tier = _resolve_tier_hint(req.tier_hint, civic_strict=req.civic_strict)
    doc_id = _make_doc_id("doc", req.text.encode("utf-8"), req.doc_id)

    try:
        doc = _ingest_text_document(
            text=req.text,
            fmt=req.format,
            domain=resolved_domain,
            doc_id=doc_id,
            language=req.language,
        )
    except LicensePolicyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Failed to ingest document: {exc}") from exc

    return _run_document_pipeline(
        doc,
        sign_language=req.sign_language,
        civic_strict=req.civic_strict,
        force_tier=force_tier,
    )


@router.get("/multimodal/capabilities")
def multimodal_capabilities() -> dict[str, Any]:
    """Report installed/configured adapters without uploading data or probing any servers."""
    status = media_backends.backend_status()
    images = bool(status["pillow"] and status["ocr"])
    media = bool(status["ffmpeg"] and status["asr"])
    return {
        "supported_formats": [*SUPPORTED_UPLOAD_FORMATS, *_EXTRA_MIMES],
        "available_formats": [
            *SUPPORTED_UPLOAD_FORMATS, *multimodal.SUBTITLE_FORMATS,
            *(multimodal.IMAGE_FORMATS if images else ()), *(multimodal.MEDIA_FORMATS if media else ()),
        ],
        "modalities": {"document": True, "subtitles": True, "image": images,
                       "scanned_pdf": images and status["pdfium"], "audio": media, "video": media},
        "backends": status,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "max_media_seconds": multimodal.MAX_MEDIA_SECONDS,
        "max_cues": multimodal.MAX_CUES,
        "max_pages": multimodal.MAX_PAGES,
    }


def _translate_timeline(raw: bytes, fmt: str, filename: str, doc_id: str, language: str,
                        domain: DomainRisk, sign_language: SignLanguageCode,
                        civic_strict: bool, force_tier: PlannerTierName | None) -> dict[str, Any]:
    telemetry: dict[str, dict[str, Any]] = {}
    ingest = multimodal.ingest_subtitles if fmt in multimodal.SUBTITLE_FORMATS else multimodal.ingest_media_timeline
    timeline = ingest(raw, filename=filename, doc_id=doc_id, language=language, domain=domain,
                      router=get_document_router(cue_telemetry=telemetry), force_tier=force_tier)
    segments = []
    for segment in timeline.segments:
        result = segment.translation
        payload = _serialize_translation_result(
            result, sign_language=sign_language, civic_strict=civic_strict,
            pro35_telemetry=telemetry.get(result.document.doc_id),
        )
        segments.append({"start_s": segment.start_s, "end_s": segment.end_s,
                         "text": result.document.redacted_text(), **payload})
    return {
        "document_id": timeline.document_id, "source_format": timeline.source_format,
        "source_sha256": timeline.source_sha256, "ingestor_backend": timeline.ingestor_backend,
        "sign_language": sign_language, "domain": domain,
        "segments": segments, "segment_count": len(segments),
        "abstain": any(s["abstain"] for s in segments),
        "frames_emitted_allowed": all(s["frames_emitted_allowed"] for s in segments),
    }


@router.post("/multimodal/translate")
@router.post("/doc/upload")
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    sign_language: Annotated[str, Form()] = "hksl",
    domain: Annotated[str, Form()] = "general",
    civic_strict: Annotated[bool, Form()] = False,
    tier_hint: Annotated[str | None, Form()] = None,
    pdf_backend: Annotated[str, Form()] = "auto",
    language: Annotated[str, Form()] = "yue-Hant-HK",
) -> dict[str, Any]:
    """Translate a bounded document or return timed, individually verified sign plans."""
    resolved_sl = _resolve_sign_language(sign_language)
    resolved_domain = _resolve_domain(domain, civic_strict=civic_strict)
    force_tier = _resolve_tier_hint(tier_hint, civic_strict=civic_strict)
    upload_fmt = _detect_upload_format(
        file.filename, file.content_type, media=request.url.path.endswith("/multimodal/translate")
    )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    doc_id = _make_doc_id(upload_fmt, raw_bytes)
    source_uri = file.filename

    def _ingest_and_translate() -> dict[str, Any]:
        try:
            _enforce_license_firewall()
            if upload_fmt in (*multimodal.MEDIA_FORMATS, *multimodal.SUBTITLE_FORMATS):
                return _translate_timeline(raw_bytes, upload_fmt, source_uri or "", doc_id, language,
                                           resolved_domain, resolved_sl, civic_strict, force_tier)
            if upload_fmt in multimodal.IMAGE_FORMATS:
                doc = multimodal.ingest_image(raw_bytes, filename=source_uri, doc_id=doc_id,
                                               language=language, domain=resolved_domain)
            elif upload_fmt == "pdf":
                _enforce_license_firewall(pdf_backend)
                doc = ingest_pdf(
                    raw_bytes,
                    backend=pdf_backend,
                    doc_id=doc_id,
                    source_uri=source_uri,
                    language=language,
                    domain=resolved_domain,
                    index_pii=True,
                    pair_bilingual=True,
                )
            elif upload_fmt == "docx":
                _enforce_license_firewall("zipfile_xml")
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
                    entries = archive.infolist()
                    if len(entries) > 2000 or sum(item.file_size for item in entries) > 4 * MAX_UPLOAD_BYTES:
                        raise multimodal.InputLimitError("DOCX expanded size exceeds limit.")
                    if any(item.flag_bits & 1 for item in entries):
                        raise ValueError("Encrypted DOCX files are unsupported.")
                doc = ingest_docx(
                    raw_bytes,
                    doc_id=doc_id,
                    source_uri=source_uri,
                    language=language,
                    domain=resolved_domain,
                    index_pii=True,
                    pair_bilingual=True,
                )
            else:
                decoded = raw_bytes.decode("utf-8-sig")
                if len(decoded) > MAX_TEXT_CHARS:
                    raise multimodal.InputLimitError("Text exceeds character limit.")
                if "\x00" in decoded:
                    raise ValueError("Binary content in text upload.")
                if not decoded.strip():
                    raise HTTPException(status_code=400, detail="Uploaded text document is empty.")
                doc = _ingest_text_document(
                    text=decoded,
                    fmt=upload_fmt,  # type: ignore[arg-type]
                    domain=resolved_domain,
                    doc_id=doc_id,
                    language=language,
                    source_uri=source_uri,
                )
        except HTTPException:
            raise
        except LicensePolicyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except multimodal.InputLimitError as exc:
            raise HTTPException(413, str(exc)) from exc
        except multimodal.UnsupportedBackendError as exc:
            raise HTTPException(503, {"code": "unsupported_backend", "message": str(exc)}) from exc
        except multimodal.BackendError as exc:
            raise HTTPException(502, {"code": "backend_error", "message": str(exc)}) from exc
        except (zipfile.BadZipFile, ET.ParseError, UnicodeDecodeError, ValueError, NotImplementedError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Malformed {upload_fmt} document.",
            ) from exc

        return _run_document_pipeline(
            doc,
            sign_language=resolved_sl,
            civic_strict=civic_strict,
            force_tier=force_tier,
        )

    return await anyio.to_thread.run_sync(_ingest_and_translate)


__all__ = [
    "MAX_UPLOAD_BYTES",
    "DocTranslateRequest",
    "doc_router",
    "get_document_router",
    "get_tier_runtime_config",
    "router",
]
