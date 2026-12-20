# SPDX-License-Identifier: Apache-2.0
"""Immutable SourceDocument v2 models with Unicode code-point span invariants.

All text spans use strictly half-open ``[lo, hi)`` Unicode code-point offsets into
``SourceDocument.canonical_text``. PII indexing is strictly non-destructive:
``canonical_text`` and its ``sha256`` are NEVER mutated; redaction is applied only
on derived excerpts via ``redacted_excerpt()`` / ``redacted_text()``.
"""

from __future__ import annotations

import hashlib
import math
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "opendeaf.source_doc.v2"

BlockKind = Literal[
    "heading",
    "paragraph",
    "list_item",
    "table",
    "footnote",
    "quote_block",
    "caption",
    "asr_turn",
]
SourceFormat = Literal["pdf", "docx", "markdown", "html", "txt", "asr", "image"]
PiiCategory = Literal["hkid", "hk_phone", "bank_account", "email"]
DomainRisk = Literal["general", "news", "civic_gov", "medical", "legal"]


class CodePointSpan(BaseModel):
    """Half-open ``[lo, hi)`` Unicode code-point span into immutable ``canonical_text``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lo: int = Field(..., ge=0)
    hi: int = Field(..., gt=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "CodePointSpan":
        if self.lo >= self.hi:
            raise ValueError(f"CodePointSpan requires 0 <= lo < hi, got [{self.lo}, {self.hi})")
        return self

    @property
    def length(self) -> int:
        return self.hi - self.lo

    def slice(self, text: str) -> str:
        if self.hi > len(text):
            raise IndexError(f"Span [{self.lo}, {self.hi}) exceeds text length {len(text)}")
        return text[self.lo : self.hi]

    def overlaps(self, other: "CodePointSpan") -> bool:
        return max(self.lo, other.lo) < min(self.hi, other.hi)

    def contains(self, other: "CodePointSpan") -> bool:
        return self.lo <= other.lo and other.hi <= self.hi


class BBox(BaseModel):
    """Real physical layout bounding box on a 1-indexed page. Never fabricated."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x0: float
    y0: float
    x1: float
    y1: float
    page: int = Field(..., ge=1)
    coord_origin: Literal["TOPLEFT", "BOTTOMLEFT"] = "TOPLEFT"

    @model_validator(mode="after")
    def _validate_geometry(self) -> "BBox":
        coords = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(c) for c in coords):
            raise ValueError(f"BBox coordinates must be finite, got {coords}")
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(
                f"BBox requires x1 >= x0 and y1 >= y0, got ({self.x0}, {self.y0}, {self.x1}, {self.y1})"
            )
        if self.x0 == 0.0 and self.y0 == 0.0 and self.x1 == 0.0 and self.y1 == 0.0:
            raise ValueError("Zero-area origin bbox (0,0,0,0) is rejected; omit bbox (None) when unavailable")
        return self


class TableCell(BaseModel):
    """Structured table cell preserving grid span, headers, and footnote links."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row: int = Field(..., ge=0)
    col: int = Field(..., ge=0)
    rowspan: int = Field(default=1, ge=1)
    colspan: int = Field(default=1, ge=1)
    is_header: bool = False
    headers: tuple[str, ...] = ()
    footnote_ids: tuple[str, ...] = ()
    span: CodePointSpan
    text: str
    bbox: BBox | None = None


class AsrMeta(BaseModel):
    """Provenance and N-best alternatives for a live ASR turn block."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_id: str = Field(..., min_length=1)
    speaker_id: str | None = None
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., ge=0)
    is_final: bool = True
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    nbest: tuple[tuple[str, float], ...] = ()

    @model_validator(mode="after")
    def _validate_asr(self) -> "AsrMeta":
        if self.end_ms < self.start_ms:
            raise ValueError(f"AsrMeta end_ms ({self.end_ms}) < start_ms ({self.start_ms})")
        for hyp, score in self.nbest:
            if not math.isfinite(score) or score < 0.0 or score > 1.0:
                raise ValueError(f"Invalid N-best score {score!r} for hypothesis {hyp!r}")
        return self


class SourceBlock(BaseModel):
    """One structural unit of a SourceDocument anchored to canonical_text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    block_id: str = Field(..., min_length=1)
    kind: BlockKind
    span: CodePointSpan
    text: str
    language: str = "und"
    page: int | None = Field(default=None, ge=1)
    bbox: BBox | None = None
    heading_level: int | None = Field(default=None, ge=1, le=6)
    bilingual_pair_block_id: str | None = None
    footnote_id: str | None = None
    footnote_refs: tuple[str, ...] = ()
    cells: tuple[TableCell, ...] = ()
    asr_meta: AsrMeta | None = None

    @model_validator(mode="after")
    def _validate_block(self) -> "SourceBlock":
        if self.kind == "heading" and self.heading_level is None:
            raise ValueError("Heading block requires heading_level in 1..6")
        if self.kind != "heading" and self.heading_level is not None:
            raise ValueError(f"Non-heading block {self.kind!r} must not set heading_level")
        if self.kind == "table" and not self.cells:
            raise ValueError("Table block must include at least one TableCell")
        if self.kind != "table" and self.cells:
            raise ValueError(f"Non-table block {self.kind!r} must not contain cells")
        if self.kind == "asr_turn" and self.asr_meta is None:
            raise ValueError("asr_turn block requires asr_meta")
        if self.bbox is not None and self.page is not None and self.bbox.page != self.page:
            raise ValueError(f"Block page ({self.page}) mismatches bbox.page ({self.bbox.page})")
        if self.bilingual_pair_block_id is not None and self.bilingual_pair_block_id == self.block_id:
            raise ValueError("bilingual_pair_block_id cannot reference itself")
        return self


class PiiSpan(BaseModel):
    """Non-destructive PCPD PII index entry referencing canonical_text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: PiiCategory
    span: CodePointSpan
    placeholder: str = Field(..., min_length=1)
    redacted_sha256: str = Field(..., min_length=64, max_length=64)


class SourceDocument(BaseModel):
    """Canonical immutable Pillar B document container (`opendeaf.source_doc.v2`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["opendeaf.source_doc.v2"] = SCHEMA_VERSION
    doc_id: str = Field(..., min_length=1)
    source_format: SourceFormat
    source_uri: str | None = None
    language: str = "yue-Hant-HK"
    domain: DomainRisk = "general"
    canonical_text: str
    sha256: str = Field(..., min_length=64, max_length=64)
    blocks: tuple[SourceBlock, ...] = ()
    pii_spans: tuple[PiiSpan, ...] = ()
    ingestor_backend: str = "stdlib"

    @staticmethod
    def compute_sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def create(
        cls,
        *,
        doc_id: str,
        source_format: SourceFormat,
        canonical_text: str,
        blocks: Sequence[SourceBlock],
        pii_spans: Sequence[PiiSpan] = (),
        source_uri: str | None = None,
        language: str = "yue-Hant-HK",
        domain: DomainRisk = "general",
        ingestor_backend: str = "stdlib",
    ) -> "SourceDocument":
        return cls(
            doc_id=doc_id,
            source_format=source_format,
            source_uri=source_uri,
            language=language,
            domain=domain,
            canonical_text=canonical_text,
            sha256=cls.compute_sha256(canonical_text),
            blocks=tuple(blocks),
            pii_spans=tuple(pii_spans),
            ingestor_backend=ingestor_backend,
        )

    @model_validator(mode="after")
    def _validate_document(self) -> "SourceDocument":
        expected_hash = self.compute_sha256(self.canonical_text)
        if self.sha256 != expected_hash:
            raise ValueError(
                f"SourceDocument sha256 mismatch: expected {expected_hash}, got {self.sha256}"
            )

        text_len = len(self.canonical_text)
        seen_ids: set[str] = set()
        prev_hi = 0
        for blk in self.blocks:
            if blk.block_id in seen_ids:
                raise ValueError(f"Duplicate block_id: {blk.block_id!r}")
            seen_ids.add(blk.block_id)
            if blk.span.hi > text_len:
                raise ValueError(
                    f"Block {blk.block_id!r} span [{blk.span.lo}, {blk.span.hi}) exceeds canonical_text len {text_len}"
                )
            if self.canonical_text[blk.span.lo : blk.span.hi] != blk.text:
                raise ValueError(
                    f"Block {blk.block_id!r} text mismatch with canonical_text[{blk.span.lo}:{blk.span.hi}]"
                )
            if blk.span.lo < prev_hi:
                raise ValueError(
                    f"Blocks must be non-overlapping and monotonically ordered; "
                    f"block {blk.block_id!r} starts at {blk.span.lo} < previous hi {prev_hi}"
                )
            prev_hi = blk.span.hi

            for cell in blk.cells:
                if not blk.span.contains(cell.span):
                    raise ValueError(
                        f"TableCell ({cell.row},{cell.col}) span {cell.span} outside parent table block {blk.block_id!r}"
                    )
                if self.canonical_text[cell.span.lo : cell.span.hi] != cell.text:
                    raise ValueError(
                        f"TableCell ({cell.row},{cell.col}) text mismatch with canonical_text"
                    )

        for blk in self.blocks:
            if blk.bilingual_pair_block_id is not None and blk.bilingual_pair_block_id not in seen_ids:
                raise ValueError(
                    f"Block {blk.block_id!r} references missing bilingual_pair_block_id {blk.bilingual_pair_block_id!r}"
                )

        prev_pii_hi = 0
        for pii in self.pii_spans:
            if pii.span.hi > text_len:
                raise ValueError(f"PiiSpan {pii.span} exceeds canonical_text len {text_len}")
            if pii.span.lo < prev_pii_hi:
                raise ValueError(f"PiiSpans must be sorted and non-overlapping: {pii.span}")
            prev_pii_hi = pii.span.hi

        return self

    def slice_span(self, span: CodePointSpan) -> str:
        return span.slice(self.canonical_text)

    def block_by_id(self, block_id: str) -> SourceBlock | None:
        for blk in self.blocks:
            if blk.block_id == block_id:
                return blk
        return None

    def with_pii_spans(self, pii_spans: Sequence[PiiSpan]) -> "SourceDocument":
        """Return a new immutable SourceDocument with updated non-destructive pii_spans."""
        return SourceDocument(
            doc_id=self.doc_id,
            source_format=self.source_format,
            source_uri=self.source_uri,
            language=self.language,
            domain=self.domain,
            canonical_text=self.canonical_text,
            sha256=self.sha256,
            blocks=self.blocks,
            pii_spans=tuple(pii_spans),
            ingestor_backend=self.ingestor_backend,
        )

    def redacted_text(self) -> str:
        """Return a derived copy of canonical_text with PII spans masked. Never mutates canonical_text."""
        if not self.pii_spans:
            return self.canonical_text
        parts: list[str] = []
        cursor = 0
        for pii in self.pii_spans:
            if pii.span.lo > cursor:
                parts.append(self.canonical_text[cursor : pii.span.lo])
            parts.append(pii.placeholder)
            cursor = pii.span.hi
        if cursor < len(self.canonical_text):
            parts.append(self.canonical_text[cursor:])
        return "".join(parts)

    def redacted_excerpt(
        self,
        span: CodePointSpan | None = None,
        *,
        max_chars: int = 240,
    ) -> str:
        """Extract a PCPD-safe redacted excerpt for logs/receipts without mutating canonical_text."""
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        lo = 0 if span is None else span.lo
        hi = len(self.canonical_text) if span is None else span.hi
        if hi > len(self.canonical_text):
            raise IndexError(f"Span [{lo}, {hi}) exceeds canonical_text length {len(self.canonical_text)}")

        parts: list[str] = []
        cursor = lo
        for pii in self.pii_spans:
            if pii.span.hi <= lo:
                continue
            if pii.span.lo >= hi:
                break
            ov_lo = max(lo, pii.span.lo)
            ov_hi = min(hi, pii.span.hi)
            if ov_lo > cursor:
                parts.append(self.canonical_text[cursor:ov_lo])
            parts.append(pii.placeholder)
            cursor = ov_hi
        if cursor < hi:
            parts.append(self.canonical_text[cursor:hi])

        excerpt = "".join(parts)
        if len(excerpt) > max_chars:
            if max_chars == 1:
                return "…"
            return excerpt[: max_chars - 1] + "…"
        return excerpt


__all__ = [
    "AsrMeta",
    "BBox",
    "BlockKind",
    "CodePointSpan",
    "DomainRisk",
    "PiiCategory",
    "PiiSpan",
    "SCHEMA_VERSION",
    "SourceBlock",
    "SourceDocument",
    "SourceFormat",
    "TableCell",
]
