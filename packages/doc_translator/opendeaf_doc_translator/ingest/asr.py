# SPDX-License-Identifier: Apache-2.0
"""Append-only Live ASR SourceDocument builder with monotonic [lo, hi) spans & N-best."""

from __future__ import annotations

from typing import Sequence

from ..source_doc import AsrMeta, CodePointSpan, DomainRisk, SourceBlock, SourceDocument
from .firewall import assert_backend_allowed
from .pii import attach_pii_index


class LiveAsrDocumentBuilder:
    """Append-only builder guaranteeing immutable prefix offsets across live ASR turns.

    Every previously emitted turn keeps its exact ``[lo, hi)`` code-point span across
    all subsequent ``snapshot()`` calls.
    """

    def __init__(
        self,
        *,
        doc_id: str,
        language: str = "yue-Hant-HK",
        domain: DomainRisk = "general",
        separator: str = "\n",
        index_pii: bool = True,
    ) -> None:
        assert_backend_allowed("asr_stream")
        if not doc_id.strip():
            raise ValueError("doc_id must be non-empty")
        self._doc_id = doc_id
        self._language = language
        self._domain: DomainRisk = domain
        self._separator = separator
        self._index_pii = index_pii
        self._chunks: list[str] = []
        self._blocks: list[SourceBlock] = []
        self._cursor: int = 0
        self._last_start_ms: int = -1
        self._turn_counter: int = 0

    @property
    def current_length(self) -> int:
        return self._cursor

    @property
    def turn_count(self) -> int:
        return self._turn_counter

    def append_turn(
        self,
        text: str,
        *,
        start_ms: int,
        end_ms: int,
        speaker_id: str | None = None,
        turn_id: str | None = None,
        is_final: bool = True,
        confidence: float = 1.0,
        nbest: Sequence[tuple[str, float]] = (),
        language: str | None = None,
    ) -> SourceBlock:
        """Append one ASR turn, enforcing monotonic timestamps and strictly monotonic [lo, hi) spans."""
        clean = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not clean:
            raise ValueError("ASR turn text must be non-empty")
        if start_ms < 0 or end_ms < start_ms:
            raise ValueError(f"Invalid ASR timestamps: start_ms={start_ms}, end_ms={end_ms}")
        if start_ms < self._last_start_ms:
            raise ValueError(
                f"ASR turn start_ms ({start_ms}) regressed behind previous start_ms ({self._last_start_ms})"
            )

        if self._blocks:
            self._chunks.append(self._separator)
            self._cursor += len(self._separator)

        lo = self._cursor
        hi = lo + len(clean)
        self._chunks.append(clean)
        self._cursor = hi
        self._last_start_ms = start_ms
        self._turn_counter += 1

        resolved_turn_id = turn_id or f"turn_{self._turn_counter}"
        norm_nbest = tuple((hyp.strip(), float(score)) for hyp, score in nbest if hyp.strip())

        block = SourceBlock(
            block_id=f"asr_{self._turn_counter}",
            kind="asr_turn",
            span=CodePointSpan(lo=lo, hi=hi),
            text=clean,
            language=language or self._language,
            page=None,
            bbox=None,
            asr_meta=AsrMeta(
                turn_id=resolved_turn_id,
                speaker_id=speaker_id,
                start_ms=start_ms,
                end_ms=end_ms,
                is_final=is_final,
                confidence=confidence,
                nbest=norm_nbest,
            ),
        )
        self._blocks.append(block)
        return block

    def snapshot(self) -> SourceDocument:
        """Return an immutable ``SourceDocument`` snapshot of all appended turns so far."""
        canonical_text = "".join(self._chunks)
        doc = SourceDocument.create(
            doc_id=self._doc_id,
            source_format="asr",
            canonical_text=canonical_text,
            blocks=self._blocks,
            language=self._language,
            domain=self._domain,
            ingestor_backend="asr_stream",
        )
        return attach_pii_index(doc) if self._index_pii else doc


__all__ = ["LiveAsrDocumentBuilder"]
