# SPDX-License-Identifier: Apache-2.0
"""Non-destructive Hong Kong PCPD PII span indexer.

Detects HKID numbers, Hong Kong personal phone numbers (explicitly excluding public
emergency/civic hotlines such as 999, 1823, 18222), HK bank account numbers, and
email addresses. NEVER mutates ``SourceDocument.canonical_text``; emits sorted
non-overlapping :class:`PiiSpan` entries for use by ``redacted_excerpt()``.
"""

from __future__ import annotations

import hashlib
import re
from typing import Collection

from ..source_doc import CodePointSpan, PiiCategory, PiiSpan, SourceDocument

# Public HK emergency and government civic hotlines that MUST NOT be redacted as PII.
PUBLIC_HK_HOTLINES: frozenset[str] = frozenset({
    "999",
    "112",
    "911",
    "110",
    "119",
    "1823",
    "18222",
    "182182",
    "18288",
    "23820000",
    "23892222",
    "21251111",
    "21251122",
})

_PLACEHOLDERS: dict[PiiCategory, str] = {
    "hkid": "[HKID]",
    "hk_phone": "[HK_PHONE]",
    "bank_account": "[BANK_ACCOUNT]",
    "email": "[EMAIL]",
}

# 1. Email address
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)

# 2. Hong Kong Identity Card (HKID):
#    - Parenthesized check digit: A123456(7), AB123456(A), K987654（0）
#    - Contextual unparenthesized HKID: HKID: A1234567 / 身分證號碼 A123456A
_HKID_PAREN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{1,2}\d{6}[\(（][0-9A][\)）](?![A-Za-z0-9])"
)
_HKID_CONTEXT_RE = re.compile(
    r"(?:HKID|身分證(?:號碼)?|身份證(?:號碼)?|證件編號)\s*[:：#]?\s*([A-Z]{1,2}\d{6}[0-9A])(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# 3. HK Bank account numbers:
#    - Classic HK hyphenated formats: 012-345-6-789012-3, 123-456789-838, 004-123456-001
#    - Contextual unhyphenated account numbers (9-16 digits after 戶口/銀行/帳號/account/a/c)
_BANK_HYPHEN_RE = re.compile(
    r"(?<![\d\-])\d{3}-\d{1,6}-\d{1,6}(?:-\d{1,6}){0,3}(?![\d\-])"
)
_BANK_CONTEXT_RE = re.compile(
    r"(?:銀行戶口|戶口號碼|戶口|帳號|賬號|帳戶|賬戶|bank\s+account|account\s*(?:no\.?|number|#)|a/c)\s*[:：#]?\s*(\d{9,16})(?!\d)",
    re.IGNORECASE,
)

# 4. Hong Kong phone numbers:
#    - Optional +852 / (852) / 852- prefix + 8-digit HK local number starting with 2,3,5,6,7,8,9
#    - Hyphenated/spaced 4+4 (e.g., 9123-4567, 2823 1234) or contextual 8-digit phone
_HK_PHONE_PREFIXED_RE = re.compile(
    r"(?<![\d+])(?:\+852[\s\-]?|\(852\)[\s\-]?|852[\s\-])([2356789]\d{3}[\s\-]?\d{4})(?!\d)"
)
_HK_PHONE_LOCAL_SEP_RE = re.compile(
    r"(?<![\d\-+])([2356789]\d{3}[\s\-]\d{4})(?![\d\-])"
)
_HK_PHONE_CONTEXT_8_RE = re.compile(
    r"(?:電話|手提|手機|聯絡|致電|tel|phone|mobile|whatsapp)\s*[:：]?\s*([2356789]\d{7})(?!\d)",
    re.IGNORECASE,
)

# ISO date guard so YYYY-MM-DD is never treated as bank account
_ISO_DATE_RE = re.compile(r"^(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$")


def _digits_only(raw: str) -> str:
    return "".join(ch for ch in raw if ch.isdigit())


def _is_valid_hk_bank_hyphen(text: str) -> bool:
    if _ISO_DATE_RE.match(text):
        return False
    digits = _digits_only(text)
    return 9 <= len(digits) <= 16


def _is_public_hotline(raw: str, excluded: frozenset[str]) -> bool:
    digits = _digits_only(raw)
    if digits in excluded:
        return True
    if digits.startswith("852") and digits[3:] in excluded:
        return True
    return False


def index_pii_spans(
    text: str,
    *,
    extra_public_hotlines: Collection[str] = (),
) -> tuple[PiiSpan, ...]:
    """Return sorted, non-overlapping :class:`PiiSpan` entries for ``text``."""
    excluded = PUBLIC_HK_HOTLINES | frozenset(_digits_only(h) for h in extra_public_hotlines if _digits_only(h))
    occupied: list[tuple[int, int]] = []
    results: list[PiiSpan] = []

    def overlaps(lo: int, hi: int) -> bool:
        return any(max(lo, s) < min(hi, e) for s, e in occupied)

    def add(category: PiiCategory, lo: int, hi: int) -> None:
        if lo >= hi or overlaps(lo, hi):
            return
        raw = text[lo:hi]
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        occupied.append((lo, hi))
        results.append(
            PiiSpan(
                category=category,
                span=CodePointSpan(lo=lo, hi=hi),
                placeholder=_PLACEHOLDERS[category],
                redacted_sha256=digest,
            )
        )

    # Priority 1: Email
    for m in _EMAIL_RE.finditer(text):
        add("email", m.start(), m.end())

    # Priority 2: HKID
    for m in _HKID_PAREN_RE.finditer(text):
        add("hkid", m.start(), m.end())
    for m in _HKID_CONTEXT_RE.finditer(text):
        add("hkid", m.start(1), m.end(1))

    # Priority 3: Bank account
    for m in _BANK_HYPHEN_RE.finditer(text):
        if _is_valid_hk_bank_hyphen(m.group(0)):
            add("bank_account", m.start(), m.end())
    for m in _BANK_CONTEXT_RE.finditer(text):
        add("bank_account", m.start(1), m.end(1))

    # Priority 4: HK personal phone numbers (excluding public hotlines 999, 1823, 18222, ...)
    for m in _HK_PHONE_PREFIXED_RE.finditer(text):
        if not _is_public_hotline(m.group(0), excluded):
            add("hk_phone", m.start(), m.end())
    for m in _HK_PHONE_LOCAL_SEP_RE.finditer(text):
        # Avoid false positives on currency/amount separators or dates
        lo, hi = m.start(1), m.end(1)
        if lo > 0 and text[lo - 1] in "$€£¥":
            continue
        if not _is_public_hotline(m.group(1), excluded):
            add("hk_phone", lo, hi)
    for m in _HK_PHONE_CONTEXT_8_RE.finditer(text):
        if not _is_public_hotline(m.group(1), excluded):
            add("hk_phone", m.start(1), m.end(1))

    results.sort(key=lambda p: p.span.lo)
    return tuple(results)


def attach_pii_index(
    doc: SourceDocument,
    *,
    extra_public_hotlines: Collection[str] = (),
) -> SourceDocument:
    """Attach non-destructive PCPD PII spans to ``doc`` without changing ``canonical_text``."""
    spans = index_pii_spans(doc.canonical_text, extra_public_hotlines=extra_public_hotlines)
    return doc.with_pii_spans(spans)


__all__ = [
    "PUBLIC_HK_HOTLINES",
    "attach_pii_index",
    "index_pii_spans",
]
