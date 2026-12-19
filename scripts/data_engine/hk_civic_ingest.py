"""HKSAR Civic Open-Data Ingestion, Bilingual RSS/Hansard Parsers & Two-Stage Cantonese Rescue Re-LID.

Provides offline-testable parsers and rate-limited sync/async fetchers (with User-Agent,
exponential retry backoff, and source attribution records) for:
  (a) HKSAR info.gov.hk bilingual EN/ZH RSS XML + press-release boilerplate stripper
  (b) LegCo Open Data Hansard JSON API normalizer (preserving speaker, Q&A turns, timestamps)
  (c) Two-stage Cantonese Rescue Re-LID filter:
      - Stage 1: Lexical HK Cantonese density scorer (rescuing Written Cantonese mislabeled by GlotLID)
      - Stage 2: Character 5-gram MinHash LSH deduplicator for unsegmented CJK text
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import html as _html
from html.parser import HTMLParser
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
from typing import Any, Awaitable, Callable, Iterable, Mapping, Sequence
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np


DEFAULT_USER_AGENT = (
    "OpenDeaf-DataEngine/1.0 (+https://opendeaf.org; clean-room-tier-a-open-data)"
)
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_MERSENNE_61 = (1 << 61) - 1


# ---------------------------------------------------------------------------
# Source Attribution & Rate-Limited Sync/Async Fetcher
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceAttribution:
    """Immutable provenance & licensing attribution attached to every ingested document."""

    source_id: str
    url: str
    license_spdx: str
    tier: str
    attribution_text: str
    fetched_at_utc: str
    status_code: int
    content_sha256: str
    user_agent: str = DEFAULT_USER_AGENT
    etag: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FetchPolicy:
    """Polite rate-limiting and retry backoff policy for civic endpoints."""

    user_agent: str = DEFAULT_USER_AGENT
    min_interval_sec: float = 1.0
    max_retries: int = 3
    backoff_base_sec: float = 0.5
    backoff_factor: float = 2.0
    timeout_sec: float = 15.0


@dataclass(frozen=True)
class FetchResponse:
    """Raw HTTP response returned by a transport implementation."""

    status_code: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class FetchedPayload:
    """Payload paired with its verified SourceAttribution record."""

    body: bytes
    text: str
    attribution: SourceAttribution
    attempts: int


class FetchError(RuntimeError):
    """Raised when a fetch exhausts retries or encounters a non-retryable HTTP error."""

    def __init__(self, message: str, *, status_code: int | None = None, url: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url


SyncTransport = Callable[[str, dict[str, str], float], FetchResponse]
AsyncTransport = Callable[[str, dict[str, str], float], Awaitable[FetchResponse]]


def build_verified_ssl_context() -> ssl.SSLContext:
    """Create a strictly verified TLS SSLContext (using certifi CA bundle when installed).

    TLS certificate and hostname verification are NEVER disabled.
    """
    cafile: str | None = None
    try:
        import certifi

        cafile = certifi.where()
    except ImportError:
        cafile = None

    ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def _is_ssl_cert_verification_error(exc: BaseException) -> bool:
    """Return True if an exception chain contains a TLS certificate verification error."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(8):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLCertVerificationError):
            return True
        if isinstance(cur, ssl.SSLError):
            msg = str(cur).lower()
            if "certificate verify failed" in msg or "unable to get local issuer certificate" in msg:
                return True
        next_exc = getattr(cur, "reason", None)
        if isinstance(next_exc, BaseException):
            cur = next_exc
            continue
        cur = cur.__cause__ or cur.__context__
    return False


def _resolve_verified_curl_binary() -> str | None:
    """Locate a system curl binary (preferring macOS SecureTransport /usr/bin/curl)."""
    if sys.platform == "darwin" and os.access("/usr/bin/curl", os.X_OK):
        return "/usr/bin/curl"
    return shutil.which("curl")


def _parse_curl_final_headers(raw_headers: str) -> dict[str, str]:
    """Parse the final HTTP response header block from `curl --dump-header` output."""
    normalized = raw_headers.replace("\r\n", "\n")
    blocks = [blk.strip() for blk in normalized.split("\n\n") if blk.strip()]
    http_blocks = [blk for blk in blocks if blk.upper().startswith("HTTP/")]
    if not http_blocks:
        return {}
    final_block = http_blocks[-1]
    headers: dict[str, str] = {}
    for line in final_block.splitlines()[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        headers[k.strip().lower()] = v.strip()
    return headers


def _curl_verified_tls_transport(
    url: str, headers: dict[str, str], timeout_sec: float
) -> FetchResponse:
    """Fallback transport using system curl with strict OS-verified TLS (never `-k`/`--insecure`).

    This handles HKSAR / LegCo servers (e.g. `app.legco.gov.hk`) whose TLS handshake omits an
    intermediate Hongkong Post e-Cert CA certificate: macOS SecureTransport performs full
    certificate verification + Authority Information Access (AIA) intermediate chain resolution
    against the OS trust store without weakening TLS security.
    """
    curl_bin = _resolve_verified_curl_binary()
    if not curl_bin:
        raise ssl.SSLError(
            f"Verified TLS fallback unavailable (curl not found) for {url}"
        )

    with tempfile.TemporaryDirectory(prefix="opendeaf_curl_") as tmpdir:
        hdr_path = os.path.join(tmpdir, "headers.txt")
        body_path = os.path.join(tmpdir, "body.bin")
        cmd = [
            curl_bin,
            "-sS",
            "-L",
            "--max-time",
            f"{max(1.0, float(timeout_sec)):.2f}",
            "--dump-header",
            hdr_path,
            "--output",
            body_path,
            "-w",
            "%{http_code}",
        ]
        for k, v in headers.items():
            cmd.extend(["-H", f"{k}: {v}"])
        cmd.extend(["--", url])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_msg = (proc.stderr or "").strip() or f"curl exit code {proc.returncode}"
            if proc.returncode in (35, 51, 58, 60, 77, 83, 90, 91):
                raise ssl.SSLError(f"Verified OS-trust-store TLS failed for {url}: {err_msg}")
            raise urllib.error.URLError(f"curl transport failed for {url}: {err_msg}")

        code_str = (proc.stdout or "").strip()
        try:
            status_code = int(code_str)
        except ValueError as exc:
            raise urllib.error.URLError(
                f"Invalid HTTP status code from curl for {url}: {code_str!r}"
            ) from exc

        raw_hdrs = ""
        if os.path.exists(hdr_path):
            with open(hdr_path, "r", encoding="latin-1", errors="replace") as fh:
                raw_hdrs = fh.read()
        body = b""
        if os.path.exists(body_path):
            with open(body_path, "rb") as fb:
                body = fb.read()

        return FetchResponse(
            status_code=status_code,
            body=body,
            headers=_parse_curl_final_headers(raw_hdrs),
        )


def _default_sync_transport(
    url: str, headers: dict[str, str], timeout_sec: float
) -> FetchResponse:
    req = urllib.request.Request(url, headers=headers, method="GET")
    ssl_ctx = build_verified_ssl_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_ctx) as resp:
            return FetchResponse(
                status_code=int(getattr(resp, "status", 200)),
                body=resp.read(),
                headers={k.lower(): v for k, v in resp.headers.items()},
            )
    except urllib.error.HTTPError as exc:
        body = exc.read() if hasattr(exc, "read") else b""
        hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return FetchResponse(status_code=int(exc.code), body=body, headers=hdrs)
    except (urllib.error.URLError, ssl.SSLError) as exc:
        if url.lower().startswith("https://") and _is_ssl_cert_verification_error(exc):
            return _curl_verified_tls_transport(url, headers, timeout_sec)
        raise


async def _default_async_transport(
    url: str, headers: dict[str, str], timeout_sec: float
) -> FetchResponse:
    try:
        import httpx

        ssl_ctx = build_verified_ssl_context()
        async with httpx.AsyncClient(
            timeout=timeout_sec, follow_redirects=True, verify=ssl_ctx
        ) as client:
            try:
                resp = await client.get(url, headers=headers)
            except Exception as exc:  # noqa: BLE001
                if url.lower().startswith("https://") and _is_ssl_cert_verification_error(exc):
                    return await asyncio.to_thread(
                        _curl_verified_tls_transport, url, headers, timeout_sec
                    )
                raise
            return FetchResponse(
                status_code=int(resp.status_code),
                body=bytes(resp.content),
                headers={k.lower(): v for k, v in resp.headers.items()},
            )
    except ImportError:
        return await asyncio.to_thread(_default_sync_transport, url, headers, timeout_sec)


class RateLimitedFetcher:
    """Polite sync & async HTTP fetcher with User-Agent, rate spacing, retry backoff, and attribution."""

    def __init__(
        self,
        policy: FetchPolicy | None = None,
        *,
        sync_transport: SyncTransport | None = None,
        async_transport: AsyncTransport | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        async_sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.policy = policy or FetchPolicy()
        self._sync_transport = sync_transport or _default_sync_transport
        self._async_transport = async_transport or _default_async_transport
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self._async_sleep = async_sleep_fn or asyncio.sleep
        self._last_request_ts: float | None = None

    def _build_headers(self, extra_headers: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {
            "User-Agent": self.policy.user_agent,
            "Accept": "application/json, application/xml, text/xml;q=0.9, */*;q=0.8",
        }
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def _compute_rate_delay(self) -> float:
        if self._last_request_ts is None or self.policy.min_interval_sec <= 0:
            return 0.0
        elapsed = self._clock() - self._last_request_ts
        return max(0.0, self.policy.min_interval_sec - elapsed)

    def _retry_delay(self, attempt_idx: int, headers: Mapping[str, str] | None = None) -> float:
        if headers:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return max(0.0, float(retry_after))
                except ValueError:
                    pass
        return self.policy.backoff_base_sec * (self.policy.backoff_factor ** attempt_idx)

    def _make_payload(
        self,
        *,
        url: str,
        resp: FetchResponse,
        source_id: str,
        license_spdx: str,
        tier: str,
        attribution_text: str,
        attempts: int,
    ) -> FetchedPayload:
        sha = hashlib.sha256(resp.body).hexdigest()
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        lower_hdrs = {k.lower(): v for k, v in resp.headers.items()}
        attr = SourceAttribution(
            source_id=source_id,
            url=url,
            license_spdx=license_spdx,
            tier=tier,
            attribution_text=attribution_text,
            fetched_at_utc=now_iso,
            status_code=resp.status_code,
            content_sha256=sha,
            user_agent=self.policy.user_agent,
            etag=lower_hdrs.get("etag"),
        )
        return FetchedPayload(
            body=resp.body,
            text=resp.text,
            attribution=attr,
            attempts=attempts,
        )

    def fetch_sync(
        self,
        url: str,
        *,
        source_id: str = "civic_source",
        license_spdx: str = "HKSAR-OPEN-DATA-TERMS",
        tier: str = "A",
        attribution_text: str = "HKSAR Government Open Data",
        extra_headers: Mapping[str, str] | None = None,
    ) -> FetchedPayload:
        """Synchronously fetch a URL with rate limiting and exponential retry backoff."""
        headers = self._build_headers(extra_headers)
        last_error: Exception | None = None
        last_status: int | None = None

        for attempt in range(self.policy.max_retries + 1):
            delay = self._compute_rate_delay()
            if delay > 0:
                self._sleep(delay)
            self._last_request_ts = self._clock()

            try:
                resp = self._sync_transport(url, headers, self.policy.timeout_sec)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.policy.max_retries:
                    self._sleep(self._retry_delay(attempt))
                    continue
                raise FetchError(
                    f"Sync fetch failed for {url} after {attempt + 1} attempts: {exc}",
                    url=url,
                ) from exc

            last_status = resp.status_code
            if 200 <= resp.status_code < 300:
                return self._make_payload(
                    url=url,
                    resp=resp,
                    source_id=source_id,
                    license_spdx=license_spdx,
                    tier=tier,
                    attribution_text=attribution_text,
                    attempts=attempt + 1,
                )

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.policy.max_retries:
                self._sleep(self._retry_delay(attempt, resp.headers))
                continue

            raise FetchError(
                f"HTTP {resp.status_code} fetching {url} after {attempt + 1} attempt(s)",
                status_code=resp.status_code,
                url=url,
            )

        raise FetchError(
            f"Sync fetch exhausted retries for {url} (status={last_status}, err={last_error})",
            status_code=last_status,
            url=url,
        )

    async def fetch_async(
        self,
        url: str,
        *,
        source_id: str = "civic_source",
        license_spdx: str = "HKSAR-OPEN-DATA-TERMS",
        tier: str = "A",
        attribution_text: str = "HKSAR Government Open Data",
        extra_headers: Mapping[str, str] | None = None,
    ) -> FetchedPayload:
        """Asynchronously fetch a URL with rate limiting and exponential retry backoff."""
        headers = self._build_headers(extra_headers)
        last_error: Exception | None = None
        last_status: int | None = None

        for attempt in range(self.policy.max_retries + 1):
            delay = self._compute_rate_delay()
            if delay > 0:
                await self._async_sleep(delay)
            self._last_request_ts = self._clock()

            try:
                resp = await self._async_transport(url, headers, self.policy.timeout_sec)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < self.policy.max_retries:
                    await self._async_sleep(self._retry_delay(attempt))
                    continue
                raise FetchError(
                    f"Async fetch failed for {url} after {attempt + 1} attempts: {exc}",
                    url=url,
                ) from exc

            last_status = resp.status_code
            if 200 <= resp.status_code < 300:
                return self._make_payload(
                    url=url,
                    resp=resp,
                    source_id=source_id,
                    license_spdx=license_spdx,
                    tier=tier,
                    attribution_text=attribution_text,
                    attempts=attempt + 1,
                )

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.policy.max_retries:
                await self._async_sleep(self._retry_delay(attempt, resp.headers))
                continue

            raise FetchError(
                f"HTTP {resp.status_code} fetching {url} after {attempt + 1} attempt(s)",
                status_code=resp.status_code,
                url=url,
            )

        raise FetchError(
            f"Async fetch exhausted retries for {url} (status={last_status}, err={last_error})",
            status_code=last_status,
            url=url,
        )


# ---------------------------------------------------------------------------
# (a) HKSAR info.gov.hk Bilingual EN/ZH RSS XML + Boilerplate Stripper
# ---------------------------------------------------------------------------
_SCRIPT_STYLE_RE = re.compile(
    r"<\s*(script|style|noscript)\b[^>]*>.*?<\s*/\s*\1\s*>", re.IGNORECASE | re.DOTALL
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_BREAK_RE = re.compile(r"<\s*(?:br\s*/?|/p|/div|/li|/tr|/h[1-6])\s*>", re.IGNORECASE)
_HTML_CELL_SEP_RE = re.compile(r"<\s*/(?:td|th)\s*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_RELEASE_ID_RE = re.compile(r"\b(P\d{12,14})\b", re.IGNORECASE)

# Standard HKSAR English & Traditional Chinese press-release boilerplate lines/footers
_EN_HEADER_LINE_RE = re.compile(
    r"^(?:Press Releases?|Government Press Releases?)\s*$", re.IGNORECASE
)
_EN_ENDS_FOOTER_RE = re.compile(
    r"^\s*Ends\s*/\s*(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s*,\s*"
    r"[A-Za-z]+\s+\d{1,2}\s*,\s*\d{4}\s*$",
    re.IGNORECASE,
)
_EN_ISSUED_HKT_RE = re.compile(
    r"^\s*Issued\s+at\s+HKT\s+\d{1,2}:\d{2}(?::\d{2})?\s*$", re.IGNORECASE
)
_ZH_HEADER_LINE_RE = re.compile(r"^(?:新聞公報|政府新聞公報)\s*$")
_ZH_ENDS_LINE_RE = re.compile(r"^\s*完\s*$")
_ZH_DATE_FOOTER_RE = re.compile(
    r"^\s*(?:\d{4}|[二二零○〇一三四五六七八九十]{4})年"
    r"(?:\d{1,2}|[一二三四五六七八九十]{1,2})月"
    r"(?:\d{1,2}|[一二三四五六七八九十]{1,3})日"
    r"(?:\s*[（(]星期[一二三四五六日天][）)])?\s*$"
)
_ZH_HKT_FOOTER_RE = re.compile(
    r"^\s*香港時間\s*(?:\d{1,2}|[零○〇一二三四五六七八九十]{1,3})時"
    r"(?:\d{1,2}|[零○〇一二三四五六七八九十]{1,3})分\s*$"
)
_NNNN_OR_RULE_RE = re.compile(r"^\s*(?:NNNN|[\*＊\-—=＝_]{3,})\s*$", re.IGNORECASE)
_TRAILING_INLINE_ENDS_EN_RE = re.compile(
    r"\s+Ends\s*/\s*(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    r"\s*,\s*[A-Za-z]+\s+\d{1,2}\s*,\s*\d{4}"
    r"(?:\s+Issued\s+at\s+HKT\s+\d{1,2}:\d{2}(?::\d{2})?)?"
    r"(?:\s+NNNN)?\s*$",
    re.IGNORECASE,
)
_TRAILING_INLINE_ENDS_ZH_RE = re.compile(
    r"\s*完\s*(?:(?:\d{4}|[二二零○〇一三四五六七八九十]{4})年"
    r"(?:\d{1,2}|[一二三四五六七八九十]{1,2})月"
    r"(?:\d{1,2}|[一二三四五六七八九十]{1,3})日"
    r"(?:\s*[（(]星期[一二三四五六日天][）)])?)?"
    r"(?:\s*香港時間\s*(?:\d{1,2}|[零一二三四五六七八九十]{1,3})時"
    r"(?:\d{1,2}|[零一二三四五六七八九十]{1,3})分)?"
    r"(?:\s*NNNN)?\s*$",
    re.IGNORECASE,
)


def strip_html_markup(raw: str) -> str:
    """Convert HTML snippets inside RSS descriptions into clean multi-line plain text."""
    if not raw:
        return ""
    text = _SCRIPT_STYLE_RE.sub("", raw)
    text = _HTML_COMMENT_RE.sub("", text)
    text = _HTML_CELL_SEP_RE.sub("\t", text)
    text = _HTML_BREAK_RE.sub("\n", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _html.unescape(text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return text


_VOID_HTML_TAGS: frozenset[str] = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)
_BLOCK_HTML_TAGS: frozenset[str] = frozenset(
    {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "hr", "table"}
)
_SKIP_CONTENT_TAGS: frozenset[str] = frozenset({"script", "style", "noscript", "template"})
_CONTENT_BODY_CHROME_CLASSES: frozenset[str] = frozenset(
    {"sharepost2", "btm_btn", "rescontentbacktop", "resheaderrow"}
)


class _IdElementTextExtractor(HTMLParser):
    """Balanced HTML parser that extracts clean text from a specific `<tag id="...">` container."""

    def __init__(self, target_tag: str, target_id: str, *, skip_chrome: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self._target_tag = target_tag.lower()
        self._target_id = target_id.lower()
        self._skip_chrome = skip_chrome
        self.found = False
        self._capturing = False
        self._depth = 0
        self._skip_stack: list[str] = []
        self._chunks: list[str] = []

    def _is_chrome_div(self, tag: str, attr_map: dict[str, str]) -> bool:
        if not self._skip_chrome:
            return False
        style = attr_map.get("style", "").lower().replace(" ", "")
        if "display:none" in style:
            return True
        if tag == "div":
            classes = {c.strip().lower() for c in attr_map.get("class", "").split() if c.strip()}
            if classes & _CONTENT_BODY_CHROME_CLASSES:
                return True
            if attr_map.get("id", "").strip().lower() in {"starbar", "starbarspacing", "includedcontent"}:
                return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if not self._capturing:
            if not self.found and t == self._target_tag and attr_map.get("id", "").strip().lower() == self._target_id:
                self._capturing = True
                self._depth = 1
            return

        if t == self._target_tag and t not in _VOID_HTML_TAGS:
            self._depth += 1

        if self._skip_stack:
            if t not in _VOID_HTML_TAGS:
                self._skip_stack.append(t)
            return

        if t in _SKIP_CONTENT_TAGS or self._is_chrome_div(t, attr_map):
            if t not in _VOID_HTML_TAGS:
                self._skip_stack.append(t)
            return

        if t == "br" or t in _BLOCK_HTML_TAGS:
            self._chunks.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._capturing or self._skip_stack:
            return
        t = tag.lower()
        if t == "br" or t == "hr":
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if not self._capturing:
            return
        t = tag.lower()
        if self._skip_stack:
            if self._skip_stack[-1] == t:
                self._skip_stack.pop()
            elif t in self._skip_stack:
                while self._skip_stack and self._skip_stack[-1] != t:
                    self._skip_stack.pop()
                if self._skip_stack:
                    self._skip_stack.pop()
            if t == self._target_tag:
                self._depth -= 1
                if self._depth <= 0:
                    self._capturing = False
                    self.found = True
            return

        if t == self._target_tag:
            self._depth -= 1
            if self._depth <= 0:
                self._capturing = False
                self.found = True
                return

        if t in ("td", "th"):
            self._chunks.append("\t")
        elif t in _BLOCK_HTML_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._capturing and not self._skip_stack:
            self._chunks.append(data)

    @property
    def text(self) -> str:
        raw = "".join(self._chunks)
        raw = _ZERO_WIDTH_RE.sub("", raw)
        return unicodedata.normalize("NFC", raw).replace("\r\n", "\n").replace("\r", "\n")


def extract_info_gov_press_release_body(html: str, *, lang: str = "en-HK") -> str:
    """Extract and clean the main press release body from an HKSAR `info.gov.hk` HTML page.

    Container priority:
      1. `<span id="pressrelease">...</span>` (standard `info.gov.hk` GIA press release markup)
      2. `<div id="pressrelease">...</div>` (alternate wrapper)
      3. `<div id="contentBody">...</div>` (page content container fallback, excluding share/nav chrome)
      4. Full HTML fallback if none of the known containers exist

    Strips HKSAR headers, Ends/完 footers, HKT timestamps, divider bars, and `NNNN` markers
    via :func:`strip_hksar_press_boilerplate`.
    """
    if not html or not html.strip():
        return ""

    extracted: str | None = None
    extracted_is_html = True
    for tag_name, elem_id, skip_chrome in (
        ("span", "pressrelease", False),
        ("div", "pressrelease", False),
        ("div", "contentBody", True),
    ):
        parser = _IdElementTextExtractor(tag_name, elem_id, skip_chrome=skip_chrome)
        parser.feed(html)
        parser.close()
        if parser.found and parser.text.strip():
            extracted = parser.text
            extracted_is_html = False
            break

    if extracted is None:
        extracted = html
        extracted_is_html = True

    return strip_hksar_press_boilerplate(extracted, lang=lang, is_html=extracted_is_html)


def strip_hksar_press_boilerplate(
    text: str, lang: str | None = None, *, is_html: bool = True
) -> str:
    """Remove standard HKSAR info.gov.hk headers, Ends/date/HKT/NNNN footers, and divider bars."""
    if is_html:
        plain = strip_html_markup(text)
    else:
        plain = _ZERO_WIDTH_RE.sub("", text or "")
        plain = unicodedata.normalize("NFC", plain).replace("\r\n", "\n").replace("\r", "\n")
    # Handle inline single-line trailing HKSAR footers before line-by-line pass.
    plain = _TRAILING_INLINE_ENDS_EN_RE.sub("", plain)
    plain = _TRAILING_INLINE_ENDS_ZH_RE.sub("", plain)

    lines = plain.split("\n")
    cleaned_lines: list[str] = []
    for raw_line in lines:
        line = re.sub(r"[ \t\u00a0]+", " ", raw_line).strip()
        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        if _NNNN_OR_RULE_RE.match(line):
            continue
        if _EN_HEADER_LINE_RE.match(line) or _ZH_HEADER_LINE_RE.match(line):
            continue
        if _EN_ENDS_FOOTER_RE.match(line) or _EN_ISSUED_HKT_RE.match(line):
            continue
        if _ZH_ENDS_LINE_RE.match(line) or _ZH_DATE_FOOTER_RE.match(line) or _ZH_HKT_FOOTER_RE.match(line):
            continue
        cleaned_lines.append(line)

    # Trim leading/trailing blank lines.
    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    # Keep paragraph separation while preventing double blank lines.
    return "\n".join(cleaned_lines)


def _extract_release_id(link: str, guid: str, title: str) -> str:
    for candidate in (link, guid, title):
        match = _RELEASE_ID_RE.search(candidate or "")
        if match:
            return match.group(1).upper()
    seed = f"{link}|{guid}|{title}".encode("utf-8")
    return "HKSAR-" + hashlib.sha256(seed).hexdigest()[:12].upper()


def _parse_rss_datetime_iso(raw_dt: str) -> str | None:
    if not raw_dt or not raw_dt.strip():
        return None
    s = raw_dt.strip()
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


def _detect_feed_lang(channel_lang: str | None, title: str, body: str) -> str:
    if channel_lang:
        low = channel_lang.strip().lower()
        if low.startswith(("zh", "yue")):
            return "zh-Hant-HK"
        if low.startswith("en"):
            return "en-HK"
    sample = f"{title} {body}"
    cjk_count = sum(1 for ch in sample if "\u4e00" <= ch <= "\u9fff")
    return "zh-Hant-HK" if cjk_count >= 4 else "en-HK"


@dataclass(frozen=True)
class PressReleaseItem:
    """Normalized HKSAR info.gov.hk press release item."""

    release_id: str
    title: str
    link: str
    guid: str
    pub_date_raw: str
    pub_date_iso: str | None
    language: str
    raw_text: str
    clean_text: str
    content_sha256: str
    attribution: SourceAttribution | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.attribution is not None:
            out["attribution"] = self.attribution.to_dict()
        return out


@dataclass(frozen=True)
class BilingualPressReleasePair:
    """Aligned English + Traditional Chinese HKSAR press release pair by release_id."""

    release_id: str
    en: PressReleaseItem
    zh: PressReleaseItem

    def to_dict(self) -> dict[str, Any]:
        return {
            "release_id": self.release_id,
            "en": self.en.to_dict(),
            "zh": self.zh.to_dict(),
        }


def parse_info_gov_rss(
    xml_payload: str | bytes,
    *,
    lang: str | None = None,
    attribution: SourceAttribution | None = None,
    strip_boilerplate: bool = True,
) -> list[PressReleaseItem]:
    """Parse HKSAR info.gov.hk RSS 2.0 or Atom XML into clean PressReleaseItems."""
    if isinstance(xml_payload, bytes):
        xml_text = xml_payload.decode("utf-8", errors="replace")
    else:
        xml_text = xml_payload

    root = ET.fromstring(xml_text)

    def _local_name(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    def _child_text(elem: ET.Element, *names: str) -> str:
        for child in elem:
            if _local_name(child.tag) in names and child.text:
                return child.text.strip()
        return ""

    items_out: list[PressReleaseItem] = []

    channel = None
    for child in root:
        if _local_name(child.tag) == "channel":
            channel = child
            break

    if channel is not None:
        channel_lang = lang or _child_text(channel, "language")
        raw_nodes = [c for c in channel if _local_name(c.tag) == "item"]
    else:
        channel_lang = lang or root.attrib.get("{http://www.w3.org/XML/1998/namespace}lang", "")
        raw_nodes = [c for c in root if _local_name(c.tag) == "entry"]

    for node in raw_nodes:
        title = strip_html_markup(_child_text(node, "title")).strip()
        link = _child_text(node, "link")
        if not link:
            for child in node:
                if _local_name(child.tag) == "link" and child.attrib.get("href"):
                    link = child.attrib["href"].strip()
                    break
        guid = _child_text(node, "guid", "id") or link
        pub_raw = _child_text(node, "pubDate", "updated", "published")
        raw_body = _child_text(node, "encoded", "content", "description", "summary")
        resolved_lang = _detect_feed_lang(channel_lang, title, raw_body)
        clean_body = (
            strip_hksar_press_boilerplate(raw_body, lang=resolved_lang)
            if strip_boilerplate
            else strip_html_markup(raw_body).strip()
        )
        release_id = _extract_release_id(link, guid, title)
        digest = hashlib.sha256(f"{title}\n{clean_body}".encode("utf-8")).hexdigest()
        items_out.append(
            PressReleaseItem(
                release_id=release_id,
                title=title,
                link=link,
                guid=guid,
                pub_date_raw=pub_raw,
                pub_date_iso=_parse_rss_datetime_iso(pub_raw),
                language=resolved_lang,
                raw_text=raw_body,
                clean_text=clean_body,
                content_sha256=digest,
                attribution=attribution,
            )
        )
    return items_out


def _parse_p_release_parts(release_id: str) -> tuple[str, int] | None:
    m = re.fullmatch(r"P(\d{8})(\d{4,6})", release_id.upper())
    if not m:
        return None
    return m.group(1), int(m.group(2))


def pair_bilingual_press_releases(
    en_items: Sequence[PressReleaseItem],
    zh_items: Sequence[PressReleaseItem],
    *,
    max_seq_delta: int = 20,
) -> list[BilingualPressReleasePair]:
    """Match EN and ZH HKSAR press releases.

    1. Exact ``PYYYYMMDDNNNNN`` ``release_id`` match (canonical fixtures & same-ID releases).
    2. Live ``info.gov.hk`` fallback: HKSAR assigns adjacent sequential IDs to EN/ZH versions
       of the same release (e.g. ``P2026121900212`` vs ``P2026121900214``) published at the
       exact same second. Pair remaining items when there is a unique 1-to-1 ``pub_date_iso``
       match on the same ``PYYYYMMDD`` date prefix with ``|seq_en - seq_zh| <= max_seq_delta``.
    """
    zh_by_id = {item.release_id.upper(): item for item in zh_items}
    pairs: list[BilingualPressReleasePair] = []
    used_en: set[str] = set()
    used_zh: set[str] = set()

    for en in en_items:
        rid = en.release_id.upper()
        zh = zh_by_id.get(rid)
        if zh is not None:
            pairs.append(BilingualPressReleasePair(release_id=rid, en=en, zh=zh))
            used_en.add(rid)
            used_zh.add(rid)

    unmatched_en = [it for it in en_items if it.release_id.upper() not in used_en and it.pub_date_iso]
    unmatched_zh = [it for it in zh_items if it.release_id.upper() not in used_zh and it.pub_date_iso]
    en_by_ts: dict[str, list[PressReleaseItem]] = {}
    zh_by_ts: dict[str, list[PressReleaseItem]] = {}
    for it in unmatched_en:
        assert it.pub_date_iso is not None
        en_by_ts.setdefault(it.pub_date_iso, []).append(it)
    for it in unmatched_zh:
        assert it.pub_date_iso is not None
        zh_by_ts.setdefault(it.pub_date_iso, []).append(it)

    for en in unmatched_en:
        ts = en.pub_date_iso
        assert ts is not None
        en_bucket = en_by_ts.get(ts, [])
        zh_bucket = zh_by_ts.get(ts, [])
        if len(en_bucket) != 1 or len(zh_bucket) != 1:
            continue
        zh = zh_bucket[0]
        en_parts = _parse_p_release_parts(en.release_id)
        zh_parts = _parse_p_release_parts(zh.release_id)
        if en_parts is not None and zh_parts is not None:
            if en_parts[0] != zh_parts[0] or abs(en_parts[1] - zh_parts[1]) > max_seq_delta:
                continue
        pair_id = f"{en.release_id.upper()}/{zh.release_id.upper()}"
        pairs.append(BilingualPressReleasePair(release_id=pair_id, en=en, zh=zh))
        used_en.add(en.release_id.upper())
        used_zh.add(zh.release_id.upper())

    return pairs


# ---------------------------------------------------------------------------
# (b) LegCo Open Data Hansard JSON API Normalizer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HansardTurn:
    """Normalized LegCo Hansard parliamentary speech / question / answer turn."""

    record_id: str
    meeting_date: str
    timestamp_iso: str | None
    speaker: str
    speaker_role: str | None
    turn_type: str  # question | supplementary_question | answer | speech | motion | procedural
    question_no: str | None
    agenda_item: str | None
    language: str
    text: str
    content_sha256: str
    attribution: SourceAttribution | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.attribution is not None:
            out["attribution"] = self.attribution.to_dict()
        return out


@dataclass(frozen=True)
class HansardQAPair:
    """Linked parliamentary Question + Government Answer turns."""

    meeting_date: str
    question_no: str
    question_turns: tuple[HansardTurn, ...]
    answer_turns: tuple[HansardTurn, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "meeting_date": self.meeting_date,
            "question_no": self.question_no,
            "question_turns": [t.to_dict() for t in self.question_turns],
            "answer_turns": [t.to_dict() for t in self.answer_turns],
        }


def _first_present(row: Mapping[str, Any], keys: Sequence[str], default: str = "") -> str:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip():
            return str(val).strip()
    return default


def _normalize_legco_timestamp(raw_ts: str, meeting_date: str) -> str | None:
    s = (raw_ts or "").strip()
    if not s:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", meeting_date):
            return f"{meeting_date}T00:00:00+08:00"
        return None
    # Handle OData /Date(1734500400000)/ format
    odata_m = re.fullmatch(r"/Date\((\d+)(?:[+-]\d{4})?\)/", s)
    if odata_m:
        ms = int(odata_m.group(1))
        dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    # Handle HH:MM or HH:MM:SS paired with meeting_date
    if re.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?", s) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", meeting_date):
        parts = s.split(":")
        hh = int(parts[0])
        mm = int(parts[1])
        ss = int(parts[2]) if len(parts) == 3 else 0
        return f"{meeting_date}T{hh:02d}:{mm:02d}:{ss:02d}+08:00"
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")
        return dt.isoformat()
    except ValueError:
        return s


def _classify_hansard_turn_type(raw_type: str, speaker: str, speaker_role: str | None, text: str) -> str:
    low = f"{raw_type} {speaker_role or ''}".lower()
    if any(tok in low for tok in ("supplementary", "補充質詢", "跟進質詢")):
        return "supplementary_question"
    if any(tok in low for tok in ("answer", "reply", "答覆", "回應", "書面答覆")):
        return "answer"
    if any(tok in low for tok in ("question", "質詢", "口頭質詢", "書面質詢")):
        return "question"
    if any(tok in low for tok in ("motion", "議案", "動議")):
        return "motion"
    if any(tok in low for tok in ("procedural", "ruling", "主席", "president")):
        return "procedural"
    # Fallback heuristics on speaker title & content
    if any(tok in speaker for tok in ("局長", "司長", "Secretary for", "Chief Secretary", "Financial Secretary")):
        if any(tok in text[:60] for tok in ("主席", "回覆", "答覆", "President", "reply")):
            return "answer"
    if any(tok in speaker for tok in ("議員", "Hon ", "Dr Hon", "Ir Dr")):
        if "？" in text or "?" in text:
            return "question"
    return "speech"


def _normalize_speaker(raw_speaker: str) -> tuple[str, str | None]:
    cleaned = re.sub(r"\s+", " ", (raw_speaker or "").strip())
    if not cleaned:
        return "Unknown Speaker", None
    # Split optional parenthetical role, e.g. "盧寵茂教授（醫務衞生局局長）" or "Prof LO Chung-mau (Secretary for Health)"
    m = re.match(r"^(.+?)\s*[（(]([^）)]+)[）)]\s*$", cleaned)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return cleaned, None


def parse_legco_hansard_json(
    payload: str | bytes | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    attribution: SourceAttribution | None = None,
) -> list[HansardTurn]:
    """Normalize LegCo Open Data Hansard OData/JSON payloads into structured HansardTurns."""
    if isinstance(payload, bytes):
        data = json.loads(payload.decode("utf-8"))
    elif isinstance(payload, str):
        data = json.loads(payload)
    else:
        data = payload

    if isinstance(data, Mapping):
        if isinstance(data.get("value"), list):
            rows = data["value"]
        elif isinstance(data.get("d"), Mapping) and isinstance(data["d"].get("results"), list):
            rows = data["d"]["results"]
        elif isinstance(data.get("records"), list):
            rows = data["records"]
        else:
            rows = [data]
    elif isinstance(data, Sequence):
        rows = list(data)
    else:
        raise ValueError(f"Unsupported Hansard payload type: {type(payload)!r}")

    turns: list[HansardTurn] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        raw_text = _first_present(row, ("Text", "Content", "Speech", "HansardText", "text", "content"))
        clean_text = re.sub(r"[ \t\u00a0]+", " ", strip_html_markup(raw_text)).strip()
        if not clean_text:
            continue

        meeting_date = _first_present(
            row, ("MeetingDate", "meeting_date", "Date", "date")
        )[:10]
        raw_ts = _first_present(
            row, ("Timestamp", "SpeechTime", "StartTime", "timestamp", "time")
        )
        raw_speaker = _first_present(
            row, ("Speaker", "SpeakerName", "MemberName", "speaker", "speaker_name")
        )
        speaker, parsed_role = _normalize_speaker(raw_speaker)
        explicit_role = _first_present(row, ("SpeakerRole", "Role", "Title", "speaker_role"))
        speaker_role = explicit_role or parsed_role

        raw_type = _first_present(
            row, ("TurnType", "QuestionType", "SectionType", "Category", "turn_type", "type")
        )
        turn_type = _classify_hansard_turn_type(raw_type, speaker, speaker_role, clean_text)

        question_no = _first_present(row, ("QuestionNo", "QuestionNumber", "question_no")) or None
        agenda_item = _first_present(row, ("AgendaItem", "Subject", "Heading", "agenda_item")) or None
        raw_lang = _first_present(row, ("Language", "Lang", "language"))
        lang = _detect_feed_lang(raw_lang, speaker, clean_text)

        rec_id = _first_present(row, ("RecordID", "HansardID", "ID", "id", "record_id"))
        if not rec_id:
            seed = f"{meeting_date}|{idx}|{speaker}|{clean_text[:64]}".encode("utf-8")
            rec_id = "LEGCO-" + hashlib.sha256(seed).hexdigest()[:12].upper()

        digest = hashlib.sha256(f"{speaker}|{turn_type}|{clean_text}".encode("utf-8")).hexdigest()
        turns.append(
            HansardTurn(
                record_id=rec_id,
                meeting_date=meeting_date,
                timestamp_iso=_normalize_legco_timestamp(raw_ts, meeting_date),
                speaker=speaker,
                speaker_role=speaker_role,
                turn_type=turn_type,
                question_no=question_no,
                agenda_item=agenda_item,
                language=lang,
                text=clean_text,
                content_sha256=digest,
                attribution=attribution,
            )
        )
    return turns


def group_hansard_qa_pairs(turns: Sequence[HansardTurn]) -> list[HansardQAPair]:
    """Group parliamentary questions/supplementary questions with their corresponding answers."""
    grouped: dict[tuple[str, str], dict[str, list[HansardTurn]]] = {}
    order_keys: list[tuple[str, str]] = []
    for t in turns:
        if t.turn_type not in ("question", "supplementary_question", "answer"):
            continue
        qkey = (t.meeting_date, t.question_no or t.agenda_item or "UNNUMBERED")
        if qkey not in grouped:
            grouped[qkey] = {"q": [], "a": []}
            order_keys.append(qkey)
        if t.turn_type == "answer":
            grouped[qkey]["a"].append(t)
        else:
            grouped[qkey]["q"].append(t)

    pairs: list[HansardQAPair] = []
    for meeting_date, qno in order_keys:
        bucket = grouped[(meeting_date, qno)]
        if bucket["q"] and bucket["a"]:
            pairs.append(
                HansardQAPair(
                    meeting_date=meeting_date,
                    question_no=qno,
                    question_turns=tuple(bucket["q"]),
                    answer_turns=tuple(bucket["a"]),
                )
            )
    return pairs


# ---------------------------------------------------------------------------
# (c) Two-Stage Cantonese Rescue Re-LID & CJK 5-Gram MinHash LSH Deduplicator
# ---------------------------------------------------------------------------
# Stage 1: Curated high-precision HK Cantonese vs Mandarin/SWC lexical markers
YUE_CORE_CHARS: frozenset[str] = frozenset(
    "嘅喺唔咗啲佢咁冇嘢嗰咪畀俾嚟啱搵拎瞓喎㗎囉啫嘞咩乜"
)
YUE_MULTI_MARKERS: tuple[str, ...] = (
    "唔係", "係咪", "有冇", "點解", "點樣", "點算", "而家", "依家",
    "仲未", "唔使", "唔駛", "唔好", "唔准", "唔該", "唔該晒", "多謝晒",
    "佢哋", "我哋", "你哋", "呢個", "嗰個", "呢啲", "嗰啲", "邊度",
    "乜嘢", "屋企", "返工", "返學", "落街", "傾計", "好似", "真係",
    "頭先", "一陣", "尋日", "聽日", "琴日", "嗰陣", "好彩", "搞掂",
    "睇醫生", "覆診", "係咁", "其實佢", "冇問題", "冇晒", "仲有", "仲係",
    "講笑", "執笠", "食飯", "飲茶", "搭地鐵", "行山", "沖涼",
)
# Mandarin / Standard Written Chinese markers (especially Simplified & exclusive cmn forms)
MANDARIN_MARKERS: tuple[str, ...] = (
    "的是", "不是", "没有", "沒有", "什么", "什麼", "怎么", "怎麼",
    "这里", "這裡", "那里", "那裡", "我们", "我們", "你们", "你們",
    "他们", "他們", "她们", "她們", "已经", "非常", "因为", "所以",
    "但是", "如果", "虽然", "這樣", "这样", "那样", "那樣", "东西",
    "事情", "还是", "還是", "就是", "一下", "大家", "觉得", "时候",
)
SIMPLIFIED_INDICATORS: frozenset[str] = frozenset(
    "这那们为国发时经说后会来对进动还点关开长书学见现体机业实"
)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
    )


@dataclass(frozen=True)
class CantoneseReLIDResult:
    """Output of Stage 1 Lexical HK Cantonese Rescue Re-LID filter."""

    is_cantonese: bool
    original_lang: str | None
    assigned_lang: str
    rescued: bool
    cjk_char_count: int
    cjk_ratio: float
    cantonese_density: float
    distinct_marker_count: int
    marker_hits: tuple[str, ...]
    mandarin_hits: int
    simplified_ratio: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CantoneseRescueReLID:
    """Stage 1 Lexical HK Cantonese density scorer to rescue Written Cantonese from FineWeb-2 GlotLID."""

    def __init__(
        self,
        *,
        target_lang: str = "yue_Hant",
        rescue_source_langs: Iterable[str] = (
            "zho_Hant",
            "cmn_Hant",
            "zh",
            "zh-Hant",
            "zh-HK",
            "und",
        ),
        min_cjk_chars: int = 12,
        min_cjk_ratio: float = 0.50,
        min_cantonese_density: float = 0.045,
        min_distinct_markers: int = 2,
        max_simplified_ratio: float = 0.08,
        max_mandarin_dominance_ratio: float = 0.65,
    ) -> None:
        self.target_lang = target_lang
        self.rescue_source_langs = frozenset(s.lower() for s in rescue_source_langs)
        self.min_cjk_chars = min_cjk_chars
        self.min_cjk_ratio = min_cjk_ratio
        self.min_cantonese_density = min_cantonese_density
        self.min_distinct_markers = min_distinct_markers
        self.max_simplified_ratio = max_simplified_ratio
        self.max_mandarin_dominance_ratio = max_mandarin_dominance_ratio

    def score_text(
        self, text: str, *, original_lang: str | None = None
    ) -> CantoneseReLIDResult:
        norm = unicodedata.normalize("NFKC", text or "")
        non_ws = [ch for ch in norm if not ch.isspace()]
        cjk_chars = [ch for ch in non_ws if _is_cjk(ch)]
        cjk_count = len(cjk_chars)
        cjk_ratio = (cjk_count / len(non_ws)) if non_ws else 0.0

        if cjk_count == 0:
            return CantoneseReLIDResult(
                is_cantonese=False,
                original_lang=original_lang,
                assigned_lang=original_lang or "und",
                rescued=False,
                cjk_char_count=0,
                cjk_ratio=0.0,
                cantonese_density=0.0,
                distinct_marker_count=0,
                marker_hits=(),
                mandarin_hits=0,
                simplified_ratio=0.0,
                confidence=0.0,
            )

        hits_set: list[str] = []
        weighted_yue = 0.0

        for ch in YUE_CORE_CHARS:
            cnt = norm.count(ch)
            if cnt > 0:
                hits_set.append(ch)
                weighted_yue += cnt * 1.0

        for tok in YUE_MULTI_MARKERS:
            cnt = norm.count(tok)
            if cnt > 0:
                hits_set.append(tok)
                weighted_yue += cnt * 1.6

        mandarin_hits = 0
        for mtok in MANDARIN_MARKERS:
            mandarin_hits += norm.count(mtok)

        simp_count = sum(1 for ch in cjk_chars if ch in SIMPLIFIED_INDICATORS)
        simplified_ratio = simp_count / cjk_count

        cantonese_density = weighted_yue / cjk_count
        distinct_markers = len(hits_set)
        mandarin_dominance = (
            mandarin_hits / (mandarin_hits + weighted_yue)
            if (mandarin_hits + weighted_yue) > 0
            else 1.0
        )

        is_yue = (
            cjk_count >= self.min_cjk_chars
            and cjk_ratio >= self.min_cjk_ratio
            and cantonese_density >= self.min_cantonese_density
            and distinct_markers >= self.min_distinct_markers
            and simplified_ratio <= self.max_simplified_ratio
            and mandarin_dominance <= self.max_mandarin_dominance_ratio
        )

        # Calibrated confidence score in [0, 1]
        if is_yue:
            raw_conf = min(
                1.0,
                0.45
                + min(0.35, cantonese_density * 2.2)
                + min(0.20, distinct_markers * 0.04)
                - mandarin_dominance * 0.25,
            )
            confidence = round(max(0.50, raw_conf), 4)
        else:
            confidence = round(max(0.0, min(0.49, cantonese_density * 2.0)), 4)

        orig_norm = (original_lang or "").lower()
        rescued = bool(is_yue and (not orig_norm or orig_norm in self.rescue_source_langs))
        assigned = self.target_lang if is_yue else (original_lang or "und")

        return CantoneseReLIDResult(
            is_cantonese=is_yue,
            original_lang=original_lang,
            assigned_lang=assigned,
            rescued=rescued,
            cjk_char_count=cjk_count,
            cjk_ratio=round(cjk_ratio, 4),
            cantonese_density=round(cantonese_density, 4),
            distinct_marker_count=distinct_markers,
            marker_hits=tuple(sorted(set(hits_set))),
            mandarin_hits=mandarin_hits,
            simplified_ratio=round(simplified_ratio, 4),
            confidence=confidence,
        )


def normalize_cjk_for_shingles(text: str) -> str:
    """Normalize unsegmented CJK text by NFKC-folding and keeping only alnum/CJK characters."""
    norm = unicodedata.normalize("NFKC", text or "").casefold()
    return "".join(ch for ch in norm if ch.isalnum())


def char_ngrams(text: str, n: int = 5) -> set[str]:
    """Extract character n-grams from normalized unsegmented CJK text."""
    s = normalize_cjk_for_shingles(text)
    if not s:
        return set()
    if len(s) <= n:
        return {s}
    return {s[i : i + n] for i in range(len(s) - n + 1)}


@dataclass(frozen=True)
class DedupRecordResult:
    """Deduplication audit entry for a single document."""

    doc_id: str
    is_duplicate: bool
    duplicate_of: str | None
    estimated_jaccard: float
    exact_jaccard: float


@dataclass(frozen=True)
class DeduplicationBatchResult:
    """Summary of Stage 2 CJK 5-gram MinHash LSH deduplication."""

    total_docs: int
    kept_ids: tuple[str, ...]
    dropped_ids: tuple[str, ...]
    duplicate_map: dict[str, str]
    details: tuple[DedupRecordResult, ...]


class CJKMinHashDeduplicator:
    """Stage 2 Character 5-gram MinHash LSH deduplicator for unsegmented CJK corpora."""

    def __init__(
        self,
        *,
        ngram_size: int = 5,
        num_perm: int = 128,
        bands: int = 16,
        jaccard_threshold: float = 0.75,
        seed: int = 20261218,
    ) -> None:
        if num_perm <= 0 or bands <= 0 or num_perm % bands != 0:
            raise ValueError(
                f"num_perm ({num_perm}) must be a positive multiple of bands ({bands})"
            )
        if not (0.0 < jaccard_threshold <= 1.0):
            raise ValueError("jaccard_threshold must be in (0, 1]")

        self.ngram_size = ngram_size
        self.num_perm = num_perm
        self.bands = bands
        self.rows_per_band = num_perm // bands
        self.jaccard_threshold = jaccard_threshold
        self.seed = seed

        rng = np.random.default_rng(seed)
        # Universal hash coefficients mod Mersenne prime 2^61 - 1 (fits in uint64 safely with object/mod)
        # Use 31-bit prime P = 2147483647 so vectorized int64 arithmetic never overflows!
        self._prime = np.int64(2147483647)
        self._a = rng.integers(1, int(self._prime), size=(num_perm,), dtype=np.int64)
        self._b = rng.integers(0, int(self._prime), size=(num_perm,), dtype=np.int64)

        self._buckets: list[dict[tuple[int, ...], list[str]]] = [
            {} for _ in range(self.bands)
        ]
        self._signatures: dict[str, np.ndarray] = {}
        self._shingles: dict[str, set[str]] = {}

    @staticmethod
    def _hash_shingle(shingle: str) -> int:
        digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % 2147483647

    def signature(self, text: str) -> np.ndarray:
        """Compute deterministic 128-permutation MinHash signature over character n-grams."""
        shingles = char_ngrams(text, self.ngram_size)
        if not shingles:
            return np.full((self.num_perm,), self._prime, dtype=np.int64)
        hashes = np.fromiter(
            (self._hash_shingle(s) for s in sorted(shingles)),
            dtype=np.int64,
            count=len(shingles),
        )
        # Vectorized: (num_shingles, num_perm) -> min over axis=0
        permuted = (hashes[:, None] * self._a[None, :] + self._b[None, :]) % self._prime
        return permuted.min(axis=0)

    @staticmethod
    def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        if sig_a.shape != sig_b.shape or sig_a.size == 0:
            return 0.0
        return float(np.mean(sig_a == sig_b))

    def exact_shingle_jaccard(self, text_a: str, text_b: str) -> float:
        sa = char_ngrams(text_a, self.ngram_size)
        sb = char_ngrams(text_b, self.ngram_size)
        if not sa and not sb:
            return 1.0
        union = len(sa | sb)
        return (len(sa & sb) / union) if union else 0.0

    def _band_keys(self, sig: np.ndarray) -> list[tuple[int, ...]]:
        r = self.rows_per_band
        return [
            tuple(int(x) for x in sig[b * r : (b + 1) * r]) for b in range(self.bands)
        ]

    def add_and_check(self, doc_id: str, text: str) -> DedupRecordResult:
        """Query LSH index for near-duplicates; insert into index only if novel."""
        shingles = char_ngrams(text, self.ngram_size)
        sig = self.signature(text)
        band_keys = self._band_keys(sig)

        candidates: set[str] = set()
        for b_idx, key in enumerate(band_keys):
            for existing_id in self._buckets[b_idx].get(key, ()):
                candidates.add(existing_id)

        best_match: str | None = None
        best_exact = 0.0
        best_est = 0.0
        for cand_id in sorted(candidates):
            est = self.estimate_jaccard(sig, self._signatures[cand_id])
            cand_shingles = self._shingles[cand_id]
            union = len(shingles | cand_shingles)
            exact = (len(shingles & cand_shingles) / union) if union else 1.0
            if exact >= self.jaccard_threshold and exact > best_exact:
                best_exact = exact
                best_est = est
                best_match = cand_id

        if best_match is not None:
            return DedupRecordResult(
                doc_id=doc_id,
                is_duplicate=True,
                duplicate_of=best_match,
                estimated_jaccard=round(best_est, 4),
                exact_jaccard=round(best_exact, 4),
            )

        # Register novel document into all LSH bands
        self._signatures[doc_id] = sig
        self._shingles[doc_id] = shingles
        for b_idx, key in enumerate(band_keys):
            self._buckets[b_idx].setdefault(key, []).append(doc_id)

        return DedupRecordResult(
            doc_id=doc_id,
            is_duplicate=False,
            duplicate_of=None,
            estimated_jaccard=0.0,
            exact_jaccard=0.0,
        )

    def deduplicate(
        self, docs: Sequence[tuple[str, str]]
    ) -> DeduplicationBatchResult:
        """Deduplicate a sequence of ``(doc_id, text)`` tuples in deterministic order."""
        kept: list[str] = []
        dropped: list[str] = []
        dup_map: dict[str, str] = {}
        details: list[DedupRecordResult] = []
        for doc_id, text in docs:
            res = self.add_and_check(doc_id, text)
            details.append(res)
            if res.is_duplicate and res.duplicate_of is not None:
                dropped.append(doc_id)
                dup_map[doc_id] = res.duplicate_of
            else:
                kept.append(doc_id)
        return DeduplicationBatchResult(
            total_docs=len(docs),
            kept_ids=tuple(kept),
            dropped_ids=tuple(dropped),
            duplicate_map=dup_map,
            details=tuple(details),
        )


def run_cantonese_rescue_pipeline(
    documents: Sequence[Mapping[str, Any]],
    *,
    relid: CantoneseRescueReLID | None = None,
    dedup: CJKMinHashDeduplicator | None = None,
) -> dict[str, Any]:
    """Run Stage 1 Cantonese Rescue Re-LID followed by Stage 2 CJK 5-gram MinHash LSH dedup."""
    stage1 = relid or CantoneseRescueReLID()
    stage2 = dedup or CJKMinHashDeduplicator()

    rescued_docs: list[dict[str, Any]] = []
    rejected_relid_ids: list[str] = []

    for idx, doc in enumerate(documents):
        doc_id = str(doc.get("id", f"doc-{idx:06d}"))
        text = str(doc.get("text", ""))
        orig_lang = doc.get("lang") or doc.get("original_lang")
        score = stage1.score_text(text, original_lang=orig_lang)
        if score.is_cantonese:
            rescued_docs.append(
                {
                    "id": doc_id,
                    "text": text,
                    "original_lang": orig_lang,
                    "assigned_lang": score.assigned_lang,
                    "relid": score.to_dict(),
                }
            )
        else:
            rejected_relid_ids.append(doc_id)

    dedup_batch = stage2.deduplicate([(d["id"], d["text"]) for d in rescued_docs])
    kept_set = set(dedup_batch.kept_ids)
    final_docs = [d for d in rescued_docs if d["id"] in kept_set]

    return {
        "input_count": len(documents),
        "stage1_cantonese_kept": len(rescued_docs),
        "stage1_rejected_ids": rejected_relid_ids,
        "stage2_dedup_kept": len(final_docs),
        "stage2_dropped_ids": list(dedup_batch.dropped_ids),
        "duplicate_map": dict(dedup_batch.duplicate_map),
        "documents": final_docs,
    }
