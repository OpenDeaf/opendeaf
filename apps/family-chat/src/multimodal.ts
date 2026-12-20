// MARK: - Live `/api/v3/doc` & `/api/v3/multimodal` Contract Types

export type DocDomain =
  | "general"
  | "civic"
  | "civic_gov"
  | "medical"
  | "legal"
  | "news";

export type DocTextFormat = "auto" | "txt" | "md" | "html";

export type DocStatus6 =
  | "ASSERTED"
  | "AFFIRMED"
  | "NEGATED"
  | "NOT_YET"
  | "PROHIBITED"
  | "NOT_REQUIRED"
  | "UNSPECIFIED"
  | "UNCERTAIN";

export type MultimodalTierOption = "auto" | "tier0" | "tier1" | "tier2";

export type MultimodalKind =
  | "text"
  | "document"
  | "image"
  | "subtitles"
  | "audio_video";

export type CapabilityKey =
  | "text"
  | "document"
  | "subtitles"
  | "image_ocr_or_vlm"
  | "audio_video_asr";

export interface DocHealthResponse {
  status: string;
  package: string;
  supported_formats: string[];
  license_firewall: string;
}

export interface DocCodePointSpan {
  lo: number;
  hi: number;
}

export interface HKSLNMMControlsV2 {
  sign_language: string;
  use_headshake: boolean;
  neg_backward_tilt: boolean;
  polar_brow_raise: boolean;
  wh_brow_raise_gaze: boolean;
  conditional_brow_forward: boolean;
  topic_brow_raise: boolean;
  role_shift_target: string | null;
}

export interface QuantityObligationV2 {
  obligation_id: string;
  kind: string;
  surface: string;
  span: DocCodePointSpan;
  value_num: number | null;
  value_den: number | null;
  range_hi_num: number | null;
  range_hi_den: number | null;
  literal_id: string | null;
  unit_canonical: string | null;
  inequality: string;
  glosses: string[];
  numeral_glosses: string[];
  range_hi_glosses: string[];
}

export interface DocLocusAssignment {
  entity_id: string | null;
  entity: string;
  slot: string;
  legacy_slot: string;
  coords_3d: number[];
  transition_kind: string | null;
  anchor_gloss: string | null;
  role: string | null;
}

export interface DocDirectionalArc {
  verb_gloss: string;
  actor_surface: string | null;
  recipient_surface: string | null;
  actor_entity_id: string | null;
  recipient_entity_id: string | null;
  actor_locus: string;
  recipient_locus: string;
  source_span: DocCodePointSpan | null;
}

export interface DocStreamPlanItem {
  text: string;
  nmm_tags: string[];
  char_start: number;
  char_end: number;
  source_span_id: string;
  is_high_stakes: boolean;
}

export interface DocStreamPayload {
  type: string;
  text: string;
  sign_language: string;
  nmm_tags: string[];
  capabilities: string[];
  is_high_stakes: boolean;
  plan: DocStreamPlanItem[];
}

export interface DocClausePlanV2 {
  clause_id: string;
  block_id: string;
  parent_clause_id: string | null;
  nesting_depth: number;
  epoch_id: number;
  discontinuity_before: boolean;
  relation: string;
  source_span: DocCodePointSpan;
  text: string;
  status6: DocStatus6;
  nmm_controls: HKSLNMMControlsV2;
  quantities: QuantityObligationV2[];
  loci_assignments: DocLocusAssignment[];
  directional_arcs: DocDirectionalArc[];
  gloss_tokens: string[];
  confidence: number;
  stream_payload: DocStreamPayload | null;
}

export interface DocVerificationViolation {
  rule: string;
  code: string;
  clause_id: string | null;
  message: string;
  source_span: DocCodePointSpan | null;
}

export interface DocVerificationReport {
  passed: boolean;
  checked_rules: string[];
  rules: Record<string, { passed: boolean; violation_count: number }>;
  violations: DocVerificationViolation[];
}

export interface DocTranslateRequest {
  text: string;
  format?: DocTextFormat;
  sign_language?: string;
  domain?: DocDomain;
  civic_strict?: boolean;
  tier_hint?: string | null;
  doc_id?: string | null;
  language?: string;
}

export interface DocTranslateResponse {
  document_id: string;
  source_sha256: string;
  source_format: string;
  ingestor_backend: string;
  sign_language: string;
  domain: string;
  block_count: number;
  pii_span_count: number;
  redacted_excerpt: string;
  tier_used: string;
  initial_tier: string;
  escalated_from: string | null;
  escalation_reason: string | null;
  latency_ms: number;
  clauses: DocClausePlanV2[];
  quantities: QuantityObligationV2[];
  verification: DocVerificationReport;
  abstain: boolean;
  abstain_reason: string | null;
  abstain_reasons: string[];
  is_high_stakes: boolean;
  frames_emitted_allowed: boolean;
  gate_action: string;
  wire_event?: Record<string, unknown> | null;
}

// MARK: - Multimodal Capabilities & Unified Translation Models

export interface ModalityCapabilityStatus {
  key: CapabilityKey;
  label: string;
  shortLabel: string;
  available: boolean;
  backend: string | null;
  mode: "live" | "client_preview" | "unconfigured" | "offline";
  hint: string | null;
}

export interface MultimodalCapabilitiesState {
  source: "multimodal_api" | "doc_health_fallback" | "offline";
  bridgeOnline: boolean;
  multimodalEndpointLive: boolean;
  deploymentMode: string;
  modalities: Record<CapabilityKey, ModalityCapabilityStatus>;
}

export interface SubtitleCue {
  id: string;
  index: number;
  start_s: number;
  end_s: number;
  text: string;
}

export interface MultimodalTimelineSegment {
  id: string;
  index: number;
  start_s: number;
  end_s: number;
  text: string;
  clauses: DocClausePlanV2[];
  quantities: QuantityObligationV2[];
  verified: boolean | null;
  abstain: boolean;
  is_high_stakes: boolean;
  abstain_reason: string | null;
  verification: DocVerificationReport | null;
}

export type MultimodalResultFallback =
  | "none"
  | "doc_upload_fallback"
  | "client_subtitle_preview"
  | "client_subtitle_with_bridge_verify"
  | "image_preview_only"
  | "media_preview_only";

export interface MultimodalTranslationResult {
  modality: MultimodalKind;
  document_id: string;
  source_format: string;
  ingestor_backend: string;
  sign_language: string;
  domain: string;
  tier_used: string;
  initial_tier: string;
  escalated_from: string | null;
  escalation_reason: string | null;
  latency_ms: number | null;
  block_count: number;
  pii_span_count: number;
  extracted_text: string;
  extracted_blocks: string[];
  clauses: DocClausePlanV2[];
  quantities: QuantityObligationV2[];
  segments: MultimodalTimelineSegment[];
  verification: DocVerificationReport | null;
  abstain: boolean;
  abstain_reason: string | null;
  abstain_reasons: string[];
  is_high_stakes: boolean;
  requires_human_review: boolean;
  frames_emitted_allowed: boolean;
  fallbackMode: MultimodalResultFallback;
  statusNote: string | null;
  fileName: string | null;
}

export interface SixPointCheckItem {
  point: number;
  key: string;
  label: string;
  passed: boolean | null;
  violationCount: number;
}

export interface SixPointVerificationSummary {
  status: "verified" | "review_required" | "unverified";
  passedCount: number;
  totalPoints: 6;
  requiresHumanReview: boolean;
  headline: string;
  checks: SixPointCheckItem[];
  violations: DocVerificationViolation[];
}

// MARK: - Constants & File Modality Detection

export const MAX_DOC_UPLOAD_BYTES = 10 * 1024 * 1024;
export const MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024;
export const MAX_MEDIA_UPLOAD_BYTES = 10 * 1024 * 1024;

export const ACCEPTED_DOC_EXTENSIONS = ".pdf,.docx,.txt,.md,.markdown,.html,.htm";
export const ACCEPTED_IMAGE_EXTENSIONS = ".png,.jpg,.jpeg,.webp";
export const ACCEPTED_SUBTITLE_EXTENSIONS = ".srt,.vtt";
export const ACCEPTED_MEDIA_EXTENSIONS = ".mp3,.wav,.m4a,.mp4,.mov";
export const ACCEPTED_MULTIMODAL_EXTENSIONS = [
  ACCEPTED_DOC_EXTENSIONS,
  ACCEPTED_IMAGE_EXTENSIONS,
  ACCEPTED_SUBTITLE_EXTENSIONS,
  ACCEPTED_MEDIA_EXTENSIONS,
].join(",");

export const ACCEPT_BY_MODALITY: Record<Exclude<MultimodalKind, "text"> | "all", string> = {
  all: ACCEPTED_MULTIMODAL_EXTENSIONS,
  document: ACCEPTED_DOC_EXTENSIONS,
  image: ACCEPTED_IMAGE_EXTENSIONS,
  subtitles: ACCEPTED_SUBTITLE_EXTENSIONS,
  audio_video: ACCEPTED_MEDIA_EXTENSIONS,
};

const EXT_MODALITY_MAP: Record<string, Exclude<MultimodalKind, "text">> = {
  txt: "document",
  md: "document",
  markdown: "document",
  html: "document",
  htm: "document",
  docx: "document",
  pdf: "document",
  srt: "subtitles",
  vtt: "subtitles",
  png: "image",
  jpg: "image",
  jpeg: "image",
  webp: "image",
  mp3: "audio_video",
  wav: "audio_video",
  m4a: "audio_video",
  mp4: "audio_video",
  mov: "audio_video",
};

const MIME_MODALITY_PREFIX: Array<[string, Exclude<MultimodalKind, "text">]> = [
  ["image/", "image"],
  ["audio/", "audio_video"],
  ["video/", "audio_video"],
  ["text/vtt", "subtitles"],
  ["application/x-subrip", "subtitles"],
  ["application/pdf", "document"],
  ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "document"],
  ["text/html", "document"],
  ["text/markdown", "document"],
  ["text/plain", "document"],
];

export function extractFileExtension(filename: string): string {
  const base = filename.trim().split(/[\\/]/).pop() ?? "";
  const dot = base.lastIndexOf(".");
  if (dot <= 0 || dot === base.length - 1) return "";
  return base.slice(dot + 1).toLowerCase();
}

export function detectModalityFromFilename(
  filename: string,
  mimeType = "",
): Exclude<MultimodalKind, "text"> | null {
  const ext = extractFileExtension(filename);
  if (ext && ext in EXT_MODALITY_MAP) {
    return EXT_MODALITY_MAP[ext];
  }
  const normalizedMime = mimeType.trim().toLowerCase();
  if (normalizedMime) {
    for (const [prefix, modality] of MIME_MODALITY_PREFIX) {
      if (normalizedMime === prefix || normalizedMime.startsWith(prefix)) {
        return modality;
      }
    }
  }
  return null;
}

export function detectModalityFromFile(
  file: Pick<File, "name" | "type">,
): Exclude<MultimodalKind, "text"> | null {
  return detectModalityFromFilename(file.name, file.type);
}

export function isVideoFile(file: Pick<File, "name" | "type">): boolean {
  const ext = extractFileExtension(file.name);
  if (ext === "mp4" || ext === "mov") return true;
  return file.type.toLowerCase().startsWith("video/");
}

export function modalityToCapabilityKey(modality: MultimodalKind): CapabilityKey {
  switch (modality) {
    case "text":
      return "text";
    case "document":
      return "document";
    case "subtitles":
      return "subtitles";
    case "image":
      return "image_ocr_or_vlm";
    case "audio_video":
      return "audio_video_asr";
  }
}

export function sanitizeDisplayLabel(raw: string | null | undefined, fallback = "Private on-premise"): string {
  if (!raw || !raw.trim()) return fallback;
  const cleaned = raw
    .replace(/apache-2\.0-clean-room/gi, "Private on-premise")
    .replace(/clean[-\s]?room/gi, "private on-premise")
    .replace(/air[-\s]?gapped/gi, "private on-premise")
    .replace(/v1\s*[–—-]\s*v6/gi, "6-point deterministic verification")
    .replace(/0\.0\s*mm\s*pen\.?/gi, "anatomical contact fidelity")
    .trim();
  return cleaned || fallback;
}

// MARK: - Zero-Dep Client-Side SRT / WebVTT Parser

const SUBTITLE_TIME_RE =
  /((?:\d{1,3}:)?[0-5]?\d:[0-5]\d[.,]\d{1,3})\s*-->\s*((?:\d{1,3}:)?[0-5]?\d:[0-5]\d[.,]\d{1,3})(?:\s+.*)?$/;

const SUBTITLE_INLINE_TAG_RE =
  /<\/?(?:b|i|u|font|ruby|rt|c|v|lang)(?:[. ][^>]*)?>|<(?:\d{1,3}:)?[0-5]?\d:[0-5]\d[.,]\d{1,3}>/gi;

function decodeHtmlEntities(input: string): string {
  return input
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&nbsp;/g, " ");
}

export function parseSubtitleTimestamp(stamp: string): number | null {
  const trimmed = stamp.trim().replace(",", ".");
  const dotIdx = trimmed.lastIndexOf(".");
  if (dotIdx === -1) return null;
  const hms = trimmed.slice(0, dotIdx);
  const msRaw = trimmed.slice(dotIdx + 1);
  if (!/^\d{1,3}$/.test(msRaw)) return null;
  const ms = Number(msRaw.padEnd(3, "0"));
  const parts = hms.split(":").map((part) => Number(part));
  if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
  if (parts.length === 2) {
    const [mm, ss] = parts;
    return Math.round((mm * 60 + ss) * 1000 + ms) / 1000;
  }
  if (parts.length === 3) {
    const [hh, mm, ss] = parts;
    return Math.round((hh * 3600 + mm * 60 + ss) * 1000 + ms) / 1000;
  }
  return null;
}

export function parseSubtitles(
  rawText: string,
  filename = "",
): { format: "srt" | "vtt"; cues: SubtitleCue[] } {
  const normalized = rawText
    .replace(/^\uFEFF/, "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .trim();

  const ext = extractFileExtension(filename);
  const hasVttHeader = /^WEBVTT(?:\s|$)/i.test(normalized);
  const format: "srt" | "vtt" = ext === "vtt" || hasVttHeader ? "vtt" : "srt";

  if (!normalized) {
    return { format, cues: [] };
  }

  const blocks = normalized.split(/\n[ \t]*\n+/);
  const cues: SubtitleCue[] = [];

  for (let b = 0; b < blocks.length; b++) {
    const block = blocks[b].trim();
    if (!block) continue;
    if (
      format === "vtt" &&
      ((b === 0 && /^WEBVTT(?:\s|$)/i.test(block) && !block.includes("-->")) ||
        /^(?:NOTE|STYLE|REGION)(?:\s|$)/i.test(block))
    ) {
      continue;
    }

    const lines = block
      .split("\n")
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
    if (!lines.length) continue;

    const timingRow = lines.findIndex((line) => line.includes("-->"));
    if (timingRow === -1) continue;

    const match = SUBTITLE_TIME_RE.exec(lines[timingRow]);
    if (!match) continue;

    const start_s = parseSubtitleTimestamp(match[1]);
    const end_s = parseSubtitleTimestamp(match[2]);
    if (start_s === null || end_s === null || end_s <= start_s) continue;

    const bodyLines = lines
      .slice(timingRow + 1)
      .map((line) => decodeHtmlEntities(line.replace(SUBTITLE_INLINE_TAG_RE, "")).trim())
      .filter((line) => line.length > 0);
    const text = bodyLines.join(" ").trim();
    if (!text) continue;

    const index = cues.length + 1;
    cues.push({
      id: `cue-${index}`,
      index,
      start_s,
      end_s,
      text,
    });
  }

  return { format, cues };
}

export function formatTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00.0";
  const totalTenths = Math.round(seconds * 10);
  const tenths = totalTenths % 10;
  const totalSeconds = Math.floor(totalTenths / 10);
  const secs = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const mins = totalMinutes % 60;
  const hours = Math.floor(totalMinutes / 60);
  const mm = String(mins).padStart(2, "0");
  const ss = String(secs).padStart(2, "0");
  if (hours > 0) {
    return `${String(hours).padStart(2, "0")}:${mm}:${ss}.${tenths}`;
  }
  return `${mm}:${ss}.${tenths}`;
}

export function formatTimeRange(start_s: number, end_s: number): string {
  return `${formatTimestamp(start_s)} → ${formatTimestamp(end_s)}`;
}

// MARK: - Existing DocumentTranslator Pure Helpers (100% Backwards-Compatible)

export function formatExactRational(num: number, den: number): string {
  if (!Number.isInteger(num) || !Number.isInteger(den) || den <= 0) {
    return `${num}/${den}`;
  }
  if (den === 1) {
    return num.toLocaleString("en-US");
  }
  let rem = den;
  let pow2 = 0;
  let pow5 = 0;
  while (rem % 2 === 0) {
    rem /= 2;
    pow2 += 1;
  }
  while (rem % 5 === 0) {
    rem /= 5;
    pow5 += 1;
  }
  if (rem === 1 && Math.max(pow2, pow5) <= 6) {
    const sign = num < 0 ? "-" : "";
    const absNum = Math.abs(num);
    const whole = Math.floor(absNum / den);
    let r = absNum % den;
    let frac = "";
    while (r !== 0 && frac.length < 6) {
      r *= 10;
      frac += String(Math.floor(r / den));
      r %= den;
    }
    return frac
      ? `${sign}${whole.toLocaleString("en-US")}.${frac}`
      : `${sign}${whole.toLocaleString("en-US")}`;
  }
  return `${num}/${den}`;
}

export function formatQuantityObligation(q: QuantityObligationV2): string {
  const prefixMap: Record<string, string> = {
    le: "≤ ",
    lt: "< ",
    ge: "≥ ",
    gt: "> ",
    approx: "≈ ",
  };
  const prefix = prefixMap[q.inequality] ?? "";
  let core = q.surface;
  if (q.value_num !== null && q.value_den !== null) {
    const lo = formatExactRational(q.value_num, q.value_den);
    if (q.range_hi_num !== null && q.range_hi_den !== null) {
      core = `${lo}–${formatExactRational(q.range_hi_num, q.range_hi_den)}`;
    } else {
      core = lo;
    }
  } else if (q.literal_id) {
    core = q.literal_id;
  }
  if (q.unit_canonical === "percent") {
    return `${prefix}${core}%`;
  }
  if (q.unit_canonical) {
    return `${prefix}${core} ${q.unit_canonical}`;
  }
  return `${prefix}${core}`;
}

export function getStatus6Meta(raw: string): {
  code: string;
  zhLabel: string;
  tone: "affirmed" | "negated" | "not-yet" | "prohibited" | "not-required" | "uncertain";
} {
  const norm = raw.trim().toUpperCase();
  switch (norm) {
    case "ASSERTED":
    case "AFFIRMED":
      return { code: "AFFIRMED", zhLabel: "肯定", tone: "affirmed" };
    case "NEGATED":
      return { code: "NEGATED", zhLabel: "否定", tone: "negated" };
    case "NOT_YET":
      return { code: "NOT_YET", zhLabel: "仲未", tone: "not-yet" };
    case "PROHIBITED":
      return { code: "PROHIBITED", zhLabel: "禁止", tone: "prohibited" };
    case "NOT_REQUIRED":
      return { code: "NOT_REQUIRED", zhLabel: "唔使", tone: "not-required" };
    case "UNSPECIFIED":
    case "UNCERTAIN":
    default:
      return { code: "UNCERTAIN", zhLabel: "未定／疑問", tone: "uncertain" };
  }
}

export function getActiveNmmCues(nmm: HKSLNMMControlsV2): string[] {
  const cues: string[] = [];
  if (nmm.neg_backward_tilt) cues.push("後仰否定");
  if (nmm.use_headshake && nmm.sign_language.toLowerCase() !== "hksl") {
    cues.push("搖頭否定");
  }
  if (nmm.polar_brow_raise) cues.push("是非問揚眉");
  if (nmm.wh_brow_raise_gaze) cues.push("疑問揚眉注視");
  if (nmm.conditional_brow_forward) cues.push("條件前傾");
  if (nmm.topic_brow_raise) cues.push("話題揚眉");
  if (nmm.role_shift_target) cues.push(`角色轉換 ${nmm.role_shift_target}`);
  return cues;
}

// MARK: - 6-Point Deterministic Verification Summarizer (Clean Terminology)

const SIX_POINT_CHECKS: ReadonlyArray<{ point: number; key: string; label: string; aliases: string[] }> = [
  { point: 1, key: "negation_polarity", label: "Negation & polarity", aliases: ["v1", "negation", "polarity", "status6"] },
  { point: 2, key: "numbers_quantities", label: "Numbers & quantities", aliases: ["v2", "quantities", "numbers", "numerals"] },
  { point: 3, key: "order_spans", label: "Clause order & source spans", aliases: ["v3", "spans", "order", "coverage"] },
  { point: 4, key: "spatial_loci", label: "Spatial loci & direction", aliases: ["v4", "loci", "spatial"] },
  { point: 5, key: "nmm", label: "HKSL non-manual markers", aliases: ["v5", "nmm", "grammar"] },
  { point: 6, key: "provenance", label: "Completeness & provenance", aliases: ["v6", "bilingual", "provenance"] },
];

export function summarizeSixPointVerification(
  verification: DocVerificationReport | null | undefined,
  opts: { abstain?: boolean; isHighStakes?: boolean; requiresHumanReview?: boolean } = {},
): SixPointVerificationSummary {
  const abstain = Boolean(opts.abstain);
  const isHighStakes = Boolean(opts.isHighStakes);

  if (!verification) {
    const requiresHumanReview = Boolean(opts.requiresHumanReview || abstain || isHighStakes);
    return {
      status: requiresHumanReview ? "review_required" : "unverified",
      passedCount: 0,
      totalPoints: 6,
      requiresHumanReview,
      headline: requiresHumanReview
        ? "Human-in-the-loop review required"
        : "Local preview — awaiting 6-point deterministic verification",
      checks: SIX_POINT_CHECKS.map((item) => ({
        point: item.point,
        key: item.key,
        label: item.label,
        passed: null,
        violationCount: 0,
      })),
      violations: [],
    };
  }

  const normalizedRules = new Map<string, { passed: boolean; violation_count: number }>();
  for (const [ruleName, info] of Object.entries(verification.rules ?? {})) {
    normalizedRules.set(ruleName.trim().toLowerCase(), info);
  }

  const checked = new Set((verification.checked_rules ?? []).map((r) => r.trim().toLowerCase()));
  const checks: SixPointCheckItem[] = SIX_POINT_CHECKS.map((item) => {
    let matched: { passed: boolean; violation_count: number } | undefined;
    for (const alias of item.aliases) {
      const hit = normalizedRules.get(alias);
      if (hit) {
        matched = hit;
        break;
      }
    }
    const matchingViolations = (verification.violations ?? []).filter((v) => {
      const r = v.rule.trim().toLowerCase();
      return item.aliases.some((alias) => r === alias || r.includes(alias));
    });
    const violationCount = Math.max(matched?.violation_count ?? 0, matchingViolations.length);
    const passed = violationCount > 0
      ? false
      : matched?.passed ?? (item.aliases.some((key) => checked.has(key)) ? verification.passed : null);

    return {
      point: item.point,
      key: item.key,
      label: item.label,
      passed,
      violationCount,
    };
  });

  const passedCount = checks.filter((c) => c.passed === true).length;
  const hasViolations = !verification.passed || passedCount !== checks.length ||
    (verification.violations?.length ?? 0) > 0;
  const requiresHumanReview = Boolean(
    opts.requiresHumanReview || abstain || hasViolations || isHighStakes,
  );

  const status: SixPointVerificationSummary["status"] =
    requiresHumanReview ? "review_required" : "verified";

  const headline =
    abstain || hasViolations
      ? "Human-in-the-loop review required — sign playback gated"
      : requiresHumanReview
        ? "6-point deterministic verification passed · Human-in-the-loop review recommended"
        : "6-point deterministic verification passed (6/6)";

  return {
    status,
    passedCount,
    totalPoints: 6,
    requiresHumanReview,
    headline,
    checks,
    violations: verification.violations ?? [],
  };
}

// MARK: - Capability Normalization & Fallback

const CAPABILITY_LABELS: Record<CapabilityKey, { label: string; shortLabel: string }> = {
  text: { label: "Direct text", shortLabel: "Text" },
  document: { label: "Documents (PDF / DOCX / HTML)", shortLabel: "PDF / DOCX" },
  subtitles: { label: "Subtitles (SRT / VTT)", shortLabel: "SRT / VTT" },
  image_ocr_or_vlm: { label: "Photos & OCR / VLM", shortLabel: "Image OCR" },
  audio_video_asr: { label: "Audio & Video ASR", shortLabel: "Audio / Video" },
};

const DEFAULT_OFFLINE_HINTS: Record<CapabilityKey, string> = {
  text: "Bridge offline — type Cantonese or English to preview local 3D sign playback.",
  document: "Bridge offline — start the local bridge service to parse PDF/DOCX files.",
  subtitles: "Built-in SRT/VTT parser active — drop captions to scrub cues directly on the 3D stage.",
  image_ocr_or_vlm: "Image OCR/VLM backend not configured — photo preview remains active with manual text entry.",
  audio_video_asr: "Audio/video ASR backend not configured — attach .srt/.vtt captions or configure on-premise ASR.",
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readString(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function readBoolean(value: unknown): boolean | null {
  return typeof value === "boolean" ? value : null;
}

export function buildOfflineCapabilities(): MultimodalCapabilitiesState {
  return {
    source: "offline",
    bridgeOnline: false,
    multimodalEndpointLive: false,
    deploymentMode: "Private on-premise",
    modalities: {
      text: {
        key: "text",
        ...CAPABILITY_LABELS.text,
        available: false,
        backend: null,
        mode: "offline",
        hint: DEFAULT_OFFLINE_HINTS.text,
      },
      document: {
        key: "document",
        ...CAPABILITY_LABELS.document,
        available: false,
        backend: null,
        mode: "offline",
        hint: DEFAULT_OFFLINE_HINTS.document,
      },
      subtitles: {
        key: "subtitles",
        ...CAPABILITY_LABELS.subtitles,
        available: true,
        backend: "Local parser",
        mode: "client_preview",
        hint: DEFAULT_OFFLINE_HINTS.subtitles,
      },
      image_ocr_or_vlm: {
        key: "image_ocr_or_vlm",
        ...CAPABILITY_LABELS.image_ocr_or_vlm,
        available: false,
        backend: null,
        mode: "offline",
        hint: DEFAULT_OFFLINE_HINTS.image_ocr_or_vlm,
      },
      audio_video_asr: {
        key: "audio_video_asr",
        ...CAPABILITY_LABELS.audio_video_asr,
        available: false,
        backend: null,
        mode: "offline",
        hint: DEFAULT_OFFLINE_HINTS.audio_video_asr,
      },
    },
  };
}

export function buildDocHealthFallbackCapabilities(
  health: DocHealthResponse,
): MultimodalCapabilitiesState {
  return {
    source: "doc_health_fallback",
    bridgeOnline: true,
    multimodalEndpointLive: false,
    deploymentMode: sanitizeDisplayLabel(health.license_firewall, "Private on-premise"),
    modalities: {
      text: {
        key: "text",
        ...CAPABILITY_LABELS.text,
        available: true,
        backend: "Document translation bridge",
        mode: "live",
        hint: null,
      },
      document: {
        key: "document",
        ...CAPABILITY_LABELS.document,
        available: true,
        backend: "Document ingestion bridge",
        mode: "live",
        hint: null,
      },
      subtitles: {
        key: "subtitles",
        ...CAPABILITY_LABELS.subtitles,
        available: true,
        backend: "Local + bridge",
        mode: "client_preview",
        hint: "Client-side timeline parser active; cues are verified through the document bridge.",
      },
      image_ocr_or_vlm: {
        key: "image_ocr_or_vlm",
        ...CAPABILITY_LABELS.image_ocr_or_vlm,
        available: false,
        backend: null,
        mode: "unconfigured",
        hint: "Restart bridge with multimodal OCR/VLM enabled to extract text from photos.",
      },
      audio_video_asr: {
        key: "audio_video_asr",
        ...CAPABILITY_LABELS.audio_video_asr,
        available: false,
        backend: null,
        mode: "unconfigured",
        hint: "Configure an on-premise ASR backend on the bridge to transcribe audio/video.",
      },
    },
  };
}

function readStringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value
    .map((item) => (typeof item === "string" ? item.trim() : ""))
    .filter(Boolean);
}

export function normalizeMultimodalCapabilities(
  raw: unknown,
): MultimodalCapabilitiesState {
  if (!isRecord(raw)) {
    return buildOfflineCapabilities();
  }

  const modalitiesNode = isRecord(raw.modalities)
    ? raw.modalities
    : isRecord(raw.capabilities)
      ? raw.capabilities
      : raw;
  const backendsNode = isRecord(raw.backends) ? raw.backends : null;
  const availableList = Array.isArray(raw.available_modalities)
    ? new Set(raw.available_modalities.map((v) => String(v).trim().toLowerCase()))
    : null;

  const lookupEntry = (key: CapabilityKey): unknown => {
    if (key in modalitiesNode) return modalitiesNode[key];
    if (key === "text" && "document" in modalitiesNode) return modalitiesNode.document;
    if (key === "image_ocr_or_vlm" && "image" in modalitiesNode) return modalitiesNode.image;
    if (key === "audio_video_asr") {
      if ("audio" in modalitiesNode || "video" in modalitiesNode) {
        return Boolean(modalitiesNode.audio || modalitiesNode.video);
      }
    }
    return undefined;
  };

  const lookupBackendNames = (key: CapabilityKey): string | null => {
    if (!backendsNode) return null;
    const direct = readString(backendsNode[key]);
    if (direct) return direct;
    const directList = readStringList(backendsNode[key]);
    if (directList.length > 0) return directList.join(" + ");
    if (key === "image_ocr_or_vlm") {
      const ocrList = readStringList(backendsNode.ocr);
      if (ocrList.length > 0) return ocrList.join(" + ");
      return readString(backendsNode.ocr);
    }
    if (key === "audio_video_asr") {
      const asrList = readStringList(backendsNode.asr);
      if (asrList.length > 0) return asrList.join(" + ");
      return readString(backendsNode.asr);
    }
    if (key === "text" || key === "document") {
      return modalitiesNode.document === true ? "Document pipeline" : null;
    }
    if (key === "subtitles") {
      return modalitiesNode.subtitles === true ? "SRT / WebVTT parser" : null;
    }
    return null;
  };

  const deriveHintFromBackends = (key: CapabilityKey): string | null => {
    if (!backendsNode) return null;
    if (key === "image_ocr_or_vlm") {
      const vlmState = readString(backendsNode.vlm_endpoint);
      if (vlmState === "blocked_by_privacy") {
        return "Remote VLM endpoint blocked by private on-premise policy — use a local VLM or Tesseract.";
      }
      if (backendsNode.pillow === false) {
        return "Install Pillow + Tesseract or configure a local VLM endpoint to enable photo OCR.";
      }
      return "Configure local Tesseract or a private on-premise VLM endpoint to extract text from photos.";
    }
    if (key === "audio_video_asr") {
      const asrState = readString(backendsNode.asr_endpoint);
      if (asrState === "blocked_by_privacy") {
        return "Remote ASR endpoint blocked by private on-premise policy — use local Whisper or a local ASR endpoint.";
      }
      if (backendsNode.ffmpeg === false) {
        return "Install ffmpeg and a local ASR backend to transcribe audio/video, or upload .srt/.vtt subtitles.";
      }
      return "Configure a local Whisper or private on-premise ASR backend, or upload .srt/.vtt subtitles.";
    }
    return null;
  };

  const parseEntry = (key: CapabilityKey): ModalityCapabilityStatus => {
    const entry = lookupEntry(key);
    const fallbackBackend = lookupBackendNames(key);
    let available = false;
    let backend: string | null = fallbackBackend;
    let hint: string | null = null;

    if (typeof entry === "boolean") {
      available = entry;
    } else if (typeof entry === "string") {
      available = entry.trim().length > 0 && entry.trim().toLowerCase() !== "unavailable";
      backend = available ? entry.trim() : null;
    } else if (isRecord(entry)) {
      const explicitAvail =
        readBoolean(entry.available) ??
        readBoolean(entry.enabled) ??
        readBoolean(entry.ready);
      const statusText = readString(entry.status)?.toLowerCase();
      backend =
        readString(entry.backend) ??
        readString(entry.active_backend) ??
        readString(entry.provider) ??
        (Array.isArray(entry.backends) && entry.backends.length > 0
          ? readString(entry.backends[0])
          : null) ??
        fallbackBackend;
      hint = readString(entry.hint) ?? readString(entry.reason) ?? readString(entry.message);
      if (explicitAvail !== null) {
        available = explicitAvail;
      } else if (statusText) {
        available = statusText === "ok" || statusText === "ready" || statusText === "available";
      } else {
        available = Boolean(backend);
      }
    } else if (availableList) {
      available = availableList.has(key);
    }

    if (key === "subtitles" && !available) {
      return {
        key,
        ...CAPABILITY_LABELS[key],
        available: true,
        backend: "Local parser",
        mode: "client_preview",
        hint: hint ?? DEFAULT_OFFLINE_HINTS.subtitles,
      };
    }

    const resolvedHint =
      hint ?? deriveHintFromBackends(key) ?? DEFAULT_OFFLINE_HINTS[key];

    return {
      key,
      ...CAPABILITY_LABELS[key],
      available,
      backend: available && backend ? sanitizeDisplayLabel(backend, backend) : null,
      mode: available ? "live" : "unconfigured",
      hint: available ? null : sanitizeDisplayLabel(resolvedHint, DEFAULT_OFFLINE_HINTS[key]),
    };
  };

  return {
    source: "multimodal_api",
    bridgeOnline: true,
    multimodalEndpointLive: true,
    deploymentMode: sanitizeDisplayLabel(
      readString(raw.deployment_mode) ?? readString(raw.license_firewall),
      "Private on-premise",
    ),
    modalities: {
      text: parseEntry("text"),
      document: parseEntry("document"),
      subtitles: parseEntry("subtitles"),
      image_ocr_or_vlm: parseEntry("image_ocr_or_vlm"),
      audio_video_asr: parseEntry("audio_video_asr"),
    },
  };
}

// MARK: - HTTP Error Helper & Legacy `/api/v3/doc` Calls

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown; message?: unknown };
    if (typeof data.detail === "string" && data.detail.trim()) {
      return sanitizeDisplayLabel(data.detail, data.detail);
    }
    if (isRecord(data.detail)) {
      const nestedMsg = readString(data.detail.message) ?? readString(data.detail.detail);
      if (nestedMsg) return sanitizeDisplayLabel(nestedMsg, nestedMsg);
    }
    if (Array.isArray(data.detail) && data.detail.length > 0) {
      const first = data.detail[0] as { msg?: string };
      if (first?.msg) return sanitizeDisplayLabel(first.msg, first.msg);
    }
    if (typeof data.message === "string" && data.message.trim()) {
      return sanitizeDisplayLabel(data.message, data.message);
    }
  } catch {
    /* Fall through to status text */
  }
  return res.statusText || `HTTP ${res.status}`;
}

export async function fetchDocHealth(
  signal?: AbortSignal,
): Promise<DocHealthResponse> {
  const res = await fetch("/api/v3/doc/health", { signal });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as DocHealthResponse;
}

export async function fetchMultimodalCapabilities(
  signal?: AbortSignal,
): Promise<MultimodalCapabilitiesState> {
  try {
    const res = await fetch("/api/v3/multimodal/capabilities", { signal });
    if (res.ok) {
      return normalizeMultimodalCapabilities(await res.json());
    }
    if (res.status !== 404 && res.status !== 405 && res.status !== 501) {
      // Non-404 backend failure: still try doc/health so UI remains honest and functional.
    }
  } catch (err) {
    if (signal?.aborted) throw err;
  }

  try {
    const health = await fetchDocHealth(signal);
    if (health.status === "ok") {
      return buildDocHealthFallbackCapabilities(health);
    }
  } catch (err) {
    if (signal?.aborted) throw err;
  }

  return buildOfflineCapabilities();
}

export async function translateDocumentText(
  req: DocTranslateRequest,
  signal?: AbortSignal,
): Promise<DocTranslateResponse> {
  const res = await fetch("/api/v3/doc/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text: req.text,
      format: req.format ?? "auto",
      sign_language: req.sign_language ?? "hksl",
      domain: req.domain ?? "general",
      civic_strict: Boolean(req.civic_strict),
      ...(req.tier_hint ? { tier_hint: req.tier_hint } : {}),
      ...(req.doc_id ? { doc_id: req.doc_id } : {}),
      language: req.language ?? "yue-Hant-HK",
    }),
    signal,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as DocTranslateResponse;
}

export async function uploadDocumentFile(
  file: File,
  opts: {
    sign_language?: string;
    domain?: DocDomain;
    civic_strict?: boolean;
    tier_hint?: string | null;
    pdf_backend?: string;
    language?: string;
  } = {},
  signal?: AbortSignal,
): Promise<DocTranslateResponse> {
  if (file.size === 0) {
    throw new Error("Uploaded file is empty.");
  }
  if (file.size > MAX_DOC_UPLOAD_BYTES) {
    throw new Error("Uploaded file exceeds the 10 MB limit.");
  }
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("sign_language", opts.sign_language ?? "hksl");
  form.append("domain", opts.domain ?? "general");
  form.append("civic_strict", opts.civic_strict ? "true" : "false");
  form.append("pdf_backend", opts.pdf_backend ?? "auto");
  form.append("language", opts.language ?? "yue-Hant-HK");
  if (opts.tier_hint) {
    form.append("tier_hint", opts.tier_hint);
  }

  const res = await fetch("/api/v3/doc/upload", {
    method: "POST",
    body: form,
    signal,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as DocTranslateResponse;
}

// MARK: - Multimodal Response Normalization & Upload Orchestration

export function docResponseToMultimodalResult(
  res: DocTranslateResponse,
  opts: {
    modality?: MultimodalKind;
    fallbackMode?: MultimodalResultFallback;
    statusNote?: string | null;
    fileName?: string | null;
  } = {},
): MultimodalTranslationResult {
  const extractedText = res.redacted_excerpt || res.clauses.map((c) => c.text).join("\n");
  const extractedBlocks = extractedText
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean);
  const requiresHumanReview = Boolean(
    res.abstain || res.is_high_stakes || !res.verification?.passed,
  );

  return {
    modality: opts.modality ?? (opts.fileName ? "document" : "text"),
    document_id: res.document_id,
    source_format: res.source_format,
    ingestor_backend: sanitizeDisplayLabel(res.ingestor_backend, "Document pipeline"),
    sign_language: res.sign_language,
    domain: res.domain,
    tier_used: res.tier_used,
    initial_tier: res.initial_tier,
    escalated_from: res.escalated_from,
    escalation_reason: res.escalation_reason,
    latency_ms: res.latency_ms,
    block_count: res.block_count,
    pii_span_count: res.pii_span_count,
    extracted_text: extractedText,
    extracted_blocks: extractedBlocks,
    clauses: res.clauses ?? [],
    quantities: res.quantities ?? [],
    segments: [],
    verification: res.verification ?? null,
    abstain: Boolean(res.abstain),
    abstain_reason: res.abstain_reason,
    abstain_reasons: res.abstain_reasons ?? [],
    is_high_stakes: Boolean(res.is_high_stakes),
    requires_human_review: requiresHumanReview,
    frames_emitted_allowed: Boolean(res.frames_emitted_allowed),
    fallbackMode: opts.fallbackMode ?? "none",
    statusNote: opts.statusNote ?? null,
    fileName: opts.fileName ?? null,
  };
}

function normalizeSegment(
  rawSeg: unknown,
  idx: number,
): MultimodalTimelineSegment | null {
  if (!isRecord(rawSeg)) return null;
  const start_s = typeof rawSeg.start_s === "number" ? rawSeg.start_s : Number(rawSeg.start ?? 0);
  const end_s = typeof rawSeg.end_s === "number" ? rawSeg.end_s : Number(rawSeg.end ?? start_s);
  const text = readString(rawSeg.text) ?? "";
  if (!text) return null;

  const nested = isRecord(rawSeg.translation) ? rawSeg.translation : null;
  const rawClauses = Array.isArray(rawSeg.clauses)
    ? (rawSeg.clauses as DocClausePlanV2[])
    : nested && Array.isArray(nested.clauses)
      ? (nested.clauses as DocClausePlanV2[])
      : [];
  const rawQuantities = Array.isArray(rawSeg.quantities)
    ? (rawSeg.quantities as QuantityObligationV2[])
    : nested && Array.isArray(nested.quantities)
      ? (nested.quantities as QuantityObligationV2[])
      : rawClauses.flatMap((c) => c.quantities ?? []);
  const verification = isRecord(rawSeg.verification)
    ? (rawSeg.verification as unknown as DocVerificationReport)
    : nested && isRecord(nested.verification)
      ? (nested.verification as unknown as DocVerificationReport)
      : null;

  const verified =
    readBoolean(rawSeg.verified) ??
    (verification ? Boolean(verification.passed) : null);
  const abstain =
    Boolean(rawSeg.abstain || nested?.abstain ||
      rawSeg.frames_emitted_allowed === false || nested?.frames_emitted_allowed === false);
  const is_high_stakes =
    readBoolean(rawSeg.is_high_stakes) ??
    (nested ? readBoolean(nested.is_high_stakes) : null) ??
    false;
  const abstain_reason =
    readString(rawSeg.abstain_reason) ??
    (nested ? readString(nested.abstain_reason) : null);

  return {
    id: readString(rawSeg.segment_id) ?? `seg-${idx + 1}`,
    index: idx + 1,
    start_s: Number.isFinite(start_s) ? start_s : 0,
    end_s: Number.isFinite(end_s) ? end_s : start_s,
    text,
    clauses: rawClauses,
    quantities: rawQuantities,
    verified,
    abstain,
    is_high_stakes,
    abstain_reason,
    verification,
  };
}

function aggregateSegmentVerifications(
  segments: MultimodalTimelineSegment[],
): DocVerificationReport | null {
  const reports = segments
    .map((s) => s.verification)
    .filter((v): v is DocVerificationReport => v !== null);
  if (!reports.length) return null;
  const checkedSet = new Set<string>();
  const rules: Record<string, { passed: boolean; violation_count: number }> = {};
  const violations: DocVerificationViolation[] = [];
  for (const rep of reports) {
    for (const r of rep.checked_rules ?? []) checkedSet.add(r);
    for (const [k, info] of Object.entries(rep.rules ?? {})) {
      const prev = rules[k];
      rules[k] = prev
        ? {
            passed: prev.passed && info.passed,
            violation_count: prev.violation_count + info.violation_count,
          }
        : { passed: info.passed, violation_count: info.violation_count };
    }
    violations.push(...(rep.violations ?? []));
  }
  return {
    passed: reports.length === segments.length &&
      reports.every((r) => summarizeSixPointVerification(r).status === "verified") &&
      violations.length === 0,
    checked_rules: Array.from(checkedSet),
    rules,
    violations,
  };
}

export function normalizeMultimodalTranslateResponse(
  raw: unknown,
  fallbackMeta: {
    modality: MultimodalKind;
    signLanguage: string;
    domain: string;
    fileName?: string | null;
  },
): MultimodalTranslationResult {
  if (!isRecord(raw)) {
    throw new Error("Invalid multimodal translation response.");
  }

  // Handle nested `translation` / `plan` / `ledger` shapes seamlessly.
  const nestedDoc = isRecord(raw.translation) ? raw.translation : null;
  const planObj = isRecord(raw.plan) ? raw.plan : null;
  const ledgerObj = isRecord(raw.ledger) ? raw.ledger : null;

  const rawSegments = Array.isArray(raw.segments) ? raw.segments : [];
  const segments = rawSegments
    .map((seg, i) => normalizeSegment(seg, i))
    .filter((seg): seg is MultimodalTimelineSegment => seg !== null);

  const clauses: DocClausePlanV2[] = Array.isArray(raw.clauses)
    ? (raw.clauses as DocClausePlanV2[])
    : Array.isArray(raw.plan)
      ? (raw.plan as DocClausePlanV2[])
      : planObj && Array.isArray(planObj.clauses)
        ? (planObj.clauses as DocClausePlanV2[])
        : nestedDoc && Array.isArray(nestedDoc.clauses)
          ? (nestedDoc.clauses as DocClausePlanV2[])
          : segments.flatMap((seg) => seg.clauses);

  const quantities: QuantityObligationV2[] = Array.isArray(raw.quantities)
    ? (raw.quantities as QuantityObligationV2[])
    : ledgerObj && Array.isArray(ledgerObj.quantities)
      ? (ledgerObj.quantities as QuantityObligationV2[])
      : nestedDoc && Array.isArray(nestedDoc.quantities)
        ? (nestedDoc.quantities as QuantityObligationV2[])
        : segments.flatMap((seg) => seg.quantities);

  const verification = isRecord(raw.verification)
    ? (raw.verification as unknown as DocVerificationReport)
    : nestedDoc && isRecord(nestedDoc.verification)
      ? (nestedDoc.verification as unknown as DocVerificationReport)
      : aggregateSegmentVerifications(segments);

  const extractedText =
    readString(raw.extracted_text) ??
    readString(raw.redacted_excerpt) ??
    (nestedDoc ? readString(nestedDoc.redacted_excerpt) : null) ??
    (segments.length > 0
      ? segments.map((s) => s.text).join("\n")
      : clauses.map((c) => c.text).join("\n"));

  const extractedBlocks = Array.isArray(raw.extracted_blocks)
    ? raw.extracted_blocks.map((b) => String(b).trim()).filter(Boolean)
    : extractedText
      ? extractedText
          .split(/\n{2,}/)
          .map((b) => b.trim())
          .filter(Boolean)
      : [];

  const abstain = Boolean(
    raw.abstain || nestedDoc?.abstain || segments.some((s) => s.abstain),
  );
  const isHighStakes = Boolean(
    raw.is_high_stakes || nestedDoc?.is_high_stakes || segments.some((s) => s.is_high_stakes),
  );
  const requiresHumanReview = Boolean(
    readBoolean(raw.requires_human_review) ||
      readBoolean(raw.human_review_required) ||
      readBoolean(raw.human_in_the_loop_escalation) ||
      abstain || isHighStakes || !verification?.passed ||
      readBoolean(raw.frames_emitted_allowed) === false,
  );

  const rawModality = readString(raw.modality)?.toLowerCase();
  const resolvedModality: MultimodalKind =
    rawModality === "text" ||
    rawModality === "document" ||
    rawModality === "image" ||
    rawModality === "subtitles" ||
    rawModality === "audio_video"
      ? rawModality
      : segments.length > 0 && fallbackMeta.modality === "document"
        ? "subtitles"
        : fallbackMeta.modality;

  return {
    modality: resolvedModality,
    document_id: readString(raw.document_id) ?? `mm_${Date.now()}`,
    source_format:
      readString(raw.source_format) ??
      extractFileExtension(fallbackMeta.fileName ?? "") ??
      resolvedModality,
    ingestor_backend: sanitizeDisplayLabel(
      readString(raw.ingestor_backend) ?? readString(raw.backend),
      "Private on-premise pipeline",
    ),
    sign_language: readString(raw.sign_language) ?? fallbackMeta.signLanguage,
    domain: readString(raw.domain) ?? fallbackMeta.domain,
    tier_used: readString(raw.tier_used) ?? readString(raw.tier) ?? "auto",
    initial_tier: readString(raw.initial_tier) ?? "auto",
    escalated_from: readString(raw.escalated_from),
    escalation_reason: readString(raw.escalation_reason),
    latency_ms: typeof raw.latency_ms === "number" ? raw.latency_ms : null,
    block_count:
      typeof raw.block_count === "number"
        ? raw.block_count
        : Math.max(extractedBlocks.length, segments.length, clauses.length),
    pii_span_count: typeof raw.pii_span_count === "number" ? raw.pii_span_count : 0,
    extracted_text: extractedText,
    extracted_blocks: extractedBlocks,
    clauses,
    quantities,
    segments,
    verification,
    abstain,
    abstain_reason: readString(raw.abstain_reason),
    abstain_reasons: Array.isArray(raw.abstain_reasons)
      ? raw.abstain_reasons.map((r) => String(r))
      : [],
    is_high_stakes: isHighStakes,
    requires_human_review: requiresHumanReview,
    frames_emitted_allowed: !abstain && raw.frames_emitted_allowed !== false &&
      nestedDoc?.frames_emitted_allowed !== false && verification?.passed === true,
    fallbackMode: "none",
    statusNote: null,
    fileName: fallbackMeta.fileName ?? null,
  };
}

export interface MultimodalUploadOptions {
  domain?: DocDomain;
  tier?: MultimodalTierOption;
  sign_language?: string;
  civic_strict?: boolean;
  language?: string;
}

export function buildMultimodalFormData(
  file: File,
  opts: MultimodalUploadOptions = {},
): FormData {
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("domain", opts.domain ?? "general");
  const tier = opts.tier ?? "auto";
  form.append("tier", tier);
  if (tier !== "auto") {
    form.append("tier_hint", tier);
  }
  form.append("sign_language", opts.sign_language ?? "hksl");
  form.append("civic_strict", opts.civic_strict ? "true" : "false");
  form.append("language", opts.language ?? "yue-Hant-HK");
  return form;
}

export function buildClientSubtitleResult(
  rawText: string,
  opts: {
    fileName: string;
    signLanguage: string;
    domain: DocDomain;
    statusNote?: string;
  },
): MultimodalTranslationResult {
  const parsed = parseSubtitles(rawText, opts.fileName);
  if (parsed.cues.length === 0) {
    throw new Error("No valid timestamped cues found in this SRT/VTT file.");
  }
  const segments: MultimodalTimelineSegment[] = parsed.cues.map((cue) => ({
    id: cue.id,
    index: cue.index,
    start_s: cue.start_s,
    end_s: cue.end_s,
    text: cue.text,
    clauses: [],
    quantities: [],
    verified: null,
    abstain: false,
    is_high_stakes: false,
    abstain_reason: null,
    verification: null,
  }));

  return {
    modality: "subtitles",
    document_id: `local_${parsed.format}_${Date.now()}`,
    source_format: parsed.format,
    ingestor_backend: "Built-in browser SRT/VTT parser",
    sign_language: opts.signLanguage,
    domain: opts.domain,
    tier_used: "client_preview",
    initial_tier: "client_preview",
    escalated_from: null,
    escalation_reason: null,
    latency_ms: 1,
    block_count: segments.length,
    pii_span_count: 0,
    extracted_text: segments.map((s) => s.text).join("\n"),
    extracted_blocks: segments.map((s) => s.text),
    clauses: [],
    quantities: [],
    segments,
    verification: null,
    abstain: false,
    abstain_reason: null,
    abstain_reasons: [],
    is_high_stakes: false,
    requires_human_review: false,
    frames_emitted_allowed: true,
    fallbackMode: "client_subtitle_preview",
    statusNote:
      opts.statusNote ??
      "Instant client-side subtitle timeline active. Click any cue to send directly to the 3D HKSL stage.",
    fileName: opts.fileName,
  };
}

export async function translateMultimodalFile(
  file: File,
  opts: MultimodalUploadOptions = {},
  signal?: AbortSignal,
): Promise<MultimodalTranslationResult> {
  if (file.size === 0) {
    throw new Error("Uploaded file is empty.");
  }
  const modality = detectModalityFromFile(file);
  if (!modality) {
    throw new Error(
      `Unsupported file format (${file.name}). Supported: PDF, DOCX, TXT, MD, HTML, PNG, JPG, WEBP, SRT, VTT, MP3, WAV, M4A, MP4, MOV.`,
    );
  }
  const maxBytes =
    modality === "audio_video"
      ? MAX_MEDIA_UPLOAD_BYTES
      : modality === "image"
        ? MAX_IMAGE_UPLOAD_BYTES
        : MAX_DOC_UPLOAD_BYTES;
  if (file.size > maxBytes) {
    throw new Error(
      `Uploaded file exceeds the ${Math.round(maxBytes / (1024 * 1024))} MB limit.`,
    );
  }

  const signLanguage = opts.sign_language ?? "hksl";
  const domain = opts.domain ?? "general";
  const form = buildMultimodalFormData(file, opts);

  let endpointMissingOrOffline = false;
  let backendFailureMessage: string | null = null;

  try {
    const res = await fetch("/api/v3/multimodal/translate", {
      method: "POST",
      body: form,
      signal,
    });
    if (res.ok) {
      return normalizeMultimodalTranslateResponse(await res.json(), {
        modality,
        signLanguage,
        domain,
        fileName: file.name,
      });
    }
    if (res.status === 404 || res.status === 405 || res.status === 501 || res.status === 503) {
      endpointMissingOrOffline = true;
      backendFailureMessage = await parseErrorDetail(res);
    } else {
      throw new Error(await parseErrorDetail(res));
    }
  } catch (err) {
    if (signal?.aborted) throw err;
    if (err instanceof TypeError || endpointMissingOrOffline) {
      endpointMissingOrOffline = true;
    } else {
      throw err;
    }
  }

  // Graceful fallback paths when `/api/v3/multimodal/translate` is not live yet or bridge is offline.
  if (modality === "document") {
    const docRes = await uploadDocumentFile(
      file,
      {
        sign_language: signLanguage,
        domain,
        civic_strict: opts.civic_strict,
        tier_hint: opts.tier && opts.tier !== "auto" ? opts.tier : null,
        language: opts.language,
      },
      signal,
    );
    return docResponseToMultimodalResult(docRes, {
      modality: "document",
      fallbackMode: "doc_upload_fallback",
      statusNote:
        "Translated using the document upload endpoint.",
      fileName: file.name,
    });
  }

  if (modality === "subtitles") {
    const rawText = await file.text();
    const localResult = buildClientSubtitleResult(rawText, {
      fileName: file.name,
      signLanguage,
      domain,
    });

    // Attempt lightweight 6-point verification on combined subtitle text via /api/v3/doc/translate if reachable.
    try {
      const combined = localResult.segments.map((s) => s.text).join("\n");
      const docVerify = await translateDocumentText(
        {
          text: combined,
          format: "txt",
          sign_language: signLanguage,
          domain,
          civic_strict: opts.civic_strict,
          tier_hint: opts.tier && opts.tier !== "auto" ? opts.tier : null,
          language: opts.language,
        },
        signal,
      );
      return {
        ...localResult,
        ingestor_backend: "Built-in SRT/VTT parser + bridge verifier",
        tier_used: docVerify.tier_used,
        latency_ms: docVerify.latency_ms,
        pii_span_count: docVerify.pii_span_count,
        clauses: docVerify.clauses,
        quantities: docVerify.quantities,
        verification: docVerify.verification,
        abstain: docVerify.abstain,
        abstain_reason: docVerify.abstain_reason,
        abstain_reasons: docVerify.abstain_reasons,
        is_high_stakes: docVerify.is_high_stakes,
        requires_human_review: Boolean(
          docVerify.abstain || docVerify.is_high_stakes || !docVerify.verification.passed,
        ),
        frames_emitted_allowed: docVerify.frames_emitted_allowed,
        segments: localResult.segments.map((seg) => ({
          ...seg,
          verified: docVerify.verification.passed,
          abstain: docVerify.abstain,
          is_high_stakes: docVerify.is_high_stakes,
        })),
        fallbackMode: "client_subtitle_with_bridge_verify",
        statusNote:
          "Timeline parsed locally and verified through the document bridge. Click any cue to play on the 3D HKSL stage.",
      };
    } catch (error) {
      if (signal?.aborted) throw error;
      return localResult;
    }
  }

  if (modality === "image") {
    return {
      modality: "image",
      document_id: `preview_img_${Date.now()}`,
      source_format: extractFileExtension(file.name) || "image",
      ingestor_backend: "Local image preview (OCR/VLM unavailable)",
      sign_language: signLanguage,
      domain,
      tier_used: "unconfigured",
      initial_tier: "unconfigured",
      escalated_from: null,
      escalation_reason: null,
      latency_ms: null,
      block_count: 0,
      pii_span_count: 0,
      extracted_text: "",
      extracted_blocks: [],
      clauses: [],
      quantities: [],
      segments: [],
      verification: null,
      abstain: false,
      abstain_reason: null,
      abstain_reasons: [],
      is_high_stakes: false,
      requires_human_review: true,
      frames_emitted_allowed: false,
      fallbackMode: "image_preview_only",
      statusNote:
        backendFailureMessage
          ? `Image OCR/VLM backend unavailable (${backendFailureMessage}). Photo preview is loaded — paste or transcribe text below to verify and sign.`
          : "Image OCR/VLM backend is offline or unconfigured. Photo preview is loaded — paste or transcribe text below to verify and sign.",
      fileName: file.name,
    };
  }

  return {
    modality: "audio_video",
    document_id: `preview_media_${Date.now()}`,
    source_format: extractFileExtension(file.name) || "media",
    ingestor_backend: "Local media player (ASR unavailable)",
    sign_language: signLanguage,
    domain,
    tier_used: "unconfigured",
    initial_tier: "unconfigured",
    escalated_from: null,
    escalation_reason: null,
    latency_ms: null,
    block_count: 0,
    pii_span_count: 0,
    extracted_text: "",
    extracted_blocks: [],
    clauses: [],
    quantities: [],
    segments: [],
    verification: null,
    abstain: false,
    abstain_reason: null,
    abstain_reasons: [],
    is_high_stakes: false,
    requires_human_review: true,
    frames_emitted_allowed: false,
    fallbackMode: "media_preview_only",
    statusNote:
      backendFailureMessage
        ? `Audio/video ASR backend unavailable (${backendFailureMessage}). Drop a matching .srt/.vtt subtitle track for instant synchronized 3D cue playback.`
        : "Audio/video ASR backend is offline or unconfigured. Drop a matching .srt/.vtt subtitle track for instant synchronized 3D cue playback.",
    fileName: file.name,
  };
}

export async function translateMultimodalText(
  req: DocTranslateRequest,
  signal?: AbortSignal,
): Promise<MultimodalTranslationResult> {
  const docRes = await translateDocumentText(req, signal);
  return docResponseToMultimodalResult(docRes, {
    modality: "text",
    fallbackMode: "none",
    statusNote: null,
    fileName: null,
  });
}
