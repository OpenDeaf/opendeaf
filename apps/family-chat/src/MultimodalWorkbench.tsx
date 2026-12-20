import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type ReactNode,
} from "react";
import { type PhraseEntry } from "@opendeaf/phrase-match";
import { AvatarPlayer } from "./AvatarPlayer";
import {
  DEFAULT_NEURAL_MAX_SLT_FRAMES,
  DEFAULT_NEURAL_MAX_TEXT_TOKENS,
  SUPPORTED_NEURAL_SIGN_LANGUAGES,
  advancePlanGeneration,
  api,
  evaluateSourceAndCaptionEligibility,
  localPlan,
  resolveCaptionDisplay,
  resolveFamilyChatPlayback,
  textMatches,
  type NeuralClipState,
  type Plan,
  type PlanGeneration,
  type Script,
  type SettledPlanState,
  type Spoken,
} from "./domain";
import { requestNeuralSignClip } from "./FamilyChat";
import {
  ACCEPT_BY_MODALITY,
  buildClientSubtitleResult,
  buildOfflineCapabilities,
  detectModalityFromFile,
  fetchMultimodalCapabilities,
  formatQuantityObligation,
  formatTimeRange,
  formatTimestamp,
  getActiveNmmCues,
  getStatus6Meta,
  isVideoFile,
  modalityToCapabilityKey,
  summarizeSixPointVerification,
  translateMultimodalFile,
  translateMultimodalText,
  type CapabilityKey,
  type DocDomain,
  type ModalityCapabilityStatus,
  type MultimodalCapabilitiesState,
  type MultimodalKind,
  type MultimodalTierOption,
  type MultimodalTimelineSegment,
  type MultimodalTranslationResult,
  type SixPointVerificationSummary,
} from "./multimodal";

// MARK: - Minimal Stroke Icons (Zero External Dependencies)

function IconUpload() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="17 8 12 3 7 8" />
      <line x1="12" y1="3" x2="12" y2="15" />
    </svg>
  );
}

function IconDoc() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
      <polyline points="14 2 14 8 20 8" />
      <line x1="16" y1="13" x2="8" y2="13" />
      <line x1="16" y1="17" x2="8" y2="17" />
    </svg>
  );
}

function IconImage() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
      <circle cx="8.5" cy="8.5" r="1.5" />
      <polyline points="21 15 16 10 5 21" />
    </svg>
  );
}

function IconSubtitles() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="2" y="4" width="20" height="16" rx="2" />
      <line x1="6" y1="13" x2="11" y2="13" />
      <line x1="14" y1="13" x2="18" y2="13" />
      <line x1="6" y1="16" x2="14" y2="16" />
    </svg>
  );
}

function IconMedia() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polygon points="23 7 16 12 23 17 23 7" />
      <rect x="1" y="5" width="15" height="14" rx="2" ry="2" />
    </svg>
  );
}

function IconText() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="4 7 4 4 20 4 20 7" />
      <line x1="9" y1="20" x2="15" y2="20" />
      <line x1="12" y1="4" x2="12" y2="20" />
    </svg>
  );
}

function IconPlay() {
  return (
    <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <polygon points="5 3 19 12 5 21 5 3" />
    </svg>
  );
}

function IconShieldCheck() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
      <polyline points="9 12 11 14 15 10" />
    </svg>
  );
}

function IconAlert() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
      <line x1="12" y1="9" x2="12" y2="13" />
      <line x1="12" y1="17" x2="12.01" y2="17" />
    </svg>
  );
}

// MARK: - Sample Presets (Instant Interactive Demos)

const SAMPLE_SRT_TRACK = `1
00:00:00,000 --> 00:00:03,200
食飯

2
00:00:03,200 --> 00:00:06,800
你好，歡迎使用 OpenDeaf 香港手語翻譯。

3
00:00:06,800 --> 00:00:10,500
請於星期五上午九點半到達專科門診。

4
00:00:10,500 --> 00:00:14,000
謝謝大家，有需要請致電 1823 查詢。
`;

const SAMPLE_DOCS: Array<{
  id: string;
  label: string;
  domain: DocDomain;
  strict: boolean;
  text: string;
}> = [
  {
    id: "civic",
    label: "長者津貼通告",
    domain: "civic",
    strict: true,
    text: "# 香港特區政府長者津貼通告\n\n本計劃不斷進步，每名合資格長者可獲 HK$12,500 津貼。\n現時仲未截止，長者唔使親身排隊，查詢請致電 1823。",
  },
  {
    id: "medical",
    label: "醫院轉介通知",
    domain: "medical",
    strict: true,
    text: "病人畀醫生轉介到專科門診覆診。\n請於 2026年5月15日 上午 9:30 到達，檢查前 8 小時不得進食。",
  },
  {
    id: "news",
    label: "港聞交通消息",
    domain: "news",
    strict: false,
    text: "今日天氣幾好，市民可以去公園散步。\n港鐵維持正常班次，車費維持 HK$12，恒指上升 15.5%。",
  },
];

type ModalityFilter = "all" | MultimodalKind;

const CAPABILITY_ORDER: CapabilityKey[] = [
  "text",
  "document",
  "subtitles",
  "image_ocr_or_vlm",
  "audio_video_asr",
];

// MARK: - Sub-Components (Exported for Focused Testing & Reuse)

export function CapabilityStrip({
  capabilities,
  loading = false,
}: {
  capabilities: MultimodalCapabilitiesState;
  loading?: boolean;
}) {
  const unavailableHints = CAPABILITY_ORDER.map((k) => capabilities.modalities[k])
    .filter((item) => item.mode === "unconfigured" || item.mode === "offline")
    .map((item) => item.hint)
    .filter((h): h is string => Boolean(h));

  const primaryHint =
    capabilities.source === "offline"
      ? "Local bridge offline — client-side SRT/VTT timeline and local 3D sign stage remain active; start the bridge for PDF/DOCX, OCR/VLM, or ASR."
      : unavailableHints[0] ?? null;

  return (
    <div className="mm-cap-bar" aria-label="Multimodal backend capabilities">
      <div className="mm-cap-pills">
        {CAPABILITY_ORDER.map((key) => {
          const cap: ModalityCapabilityStatus = capabilities.modalities[key];
          const tone =
            cap.mode === "live"
              ? "live"
              : cap.mode === "client_preview"
                ? "preview"
                : "amber";
          const statusLabel =
            cap.mode === "live"
              ? cap.backend ?? "Active"
              : cap.mode === "client_preview"
                ? cap.backend ?? "Client preview"
                : cap.mode === "unconfigured"
                  ? "Unconfigured"
                  : "Offline";
          return (
            <span
              key={key}
              className={`mm-cap-pill mm-cap-${tone}`}
              title={cap.hint ?? `${cap.label}: ${statusLabel}`}
            >
              <span className="mm-cap-dot" aria-hidden="true" />
              <span className="mm-cap-name">{cap.shortLabel}</span>
              <span className="mm-cap-meta">
                {loading ? "Checking…" : statusLabel}
              </span>
            </span>
          );
        })}
      </div>
      {!loading && primaryHint && (
        <p className="mm-cap-hint" role="status">
          {primaryHint}
        </p>
      )}
    </div>
  );
}

export function SixPointVerificationPanel({
  summary,
  piiSpanCount = 0,
  abstainReason,
}: {
  summary: SixPointVerificationSummary;
  piiSpanCount?: number;
  abstainReason?: string | null;
}) {
  const tone =
    summary.status === "verified"
      ? "verified"
      : summary.status === "review_required"
        ? "review"
        : "pending";

  return (
    <section
      className={`mm-verify-panel mm-verify-${tone}`}
      aria-label="6-point deterministic verification"
    >
      <div className="mm-verify-head">
        <div className="mm-verify-title">
          {tone === "verified" ? <IconShieldCheck /> : <IconAlert />}
          <div>
            <strong>6-point deterministic verification</strong>
            <p className="mm-verify-sub">{summary.headline}</p>
          </div>
        </div>
        <div className="mm-verify-badges">
          <span className={`mm-status-badge mm-badge-${tone}`}>
            {summary.status === "unverified"
              ? "Preview only"
              : `${summary.passedCount}/${summary.totalPoints} checks passed`}
          </span>
          {summary.requiresHumanReview && (
            <span className="mm-status-badge mm-badge-escalation">
              Human-in-the-loop review
            </span>
          )}
        </div>
      </div>

      {abstainReason && (
        <p className="mm-verify-reason">
          Escalation detail: {abstainReason}
        </p>
      )}

      {piiSpanCount > 0 && (
        <div className="mm-pdpo-pill">
          Hong Kong PDPO (Cap. 486): {piiSpanCount} personal identifier
          {piiSpanCount === 1 ? "" : "s"} redacted in display excerpts.
        </div>
      )}

      <div className="mm-verify-grid">
        {summary.checks.map((check) => {
          const state =
            check.passed === true
              ? "pass"
              : check.passed === false
                ? "fail"
                : "idle";
          return (
            <div key={check.key} className={`mm-check-cell mm-check-${state}`}>
              <span className="mm-check-indicator" aria-hidden="true">
                {state === "pass" ? "✓" : state === "fail" ? "!" : "·"}
              </span>
              <span className="mm-check-label">{check.label}</span>
              {check.violationCount > 0 && (
                <span className="mm-check-count">{check.violationCount}</span>
              )}
            </div>
          );
        })}
      </div>

      {summary.violations.length > 0 && (
        <ul className="mm-violation-list">
          {summary.violations.map((v, i) => (
            <li key={`${v.code}-${i}`}>
              <strong>{v.code}</strong>: {v.message}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export function SubtitleTimelineRail({
  segments,
  activeIndex,
  playingSequence,
  onSelectIndex,
  onToggleSequence,
}: {
  segments: MultimodalTimelineSegment[];
  activeIndex: number;
  playingSequence: boolean;
  onSelectIndex: (index: number) => void;
  onToggleSequence: () => void;
}) {
  if (!segments.length) return null;
  const active = segments[Math.min(activeIndex, segments.length - 1)];
  const totalDuration = segments[segments.length - 1]?.end_s ?? 0;

  return (
    <section className="mm-timeline" aria-label="Synchronized subtitle cue rail">
      <div className="mm-timeline-head">
        <div>
          <div className="mm-eyebrow-small">Synchronized Cue Timeline</div>
          <div className="mm-timeline-meta">
            <span className="mm-tabular">
              Cue {activeIndex + 1} / {segments.length}
            </span>
            <span className="mm-dot-sep" aria-hidden="true">·</span>
            <span className="mm-tabular">
              {formatTimeRange(active.start_s, active.end_s)}
            </span>
            {totalDuration > 0 && (
              <>
                <span className="mm-dot-sep" aria-hidden="true">·</span>
                <span className="mm-tabular">
                  Total {formatTimestamp(totalDuration)}
                </span>
              </>
            )}
          </div>
        </div>
        <div className="mm-timeline-controls">
          <button
            type="button"
            className="mm-btn-subtle"
            disabled={activeIndex <= 0}
            onClick={() => onSelectIndex(Math.max(0, activeIndex - 1))}
          >
            Prev
          </button>
          <button
            type="button"
            className={playingSequence ? "mm-btn-active" : "primary"}
            onClick={onToggleSequence}
          >
            <IconPlay />
            <span>{playingSequence ? "Pause sequence" : "Play sequence"}</span>
          </button>
          <button
            type="button"
            className="mm-btn-subtle"
            disabled={activeIndex >= segments.length - 1}
            onClick={() =>
              onSelectIndex(Math.min(segments.length - 1, activeIndex + 1))
            }
          >
            Next
          </button>
        </div>
      </div>

      <div className="mm-rail-scrubber">
        <input
          type="range"
          min={0}
          max={Math.max(0, segments.length - 1)}
          step={1}
          value={activeIndex}
          aria-label="Scrub subtitle cue"
          onChange={(e) => onSelectIndex(Number(e.target.value))}
        />
      </div>

      <div className="mm-cue-rail" role="list">
        {segments.map((seg, idx) => {
          const isActive = idx === activeIndex;
          return (
            <button
              key={seg.id}
              type="button"
              role="listitem"
              className={`mm-cue-chip${isActive ? " active" : ""}${seg.abstain ? " gated" : ""}`}
              aria-pressed={isActive}
              onClick={() => onSelectIndex(idx)}
            >
              <span className="mm-cue-time mm-tabular">
                {formatTimeRange(seg.start_s, seg.end_s)}
              </span>
              <span className="mm-cue-text">{seg.text}</span>
              <span className="mm-cue-foot">
                <span className="mm-cue-idx">#{seg.index}</span>
                {seg.abstain ? (
                  <span className="mm-cue-tag review">Human review</span>
                ) : seg.verified === true ? (
                  <span className="mm-cue-tag verified">Verified</span>
                ) : (
                  <span className="mm-cue-tag preview">3D cue</span>
                )}
              </span>
            </button>
          );
        })}
      </div>

      <div className="mm-active-cue-card">
        <div className="mm-active-cue-top">
          <span className="mm-tabular mm-active-time">
            {formatTimeRange(active.start_s, active.end_s)}
          </span>
          {active.abstain ? (
            <span className="mm-status-badge mm-badge-escalation">
              Human-in-the-loop review
            </span>
          ) : active.verified === true ? (
            <span className="mm-status-badge mm-badge-verified">
              6-point verified
            </span>
          ) : (
            <span className="mm-status-badge mm-badge-pending">
              Sent to 3D stage
            </span>
          )}
        </div>
        <p className="mm-active-cue-text">{active.text}</p>
        {active.quantities.length > 0 && (
          <div className="gloss-strip">
            {active.quantities.map((q) => (
              <span key={q.obligation_id} className="qty-pill">
                <strong>{formatQuantityObligation(q)}</strong>
              </span>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}

// MARK: - Main Multimodal Workbench Component

export interface MultimodalWorkbenchProps {
  sign: string;
  onPlayClause: (clauseText: string, signLanguage: string) => void;
  onClose?: () => void;
  onResultChange?: (result: MultimodalTranslationResult | null) => void;
  activeClauseText?: string;
  embedded?: boolean;
  initialDemo?: "srt" | "civic" | null;
}

export function MultimodalWorkbench({
  sign,
  onPlayClause,
  onClose,
  onResultChange,
  activeClauseText = "",
  embedded = false,
  initialDemo = null,
}: MultimodalWorkbenchProps) {
  const effectiveSign = sign === "family" ? "hksl" : sign;

  const [capabilities, setCapabilities] = useState<MultimodalCapabilitiesState>(
    () => buildOfflineCapabilities(),
  );
  const [capsLoading, setCapsLoading] = useState(true);
  const [activeFilter, setActiveFilter] = useState<ModalityFilter>("all");
  const [domain, setDomain] = useState<DocDomain>("civic");
  const [tier, setTier] = useState<MultimodalTierOption>("auto");
  const [civicStrict, setCivicStrict] = useState(true);

  const [text, setText] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [isDragging, setIsDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<MultimodalTranslationResult | null>(null);

  const [activeSegmentIdx, setActiveSegmentIdx] = useState(0);
  const [playingSequence, setPlayingSequence] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const mediaRef = useRef<HTMLMediaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const initDemoApplied = useRef(false);

  useEffect(() => {
    const controller = new AbortController();
    setCapsLoading(true);
    void fetchMultimodalCapabilities(controller.signal)
      .then((state) => {
        if (!controller.signal.aborted) {
          setCapabilities(state);
          setCapsLoading(false);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setCapabilities(buildOfflineCapabilities());
          setCapsLoading(false);
        }
      });
    return () => {
      controller.abort();
      abortRef.current?.abort();
    };
  }, []);

  // Object URL lifecycle for image and audio/video local previews.
  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl("");
      return;
    }
    const kind = detectModalityFromFile(selectedFile);
    if (kind !== "image" && kind !== "audio_video") {
      setPreviewUrl("");
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  // Notify studio host when result updates.
  useEffect(() => {
    onResultChange?.(result);
  }, [result, onResultChange]);

  // Optional initial demo loader (e.g. `?demo=srt`).
  useEffect(() => {
    if (initDemoApplied.current || !initialDemo) return;
    initDemoApplied.current = true;
    if (initialDemo === "srt") {
      loadSampleSrtTimeline();
    } else if (initialDemo === "civic") {
      const sample = SAMPLE_DOCS[0];
      setText(sample.text);
      setDomain(sample.domain);
      setCivicStrict(sample.strict);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialDemo]);

  // Real-time cue sequence playback timer.
  useEffect(() => {
    if (!playingSequence || !result || result.segments.length === 0) return;
    const seg = result.segments[activeSegmentIdx];
    if (!seg) {
      setPlayingSequence(false);
      return;
    }
    const durationMs = Math.max(
      1400,
      Math.min(7000, Math.round((seg.end_s - seg.start_s) * 1000)),
    );
    const timer = window.setTimeout(() => {
      if (activeSegmentIdx + 1 < result.segments.length) {
        selectSegment(activeSegmentIdx + 1, result);
      } else {
        setPlayingSequence(false);
      }
    }, durationMs);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playingSequence, activeSegmentIdx, result]);

  const verificationSummary = useMemo(
    () =>
      summarizeSixPointVerification(result?.verification, {
        abstain: result?.abstain,
        isHighStakes: result?.is_high_stakes,
        requiresHumanReview: result?.requires_human_review,
      }),
    [result],
  );

  function selectSegment(
    idx: number,
    targetResult: MultimodalTranslationResult | null = result,
  ) {
    if (!targetResult || !targetResult.segments[idx]) return;
    setActiveSegmentIdx(idx);
    const seg = targetResult.segments[idx];
    if (mediaRef.current && Number.isFinite(seg.start_s)) {
      mediaRef.current.currentTime = seg.start_s;
    }
    if (targetResult.frames_emitted_allowed && !seg.abstain) {
      onPlayClause(seg.text, targetResult.sign_language);
    }
  }

  function loadSampleSrtTimeline() {
    setError("");
    setSelectedFile(null);
    setActiveFilter("subtitles");
    setPlayingSequence(false);
    const parsed = buildClientSubtitleResult(SAMPLE_SRT_TRACK, {
      fileName: "hksl-broadcast-sample.srt",
      signLanguage: effectiveSign,
      domain,
      statusNote:
        "Sample Cantonese SRT broadcast loaded locally. Click any timestamped cue to drive the 3D HKSL stage.",
    });
    setResult(parsed);
    setActiveSegmentIdx(0);
    if (parsed.segments[0]) {
      onPlayClause(parsed.segments[0].text, effectiveSign);
    }
  }

  async function handleTranslateText() {
    if (!text.trim() || busy) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setBusy(true);
    setError("");
    setPlayingSequence(false);
    try {
      const res = await translateMultimodalText(
        {
          text,
          format: "auto",
          sign_language: effectiveSign,
          domain,
          civic_strict: civicStrict,
          tier_hint: tier !== "auto" ? tier : null,
        },
        controller.signal,
      );
      if (!controller.signal.aborted) {
        setResult(res);
        setActiveSegmentIdx(0);
        const firstPlayable = res.clauses.find((c) => res.frames_emitted_allowed && !res.abstain && c.stream_payload != null);
        if (firstPlayable) {
          onPlayClause(firstPlayable.text, res.sign_language);
        }
      }
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(
          err instanceof Error
            ? err.message
            : "Translation bridge is currently unavailable.",
        );
      }
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  async function handleFileUpload(file: File) {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const detected = detectModalityFromFile(file);
    if (detected) {
      setActiveFilter(detected);
    }
    setSelectedFile(file);
    setBusy(true);
    setError("");
    setPlayingSequence(false);
    try {
      const res = await translateMultimodalFile(
        file,
        {
          domain,
          tier,
          sign_language: effectiveSign,
          civic_strict: civicStrict,
        },
        controller.signal,
      );
      if (!controller.signal.aborted) {
        setResult(res);
        setActiveSegmentIdx(0);
        if (res.extracted_text && res.modality === "image") {
          setText(res.extracted_text);
        }
        if (res.frames_emitted_allowed && res.segments.length > 0 && !res.segments[0].abstain) {
          onPlayClause(res.segments[0].text, res.sign_language);
        } else {
          const firstPlayable = res.clauses.find(
            (c) => res.frames_emitted_allowed && !res.abstain && c.stream_payload != null,
          );
          if (firstPlayable) {
            onPlayClause(firstPlayable.text, res.sign_language);
          }
        }
      }
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(
          err instanceof Error ? err.message : "Multimodal file upload failed.",
        );
      }
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  function onFileInputChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (file) {
      void handleFileUpload(file);
    }
    e.target.value = "";
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleFileUpload(file);
    }
  }

  function triggerFilePicker(modality: Exclude<MultimodalKind, "text"> | "all") {
    setActiveFilter(modality);
    const input = fileInputRef.current;
    if (!input) return;
    input.accept = ACCEPT_BY_MODALITY[modality];
    input.click();
  }

  const activeAccept =
    activeFilter === "text"
      ? ACCEPT_BY_MODALITY.all
      : ACCEPT_BY_MODALITY[activeFilter];

  const selectedModalityHint =
    activeFilter !== "all"
      ? capabilities.modalities[modalityToCapabilityKey(activeFilter)].hint
      : null;

  const hasProminentResult = Boolean(result && result.modality !== "text");

  const renderResultPanel = (prominent: boolean) => {
    if (!result) return null;
    return (
      <div className={`mm-results${prominent ? " mm-results-prominent" : ""}`}>
        {result.statusNote && (
          <div className="mm-status-note" role="status">
            {result.statusNote}
          </div>
        )}

        <div className="mm-telemetry">
          <span>
            Modality: <strong>{result.modality.replace("_", " / ")}</strong>
          </span>
          <span>
            Format: <strong>{result.source_format.toUpperCase()}</strong>
          </span>
          <span>
            Pipeline: <strong>{result.ingestor_backend}</strong>
          </span>
          {result.latency_ms !== null && (
            <span className="mm-tabular">
              Latency: <strong>{Math.round(result.latency_ms)} ms</strong>
            </span>
          )}
          <span>
            Units:{" "}
            <strong className="mm-tabular">
              {result.segments.length > 0
                ? `${result.segments.length} cues`
                : `${result.clauses.length} clauses`}
            </strong>
          </span>
        </div>

        {result.segments.length > 0 && (
          <SubtitleTimelineRail
            segments={result.segments}
            activeIndex={activeSegmentIdx}
            playingSequence={playingSequence}
            onSelectIndex={(idx) => {
              setPlayingSequence(false);
              selectSegment(idx);
            }}
            onToggleSequence={() => {
              if (!playingSequence) {
                const seg = result.segments[activeSegmentIdx];
                if (result.frames_emitted_allowed && seg && !seg.abstain) {
                  onPlayClause(seg.text, result.sign_language);
                }
              }
              setPlayingSequence((p) => !p);
            }}
          />
        )}

        {(result.verification ||
          result.requires_human_review ||
          result.modality === "image") && (
          <SixPointVerificationPanel
            summary={verificationSummary}
            piiSpanCount={result.pii_span_count}
            abstainReason={result.abstain_reason}
          />
        )}

        {result.modality === "image" && (
          <div className="mm-image-split">
            <figure className="mm-image-frame">
              {previewUrl ? (
                <img
                  src={previewUrl}
                  alt={result.fileName ?? "Uploaded document photo preview"}
                />
              ) : (
                <div className="mm-image-placeholder">
                  <IconImage />
                  <span>Image preview</span>
                </div>
              )}
              <figcaption>
                <span>{result.fileName ?? "Uploaded image"}</span>
                <span className="mm-tabular">
                  {result.source_format.toUpperCase()}
                </span>
              </figcaption>
            </figure>

            <div className="mm-extracted-col">
              <div className="mm-eyebrow-small">Extracted text blocks</div>
              {result.extracted_blocks.length > 0 ? (
                <div className="mm-block-list">
                  {result.extracted_blocks.map((block, i) => (
                    <div key={i} className="mm-extracted-block">
                      <p>{block}</p>
                      <button
                        type="button"
                        className="mm-btn-subtle"
                        disabled={result.abstain || !result.frames_emitted_allowed}
                        onClick={() =>
                          onPlayClause(block, result.sign_language)
                        }
                      >
                        <IconPlay />
                        <span>Send to 3D signer</span>
                      </button>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="muted">
                  No OCR text returned yet. Edit or paste the photo text in the
                  box below, then click <strong>Translate &amp; verify to HKSL</strong>.
                </p>
              )}
            </div>
          </div>
        )}

        {result.modality === "audio_video" && previewUrl && selectedFile && (
          <div className="mm-media-player">
            {isVideoFile(selectedFile) ? (
              <video
                ref={(el) => {
                  mediaRef.current = el;
                }}
                controls
                playsInline
                src={previewUrl}
                onTimeUpdate={(e) => {
                  const t = e.currentTarget.currentTime;
                  const matchIdx = result.segments.findIndex(
                    (s) => t >= s.start_s && t <= s.end_s,
                  );
                  if (matchIdx !== -1 && matchIdx !== activeSegmentIdx) {
                    setActiveSegmentIdx(matchIdx);
                    if (result.frames_emitted_allowed && !result.segments[matchIdx].abstain) {
                      onPlayClause(
                        result.segments[matchIdx].text,
                        result.sign_language,
                      );
                    }
                  }
                }}
              />
            ) : (
              <audio
                ref={(el) => {
                  mediaRef.current = el;
                }}
                controls
                src={previewUrl}
                onTimeUpdate={(e) => {
                  const t = e.currentTarget.currentTime;
                  const matchIdx = result.segments.findIndex(
                    (s) => t >= s.start_s && t <= s.end_s,
                  );
                  if (matchIdx !== -1 && matchIdx !== activeSegmentIdx) {
                    setActiveSegmentIdx(matchIdx);
                    if (result.frames_emitted_allowed && !result.segments[matchIdx].abstain) {
                      onPlayClause(
                        result.segments[matchIdx].text,
                        result.sign_language,
                      );
                    }
                  }
                }}
              />
            )}
          </div>
        )}

        {result.clauses.length > 0 && (
          <div className="mm-clause-section">
            <div className="mm-eyebrow-small">
              Verified HKSL Clause Plan ({result.clauses.length})
            </div>
            <div className="doc-clause-list">
              {result.clauses.map((clause, idx) => {
                const status = getStatus6Meta(clause.status6);
                const nmmCues = getActiveNmmCues(clause.nmm_controls);
                const canPlay =
                  result.frames_emitted_allowed && !result.abstain && clause.stream_payload != null;
                const isCurrent =
                  activeClauseText.trim() !== "" &&
                  activeClauseText.trim() === clause.text.trim();
                return (
                  <article
                    key={clause.clause_id}
                    className={`doc-clause-card mm-clause-card${isCurrent ? " active" : ""}`}
                    style={{
                      marginLeft: `${Math.min(clause.nesting_depth, 3) * 14}px`,
                    }}
                  >
                    <div className="doc-clause-top">
                      <span className="technical mm-tabular">#{idx + 1}</span>
                      <span className={`status6-badge status6-${status.tone}`}>
                        {status.zhLabel} · {status.code}
                      </span>
                      {clause.relation !== "NONE" &&
                        clause.relation !== "ROOT" && (
                          <span className="gloss-pill">{clause.relation}</span>
                        )}
                      <span className="muted technical mm-tabular">
                        [{clause.source_span.lo}–{clause.source_span.hi}]
                      </span>
                    </div>

                    <p className="doc-clause-text">{clause.text}</p>

                    {clause.quantities.length > 0 && (
                      <div className="gloss-strip">
                        {clause.quantities.map((q) => (
                          <span key={q.obligation_id} className="qty-pill mm-tabular">
                            <strong>{formatQuantityObligation(q)}</strong>
                            {q.glosses.length > 0 && (
                              <span> · {q.glosses.join(" ")}</span>
                            )}
                          </span>
                        ))}
                      </div>
                    )}

                    {(nmmCues.length > 0 ||
                      clause.directional_arcs.length > 0) && (
                      <div className="gloss-strip">
                        {nmmCues.map((cue) => (
                          <span key={cue} className="nmm-pill">
                            {cue}
                          </span>
                        ))}
                        {clause.directional_arcs.map((arc, aIdx) => (
                          <span key={aIdx} className="gloss-pill personal">
                            {arc.actor_surface ?? arc.actor_locus} —
                            {arc.verb_gloss}→{" "}
                            {arc.recipient_surface ?? arc.recipient_locus}
                          </span>
                        ))}
                      </div>
                    )}

                    {clause.gloss_tokens.length > 0 && (
                      <p className="muted technical">
                        {clause.gloss_tokens.join(" · ")}
                      </p>
                    )}

                    <div className="actions">
                      <button
                        type="button"
                        className={canPlay ? "primary" : undefined}
                        disabled={!canPlay}
                        onClick={() =>
                          onPlayClause(clause.text, result.sign_language)
                        }
                      >
                        {canPlay
                          ? isCurrent
                            ? "Loaded on 3D HKSL Stage"
                            : "Play in 3D HKSL Stage"
                          : "Human-in-the-loop review required"}
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <section
      className={`mm-workbench${embedded ? " mm-embedded" : ""}`}
      aria-label="Multimodal Sign Translation Workbench"
    >
      {/* Obsidian Studio Header */}
      <div className="mm-mast">
        <div className="mm-mast-top">
          <div>
            <div className="mm-eyebrow">
              <span>Real-time 3D sign language generation</span>
              <span className="mm-dot-sep" aria-hidden="true">·</span>
              <span>{capabilities.deploymentMode}</span>
              <span className="mm-dot-sep" aria-hidden="true">·</span>
              <span>Hong Kong PDPO (Cap. 486)</span>
            </div>
            <h2 className="mm-title">Multimodal Sign Translation Workbench</h2>
            <p className="mm-subtitle">
              Drop documents, photos, timed subtitles, or audio/video — or enter Cantonese &amp;
              English text for synchronized 3D HKSL playback with 6-point deterministic verification.
            </p>
          </div>
          {onClose && (
            <button type="button" className="mm-close-btn" onClick={onClose}>
              Hide workbench
            </button>
          )}
        </div>

        <CapabilityStrip capabilities={capabilities} loading={capsLoading} />
      </div>

      {/* Modality Selector Pills */}
      <div className="mm-body">
        <div className="mm-modality-row" role="tablist" aria-label="Input modality">
          {(
            [
              { id: "all", label: "All media", icon: <IconUpload /> },
              { id: "document", label: "PDF / DOCX", icon: <IconDoc /> },
              { id: "image", label: "Images", icon: <IconImage /> },
              { id: "subtitles", label: "SRT / VTT", icon: <IconSubtitles /> },
              { id: "audio_video", label: "Audio / Video", icon: <IconMedia /> },
              { id: "text", label: "Text", icon: <IconText /> },
            ] as Array<{ id: ModalityFilter; label: string; icon: ReactNode }>
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={activeFilter === item.id}
              className={`mm-pill-btn${activeFilter === item.id ? " active" : ""}`}
              onClick={() => setActiveFilter(item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </div>

        {selectedModalityHint && (
          <p className="mm-inline-hint">{selectedModalityHint}</p>
        )}

        {/* Unified Obsidian / Gallery Dropzone */}
        <input
          ref={fileInputRef}
          type="file"
          className="mm-sr-file-input"
          accept={activeAccept}
          disabled={busy}
          onChange={onFileInputChange}
          aria-label="Upload multimodal file"
        />

        {activeFilter !== "text" && (
          <div
            className={`mm-dropzone${isDragging ? " dragging" : ""}${busy ? " busy" : ""}${hasProminentResult ? " mm-dropzone-compact" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={onDrop}
          >
            <div className="mm-drop-left">
              <span className="mm-drop-icon">
                <IconUpload />
              </span>
              <div>
                <strong className="mm-drop-title">
                  {busy
                    ? "Processing input & running 6-point deterministic verification…"
                    : selectedFile
                      ? `${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} KB)`
                      : result?.fileName
                        ? `${result.fileName} loaded`
                        : "Drop PDF, DOCX, photo, SRT/VTT, or audio/video here"}
                </strong>
                {!hasProminentResult && (
                  <p className="mm-drop-meta">
                    Supports <code>.pdf</code> <code>.docx</code> <code>.html</code>{" "}
                    <code>.png</code> <code>.jpg</code> <code>.webp</code> <code>.srt</code>{" "}
                    <code>.vtt</code> <code>.mp3</code> <code>.wav</code> <code>.mp4</code>{" "}
                    <code>.mov</code> · Private on-premise with Hong Kong PDPO (Cap. 486) PII protection
                  </p>
                )}
              </div>
            </div>
            <div className="mm-drop-actions">
              <button
                type="button"
                className="primary"
                disabled={busy}
                onClick={() =>
                  triggerFilePicker(
                    activeFilter === "all" ? "all" : activeFilter,
                  )
                }
              >
                {selectedFile || result?.fileName ? "Replace file" : "Choose file"}
              </button>
            </div>
          </div>
        )}

        {/* Domain, Tier, and Strict Verification Controls */}
        <div className="mm-controls-grid">
          <label className="mm-control-field">
            Domain profile
            <select
              value={domain}
              onChange={(e) => {
                const next = e.target.value as DocDomain;
                setDomain(next);
                if (next === "civic" || next === "medical" || next === "legal") {
                  setCivicStrict(true);
                }
              }}
            >
              <option value="civic">Civic / Gov (政務)</option>
              <option value="medical">Medical (醫療)</option>
              <option value="legal">Legal (法律)</option>
              <option value="news">News (新聞)</option>
              <option value="general">General (一般)</option>
            </select>
          </label>

          <label className="mm-control-field">
            Routing tier
            <select
              value={tier}
              onChange={(e) => setTier(e.target.value as MultimodalTierOption)}
            >
              <option value="auto">Auto routing</option>
              <option value="tier0">Fast deterministic</option>
              <option value="tier1">Edge 4B planner</option>
              <option value="tier2">Pro 35B planner</option>
            </select>
          </label>

          <label className="check mm-strict-check">
            <input
              type="checkbox"
              checked={civicStrict}
              onChange={(e) => setCivicStrict(e.target.checked)}
            />
            <span>
              Strict 6-point deterministic verification &amp; human-in-the-loop review
            </span>
          </label>
        </div>

        {/* Active Media / Subtitle / Image Result Stage */}
        {hasProminentResult && renderResultPanel(true)}

        {/* Direct Text / Cantonese & English Composer */}
        <div className="mm-composer">
          <label className="mm-composer-label">
            Direct text or extracted transcript (Cantonese / English / Markdown)
            <textarea
              rows={2}
              value={text}
              placeholder="貼上香港政府通告、醫院覆診信、新聞內容或手語字幕文字…"
              onChange={(e) => setText(e.target.value)}
            />
          </label>

          <div className="mm-composer-bar">
            <div className="mm-sample-row">
              <button
                type="button"
                className="mm-sample-chip mm-sample-srt"
                onClick={loadSampleSrtTimeline}
              >
                <IconSubtitles />
                <span>Demo: SRT timeline</span>
              </button>
              {SAMPLE_DOCS.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  className="mm-sample-chip"
                  onClick={() => {
                    setText(sample.text);
                    setDomain(sample.domain);
                    setCivicStrict(sample.strict);
                    setError("");
                  }}
                >
                  {sample.label}
                </button>
              ))}
            </div>

            <div className="mm-composer-actions">
              {result && (
                <button
                  type="button"
                  className="mm-btn-subtle"
                  onClick={() => {
                    setResult(null);
                    setSelectedFile(null);
                    setPlayingSequence(false);
                    setError("");
                  }}
                >
                  Clear
                </button>
              )}
              <button
                type="button"
                className="primary"
                disabled={busy || !text.trim()}
                onClick={() => void handleTranslateText()}
              >
                {busy
                  ? "Translating & verifying…"
                  : "Translate & verify to HKSL"}
              </button>
            </div>
          </div>
        </div>

        {/* Error Alert */}
        {error && (
          <aside role="alert" className="safety mm-error-box">
            <strong>Multimodal translation notice</strong>
            <p>{error}</p>
          </aside>
        )}

        {/* Direct-Text Result Stage */}
        {result && result.modality === "text" && renderResultPanel(false)}
      </div>
    </section>
  );
}

// MARK: - Full Two-Column Multimodal Studio (Workbench + Synchronized 3D VRM Stage)

export interface MultimodalStudioProps {
  text: string;
  setText: (text: string) => void;
  sign: string;
  onSelectSign?: (sign: string) => void;
  spoken: Spoken;
  script: Script;
  entries: PhraseEntry[];
}

export function MultimodalStudio({
  text,
  setText,
  sign,
  onSelectSign,
  spoken,
  script,
  entries,
}: MultimodalStudioProps) {
  const [server, setServer] = useState<{
    gen: number;
    requestKey: string;
    plan: Plan;
  } | null>(null);
  const [settledPlan, setSettledPlan] = useState<SettledPlanState | null>(null);
  const [blockedRequestKey, setBlockedRequestKey] = useState<string | null>(null);
  const blockedKeysRef = useRef<Set<string>>(new Set());
  const [neuralState, setNeuralState] = useState<NeuralClipState | null>(null);
  const [latestResult, setLatestResult] = useState<MultimodalTranslationResult | null>(null);
  const [neuralCaps, setNeuralCaps] = useState<{
    available: boolean;
    supportedSignLanguages: string[];
    maxTextTokens: number;
    maxSltFrames: number;
  }>({
    available: false,
    supportedSignLanguages: [...SUPPORTED_NEURAL_SIGN_LANGUAGES],
    maxTextTokens: DEFAULT_NEURAL_MAX_TEXT_TOKENS,
    maxSltFrames: DEFAULT_NEURAL_MAX_SLT_FRAMES,
  });

  const initialDemo = useMemo<"srt" | "civic" | null>(() => {
    if (typeof window === "undefined") return null;
    const param = new URLSearchParams(window.location.search).get("demo");
    if (param === "srt" || param === "civic") return param;
    return null;
  }, []);

  const local = useMemo(
    () => localPlan(text, sign, script, entries),
    [text, sign, script, entries],
  );
  const requestKey = JSON.stringify([text, sign, spoken, script, local]);
  const [planGen, setPlanGen] = useState<PlanGeneration>(() => ({
    key: requestKey,
    gen: 1,
  }));
  const activePlanGen = advancePlanGeneration(planGen, requestKey);
  if (activePlanGen !== planGen) {
    setPlanGen(activePlanGen);
  }
  const plan =
    server?.requestKey === requestKey && server.gen === activePlanGen.gen
      ? server.plan
      : local;
  const { caption, llmSuggestion } = resolveCaptionDisplay(local, plan, null);
  const matches = useMemo(
    () => textMatches(text, sign, entries),
    [text, sign, entries],
  );
  const exactValid =
    matches.length > 0 &&
    matches.length === plan.matched_phrase_ids.length &&
    matches.every((p, i) => p.id === plan.matched_phrase_ids[i]);

  const {
    neuralEligibility,
    effectiveHighStakes,
    selectedPlayback,
    isExactPersonal,
  } = useMemo(
    () =>
      resolveFamilyChatPlayback({
        text,
        caption,
        llmSuggestion,
        sign,
        entries,
        matches,
        exactValid,
        plan,
        requestKey,
        activePlanGen,
        server,
        settledPlan,
        blockedRequestKey,
        blockedKeys: blockedKeysRef.current,
        neuralCaps,
        neuralState,
      }),
    [
      text,
      caption,
      llmSuggestion,
      sign,
      entries,
      matches,
      exactValid,
      plan,
      requestKey,
      activePlanGen,
      server,
      settledPlan,
      blockedRequestKey,
      neuralCaps,
      neuralState,
    ],
  );

  const known = useMemo(
    () =>
      entries
        .filter((e) => e.signLanguage === sign)
        .slice(0, 500)
        .map(({ clips, createdAt, ...p }) => p),
    [entries, sign],
  );

  useEffect(() => {
    const controller = new AbortController();
    void fetch("/api/health", { signal: controller.signal })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (
          !controller.signal.aborted &&
          data &&
          data.neural_backend === "opendeaf-bilm"
        ) {
          setNeuralCaps({
            available: true,
            supportedSignLanguages: Array.isArray(
              data.neural_supported_sign_languages,
            )
              ? data.neural_supported_sign_languages.map((s: unknown) =>
                  String(s).trim().toLowerCase(),
                )
              : [...SUPPORTED_NEURAL_SIGN_LANGUAGES],
            maxTextTokens:
              typeof data.neural_max_text_tokens === "number"
                ? data.neural_max_text_tokens
                : DEFAULT_NEURAL_MAX_TEXT_TOKENS,
            maxSltFrames:
              typeof data.neural_max_slt_frames === "number"
                ? data.neural_max_slt_frames
                : DEFAULT_NEURAL_MAX_SLT_FRAMES,
          });
        }
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!text.trim()) return;
    const reqGen = activePlanGen.gen;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void api<Plan>(
        "plan-sign",
        {
          text,
          spoken_language: spoken,
          written_script: script,
          sign_language: sign,
          known_phrases: known,
        },
        controller.signal,
      )
        .then(async (p) => {
          if (
            controller.signal.aborted ||
            p.sign_language !== sign ||
            !Array.isArray(p.matched_phrase_ids)
          )
            return;
          setServer({ gen: reqGen, requestKey, plan: p });
          setSettledPlan({ key: requestKey, gen: reqGen, state: "settled" });
          const {
            isTurnHighStakes: pHighStakes,
            neuralEligibility: resolvedElig,
          } = evaluateSourceAndCaptionEligibility({
            text,
            caption: p.caption,
            llmSuggestion: p.llm_suggestion,
            planIsHighStakes: p.is_high_stakes,
            stickyBlocked: blockedKeysRef.current.has(requestKey),
            sign,
            nmmTags: p.nmm_tags,
            supportedSignLanguages: neuralCaps.supportedSignLanguages,
            maxTextTokens: neuralCaps.maxTextTokens,
          });
          if (
            blockedKeysRef.current.has(requestKey) ||
            pHighStakes ||
            resolvedElig.isHighStakes
          ) {
            blockedKeysRef.current.add(requestKey);
            setBlockedRequestKey(requestKey);
            setNeuralState(null);
            return;
          }
          if (!neuralCaps.available || isExactPersonal || !resolvedElig.eligible) {
            return;
          }
          try {
            const { blocked, clip } = await requestNeuralSignClip(
              {
                text,
                sign_language: sign,
                written_script: script,
                nmm_tags: p.nmm_tags,
              },
              controller.signal,
            );
            if (controller.signal.aborted) return;
            if (blocked) {
              blockedKeysRef.current.add(requestKey);
              setBlockedRequestKey(requestKey);
              setNeuralState(null);
              return;
            }
            if (clip) setNeuralState({ gen: reqGen, key: requestKey, clip });
          } catch {
            /* Retain fallback clip when neural synthesis bridge is offline. */
          }
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            setSettledPlan({ key: requestKey, gen: reqGen, state: "offline" });
          }
        });
    }, 240);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [
    activePlanGen.gen,
    text,
    spoken,
    script,
    sign,
    known,
    requestKey,
    neuralCaps,
    isExactPersonal,
  ]);

  const stageSummary = useMemo(
    () =>
      summarizeSixPointVerification(latestResult?.verification, {
        abstain: latestResult?.abstain,
        isHighStakes: latestResult?.is_high_stakes || effectiveHighStakes,
        requiresHumanReview:
          latestResult?.requires_human_review || effectiveHighStakes,
      }),
    [latestResult, effectiveHighStakes],
  );

  return (
    <div className="mm-studio-shell">
      <div className="mm-studio-left">
        <MultimodalWorkbench
          sign={sign}
          activeClauseText={text}
          initialDemo={initialDemo}
          onResultChange={setLatestResult}
          onPlayClause={(clauseText, clauseSign) => {
            if (
              onSelectSign &&
              (clauseSign === "hksl" ||
                clauseSign === "csl" ||
                clauseSign === "asl")
            ) {
              onSelectSign(clauseSign);
            }
            setText(clauseText);
          }}
        />
      </div>

      <aside
        className="mm-studio-stage"
        aria-label="Synchronized 3D HKSL sign stage"
      >
        <div className="mm-stage-card">
          <div className="mm-stage-head">
            <div>
              <div className="mm-eyebrow-small">Synchronized 3D Stage</div>
              <h2 className="mm-stage-title">Real-time 3D HKSL Signer</h2>
            </div>
            <span className="mm-stage-sign-pill">
              {(sign === "family" ? "HKSL / Family" : sign.toUpperCase())}
            </span>
          </div>

          {selectedPlayback.clips.length > 0 ? (
            <AvatarPlayer
              clip={selectedPlayback.clips[0]}
              sequence={selectedPlayback.clips}
              title={caption || "3D HKSL playback"}
              badge={selectedPlayback.badge}
              steps={selectedPlayback.steps}
              auto={selectedPlayback.tier === "personal_clip"}
            />
          ) : selectedPlayback.tier === "blocked_high_stakes" ? (
            <div className="mm-stage-blocked">
              <div className="mm-stage-blocked-badge">
                <IconAlert />
                <span>Human-in-the-loop review</span>
              </div>
              <strong>Caption-only high-stakes guardrail</strong>
              <p>
                Approximate signing is paused for medical, legal, financial, or
                prohibitive clauses. Review the verified caption alongside a
                qualified human sign language interpreter.
              </p>
            </div>
          ) : (
            <div className="mm-stage-empty">
              <strong>{selectedPlayback.badge}</strong>
              <p>
                {!neuralEligibility.eligible &&
                neuralEligibility.status !== "caption_only" &&
                neuralEligibility.reason
                  ? neuralEligibility.reason
                  : "Select any cue, clause, or phrase to preview 3D HKSL playback."}
              </p>
            </div>
          )}

          <div className="mm-stage-caption-box">
            <div className="mm-stage-caption-label">
              <span>Active caption</span>
              <span className="mm-stage-verify-chip">
                {stageSummary.status === "verified"
                  ? "6/6 verified"
                  : stageSummary.requiresHumanReview
                    ? "Human-in-the-loop review"
                    : "Ready"}
              </span>
            </div>
            <p className="mm-stage-caption-text">
              {caption || "Select a clause or subtitle cue to play"}
            </p>
            {plan.nmm_tags.length > 0 && (
              <div className="gloss-strip">
                {plan.nmm_tags.map((tag) => (
                  <span key={tag} className="nmm-pill">
                    {tag}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
