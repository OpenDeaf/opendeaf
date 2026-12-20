import {
  SCHEMA_VERSION,
  CANONICAL_FPS,
  NUM_ARKIT_BLENDSHAPES,
  NUM_FACE_RATIOS,
  TOTAL_FRAME_DIM,
  type CanonicalPoseClip,
} from "@opendeaf/pose";
import {
  composeSignPlayback,
  normalizePhraseLabel,
  type NmmTag,
  type PhraseEntry,
  type MatchResult,
  type ComposedPlayback,
  type ComposedStep,
} from "@opendeaf/phrase-match";
import safetyLexicon from "../../../packages/safety-lexicon/safety-lexicon.json";
import safeVocab from "../../../packages/safety-lexicon/everyday-safe-vocab.json";

export const languages = {
  sign: {
    family: "Family Home Signs",
    hksl: "HKSL 香港手語",
    csl: "CSL 中國手語",
    asl: "ASL",
  },
  spoken: {
    yue: "廣東話 Cantonese · zh-HK",
    zh: "普通話 Mandarin · zh-CN",
    en: "English · en-US",
  },
  script: { "zh-Hant-HK": "繁體粵文", "zh-Hans": "簡體中文", en: "English" },
};
export type Script = keyof typeof languages.script;
export type Spoken = keyof typeof languages.spoken;
export const locale = { yue: "zh-HK", zh: "zh-CN", en: "en-US" };
export function meaning(p: PhraseEntry, script: Script) {
  const field = (
    {
      "zh-Hant-HK": "meaningYue",
      "zh-Hans": "meaningZh",
      en: "meaningEn",
    } as const
  )[script];
  return p[field] || p.meaningYue || p.meaningZh || p.meaningEn;
}

const escapeRegExp = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const SAFETY_RE = new RegExp(
  [
    ...safetyLexicon.cjk_terms.map(escapeRegExp),
    `(?<!\\d)(?:${safetyLexicon.emergency_numbers.map(escapeRegExp).join("|")})(?!\\d)`,
    `(?<![A-Za-z])(?:${safetyLexicon.english_patterns.join("|")})(?![A-Za-z])`,
  ].join("|"),
  "i",
);

const DOSAGE_OR_FINANCIAL_RE =
  /\b(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\s]+)?(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|dozen|half|quarter|double|triple|single|couple|few|several|extra|an?|\d+(?:[./]\d+)?)(?:\s+(?:of|an?))*\s+(?:milligrams?|micrograms?|grams?|millilit(?:er|re)s?|lit(?:er|re)s?|teaspoons?|tablespoons?|international\s+units?|mg|mcg|ug|\u00b5g|\u03bcg|ml|cc|iu|units?|pills?|tablets?|capsules?|drops?|puffs?|doses?|shots?|vials?|ampoules?|suppositor(?:y|ies)|patches?)\b|\b\d+(?:[./]\d+)?\s*(?:mg|mcg|ug|\u00b5g|\u03bcg|g|ml|cc|iu|u)\b|(?:\d+|[零〇一二兩两三四五六七八九十百千萬万半幾几]+)\s*[個个隻只支枝盒樽瓶包袋次份]?\s*(?:粒|片|丸|毫升|毫克|微克|公克|克|單位|单位|支針|支针|針|针|劑|剂|滴|匙|勺|膠囊|胶囊|藥水|药水)|(?:\$|HK\$|US\$|¥|€|£)\s*\d|\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:dollars?|hkd|usd|rmb|cny|eur|gbp)\b/i;

export const highStakes = (text: string) => {
  const norm = text.normalize("NFKC").replace(/[’‘ʼ]/g, "'");
  return SAFETY_RE.test(norm) || DOSAGE_OR_FINANCIAL_RE.test(norm);
};

const key = (v: string) => normalizePhraseLabel(v);
export function textMatches(
  text: string,
  sign: string,
  entries: PhraseEntry[],
) {
  function exact(clause: string) {
    return entries.filter(
      (p) =>
        p.signLanguage === sign &&
        [p.meaningYue, p.meaningZh, p.meaningEn].some(
          (v) => !!key(v) && key(v) === key(clause),
        ),
    );
  }
  const whole = exact(text);
  if (whole.length) return whole.length === 1 ? whole : [];
  const clauses = text.match(/[^.!?。！？]+[.!?。！？]*/gu) ?? [];
  if (clauses.length < 2) return [];
  const matches = clauses.map(exact);
  return matches.every((rows) => rows.length === 1)
    ? matches.map((rows) => rows[0])
    : [];
}
export interface Plan {
  caption: string;
  llm_suggestion?: string | null;
  sign_language: string;
  written_script: string;
  gloss_sequence: string[];
  nmm_tags: string[];
  matched_phrase_ids: string[];
  fingerspelling_spans: { text: string }[];
  is_high_stakes: boolean;
  backend: string;
}
export function localPlan(
  text: string,
  sign: string,
  script: Script,
  entries: PhraseEntry[],
): Plan {
  const matches = textMatches(text, sign, entries);
  const matchedLabel =
    matches.length === 1 && key(meaning(matches[0], script)) === key(text)
      ? text
      : matches
          .map((p) => meaning(p, script))
          .join(script === "en" ? ". " : "。");
  return {
    caption: matches.length ? matchedLabel : text,
    llm_suggestion: null,
    sign_language: sign,
    written_script: script,
    gloss_sequence: matches.flatMap((p) => p.glossHint.split(" ")),
    nmm_tags: [],
    matched_phrase_ids: matches.map((p) => p.id),
    fingerspelling_spans: [],
    is_high_stakes: highStakes(text) || matches.some((p) => p.isHighStakes),
    backend: "device",
  };
}
export function resolveCaptionDisplay(
  local: Plan,
  plan: Plan,
  edited: string | null,
): { caption: string; llmSuggestion: string | null } {
  const verbatimCaption = plan.matched_phrase_ids.length
    ? plan.caption
    : local.caption;
  const caption = edited ?? verbatimCaption;
  const rawSuggestion =
    plan.llm_suggestion ??
    (!plan.matched_phrase_ids.length && plan.caption !== verbatimCaption
      ? plan.caption
      : null);
  const blockSuggestion =
    local.is_high_stakes ||
    plan.is_high_stakes ||
    highStakes(local.caption) ||
    highStakes(plan.caption) ||
    highStakes(caption) ||
    highStakes(verbatimCaption) ||
    (rawSuggestion ? highStakes(rawSuggestion) : false);
  const llmSuggestion =
    !blockSuggestion &&
    rawSuggestion &&
    rawSuggestion.trim() &&
    rawSuggestion.trim() !== caption.trim() &&
    rawSuggestion.trim() !== verbatimCaption.trim()
      ? rawSuggestion.trim()
      : null;
  return { caption, llmSuggestion };
}
export type Review =
  | { stage: "idle" }
  | { stage: "review"; text: string; result: MatchResult }
  | { stage: "confirmed"; text: string; result: MatchResult };
export type ReviewAction =
  | { type: "capture"; text: string; result: MatchResult }
  | { type: "suggest"; text: string }
  | { type: "edit"; text: string }
  | { type: "confirm" }
  | { type: "retry" };
export function reviewReducer(s: Review, a: ReviewAction): Review {
  if (a.type === "capture")
    return { stage: "review", text: a.text, result: a.result };
  if (a.type === "retry") return { stage: "idle" };
  if (s.stage === "idle") return s;
  if (a.type === "suggest")
    return s.stage === "review" ? { ...s, text: a.text } : s;
  if (a.type === "edit") return { ...s, stage: "review", text: a.text };
  if (a.type === "confirm" && s.stage === "review" && s.text.trim())
    return { ...s, stage: "confirmed", text: s.text.trim() };
  return s;
}
export function confirmedText(s: Review) {
  return s.stage === "confirmed" ? s.text : null;
}
export async function api<T>(
  path: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch("/api/" + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw new Error("The family bridge is unavailable.");
  return response.json() as Promise<T>;
}

export const SUPPORTED_NEURAL_SIGN_LANGUAGES = ["hksl", "csl", "asl"] as const;
export const DEFAULT_NEURAL_MAX_CHARS = 240;
export const DEFAULT_NEURAL_MAX_TEXT_TOKENS = 47;
export const DEFAULT_NEURAL_MAX_SLT_FRAMES = 600;

const NMM_TAG_ALIASES: Record<string, string> = {
  "[NEG_HEADSHAKE]": "[HEADSHAKE_NEG]",
};

export function normalizeNmmTag(tag: string): string {
  const trimmed = tag.trim();
  return NMM_TAG_ALIASES[trimmed] ?? trimmed;
}

export function normalizeNmmTags(tags: readonly string[] = []): string[] {
  return tags.map(normalizeNmmTag);
}

const UNCONDITIONAL_PROHIBITIVE_RE =
  /唔好|咪|不要|別|别|不可|禁止|切勿|唔准|不准|(?<![A-Za-z])(?:must\s+not|mustn't|never|cannot|can't|will\s+not|won't|refuse|stop|avoid|prohibit|forbid)(?![A-Za-z])/i;

const EN_DO_NEG_RE =
  /(?<![A-Za-z])(?:do\s+not|don't|does\s+not|doesn't|did\s+not|didn't)(?![A-Za-z])/gi;

const EN_DECLARATIVE_NEG_CLAUSE_RE =
  /^(?:(?:today|tonight|tomorrow|yesterday|now|well|also)\s*,?\s*)?(?:i|we|he|she|they|mom|mum|mother|dad|father|grandma|grandpa|brother|sister|son|daughter|wife|husband|family|friend|friends)\s+(?:do\s+not|don't|does\s+not|doesn't|did\s+not|didn't)\s+([A-Za-z]+)(.*)$/i;

const EN_SAFE_DECLARATIVE_VERBS = new Set([
  "eat", "drink", "cook", "go", "come", "meet", "see", "sleep", "rest",
  "walk", "read", "play", "wait", "chat", "love", "miss", "say", "have",
]);

const CJK_DECLARATIVE_NEG_CLAUSE_RE =
  /^(?:(?:今日|今天|今晚|聽日|明天|週末|周末|一陣|一会儿)[，,]?\s*)?(?:我哋|我們|我们|佢哋|他們|他们|她們|她们|我|佢|他|她|爸爸|媽媽|妈妈|阿爸|阿媽|阿妈|婆婆|公公|爺爺|爷爷|嫲嫲|奶奶|哥哥|姐姐|細佬|弟弟|妹妹|家人|朋友)(?:都|仲|還|还)?(?:唔|不|冇|沒|没|未|還未|还未)(?:食|吃|飲|喝|去|來|来|返|見|见|瞓|睡|休息|睇|看|聽|听|影|拍|坐|煮|做|想|要|愛|爱|餓|饿|渴|攰|累|開心|开心)([\u3400-\u9fff]*)$/u;

const CLAUSE_SPLIT_RE = /[^.!?。！？;；]+[.!?。！？;；]*/gu;
const STRIP_CLAUSE_EDGE_RE = /^[\s,.!?;:\-()、。，！？；：（）]+|[\s,.!?;:\-()、。，！？；：（）]+$/gu;
const CLAUSE_FINAL_MEI_RE = /未[呀啊呢啦]?(?=$|[?？!！。，,、\s])/gu;
const A_NOT_A_RE = /係咪|系咪|有冇|有沒有|有没有|([\u3400-\u9fff]{1,2})(?:唔|不)\1/gu;

const HIGH_CONSEQUENCE_DIRECTIVE_RE =
  /必須|必须|一定要|危險|危险|小心|立即|馬上|马上|立刻|(?<![A-Za-z])(?:must|immediately|urgent|warning|caution|danger|right\s+now|asap)(?![A-Za-z])/i;

const SAFE_EN_FN = new Set(safeVocab.en_function_words.map((w) => w.toLowerCase()));
const SAFE_EN_FAMILY = new Set(safeVocab.en_family_words.map((w) => w.toLowerCase()));
const SAFE_EN_ALL = new Set([...SAFE_EN_FN, ...SAFE_EN_FAMILY]);
const SAFE_CJK_TERMS = new Set(safeVocab.cjk_safe_terms.map((t) => t.trim()).filter(Boolean));
const SAFE_CJK_MAX_LEN = Math.max(1, ...Array.from(SAFE_CJK_TERMS, (t) => t.length));
const SAFE_CHARS_RE = /^[\sA-Za-z'\u3400-\u9fff,.!?;:\-()、。，！？；：（）]+$/u;

export function estimateNeuralTextTokens(
  text: string,
  nmmTags: readonly string[] = [],
): number {
  const norm = text.normalize("NFKC").replace(/[’‘ʼ]/g, "'").trim();
  if (!norm) return 0;
  const tagTokens = normalizeNmmTags(nmmTags).length * 5;
  const cjkChars = (norm.match(/[\u3400-\u9fff]/gu) ?? []).length;
  const latinOrNumWords = norm.match(/[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?/g) ?? [];
  const wordTokens = latinOrNumWords.reduce(
    (sum, w) => sum + Math.max(1, Math.ceil(w.length / 6)),
    0,
  );
  return tagTokens + Math.ceil(cjkChars * 1.5) + wordTokens;
}

function cleanForNegationScan(text: string): string {
  return text
    .replace(A_NOT_A_RE, "")
    .replace(CLAUSE_FINAL_MEI_RE, "")
    .replace(/唔該|唔该|唔好意思/g, "");
}

function isProhibitiveClause(clause: string): boolean {
  const cleaned = cleanForNegationScan(clause);
  if (UNCONDITIONAL_PROHIBITIVE_RE.test(cleaned)) return true;
  const doNegMatches = cleaned.match(EN_DO_NEG_RE) ?? [];
  if (!doNegMatches.length) return false;
  if (doNegMatches.length > 1) return true;
  const stripped = cleaned.replace(STRIP_CLAUSE_EDGE_RE, "");
  return !EN_DECLARATIVE_NEG_CLAUSE_RE.test(stripped);
}

export function isProhibitiveText(text: string): boolean {
  const norm = text.normalize("NFKC").replace(/[’‘ʼ]/g, "'").trim();
  if (!norm) return false;
  const clauses = norm.match(CLAUSE_SPLIT_RE) ?? [norm];
  return clauses.some(isProhibitiveClause);
}

function cjkRunIsSafe(run: string): boolean {
  let i = 0;
  while (i < run.length) {
    let matched = false;
    for (let k = Math.min(SAFE_CJK_MAX_LEN, run.length - i); k >= 1; k--) {
      if (SAFE_CJK_TERMS.has(run.slice(i, i + k))) {
        i += k;
        matched = true;
        break;
      }
    }
    if (!matched) return false;
  }
  return true;
}

function isVerifiedEverydayClause(clause: string): boolean {
  const stripped = clause.replace(STRIP_CLAUSE_EDGE_RE, "");
  if (!stripped) return false;
  const latinWords = stripped.match(/[A-Za-z]+(?:'[A-Za-z]+)?/g) ?? [];
  const cjkRuns = stripped.match(/[\u3400-\u9fff]+/gu) ?? [];
  if (!latinWords.length && !cjkRuns.length) return false;

  let standardOk = true;
  let hasContent = false;
  for (const w of latinWords) {
    const wl = w.toLowerCase();
    if (!SAFE_EN_ALL.has(wl)) {
      standardOk = false;
      break;
    }
    if (SAFE_EN_FAMILY.has(wl)) hasContent = true;
  }
  if (standardOk) {
    for (const run of cjkRuns) {
      if (!cjkRunIsSafe(run)) {
        standardOk = false;
        break;
      }
      hasContent = true;
    }
  }
  if (standardOk && hasContent) return true;

  // Narrowly allow bounded everyday declarative subject-negative-verb constructions.
  if (latinWords.length && !cjkRuns.length) {
    const m = EN_DECLARATIVE_NEG_CLAUSE_RE.exec(stripped);
    if (m) {
      const verb = m[1].toLowerCase();
      const rest = m[2] ?? "";
      if (EN_SAFE_DECLARATIVE_VERBS.has(verb)) {
        const restWords = rest.match(/[A-Za-z]+(?:'[A-Za-z]+)?/g) ?? [];
        if (restWords.every((w) => SAFE_EN_ALL.has(w.toLowerCase()))) {
          if (SAFE_EN_FAMILY.has(verb) || restWords.some((w) => SAFE_EN_FAMILY.has(w.toLowerCase()))) {
            return true;
          }
        }
      }
    }
  }

  if (cjkRuns.length && !latinWords.length) {
    const mCjk = CJK_DECLARATIVE_NEG_CLAUSE_RE.exec(stripped);
    if (mCjk) {
      const tail = mCjk[1] ?? "";
      if (!tail || cjkRunIsSafe(tail)) return true;
    }
  }

  return false;
}

function isVerifiedEverydayFamilyPhrase(norm: string): boolean {
  if (!norm || /\d/.test(norm) || !SAFE_CHARS_RE.test(norm)) return false;
  const clauses = norm.match(CLAUSE_SPLIT_RE) ?? [norm];
  const nonEmpty = clauses.filter((c) => c.replace(STRIP_CLAUSE_EDGE_RE, "").length > 0);
  if (!nonEmpty.length) return false;
  return nonEmpty.every(isVerifiedEverydayClause);
}

export interface NeuralSlgEligibility {
  eligible: boolean;
  isEverydaySafe: boolean;
  status:
    | "ok"
    | "blocked_high_stakes"
    | "unsupported_language"
    | "input_too_long"
    | "caption_only";
  isHighStakes: boolean;
  reason: string;
}

export function evaluateNeuralSlgEligibility(opts: {
  text: string;
  signLanguage: string;
  nmmTags?: readonly string[];
  supportedLanguages?: readonly string[];
  maxChars?: number;
  maxTokens?: number;
  forceHighStakes?: boolean;
}): NeuralSlgEligibility {
  const norm = opts.text.normalize("NFKC").replace(/[’‘ʼ]/g, "'").trim();
  if (!norm) {
    return {
      eligible: false,
      isEverydaySafe: false,
      status: opts.forceHighStakes ? "blocked_high_stakes" : "caption_only",
      isHighStakes: Boolean(opts.forceHighStakes),
      reason: "Empty caption.",
    };
  }
  const nmmTags = normalizeNmmTags(opts.nmmTags ?? []);
  if (
    opts.forceHighStakes ||
    highStakes(norm) ||
    nmmTags.some(highStakes) ||
    isProhibitiveText(norm) ||
    HIGH_CONSEQUENCE_DIRECTIVE_RE.test(norm)
  ) {
    return {
      eligible: false,
      isEverydaySafe: false,
      status: "blocked_high_stakes",
      isHighStakes: true,
      reason:
        "OpenDeaf never synthesizes neural signs for medical, legal, financial, emergency, or prohibitive turns.",
    };
  }
  const everydaySafe = isVerifiedEverydayFamilyPhrase(norm);
  const supported = (opts.supportedLanguages ?? SUPPORTED_NEURAL_SIGN_LANGUAGES).map((s) =>
    s.trim().toLowerCase(),
  );
  if (!supported.includes(opts.signLanguage.trim().toLowerCase())) {
    return {
      eligible: false,
      isEverydaySafe: everydaySafe,
      status: "unsupported_language",
      isHighStakes: false,
      reason: `Neural preview supports ${supported.join(", ").toUpperCase()} only.`,
    };
  }
  const maxChars = opts.maxChars ?? DEFAULT_NEURAL_MAX_CHARS;
  const maxTokens = opts.maxTokens ?? DEFAULT_NEURAL_MAX_TEXT_TOKENS;
  const estTokens = estimateNeuralTextTokens(norm, nmmTags);
  if (norm.length > maxChars || estTokens > maxTokens) {
    return {
      eligible: false,
      isEverydaySafe: everydaySafe,
      status: "input_too_long",
      isHighStakes: false,
      reason: `Caption exceeds neural preview limit (${norm.length}/${maxChars} chars, ~${estTokens}/${maxTokens} tokens).`,
    };
  }
  if (!everydaySafe) {
    return {
      eligible: false,
      isEverydaySafe: false,
      status: "caption_only",
      isHighStakes: false,
      reason:
        "Caption only — approximate neural preview is limited to verified everyday family phrases.",
    };
  }
  return { eligible: true, isEverydaySafe: true, status: "ok", isHighStakes: false, reason: "" };
}

export interface NeuralSLGResponse {
  status:
    | "ok"
    | "blocked_high_stakes"
    | "unsupported_language"
    | "input_too_long"
    | "unconfigured";
  is_high_stakes: boolean;
  fps: number;
  frames: number[][];
  has_arkit_face?: boolean;
  generated_ticks: number;
  sign_language: string;
  written_script: string;
  backend: string;
  message?: string;
}

export interface NeuralSLTResponse {
  status: "ok" | "unsure" | "unsupported_language" | "input_too_long" | "unconfigured";
  text: string;
  confidence: number;
  requires_signer_confirmation: boolean;
  is_high_stakes: boolean;
  backend: string;
  message?: string;
}

export function neuralFramesToClip(
  frames: readonly (readonly number[])[],
  opts: {
    signLanguage: string;
    writtenScript: string;
    clipId?: string;
    fps?: number;
    has_arkit_face?: boolean;
  },
): CanonicalPoseClip | null {
  if (!frames.length) return null;
  const fps = opts.fps && opts.fps > 0 ? opts.fps : CANONICAL_FPS;
  const arkitEnd = TOTAL_FRAME_DIM - NUM_FACE_RATIOS;
  const arkitStart = arkitEnd - NUM_ARKIT_BLENDSHAPES;
  const validFrames = frames
    .filter((f) => Array.isArray(f) && f.length === TOTAL_FRAME_DIM && f.every(Number.isFinite))
    .map((f, frameIndex) => ({
      frameIndex,
      timestampMs: (frameIndex * 1000) / fps,
      features: Array.from(f),
      confidence: { body: 0.9, leftHand: 0.85, rightHand: 0.85, face: 0.8 },
      masks: {
        has3d: false,
        hasLeftHand: true,
        hasRightHand: true,
        hasArkitFace: opts.has_arkit_face ?? f.slice(arkitStart, arkitEnd).some((value) => value !== 0),
        hasFaceRatios: true,
      },
    }));
  if (!validFrames.length) return null;
  return {
    schemaVersion: SCHEMA_VERSION,
    clipId: opts.clipId ?? "neural-bilm-preview",
    fps,
    signLanguage: opts.signLanguage,
    writtenScript: opts.writtenScript,
    handedness: "right",
    normalization: {
      origin: { x: 0, y: 0, z: 0 },
      scale: 1,
      leftPalmScale: 0.22,
      rightPalmScale: 0.22,
    },
    provenance: {
      source: "opendeaf-bilm",
      extractorVersion: "opendeaf-bilm-v1",
      license: "research-only",
      allowPublicTraining: false,
      allowCommercialRedistribution: false,
    },
    frames: validFrames,
  };
}

export type SelectedPlayback =
  | { tier: "blocked_high_stakes"; badge: string; clips: CanonicalPoseClip[]; steps?: undefined }
  | { tier: "personal_clip"; badge: string; clips: CanonicalPoseClip[]; steps?: undefined }
  | { tier: "neural_bilm"; badge: string; clips: CanonicalPoseClip[]; steps?: undefined }
  | { tier: "composed_preview"; badge: string; clips: CanonicalPoseClip[]; steps?: ComposedStep[] }
  | { tier: "caption_only"; badge: string; clips: CanonicalPoseClip[]; steps?: undefined };

export interface PlanGeneration {
  key: string;
  gen: number;
}

export interface SettledPlanState {
  key: string;
  gen: number;
  state: "settled" | "offline";
}

export function advancePlanGeneration(
  prev: PlanGeneration,
  nextKey: string,
): PlanGeneration {
  return prev.key === nextKey ? prev : { key: nextKey, gen: prev.gen + 1 };
}

export function isPlanGenerationSettled(
  active: PlanGeneration,
  settled: SettledPlanState | null,
  hasText: boolean,
): boolean {
  if (!hasText) return true;
  return settled !== null && settled.key === active.key && settled.gen === active.gen;
}

export function selectPlaybackTier(opts: {
  isHighStakes: boolean;
  composed: ComposedPlayback;
  neuralClip?: CanonicalPoseClip | null;
  stickyBlocked?: boolean;
  serverSettled?: boolean;
  eligibility?: NeuralSlgEligibility;
}): SelectedPlayback {
  if (
    opts.stickyBlocked ||
    opts.isHighStakes ||
    opts.composed.mode === "blocked_high_stakes" ||
    opts.eligibility?.isHighStakes
  ) {
    return { tier: "blocked_high_stakes", badge: "Caption only · Safety guardrail", clips: [] };
  }
  if (opts.serverSettled === false) {
    return { tier: "caption_only", badge: "Caption only · Verifying plan", clips: [] };
  }
  if (opts.eligibility && !opts.eligibility.isEverydaySafe) {
    return { tier: "caption_only", badge: "Caption only", clips: [] };
  }
  if (
    opts.composed.mode === "exact" &&
    opts.composed.hasPersonal &&
    !opts.composed.hasSynthetic &&
    opts.composed.clips.length > 0
  ) {
    return { tier: "personal_clip", badge: "Personal recording", clips: opts.composed.clips };
  }
  const allowNeural = opts.eligibility ? opts.eligibility.eligible : true;
  if (allowNeural && opts.neuralClip && opts.neuralClip.frames.length > 0) {
    return { tier: "neural_bilm", badge: "Neural preview (OpenDeaf-BiLM)", clips: [opts.neuralClip] };
  }
  if (opts.composed.clips.length > 0) {
    const badge =
      opts.composed.mode === "exact"
        ? opts.composed.hasPersonal
          ? "Personal + demo"
          : "Synthetic demo"
        : opts.composed.hasPersonal
          ? "Personal + gloss preview"
          : "Gloss preview (illustrative)";
    return {
      tier: "composed_preview",
      badge,
      clips: opts.composed.clips,
      steps: opts.composed.mode === "composed" ? opts.composed.steps : undefined,
    };
  }
  return { tier: "caption_only", badge: "Caption only", clips: [] };
}

export interface NeuralClipState {
  gen: number;
  key: string;
  clip: CanonicalPoseClip;
}

/**
 * Evaluate fail-closed neural SLG eligibility jointly across the original spoken/written
 * turn and its resolved/translated caption so a benign caption match can never mask a
 * high-stakes or unverified source turn.
 */
export function evaluateSourceAndCaptionEligibility(opts: {
  text: string;
  caption: string;
  llmSuggestion?: string | null;
  planIsHighStakes?: boolean;
  stickyBlocked?: boolean;
  sign: string;
  nmmTags?: readonly string[];
  supportedSignLanguages: readonly string[];
  maxTextTokens: number;
}): {
  isTurnHighStakes: boolean;
  sourceEligibility: NeuralSlgEligibility;
  captionEligibility: NeuralSlgEligibility;
  neuralEligibility: NeuralSlgEligibility;
  effectiveHighStakes: boolean;
} {
  const isTurnHighStakes = Boolean(
    opts.stickyBlocked ||
      highStakes(opts.text) ||
      highStakes(opts.caption) ||
      (opts.llmSuggestion ? highStakes(opts.llmSuggestion) : false) ||
      opts.planIsHighStakes,
  );
  const sourceEligibility = evaluateNeuralSlgEligibility({
    text: opts.text,
    signLanguage: opts.sign,
    nmmTags: opts.nmmTags,
    supportedLanguages: opts.supportedSignLanguages,
    maxTokens: opts.maxTextTokens,
    forceHighStakes: isTurnHighStakes,
  });
  const captionEligibility =
    opts.caption && opts.caption !== opts.text
      ? evaluateNeuralSlgEligibility({
          text: opts.caption,
          signLanguage: opts.sign,
          nmmTags: opts.nmmTags,
          supportedLanguages: opts.supportedSignLanguages,
          maxTokens: opts.maxTextTokens,
          forceHighStakes: isTurnHighStakes,
        })
      : sourceEligibility;
  const picked = sourceEligibility.isHighStakes
    ? sourceEligibility
    : captionEligibility.isHighStakes
      ? captionEligibility
      : !sourceEligibility.eligible
        ? sourceEligibility
        : captionEligibility;
  const neuralEligibility: NeuralSlgEligibility = {
    ...picked,
    isEverydaySafe:
      sourceEligibility.isEverydaySafe && captionEligibility.isEverydaySafe,
  };
  return {
    isTurnHighStakes,
    sourceEligibility,
    captionEligibility,
    neuralEligibility,
    effectiveHighStakes: isTurnHighStakes || neuralEligibility.isHighStakes,
  };
}

/**
 * Resolve Family Chat playback tier and generation-scoped neural clip state from one
 * shared pure state machine used by both UI rendering and regression tests.
 */
export function resolveFamilyChatPlayback(opts: {
  text: string;
  caption: string;
  llmSuggestion: string | null;
  sign: string;
  entries: readonly PhraseEntry[];
  matches: readonly PhraseEntry[];
  exactValid: boolean;
  plan: Plan;
  requestKey: string;
  activePlanGen: PlanGeneration;
  server: { gen: number; requestKey: string; plan: Plan } | null;
  settledPlan: SettledPlanState | null;
  blockedRequestKey: string | null;
  blockedKeys: ReadonlySet<string>;
  neuralCaps: {
    available: boolean;
    supportedSignLanguages: readonly string[];
    maxTextTokens: number;
  };
  neuralState: NeuralClipState | null;
}) {
  const serverSettled =
    opts.server?.requestKey === opts.requestKey &&
    opts.server.gen === opts.activePlanGen.gen;
  const planResolved = isPlanGenerationSettled(
    opts.activePlanGen,
    opts.settledPlan,
    Boolean(opts.text.trim()),
  );
  const stickyBlocked =
    opts.blockedRequestKey === opts.requestKey ||
    opts.blockedKeys.has(opts.requestKey);
  const {
    isTurnHighStakes,
    sourceEligibility,
    captionEligibility,
    neuralEligibility,
    effectiveHighStakes,
  } = evaluateSourceAndCaptionEligibility({
    text: opts.text,
    caption: opts.caption,
    llmSuggestion: opts.llmSuggestion,
    planIsHighStakes: opts.plan.is_high_stakes,
    stickyBlocked,
    sign: opts.sign,
    nmmTags: opts.plan.nmm_tags,
    supportedSignLanguages: opts.neuralCaps.supportedSignLanguages,
    maxTextTokens: opts.neuralCaps.maxTextTokens,
  });
  const playback = composeSignPlayback({
    text: opts.text,
    signLanguage: opts.sign,
    glossSequence: opts.plan.gloss_sequence,
    nmmTags: normalizeNmmTags(opts.plan.nmm_tags) as NmmTag[],
    isHighStakes: effectiveHighStakes,
    entries: [...opts.entries],
    exactMatches: opts.exactValid ? [...opts.matches] : [],
  });
  const isExactPersonal =
    playback.mode === "exact" &&
    playback.hasPersonal &&
    !playback.hasSynthetic &&
    playback.clips.length > 0;
  const activeNeuralClip =
    serverSettled &&
    !effectiveHighStakes &&
    !isExactPersonal &&
    neuralEligibility.eligible &&
    opts.neuralState?.key === opts.requestKey &&
    opts.neuralState.gen === opts.activePlanGen.gen
      ? opts.neuralState.clip
      : null;
  const selectedPlayback = selectPlaybackTier({
    isHighStakes: effectiveHighStakes,
    stickyBlocked,
    serverSettled: planResolved,
    eligibility: neuralEligibility,
    composed: playback,
    neuralClip: activeNeuralClip,
  });
  return {
    serverSettled,
    planResolved,
    stickyBlocked,
    isTurnHighStakes,
    sourceEligibility,
    captionEligibility,
    neuralEligibility,
    effectiveHighStakes,
    playback,
    isExactPersonal,
    activeNeuralClip,
    selectedPlayback,
  };
}
