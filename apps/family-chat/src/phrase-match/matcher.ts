import type { CanonicalPoseClip, CanonicalPoseFrame } from "@opendeaf/pose";
import type { PhraseEntry } from "./bank.js";

export const STREAM_WEIGHTS = {
  body: 1,
  leftHand: 2.5,
  rightHand: 2.5,
  contacts: 3,
  face: 1.8,
} as const;
const USABLE_CONFIDENCE = 0.55;
const HAND_PRESENCE_MISMATCH = 0.08;
const MIN_USABLE_HAND_RATIO = 0.25;
const MIN_USABLE_BODY_RATIO = 0.25;

interface MatchGate {
  maxDistance: number;
  minMargin: number;
  maxPersonalDistance?: number;
}

export const DEFAULT_GATE = {
  maxDistance: 0.05,
  minMargin: 0.012,
  maxPersonalDistance: 0.075,
};
export interface Candidate {
  entry: PhraseEntry;
  distance: number;
}
export interface MatchResult {
  status: "matched" | "unsure" | "no_match";
  bestMatch: PhraseEntry | null;
  candidates: Candidate[];
  bestDistance: number;
  secondBestMargin: number;
  confidenceScore: number;
}

function frameCost(a: CanonicalPoseFrame, b: CanonicalPoseFrame) {
  const weight = STREAM_WEIGHTS;
  const x = a.features,
    y = b.features;
  function rms(start: number, end: number) {
    let sum = 0;
    for (let i = start; i < end; i++) sum += (x[i] - y[i]) ** 2;
    return Math.sqrt(sum / (end - start));
  }
  let total = 0,
    observed = 0;
  function add(w: number, d: number) {
    total += w * d;
    observed += w;
  }
  const body = Math.min(a.confidence.body, b.confidence.body);
  add(weight.body * body, 0.75 * rms(0, 39) + 0.25 * rms(39, 78));
  let handMismatch = 0;
  for (const side of ["leftHand", "rightHand"] as const) {
    const mask = side === "leftHand" ? "hasLeftHand" : "hasRightHand";
    const start = side === "leftHand" ? 78 : 180;
    if (a.masks[mask] !== b.masks[mask]) handMismatch += HAND_PRESENCE_MISMATCH;
    if (!a.masks[mask] || !b.masks[mask]) continue;
    const c = Math.min(a.confidence[side], b.confidence[side]);
    add(
      weight[side] * c,
      0.24 * rms(start, start + 6) +
        0.64 * rms(start + 6, start + 66) +
        0.12 * rms(start + 81, start + 102),
    );
    add((weight.contacts * c) / 2, rms(start + 66, start + 81));
  }
  const face = Math.min(a.confidence.face, b.confidence.face);
  let fd = rms(282, 294),
    parts = 1;
  if (a.masks.hasArkitFace && b.masks.hasArkitFace) {
    fd += rms(294, 346);
    parts++;
  }
  if (a.masks.hasFaceRatios && b.masks.hasFaceRatios) {
    fd += rms(346, 356);
    parts++;
  }
  add(weight.face * face, fd / parts);
  // Keep geometric distance free of absolute low-evidence penalties so rest frames
  // preserve zero self-distance; matchPhrase gates separately on usable aligned evidence.
  return (observed > 0 ? total / observed : 0) + handMismatch;
}

function hasUsableHandPair(a: CanonicalPoseFrame, b: CanonicalPoseFrame): boolean {
  const leftOk =
    a.masks.hasLeftHand &&
    b.masks.hasLeftHand &&
    Math.min(a.confidence.leftHand, b.confidence.leftHand) >= USABLE_CONFIDENCE;
  const rightOk =
    a.masks.hasRightHand &&
    b.masks.hasRightHand &&
    Math.min(a.confidence.rightHand, b.confidence.rightHand) >= USABLE_CONFIDENCE;
  return leftOk || rightOk;
}

function hasUsableBodyPair(a: CanonicalPoseFrame, b: CanonicalPoseFrame): boolean {
  return Math.min(a.confidence.body, b.confidence.body) >= USABLE_CONFIDENCE;
}

function sample(clip: CanonicalPoseClip) {
  const n = clip.frames.length;
  return n <= 72
    ? clip.frames
    : Array.from(
        { length: 72 },
        (_, i) => clip.frames[Math.round((i * (n - 1)) / 71)],
      );
}

interface ClipAlignment {
  distance: number;
  pathLength: number;
  usableHandSteps: number;
  usableBodySteps: number;
  hasUsableEvidence: boolean;
}

function alignClips(a: CanonicalPoseClip, b: CanonicalPoseClip): ClipAlignment {
  if (a.signLanguage !== b.signLanguage || !a.frames.length || !b.frames.length) {
    return {
      distance: Infinity,
      pathLength: 0,
      usableHandSteps: 0,
      usableBodySteps: 0,
      hasUsableEvidence: false,
    };
  }
  const x = sample(a),
    y = sample(b);
  let prev = new Float64Array(y.length + 1).fill(Infinity),
    curr = prev.slice();
  let lengths = new Uint16Array(y.length + 1),
    next = lengths.slice();
  let handHits = new Uint16Array(y.length + 1),
    nextHandHits = handHits.slice();
  let bodyHits = new Uint16Array(y.length + 1),
    nextBodyHits = bodyHits.slice();
  prev[0] = 0;
  for (let i = 1; i <= x.length; i++) {
    curr.fill(Infinity);
    const center = (i * y.length) / x.length,
      radius = Math.max(
        3,
        Math.ceil(y.length * 0.25),
        Math.ceil(y.length / x.length),
      );
    for (
      let j = Math.max(1, Math.floor(center - radius));
      j <= Math.min(y.length, Math.ceil(center + radius));
      j++
    ) {
      let cost = prev[j - 1],
        len = lengths[j - 1],
        hh = handHits[j - 1],
        bh = bodyHits[j - 1];
      if (prev[j] < cost) {
        cost = prev[j];
        len = lengths[j];
        hh = handHits[j];
        bh = bodyHits[j];
      }
      if (curr[j - 1] < cost) {
        cost = curr[j - 1];
        len = next[j - 1];
        hh = nextHandHits[j - 1];
        bh = nextBodyHits[j - 1];
      }
      const fa = x[i - 1];
      const fb = y[j - 1];
      curr[j] = cost + frameCost(fa, fb);
      next[j] = len + 1;
      nextHandHits[j] = hh + (hasUsableHandPair(fa, fb) ? 1 : 0);
      nextBodyHits[j] = bh + (hasUsableBodyPair(fa, fb) ? 1 : 0);
    }
    [prev, curr] = [curr, prev];
    [lengths, next] = [next, lengths];
    [handHits, nextHandHits] = [nextHandHits, handHits];
    [bodyHits, nextBodyHits] = [nextBodyHits, bodyHits];
  }
  const pathLength = lengths[y.length];
  const usableHandSteps = handHits[y.length];
  const usableBodySteps = bodyHits[y.length];
  const distance = pathLength > 0 ? prev[y.length] / pathLength : Infinity;
  const minHandSteps = Math.min(4, Math.min(x.length, y.length));
  const hasUsableEvidence =
    Number.isFinite(distance) &&
    pathLength > 0 &&
    usableHandSteps >= minHandSteps &&
    usableHandSteps / pathLength >= MIN_USABLE_HAND_RATIO &&
    usableBodySteps / pathLength >= MIN_USABLE_BODY_RATIO;
  return {
    distance,
    pathLength,
    usableHandSteps,
    usableBodySteps,
    hasUsableEvidence,
  };
}

/** Endpoint-constrained DTW with normalized-time band and path-length normalization. */
export function clipDistance(
  a: CanonicalPoseClip,
  b: CanonicalPoseClip,
): number {
  return alignClips(a, b).distance;
}

// Leave-one-repetition-out enrollment distances estimate normal within-phrase variation.
// Recompute directly from live enrollment clips so append, remove, replacement, and
// in-place mutations always recalibrate accurately without stale identity-only caches.
function distanceLimit(entry: PhraseEntry, gate: MatchGate) {
  const { maxDistance, maxPersonalDistance = maxDistance } = gate;
  if (entry.clips.length < 2 || maxPersonalDistance <= maxDistance)
    return maxDistance;
  const recordings = entry.clips.filter(
    (clip) => clip.provenance.source !== "synthetic",
  );
  let spread = 0;
  if (recordings.length >= 2) {
    const nearest = recordings.map((a, i) =>
      Math.min(
        ...recordings.map((b, j) => (i === j ? Infinity : clipDistance(a, b))),
      ),
    );
    const largest = Math.max(...nearest);
    if (Number.isFinite(largest)) spread = largest;
  }
  // Duplicate or tightly clustered repetitions retain the single-recording limit.
  return Math.min(
    maxPersonalDistance,
    Math.max(maxDistance, spread * 1.6 + 0.008),
  );
}

export function matchPhrase(
  clip: CanonicalPoseClip,
  entries: PhraseEntry[],
  gate: MatchGate = DEFAULT_GATE,
): MatchResult {
  const evaluated = entries
    .filter((e) => e.signLanguage === clip.signLanguage && e.clips.length)
    .map((entry) => {
      const alignments = entry.clips
        .map((ref) => alignClips(clip, ref))
        .filter((a) => Number.isFinite(a.distance));
      const qualified = alignments.filter((a) => a.hasUsableEvidence);
      const pool = qualified.length ? qualified : alignments;
      const bestAlign = pool.reduce<ClipAlignment | null>(
        (acc, item) => (!acc || item.distance < acc.distance ? item : acc),
        null,
      );
      return {
        entry,
        distance: bestAlign?.distance ?? Infinity,
        hasUsableEvidence: bestAlign?.hasUsableEvidence ?? false,
      };
    })
    .filter((c) => Number.isFinite(c.distance))
    .sort((a, b) => a.distance - b.distance);

  const qualifiedCandidates = evaluated.filter((c) => c.hasUsableEvidence);
  const ranked = qualifiedCandidates.length ? qualifiedCandidates : evaluated;
  const best = qualifiedCandidates[0];
  const d = best?.distance ?? evaluated[0]?.distance ?? Infinity;
  const margin = best
    ? (qualifiedCandidates[1]?.distance ?? Infinity) - best.distance
    : 0;
  const limit = best ? distanceLimit(best.entry, gate) : gate.maxDistance;
  const status =
    clip.frames.length < 4 || !best || d > limit
      ? "no_match"
      : margin < gate.minMargin
        ? "unsure"
        : "matched";
  return {
    status,
    bestMatch: status === "matched" ? best.entry : null,
    candidates: ranked.slice(0, 3).map(({ entry, distance }) => ({
      entry,
      distance,
    })),
    bestDistance: d,
    secondBestMargin: margin,
    confidenceScore:
      clip.frames.length < 4 || !best
        ? 0
        : Math.max(0, 1 - d / limit) *
          Math.min(1, margin / (2 * gate.minMargin)),
  };
}
