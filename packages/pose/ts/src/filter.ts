import {
  CANONICAL_FPS,
  NUM_ARKIT_BLENDSHAPES,
  NUM_BODY_JOINTS,
  NUM_FACE_RATIOS,
  NUM_HAND_JOINTS,
  type Landmark3D,
  type RawHolisticFrame,
} from "./schema.js";

/**
 * Adaptive One-Euro Filter (Casiez et al., CHI 2012):
 * suppresses high-frequency tracking jitter during sign holds without lagging fast transitions.
 */
export class OneEuroFilter1D {
  private prevValue: number | null = null;
  private prevDeriv = 0;
  private prevTimestampSec: number | null = null;

  constructor(
    private readonly minCutoff = 1.5,
    private readonly beta = 0.08,
    private readonly dCutoff = 1.0,
  ) {}

  private alpha(cutoff: number, dt: number): number {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / Math.max(dt, 1e-4));
  }

  filter(value: number, timestampSec: number): number {
    if (this.prevValue === null || this.prevTimestampSec === null) {
      this.prevValue = value;
      this.prevTimestampSec = timestampSec;
      return value;
    }
    const dt = Math.max(timestampSec - this.prevTimestampSec, 1e-4);
    const rawDeriv = (value - this.prevValue) / dt;
    const aD = this.alpha(this.dCutoff, dt);
    const filteredDeriv = aD * rawDeriv + (1 - aD) * this.prevDeriv;

    const cutoff = this.minCutoff + this.beta * Math.abs(filteredDeriv);
    const a = this.alpha(cutoff, dt);
    const filtered = a * value + (1 - a) * this.prevValue;

    this.prevValue = filtered;
    this.prevDeriv = filteredDeriv;
    this.prevTimestampSec = timestampSec;
    return filtered;
  }

  reset(): void {
    this.prevValue = null;
    this.prevDeriv = 0;
    this.prevTimestampSec = null;
  }
}

export function smoothLandmarkSequence(
  frames: RawHolisticFrame[],
  minCutoff = 1.5,
  beta = 0.08,
): RawHolisticFrame[] {
  if (frames.length <= 1) return frames;

  const makeTripletFilters = (count: number) =>
    Array.from({ length: count }, () => [
      new OneEuroFilter1D(minCutoff, beta),
      new OneEuroFilter1D(minCutoff, beta),
      new OneEuroFilter1D(minCutoff, beta),
    ]);

  const bodyFilters = makeTripletFilters(NUM_BODY_JOINTS);
  const leftFilters = makeTripletFilters(NUM_HAND_JOINTS);
  const rightFilters = makeTripletFilters(NUM_HAND_JOINTS);
  const arkitFilters = Array.from({ length: NUM_ARKIT_BLENDSHAPES }, () => new OneEuroFilter1D(2.0, 0.05));

  const filterList = (
    list: Landmark3D[] | null | undefined,
    filters: OneEuroFilter1D[][],
    tSec: number,
  ): Landmark3D[] | null | undefined => {
    if (!list) return list;
    return list.map((lm, i) => {
      if (lm.confidence < 0.05) return { ...lm };
      return {
        x: filters[i][0].filter(lm.x, tSec),
        y: filters[i][1].filter(lm.y, tSec),
        z: filters[i][2].filter(lm.z, tSec),
        confidence: lm.confidence,
      };
    });
  };

  return frames.map((rf) => {
    const tSec = rf.timestampMs / 1000;
    return {
      ...rf,
      body: filterList(rf.body, bodyFilters, tSec) ?? rf.body,
      leftHand: filterList(rf.leftHand, leftFilters, tSec),
      rightHand: filterList(rf.rightHand, rightFilters, tSec),
      arkitBlendshapes: rf.arkitBlendshapes
        ? rf.arkitBlendshapes.map((v, i) => arkitFilters[i].filter(v, tSec))
        : rf.arkitBlendshapes,
    };
  });
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

const MAX_HAND_BRIDGE_GAP_MS = 100;

function lerpLandmarks(
  a: Landmark3D[] | null | undefined,
  b: Landmark3D[] | null | undefined,
  alpha: number,
  options?: { allowSingleEndpoint?: boolean; gapMs?: number; halfStepMs?: number },
): Landmark3D[] | null | undefined {
  if (!a && !b) return null;
  const gap = options?.gapMs ?? 0;
  const halfStep = options?.halfStepMs ?? 1000 / (2 * CANONICAL_FPS);
  if (options?.allowSingleEndpoint === false && gap > MAX_HAND_BRIDGE_GAP_MS) {
    // Partition the timeline into half-open canonical bins [t - halfStep, t + halfStep)
    // so each measured endpoint snaps to at most one canonical grid timestamp.
    const distFromA = alpha * gap;
    const distFromB = (1 - alpha) * gap;
    if (a && distFromA < halfStep - 1e-6) return a.map((lm) => ({ ...lm }));
    if (b && distFromB <= halfStep + 1e-6) return b.map((lm) => ({ ...lm }));
    return null;
  }
  if (!a || !b) {
    if (options?.allowSingleEndpoint === false) {
      if (a && alpha <= 0.25) return a.map((lm) => ({ ...lm }));
      if (b && alpha >= 0.75) return b.map((lm) => ({ ...lm }));
      return null;
    }
    const present = a ?? b;
    return present ? present.map((lm) => ({ ...lm })) : null;
  }
  return a.map((la, i) => {
    const lb = b[i] ?? la;
    return {
      x: lerp(la.x, lb.x, alpha),
      y: lerp(la.y, lb.y, alpha),
      z: lerp(la.z, lb.z, alpha),
      confidence: lerp(la.confidence, lb.confidence, alpha),
    };
  });
}

function lerpArray(
  a: number[] | null | undefined,
  b: number[] | null | undefined,
  alpha: number,
  expectedLen: number,
): number[] | null | undefined {
  if (!a || !b || a.length !== expectedLen || b.length !== expectedLen) return a ?? b ?? null;
  return a.map((va, i) => lerp(va, b[i], alpha));
}

/**
 * Resamples arbitrary variable-rate capture frames (e.g. 15/30/60 FPS webcam)
 * onto the canonical 24 FPS grid.
 */
export function resampleToCanonicalFps(
  frames: RawHolisticFrame[],
  targetFps = CANONICAL_FPS,
): RawHolisticFrame[] {
  if (frames.length <= 1) return frames;

  const sorted = [...frames].sort((a, b) => a.timestampMs - b.timestampMs);
  const startMs = sorted[0].timestampMs;
  const endMs = sorted[sorted.length - 1].timestampMs;
  const durationMs = endMs - startMs;
  if (durationMs <= 0) return [sorted[0]];

  const stepMs = 1000 / targetFps;
  const numOut = Math.max(2, Math.round(durationMs / stepMs) + 1);
  const resampled: RawHolisticFrame[] = [];

  let cursor = 0;
  for (let i = 0; i < numOut; i++) {
    const targetMs = startMs + i * stepMs;
    while (cursor < sorted.length - 2 && sorted[cursor + 1].timestampMs < targetMs) {
      cursor++;
    }
    const f0 = sorted[cursor];
    const f1 = sorted[Math.min(cursor + 1, sorted.length - 1)];
    const span = Math.max(f1.timestampMs - f0.timestampMs, 1e-4);
    const alpha = Math.max(0, Math.min(1, (targetMs - f0.timestampMs) / span));

    resampled.push({
      timestampMs: Math.round(i * stepMs),
      body: lerpLandmarks(f0.body, f1.body, alpha) ?? f0.body,
      leftHand: lerpLandmarks(f0.leftHand, f1.leftHand, alpha, {
        allowSingleEndpoint: false,
        gapMs: span,
        halfStepMs: stepMs / 2,
      }),
      rightHand: lerpLandmarks(f0.rightHand, f1.rightHand, alpha, {
        allowSingleEndpoint: false,
        gapMs: span,
        halfStepMs: stepMs / 2,
      }),
      arkitBlendshapes: lerpArray(f0.arkitBlendshapes, f1.arkitBlendshapes, alpha, NUM_ARKIT_BLENDSHAPES),
      faceRatios: lerpArray(f0.faceRatios, f1.faceRatios, alpha, NUM_FACE_RATIOS),
      headRot6d: lerpArray(f0.headRot6d, f1.headRot6d, alpha, 6),
      has3d: f0.has3d && f1.has3d,
    });
  }

  return resampled;
}
