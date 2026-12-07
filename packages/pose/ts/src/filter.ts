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

export const RESAMPLE_TRANSFORM_VERSION = "fixed_grid_v2";
const MAX_HAND_BRIDGE_GAP_MS = 100;
const MAX_CAPTURE_DISCONTINUITY_MS = 200;

export type ChannelSupportKind = "measured" | "derived" | "missing";

export interface FrameResampleSupport {
  version: string;
  isMeasuredEndpoint: boolean;
  isDerived: boolean;
  body: ChannelSupportKind;
  leftHand: ChannelSupportKind;
  rightHand: ChannelSupportKind;
  arkitBlendshapes: ChannelSupportKind;
  faceRatios: ChannelSupportKind;
  headRot6d: ChannelSupportKind;
  has3d: ChannelSupportKind;
}

export interface ResampledHolisticFrame extends RawHolisticFrame {
  support: FrameResampleSupport;
}

export interface ResampleOptions {
  targetFps?: number;
  maxDiscontinuityMs?: number;
}

function cloneLandmarks(list: Landmark3D[]): Landmark3D[] {
  return list.map((lm) => ({ ...lm }));
}

function lerpLandmarksWithSupport(
  a: Landmark3D[] | null | undefined,
  b: Landmark3D[] | null | undefined,
  alpha: number,
  options?: {
    allowSingleEndpoint?: boolean;
    gapMs?: number;
    halfStepMs?: number;
    maxDiscontinuityMs?: number;
  },
): { landmarks: Landmark3D[] | null; support: ChannelSupportKind } {
  if (alpha <= 1e-6) {
    return a ? { landmarks: cloneLandmarks(a), support: "measured" } : { landmarks: null, support: "missing" };
  }
  if (alpha >= 1 - 1e-6) {
    return b ? { landmarks: cloneLandmarks(b), support: "measured" } : { landmarks: null, support: "missing" };
  }
  if (!a && !b) return { landmarks: null, support: "missing" };

  const gap = options?.gapMs ?? 0;
  const halfStep = options?.halfStepMs ?? 1000 / (2 * CANONICAL_FPS);
  const maxDiscontinuity = options?.maxDiscontinuityMs ?? MAX_CAPTURE_DISCONTINUITY_MS;
  const isDiscontinuity = gap > maxDiscontinuity;

  // Handle two valid tracked endpoints first on any continuous capture interval (including < 10 Hz).
  if (a && b && !isDiscontinuity) {
    return {
      landmarks: a.map((la, i) => {
        const lb = b[i] ?? la;
        return {
          x: lerp(la.x, lb.x, alpha),
          y: lerp(la.y, lb.y, alpha),
          z: lerp(la.z, lb.z, alpha),
          confidence: lerp(la.confidence, lb.confidence, alpha),
        };
      }),
      support: "derived",
    };
  }

  // Missing-side gap or real capture discontinuity: never fabricate an interpolated bridge.
  if (options?.allowSingleEndpoint === false) {
    if (gap > MAX_HAND_BRIDGE_GAP_MS) {
      // Partition the timeline into half-open canonical bins [t - halfStep, t + halfStep)
      // so each measured endpoint snaps to at most one canonical grid timestamp.
      const distFromA = alpha * gap;
      const distFromB = (1 - alpha) * gap;
      if (a && distFromA < halfStep - 1e-6) {
        return { landmarks: cloneLandmarks(a), support: "derived" };
      }
      if (b && distFromB <= halfStep + 1e-6) {
        return { landmarks: cloneLandmarks(b), support: "derived" };
      }
      return { landmarks: null, support: "missing" };
    }
    if (a && alpha <= 0.25) return { landmarks: cloneLandmarks(a), support: "derived" };
    if (b && alpha >= 0.75) return { landmarks: cloneLandmarks(b), support: "derived" };
    return { landmarks: null, support: "missing" };
  }

  if (a && b) {
    return {
      landmarks: alpha < 0.5 ? cloneLandmarks(a) : cloneLandmarks(b),
      support: "derived",
    };
  }
  const present = a ?? b;
  return present ? { landmarks: cloneLandmarks(present), support: "derived" } : { landmarks: null, support: "missing" };
}

function lerpArrayWithSupport(
  a: number[] | null | undefined,
  b: number[] | null | undefined,
  alpha: number,
  expectedLen: number,
  isDiscontinuity: boolean,
): { values: number[] | null; support: ChannelSupportKind } {
  const aValid = Boolean(a && a.length === expectedLen);
  const bValid = Boolean(b && b.length === expectedLen);
  if (alpha <= 1e-6) {
    return aValid ? { values: [...a!], support: "measured" } : { values: null, support: "missing" };
  }
  if (alpha >= 1 - 1e-6) {
    return bValid ? { values: [...b!], support: "measured" } : { values: null, support: "missing" };
  }
  if (!aValid || !bValid || isDiscontinuity) {
    return { values: null, support: "missing" };
  }
  return {
    values: a!.map((va, i) => lerp(va, b![i], alpha)),
    support: "derived",
  };
}

function exactMeasuredFrame(src: RawHolisticFrame, timestampMs: number): ResampledHolisticFrame {
  const hasArkit = Boolean(src.arkitBlendshapes && src.arkitBlendshapes.length === NUM_ARKIT_BLENDSHAPES);
  const hasRatios = Boolean(src.faceRatios && src.faceRatios.length === NUM_FACE_RATIOS);
  const hasHead = Boolean(src.headRot6d && src.headRot6d.length === 6);
  return {
    timestampMs,
    body: cloneLandmarks(src.body),
    leftHand: src.leftHand ? cloneLandmarks(src.leftHand) : null,
    rightHand: src.rightHand ? cloneLandmarks(src.rightHand) : null,
    arkitBlendshapes: hasArkit ? [...src.arkitBlendshapes!] : null,
    faceRatios: hasRatios ? [...src.faceRatios!] : null,
    headRot6d: hasHead ? [...src.headRot6d!] : null,
    has3d: Boolean(src.has3d),
    support: {
      version: RESAMPLE_TRANSFORM_VERSION,
      isMeasuredEndpoint: true,
      isDerived: false,
      body: "measured",
      leftHand: src.leftHand ? "measured" : "missing",
      rightHand: src.rightHand ? "measured" : "missing",
      arkitBlendshapes: hasArkit ? "measured" : "missing",
      faceRatios: hasRatios ? "measured" : "missing",
      headRot6d: hasHead ? "measured" : "missing",
      has3d: src.has3d ? "measured" : "missing",
    },
  };
}

function isExactTickMatch(targetMs: number, sampleMs: number, spanMs: number, stepMs: number): boolean {
  if (Math.abs(targetMs - sampleMs) <= 1e-3) return true;
  return spanMs >= 0.5 * stepMs && Number.isInteger(sampleMs) && Math.round(targetMs) === sampleMs;
}

/**
 * Resamples arbitrary variable-rate capture frames (e.g. 8/15/30/60 FPS webcam)
 * onto the fixed canonical 24 FPS target grid, preserving exact measured endpoints
 * and tagging interior interpolants as derived.
 */
export function resampleToCanonicalFps(
  frames: RawHolisticFrame[],
  targetFpsOrOptions: number | ResampleOptions = CANONICAL_FPS,
): ResampledHolisticFrame[] {
  const targetFps = typeof targetFpsOrOptions === "number"
    ? targetFpsOrOptions
    : (targetFpsOrOptions.targetFps ?? CANONICAL_FPS);
  const maxDiscontinuityMs = typeof targetFpsOrOptions === "number"
    ? MAX_CAPTURE_DISCONTINUITY_MS
    : (targetFpsOrOptions.maxDiscontinuityMs ?? MAX_CAPTURE_DISCONTINUITY_MS);

  if (frames.length === 0) return [];
  if (frames.length === 1) return [exactMeasuredFrame(frames[0], 0)];

  const sorted = [...frames].sort((a, b) => a.timestampMs - b.timestampMs);
  const startMs = sorted[0].timestampMs;
  const endMs = sorted[sorted.length - 1].timestampMs;
  const durationMs = endMs - startMs;
  if (durationMs <= 0) return [exactMeasuredFrame(sorted[0], 0)];

  const stepMs = 1000 / targetFps;
  const numOut = Math.max(1, Math.floor(durationMs / stepMs + 1e-9) + 1);
  const resampled: ResampledHolisticFrame[] = [];

  let cursor = 0;
  for (let i = 0; i < numOut; i++) {
    const targetMs = startMs + i * stepMs;
    while (cursor < sorted.length - 2 && sorted[cursor + 1].timestampMs < targetMs) {
      cursor++;
    }
    const f0 = sorted[cursor];
    const f1 = sorted[Math.min(cursor + 1, sorted.length - 1)];
    const span = Math.max(f1.timestampMs - f0.timestampMs, 1e-4);
    const outTimestampMs = Math.round(i * stepMs);

    if (isExactTickMatch(targetMs, f0.timestampMs, span, stepMs)) {
      resampled.push(exactMeasuredFrame(f0, outTimestampMs));
      continue;
    }
    if (isExactTickMatch(targetMs, f1.timestampMs, span, stepMs)) {
      resampled.push(exactMeasuredFrame(f1, outTimestampMs));
      continue;
    }

    const alpha = Math.max(0, Math.min(1, (targetMs - f0.timestampMs) / span));
    const isDiscontinuity = span > maxDiscontinuityMs;

    const bodyRes = lerpLandmarksWithSupport(f0.body, f1.body, alpha, {
      gapMs: span,
      halfStepMs: stepMs / 2,
      maxDiscontinuityMs,
    });
    const leftRes = lerpLandmarksWithSupport(f0.leftHand, f1.leftHand, alpha, {
      allowSingleEndpoint: false,
      gapMs: span,
      halfStepMs: stepMs / 2,
      maxDiscontinuityMs,
    });
    const rightRes = lerpLandmarksWithSupport(f0.rightHand, f1.rightHand, alpha, {
      allowSingleEndpoint: false,
      gapMs: span,
      halfStepMs: stepMs / 2,
      maxDiscontinuityMs,
    });
    const arkitRes = lerpArrayWithSupport(
      f0.arkitBlendshapes, f1.arkitBlendshapes, alpha, NUM_ARKIT_BLENDSHAPES, isDiscontinuity,
    );
    const ratiosRes = lerpArrayWithSupport(
      f0.faceRatios, f1.faceRatios, alpha, NUM_FACE_RATIOS, isDiscontinuity,
    );
    const headRes = lerpArrayWithSupport(
      f0.headRot6d, f1.headRot6d, alpha, 6, isDiscontinuity,
    );
    const has3d = Boolean(f0.has3d && f1.has3d && !isDiscontinuity);

    resampled.push({
      timestampMs: outTimestampMs,
      body: bodyRes.landmarks ?? cloneLandmarks(f0.body),
      leftHand: leftRes.landmarks,
      rightHand: rightRes.landmarks,
      arkitBlendshapes: arkitRes.values,
      faceRatios: ratiosRes.values,
      headRot6d: headRes.values,
      has3d,
      support: {
        version: RESAMPLE_TRANSFORM_VERSION,
        isMeasuredEndpoint: false,
        isDerived: true,
        body: bodyRes.support,
        leftHand: leftRes.support,
        rightHand: rightRes.support,
        arkitBlendshapes: arkitRes.support,
        faceRatios: ratiosRes.support,
        headRot6d: headRes.support,
        has3d: has3d ? "derived" : "missing",
      },
    });
  }

  return resampled;
}
