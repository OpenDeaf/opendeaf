import { describe, expect, it } from "vitest";
import {
  BODY_DIM,
  CANONICAL_FPS,
  FACE_DIM,
  HAND_DIM,
  NUM_ARKIT_BLENDSHAPES,
  NUM_FACE_RATIOS,
  TOTAL_FRAME_DIM,
  decodeOsPoseBinary,
  encodeOsPoseBinary,
  normalizeHolisticFrames,
  packFrameVector,
  resampleToCanonicalFps,
  smoothLandmarkSequence,
  unpackFrameVector,
  type Landmark3D,
  type RawHolisticFrame,
} from "../src/index.js";

function makeBody(offsetX = 0, offsetY = 0, scale = 1, wristLift = 0): Landmark3D[] {
  const base: Array<[number, number, number]> = [
    [0, 0.3, 0.05], // nose
    [0, 0.12, 0], // neck
    [-0.06, 0.34, 0.04], // left_eye
    [0.06, 0.34, 0.04], // right_eye
    [-0.12, 0.32, -0.02], // left_ear
    [0.12, 0.32, -0.02], // right_ear
    [-0.2, 0, 0], // left_shoulder
    [0.2, 0, 0], // right_shoulder
    [-0.28, -0.22, 0.05], // left_elbow
    [0.28, -0.22, 0.05], // right_elbow
    [-0.18, -0.1 + wristLift, 0.18], // left_wrist
    [0.18, -0.1 + wristLift, 0.18], // right_wrist
    [0, -0.45, 0], // mid_hip
  ];
  return base.map(([x, y, z]) => ({
    x: x * scale + offsetX,
    y: y * scale + offsetY,
    z: z * scale,
    confidence: 0.95,
  }));
}

function makeHand(wristX: number, wristY: number, wristZ: number, mirrorSign: number, scale = 1, pinch = false): Landmark3D[] {
  const s = 0.08 * scale;
  const pts: Array<[number, number, number]> = [
    [0, 0, 0], // 0 wrist
    [0.3 * mirrorSign, 0.25, 0.1],
    [0.5 * mirrorSign, 0.45, 0.15],
    [0.65 * mirrorSign, 0.65, 0.15],
    pinch ? [0.25 * mirrorSign, 1.05, 0.1] : [0.8 * mirrorSign, 0.85, 0.15], // 4 thumb tip
    [0.25 * mirrorSign, 0.85, 0], // 5 index mcp
    [0.25 * mirrorSign, 1.15, 0],
    [0.25 * mirrorSign, 1.35, 0],
    pinch ? [0.25 * mirrorSign, 1.08, 0.1] : [0.25 * mirrorSign, 1.55, 0], // 8 index tip
    [0, 0.95, 0], // 9 middle mcp
    [0, 1.25, 0],
    [0, 1.5, 0],
    [0, 1.75, 0], // 12 middle tip
    [-0.22 * mirrorSign, 0.9, 0], // 13 ring mcp
    [-0.22 * mirrorSign, 1.2, 0],
    [-0.22 * mirrorSign, 1.42, 0],
    [-0.22 * mirrorSign, 1.62, 0], // 16 ring tip
    [-0.42 * mirrorSign, 0.8, 0], // 17 pinky mcp
    [-0.42 * mirrorSign, 1.05, 0],
    [-0.42 * mirrorSign, 1.22, 0],
    [-0.42 * mirrorSign, 1.38, 0], // 20 pinky tip
  ];
  return pts.map(([x, y, z]) => ({
    x: wristX + x * s,
    y: wristY + y * s,
    z: wristZ + z * s,
    confidence: 0.92,
  }));
}

function makeRawClip(offsetX = 0, offsetY = 0, scale = 1, pinch = false): RawHolisticFrame[] {
  return Array.from({ length: 12 }, (_, t) => {
    const lift = t * 0.015;
    const body = makeBody(offsetX, offsetY, scale, lift);
    const lw = body[10];
    const rw = body[11];
    return {
      timestampMs: Math.round((t * 1000) / CANONICAL_FPS),
      body,
      leftHand: makeHand(lw.x, lw.y, lw.z, -1, scale, pinch),
      rightHand: makeHand(rw.x, rw.y, rw.z, 1, scale, pinch),
      arkitBlendshapes: Array.from({ length: NUM_ARKIT_BLENDSHAPES }, (_, i) => (i === 2 ? 0.8 : 0.05)),
      faceRatios: Array.from({ length: NUM_FACE_RATIOS }, () => 0.4),
      has3d: true,
    };
  });
}

describe("@opensign/pose canonical contract", () => {
  it("packs exact 356-dimensional vectors matching stream slices", () => {
    expect(TOTAL_FRAME_DIM).toBe(356);
    expect(BODY_DIM + HAND_DIM * 2 + FACE_DIM).toBe(356);

    const clip = normalizeHolisticFrames(makeRawClip(), {
      clipId: "hksl-test-1",
      signLanguage: "hksl",
      spokenLanguage: "yue",
      writtenScript: "zh-Hant-HK",
      provenance: {
        source: "synthetic",
        extractorVersion: "test-1.0",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    });

    expect(clip.frames).toHaveLength(12);
    expect(clip.frames[0].features).toHaveLength(356);
    const streams = unpackFrameVector(clip.frames[5].features);
    expect(packFrameVector(streams)).toEqual(clip.frames[5].features);
  });

  it("is invariant to global translation and uniform scaling", () => {
    const clipA = normalizeHolisticFrames(makeRawClip(0, 0, 1.0), {
      clipId: "a",
      signLanguage: "hksl",
      provenance: {
        source: "synthetic",
        extractorVersion: "1",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    });
    const clipB = normalizeHolisticFrames(makeRawClip(3.7, -2.1, 2.5), {
      clipId: "b",
      signLanguage: "hksl",
      provenance: {
        source: "synthetic",
        extractorVersion: "1",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    });

    for (let i = 0; i < TOTAL_FRAME_DIM; i++) {
      expect(clipA.frames[4].features[i]).toBeCloseTo(clipB.frames[4].features[i], 4);
    }
  });

  it("detects thumb-index pinch via fingertip contact distances", () => {
    const openClip = normalizeHolisticFrames(makeRawClip(0, 0, 1, false), {
      clipId: "open",
      signLanguage: "csl",
      provenance: {
        source: "synthetic",
        extractorVersion: "1",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    });
    const pinchClip = normalizeHolisticFrames(makeRawClip(0, 0, 1, true), {
      clipId: "pinch",
      signLanguage: "csl",
      provenance: {
        source: "synthetic",
        extractorVersion: "1",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    });

    const openRH = unpackFrameVector(openClip.frames[3].features).rightHand;
    const pinchRH = unpackFrameVector(pinchClip.frames[3].features).rightHand;
    // First contact distance (index 66 inside 102D hand vec) is thumb_tip (4) <-> index_tip (8)
    expect(pinchRH[66]).toBeLessThan(openRH[66] * 0.2);
  });

  it("shares symmetric mirror space between left and right hands", () => {
    const clip = normalizeHolisticFrames(makeRawClip(), {
      clipId: "mirror",
      signLanguage: "asl",
      provenance: {
        source: "synthetic",
        extractorVersion: "1",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    });
    const { leftHand, rightHand } = unpackFrameVector(clip.frames[2].features);
    // Finger coordinates [6..66) and contact distances [66..81) must match for symmetric hands
    for (let i = 6; i < 81; i++) {
      expect(leftHand[i]).toBeCloseTo(rightHand[i], 4);
    }
  });

  it("smooths jitter with One-Euro filter, resamples to 24 FPS, and round-trips .ospose binary", () => {
    const raw60 = Array.from({ length: 30 }, (_, i) => {
      const f = makeRawClip(0, 0, 1)[0];
      return {
        ...f,
        timestampMs: Math.round((i * 1000) / 60),
        body: f.body.map((lm, idx) => ({
          ...lm,
          x: lm.x + (idx === 10 ? (i % 2 === 0 ? 0.01 : -0.01) : 0),
        })),
      };
    });

    const smoothed = smoothLandmarkSequence(raw60);
    expect(smoothed).toHaveLength(30);
    // Smoothed amplitude on jittering wrist should be smaller than raw +/-0.01 alternating step
    const rawStep = Math.abs(raw60[10].body[10].x - raw60[9].body[10].x);
    const smoothStep = Math.abs(smoothed[10].body[10].x - smoothed[9].body[10].x);
    expect(smoothStep).toBeLessThan(rawStep);

    const resampled = resampleToCanonicalFps(smoothed, CANONICAL_FPS);
    expect(resampled.length).toBeGreaterThanOrEqual(11);
    expect(resampled.length).toBeLessThanOrEqual(14);

    const clip = normalizeHolisticFrames(resampled, {
      clipId: "bin-roundtrip",
      signLanguage: "hksl",
      spokenLanguage: "yue",
      writtenScript: "zh-Hant-HK",
      provenance: {
        source: "mediapipe-web",
        extractorVersion: "0.10",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    });

    const encoded = encodeOsPoseBinary(clip);
    const decoded = decodeOsPoseBinary(encoded);
    expect(decoded.clipId).toBe(clip.clipId);
    expect(decoded.signLanguage).toBe("hksl");
    expect(decoded.frames).toHaveLength(clip.frames.length);
    for (let i = 0; i < TOTAL_FRAME_DIM; i++) {
      expect(decoded.frames[2].features[i]).toBeCloseTo(clip.frames[2].features[i], 5);
    }
  });
});
