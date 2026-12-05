import { describe, expect, it } from "vitest";
import {
  BODY_DIM,
  CANONICAL_FPS,
  FACE_DIM,
  HAND_DIM,
  NUM_ARKIT_BLENDSHAPES,
  NUM_FACE_RATIOS,
  TOTAL_FRAME_DIM,
  decodeOdPoseBinary,
  encodeOdPoseBinary,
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

describe("@opendeaf/pose canonical contract", () => {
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

  it("smooths jitter with One-Euro filter, resamples to 24 FPS, and round-trips .odpose binary", () => {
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

    const encoded = encodeOdPoseBinary(clip);
    const decoded = decodeOdPoseBinary(encoded);
    expect(decoded.clipId).toBe(clip.clipId);
    expect(decoded.signLanguage).toBe("hksl");
    expect(decoded.frames).toHaveLength(clip.frames.length);
    for (let i = 0; i < TOTAL_FRAME_DIM; i++) {
      expect(decoded.frames[2].features[i]).toBeCloseTo(clip.frames[2].features[i], 5);
    }
  });

  it("estimates level head orientation from ear-to-eye axis and responds accurately to nods and shakes", () => {
    const prov = {
      source: "synthetic",
      extractorVersion: "1",
      license: "private-local",
      allowPublicTraining: false,
      allowCommercialRedistribution: false,
    };

    const headPitchDeg = (rot6d: number[]) => {
      const [exX, exY, exZ, eyX, eyY, eyZ] = rot6d;
      // ez = ex x ey; downward pitch tilts forward vector ez toward -Y (ey toward +Z)
      const ezY = exZ * eyX - exX * eyZ;
      const ezZ = exX * eyY - exY * eyX;
      return (Math.atan2(-ezY, ezZ) * 180) / Math.PI;
    };

    const headYawDeg = (rot6d: number[]) => {
      const [exX, exY, exZ, eyX, eyY, eyZ] = rot6d;
      const ezX = exY * eyZ - exZ * eyY;
      const ezZ = exX * eyY - exY * eyX;
      return (Math.atan2(ezX, ezZ) * 180) / Math.PI;
    };

    // 1. Default synthetic body fixture (eyes y=0.34, z=0.04; ears y=0.32, z=-0.02):
    //    must avoid the old 53-76 deg downward pitch bug (ey.y > 0.94, |pitch| < 20 deg)
    const defaultClip = normalizeHolisticFrames(makeRawClip().slice(0, 2), {
      clipId: "head-default",
      signLanguage: "hksl",
      provenance: prov,
    });
    const defaultRot = unpackFrameVector(defaultClip.frames[0].features).face.slice(0, 6);
    expect(defaultRot[0]).toBeCloseTo(1, 5);
    expect(defaultRot[4]).toBeGreaterThan(0.94);
    expect(Math.abs(headPitchDeg(defaultRot))).toBeLessThan(20);

    // 2. Level straight-ahead head (anatomical Frankfort plane): |pitch| < 12 deg
    const makeLevelBody = () => {
      const b = makeBody();
      b[2] = { x: -0.06, y: 0.34, z: 0.05, confidence: 0.95 }; // left_eye
      b[3] = { x: 0.06, y: 0.34, z: 0.05, confidence: 0.95 }; // right_eye
      b[4] = { x: -0.11, y: 0.33, z: -0.04, confidence: 0.95 }; // left_ear
      b[5] = { x: 0.11, y: 0.33, z: -0.04, confidence: 0.95 }; // right_ear
      return b;
    };
    const rotateHead = (body: Landmark3D[], pitchRad: number, yawRad: number): Landmark3D[] => {
      const pivot = body[1]; // neck
      const cp = Math.cos(pitchRad), sp = Math.sin(pitchRad);
      const cy = Math.cos(yawRad), sy = Math.sin(yawRad);
      return body.map((lm, idx) => {
        if (![0, 2, 3, 4, 5].includes(idx)) return { ...lm };
        const dx = lm.x - pivot.x, dy = lm.y - pivot.y, dz = lm.z - pivot.z;
        // Pitch around +X (positive = nod down: y' = cp*y - sp*z, z' = sp*y + cp*z)
        const py = cp * dy - sp * dz;
        const pz = sp * dy + cp * dz;
        // Yaw around +Y (positive = look toward +X: x' = cy*x + sy*z, z' = -sy*x + cy*z)
        const yx = cy * dx + sy * pz;
        const yz = -sy * dx + cy * pz;
        return { x: pivot.x + yx, y: pivot.y + py, z: pivot.z + yz, confidence: lm.confidence };
      });
    };

    const levelBody = makeLevelBody();
    const nodBody = rotateHead(levelBody, (30 * Math.PI) / 180, 0);
    const shakeBody = rotateHead(levelBody, 0, (30 * Math.PI) / 180);
    const missingEarsBody = levelBody.map((lm, idx) =>
      idx === 4 || idx === 5 ? { x: 0, y: 0, z: 0, confidence: 0 } : { ...lm },
    );

    const clip = normalizeHolisticFrames(
      [levelBody, nodBody, shakeBody, missingEarsBody].map((body, idx) => ({
        timestampMs: Math.round((idx * 1000) / CANONICAL_FPS),
        body,
        has3d: true,
      })),
      { clipId: "head-motion", signLanguage: "hksl", provenance: prov },
    );

    const rotLevel = unpackFrameVector(clip.frames[0].features).face.slice(0, 6);
    const rotNod = unpackFrameVector(clip.frames[1].features).face.slice(0, 6);
    const rotShake = unpackFrameVector(clip.frames[2].features).face.slice(0, 6);
    const rotFallback = unpackFrameVector(clip.frames[3].features).face.slice(0, 6);

    const levelPitch = headPitchDeg(rotLevel);
    expect(Math.abs(levelPitch)).toBeLessThan(12);
    expect(rotLevel[4]).toBeGreaterThan(0.98);

    // +30 deg downward nod increases pitch by ~+30 deg
    const nodPitch = headPitchDeg(rotNod);
    expect(nodPitch - levelPitch).toBeCloseTo(30, 1);

    // +30 deg right shake increases yaw by ~+30 deg
    expect(headYawDeg(rotShake)).toBeCloseTo(30, 1);
    expect(rotShake[2]).toBeCloseTo(-Math.sin((30 * Math.PI) / 180), 3);

    // Missing ears cleanly fall back to level [1,0,0, 0,1,0]
    expect(rotFallback[0]).toBeCloseTo(1, 5);
    expect(rotFallback[4]).toBeCloseTo(1, 5);
    expect(Math.abs(headPitchDeg(rotFallback))).toBeLessThan(1e-3);
  });

  it("does not bridge a single sparse hand frame across long empty gaps during resampling", () => {
    const body = makeBody();
    const rw = body[11];
    const hand = makeHand(rw.x, rw.y, rw.z, 1);
    const sparseRaw: RawHolisticFrame[] = [
      { timestampMs: 0, body, leftHand: null, rightHand: null, has3d: true },
      { timestampMs: 20, body, leftHand: null, rightHand: hand, has3d: true },
      { timestampMs: 500, body, leftHand: null, rightHand: null, has3d: true },
      { timestampMs: 530, body, leftHand: null, rightHand: null, has3d: true },
    ];
    const resampled = resampleToCanonicalFps(sparseRaw, CANONICAL_FPS);
    const withRightHand = resampled.filter((f) => Boolean(f.rightHand)).length;
    expect(withRightHand).toBeLessThanOrEqual(1);

    // Two hand observations 250 ms apart must NOT bridge across the gap (keeps only the 2 endpoints)
    const twoWide: RawHolisticFrame[] = [
      { timestampMs: 0, body, leftHand: null, rightHand: hand, has3d: true },
      { timestampMs: 250, body, leftHand: null, rightHand: hand, has3d: true },
    ];
    const resampledWide = resampleToCanonicalFps(twoWide, CANONICAL_FPS);
    expect(resampledWide.filter((f) => Boolean(f.rightHand)).length).toBe(2);

    // Off-grid midpoint timestamps (145.8 ms, 395.8 ms) must each map to at most 1 canonical frame (2 total, not 4)
    const offGridMidpoints: RawHolisticFrame[] = [
      { timestampMs: 0, body, leftHand: null, rightHand: null, has3d: true },
      { timestampMs: 145.8, body, leftHand: null, rightHand: hand, has3d: true },
      { timestampMs: 395.8, body, leftHand: null, rightHand: hand, has3d: true },
      { timestampMs: 542, body, leftHand: null, rightHand: null, has3d: true },
    ];
    const resampledOffGrid = resampleToCanonicalFps(offGridMidpoints, CANONICAL_FPS);
    expect(resampledOffGrid.filter((f) => Boolean(f.rightHand)).length).toBe(2);
  });
});
