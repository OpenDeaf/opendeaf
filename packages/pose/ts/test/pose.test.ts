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

  it("keepsBothTrackedHandsAtEightHzAndMarksInterpolants", () => {
    const body = makeBody();
    const makeFlatHand = (xVal: number): Landmark3D[] =>
      Array.from({ length: 21 }, () => ({ x: xVal, y: 0, z: 0, confidence: 0.95 }));

    // Two tracked 8 Hz hand observations (125 ms apart) resampled to 24 Hz -> 4 frames:
    // bilateral presence [yes, yes, yes, yes], left [1, 2, 3, 4], right [-1, -2, -3, -4],
    // with ONLY endpoints [0, 3] marked measured and interior [1, 2] marked derived.
    const eightHz: RawHolisticFrame[] = [
      {
        timestampMs: 0,
        body,
        leftHand: makeFlatHand(1),
        rightHand: makeFlatHand(-1),
        has3d: true,
      },
      {
        timestampMs: 125,
        body,
        leftHand: makeFlatHand(4),
        rightHand: makeFlatHand(-4),
        has3d: true,
      },
    ];
    const out = resampleToCanonicalFps(eightHz, CANONICAL_FPS);
    expect(out).toHaveLength(4);
    expect(out.map((f) => Boolean(f.leftHand))).toEqual([true, true, true, true]);
    expect(out.map((f) => Boolean(f.rightHand))).toEqual([true, true, true, true]);
    expect(out.map((f) => f.leftHand![0].x)).toEqual([1, 2, 3, 4]);
    expect(out.map((f) => f.rightHand![0].x)).toEqual([-1, -2, -3, -4]);
    expect(out.map((f) => f.support.isMeasuredEndpoint)).toEqual([true, false, false, true]);
    expect(out.map((f) => f.support.isDerived)).toEqual([false, true, true, false]);
    expect(out.map((f) => f.support.leftHand)).toEqual(["measured", "derived", "derived", "measured"]);

    // Exact 24 Hz endpoint mask preservation for (has3d, hasFace) = [(false,false), (true,true)].
    const arkit = Array.from({ length: NUM_ARKIT_BLENDSHAPES }, () => 0.3);
    const ratios = Array.from({ length: NUM_FACE_RATIOS }, () => 0.5);
    const head = [1, 0, 0, 0, 1, 0];
    for (const secondTs of [1000 / CANONICAL_FPS, 42]) {
      const gridFrames: RawHolisticFrame[] = [
        { timestampMs: 0, body, arkitBlendshapes: null, faceRatios: null, headRot6d: null, has3d: false },
        { timestampMs: secondTs, body, arkitBlendshapes: arkit, faceRatios: ratios, headRot6d: head, has3d: true },
      ];
      const gridOut = resampleToCanonicalFps(gridFrames, CANONICAL_FPS);
      expect(gridOut).toHaveLength(2);
      expect(gridOut.map((f) => [f.has3d, Boolean(f.arkitBlendshapes)])).toEqual([
        [false, false],
        [true, true],
      ]);
      expect(gridOut[0].faceRatios).toBeNull();
      expect(gridOut[0].headRot6d).toBeNull();
      expect(gridOut[1].faceRatios).toEqual(ratios);
      expect(gridOut[1].headRot6d).toEqual(head);
    }

    // Independent support for face/head/depth on an interior frame between missing and measured.
    const mixed: RawHolisticFrame[] = [
      { timestampMs: 0, body, leftHand: makeFlatHand(1), rightHand: makeFlatHand(-1), arkitBlendshapes: null, faceRatios: null, headRot6d: null, has3d: false },
      { timestampMs: 125, body, leftHand: makeFlatHand(4), rightHand: makeFlatHand(-4), arkitBlendshapes: arkit, faceRatios: ratios, headRot6d: head, has3d: true },
    ];
    const mixedOut = resampleToCanonicalFps(mixed, CANONICAL_FPS);
    expect(mixedOut[1].arkitBlendshapes).toBeNull();
    expect(mixedOut[1].faceRatios).toBeNull();
    expect(mixedOut[1].headRot6d).toBeNull();
    expect(mixedOut[1].has3d).toBe(false);
    expect(mixedOut[1].support.arkitBlendshapes).toBe("missing");
    expect(mixedOut[3].arkitBlendshapes).toEqual(arkit);
    expect(mixedOut[3].has3d).toBe(true);
  });

  it("excludesRejectedHandsFromPalmScaleMedian", () => {
    const body = makeBody();
    // Shoulder width in makeBody() is 0.40 (clipScale = 0.40).
    // Valid hand has wrist->middleMCP span = 0.25 * 0.40 = 0.10 -> normalized span 0.25.
    // Rejected low-confidence hand has span = 0.75 * 0.40 = 0.30 -> normalized span 0.75.
    const makeSpanHand = (spanM: number, confidence: number): Landmark3D[] =>
      Array.from({ length: 21 }, (_, idx) => ({
        x: idx === 5 ? 0.02 : idx === 17 ? -0.02 : 0,
        y: idx === 0 ? 0 : idx === 9 ? spanM : spanM * 0.5,
        z: 0,
        confidence,
      }));

    const clip = normalizeHolisticFrames(
      [
        {
          timestampMs: 0,
          body,
          leftHand: null,
          rightHand: makeSpanHand(0.10, 0.9),
          has3d: true,
        },
        {
          timestampMs: 42,
          body,
          leftHand: null,
          rightHand: makeSpanHand(0.30, 0.01), // rejected (< 0.05)
          has3d: true,
        },
      ],
      {
        clipId: "palm-scale-filter",
        signLanguage: "hksl",
        provenance: {
          source: "synthetic",
          extractorVersion: "1",
          license: "private-local",
          allowPublicTraining: false,
          allowCommercialRedistribution: false,
        },
      },
    );
    expect(clip.normalization.rightPalmScale).toBeCloseTo(0.25, 5);
    expect(clip.frames[0].masks.hasRightHand).toBe(true);
    expect(clip.frames[1].masks.hasRightHand).toBe(false);
    // Middle MCP is joint 9 -> packed at 6 + (9 - 1) * 3 = 30 -> (x=30, y=31, z=32).
    const rh0 = unpackFrameVector(clip.frames[0].features).rightHand;
    expect(rh0[31]).toBeCloseTo(1.0, 5);
  });

  it("decodesOffsetsZeroThroughSevenAndRejectsTruncatedSubviews", () => {
    const clip = normalizeHolisticFrames(makeRawClip().slice(0, 4), {
      clipId: "odp1-bounds",
      signLanguage: "hksl",
      provenance: {
        source: "mediapipe-web",
        extractorVersion: "0.10",
        license: "private-local",
        allowPublicTraining: false,
        allowCommercialRedistribution: false,
      },
    });
    const encoded = encodeOdPoseBinary(clip);

    // Decodes identically across ALL 8/8 unaligned byte offsets 0..7.
    for (let offset = 0; offset < 8; offset++) {
      const backing = new Uint8Array(encoded.byteLength + 16);
      backing.fill(0xab);
      backing.set(encoded, offset);
      const subview = backing.subarray(offset, offset + encoded.byteLength);
      const decoded = decodeOdPoseBinary(subview);
      expect(decoded.clipId).toBe(clip.clipId);
      expect(decoded.frames).toHaveLength(clip.frames.length);
      for (let t = 0; t < clip.frames.length; t++) {
        for (let d = 0; d < TOTAL_FRAME_DIM; d++) {
          expect(decoded.frames[t].features[d]).toBeCloseTo(clip.frames[t].features[d], 5);
        }
      }
    }

    // Rejects ALL 8/8 truncated subviews even when the backing ArrayBuffer retains full trailing bytes!
    const fullBacking = new Uint8Array(encoded.byteLength + 64);
    fullBacking.set(encoded, 3);
    const headerLen = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength).getUint32(4, true);
    const padBytes = (4 - (headerLen % 4)) % 4;
    const truncatedLengths = [
      0,
      4,
      7,
      8 + Math.min(4, headerLen - 1),
      8 + headerLen + (padBytes > 0 ? padBytes - 1 : 0),
      8 + headerLen + padBytes + 4,
      encoded.byteLength - 4,
      encoded.byteLength - 1,
    ];
    for (const truncLen of truncatedLengths) {
      const truncView = fullBacking.subarray(3, 3 + truncLen);
      expect(() => decodeOdPoseBinary(truncView)).toThrow();
    }

    // Rejects trailing bytes beyond expected payload length.
    const withTrailing = new Uint8Array(encoded.byteLength + 4);
    withTrailing.set(encoded, 0);
    expect(() => decodeOdPoseBinary(withTrailing)).toThrow();
  });
});
