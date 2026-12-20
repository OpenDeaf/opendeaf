import { describe, expect, it } from "vitest";
import { Vector3 } from "three";
import {
  CANONICAL_FPS,
  TOTAL_FRAME_DIM,
  normalizeHolisticFrames,
  unpackFrameVector,
} from "@opendeaf/pose";
import { rigPose } from "@opendeaf/avatar";
import type {
  HolisticLandmarkerResult,
  Landmark,
  NormalizedLandmark,
} from "@mediapipe/tasks-vision";
import { rawFrame } from "../src/capture";

const ASPECT = 4 / 3;

function mp(x: number, y: number, z: number, visibility = 0.85): Landmark {
  return { x, y, z, visibility };
}

/**
 * Builds realistic seated MediaPipe Pose World landmarks (33 joints):
 * MediaPipe world convention: +X = subject's left, +Y = down, +Z = behind subject.
 * Low hip visibility (0.05) models a signer seated at a desk; torso visibility ~0.85;
 * wrists have degraded pose visibility (0.45) to verify decoupling from hand confidence.
 */
function makeSeatedPoseWorld(torsoYawDeg = 0): Landmark[] {
  const lms: Landmark[] = Array.from({ length: 33 }, () => mp(0, 0, 0, 0.05));
  const yaw = (torsoYawDeg * Math.PI) / 180;
  const cy = Math.cos(yaw),
    sy = Math.sin(yaw);
  // Rotate a canonical (+X right, +Y up, +Z forward) point by yaw, then convert to MediaPipe (-X, -Y, -Z)
  const setFromCanonical = (
    idx: number,
    cx: number,
    cyVal: number,
    cz: number,
    vis: number,
  ) => {
    const rx = cy * cx + sy * cz;
    const rz = -sy * cx + cy * cz;
    lms[idx] = mp(-rx, -cyVal, -rz, vis);
  };

  setFromCanonical(0, 0, 0.3, 0.07, 0.92); // nose
  setFromCanonical(2, -0.055, 0.34, 0.05, 0.92); // left_eye
  setFromCanonical(5, 0.055, 0.34, 0.05, 0.92); // right_eye
  setFromCanonical(7, -0.105, 0.33, -0.04, 0.88); // left_ear
  setFromCanonical(8, 0.105, 0.33, -0.04, 0.88); // right_ear
  setFromCanonical(11, -0.2, 0.0, 0.0, 0.85); // left_shoulder
  setFromCanonical(12, 0.2, 0.0, 0.0, 0.85); // right_shoulder
  setFromCanonical(13, -0.28, -0.22, 0.05, 0.85); // left_elbow
  setFromCanonical(14, 0.28, -0.22, 0.05, 0.85); // right_elbow
  setFromCanonical(15, -0.18, -0.08, 0.2, 0.45); // left_wrist (low pose vis)
  setFromCanonical(16, 0.18, -0.08, 0.2, 0.42); // right_wrist (low pose vis)
  setFromCanonical(23, -0.13, -0.45, 0.0, 0.05); // left_hip (seated/occluded)
  setFromCanonical(24, 0.13, -0.45, 0.0, 0.05); // right_hip (seated/occluded)
  return lms;
}

/**
 * Builds 21 MediaPipe hand world landmarks with protobuf-default visibility = 0
 * (typical of @mediapipe/tasks-vision hand landmarker output).
 */
function makeHandWorld(mirrorSign: number, visibility = 0): Landmark[] {
  const s = 0.08;
  const canonical: Array<[number, number, number]> = [
    [0, 0, 0], // wrist
    [0.3 * mirrorSign, 0.25, 0.08],
    [0.5 * mirrorSign, 0.45, 0.12],
    [0.65 * mirrorSign, 0.65, 0.12],
    [0.8 * mirrorSign, 0.85, 0.12], // thumb tip
    [0.25 * mirrorSign, 0.85, 0], // index mcp
    [0.25 * mirrorSign, 1.15, 0],
    [0.25 * mirrorSign, 1.35, 0],
    [0.25 * mirrorSign, 1.55, 0], // index tip
    [0, 0.95, 0], // middle mcp
    [0, 1.25, 0],
    [0, 1.5, 0],
    [0, 1.75, 0], // middle tip
    [-0.22 * mirrorSign, 0.9, 0], // ring mcp
    [-0.22 * mirrorSign, 1.2, 0],
    [-0.22 * mirrorSign, 1.42, 0],
    [-0.22 * mirrorSign, 1.62, 0], // ring tip
    [-0.42 * mirrorSign, 0.8, 0], // pinky mcp
    [-0.42 * mirrorSign, 1.05, 0],
    [-0.42 * mirrorSign, 1.22, 0],
    [-0.42 * mirrorSign, 1.38, 0], // pinky tip
  ];
  return canonical.map(([x, y, z]) => mp(-x * s, -y * s, -z * s, visibility));
}

/**
 * Builds 468 MediaPipe FaceLandmarker normalized image landmarks oriented by pitchDeg (+ = nod down)
 * and yawDeg (+ = look toward anatomical right / viewer's left).
 */
function makeFaceLandmarks(
  pitchDeg = 0,
  yawDeg = 0,
  aspect = ASPECT,
): NormalizedLandmark[] {
  const face: NormalizedLandmark[] = Array.from({ length: 468 }, () =>
    mp(0.5, 0.35, 0, 1),
  );
  const p = (pitchDeg * Math.PI) / 180;
  const y = (yawDeg * Math.PI) / 180;
  const cp = Math.cos(p),
    sp = Math.sin(p);
  const cy = Math.cos(y),
    sy = Math.sin(y);
  // Canonical head offsets (width-normalized units: +X = subject right, +Y = up, +Z = toward camera)
  const place = (idx: number, cx: number, cyVal: number, cz: number) => {
    // Pitch around +X (+ = nod down: y' = cp*y - sp*z, z' = sp*y + cp*z)
    const py = cp * cyVal - sp * cz;
    const pz = sp * cyVal + cp * cz;
    // Yaw around +Y (+ = look toward +X: x' = cy*x + sy*z, z' = -sy*x + cy*z)
    const rx = cy * cx + sy * pz;
    const rz = -sy * cx + cy * pz;
    // Invert capture.ts pt(v, true): x_mp = 0.5 - rx, y_mp = 0.35 - py * aspect, z_mp = -rz
    face[idx] = mp(0.5 - rx, 0.35 - py * aspect, -rz, 1);
  };

  place(10, 0, 0.11, 0); // forehead
  place(152, 0, -0.11, 0); // chin
  place(33, 0.08, 0.01, 0); // right eye outer corner
  place(263, -0.08, 0.01, 0); // left eye outer corner
  return face;
}

function makeHolisticResult(opts?: {
  pitchDeg?: number;
  yawDeg?: number;
  torsoYawDeg?: number;
  includeFace?: boolean;
  includeLeftHand?: boolean;
  includeRightHand?: boolean;
  handVisibility?: number;
}): HolisticLandmarkerResult {
  const {
    pitchDeg = 0,
    yawDeg = 0,
    torsoYawDeg = 0,
    includeFace = true,
    includeLeftHand = true,
    includeRightHand = true,
    handVisibility = 0,
  } = opts ?? {};
  return {
    poseWorldLandmarks: [makeSeatedPoseWorld(torsoYawDeg)],
    poseLandmarks: [],
    poseSegmentationMasks: [],
    leftHandWorldLandmarks: includeLeftHand
      ? [makeHandWorld(-1, handVisibility)]
      : [],
    leftHandLandmarks: [],
    rightHandWorldLandmarks: includeRightHand
      ? [makeHandWorld(1, handVisibility)]
      : [],
    rightHandLandmarks: [],
    faceLandmarks: includeFace ? [makeFaceLandmarks(pitchDeg, yawDeg)] : [],
    faceBlendshapes: [
      {
        categories: [
          { index: 0, score: 0.4, categoryName: "jawOpen", displayName: "" },
          { index: 1, score: 0.6, categoryName: "browInnerUp", displayName: "" },
        ],
      },
    ],
  };
}

function pitchYawFromRot6d(rot6d: number[]) {
  const [exX, exY, exZ, eyX, eyY, eyZ] = rot6d;
  const ezX = exY * eyZ - exZ * eyY;
  const ezY = exZ * eyX - exX * eyZ;
  const ezZ = exX * eyY - exY * eyX;
  return {
    pitchDeg: (Math.atan2(-ezY, ezZ) * 180) / Math.PI,
    yawDeg: (Math.atan2(ezX, ezZ) * 180) / Math.PI,
  };
}

describe("MediaPipe capture pipeline (rawFrame -> normalizeHolisticFrames -> rigPose)", () => {
  const provenance = {
    source: "mediapipe-web" as const,
    extractorVersion: "holistic-test",
    license: "private-local" as const,
    allowPublicTraining: false,
    allowCommercialRedistribution: false,
  };

  it("produces level head pitch, finite 356D features, and healthy hand confidence on realistic seated fixtures", () => {
    const rawFrames = Array.from({ length: 4 }, (_, i) =>
      rawFrame(makeHolisticResult(), Math.round((i * 1000) / CANONICAL_FPS), ASPECT),
    );
    expect(rawFrames.every(Boolean)).toBe(true);
    const first = rawFrames[0]!;

    // Hand confidence is decoupled from low pose-wrist visibility (0.45 / 0.42)
    expect(first.leftHand).toHaveLength(21);
    expect(first.rightHand).toHaveLength(21);
    for (const lm of [...first.leftHand!, ...first.rightHand!]) {
      expect(lm.confidence).toBeGreaterThanOrEqual(0.9);
    }

    // Torso-canonical headRot6d extracted from faceLandmarks is level (near identity)
    expect(first.headRot6d).toHaveLength(6);
    const { pitchDeg, yawDeg } = pitchYawFromRot6d(first.headRot6d!);
    expect(Math.abs(pitchDeg)).toBeLessThan(1);
    expect(Math.abs(yawDeg)).toBeLessThan(1);

    const clip = normalizeHolisticFrames(
      rawFrames.filter((f): f is NonNullable<typeof f> => f !== null),
      { clipId: "seated-capture", signLanguage: "hksl", provenance },
    );
    const frame = clip.frames[1];
    expect(frame.features).toHaveLength(TOTAL_FRAME_DIM);
    expect(frame.features.every(Number.isFinite)).toBe(true);
    expect(frame.masks.hasLeftHand).toBe(true);
    expect(frame.masks.hasRightHand).toBe(true);
    expect(frame.masks.hasArkitFace).toBe(true);
    expect(frame.confidence.leftHand).toBeCloseTo(0.9, 6);
    expect(frame.confidence.rightHand).toBeCloseTo(0.9, 6);
    expect(frame.confidence.body).toBeGreaterThan(0.7);

    // Downstream rigPose produces finite body, hands, and level head orientation
    const rigged = rigPose(frame, clip.normalization);
    expect(rigged.body).toHaveLength(13);
    expect(rigged.left).toHaveLength(21);
    expect(rigged.right).toHaveLength(21);
    for (const v of [...rigged.body, ...rigged.left!, ...rigged.right!]) {
      expect(Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z)).toBe(true);
    }
    const worldNose = new Vector3(0, 0, 1).applyQuaternion(rigged.rotation);
    expect(worldNose.z).toBeGreaterThan(0.99);
    expect(Math.abs(worldNose.y)).toBeLessThan(0.05);
    expect(rigged.face.jawOpen).toBeCloseTo(0.4, 5);
  });

  it("projects face orientation into torso-canonical frame and tracks head nod/yaw accurately", () => {
    // 1. Torso turned 25 deg and head turned 25 deg with torso => relative head orientation is identity
    const turnedTogether = rawFrame(
      makeHolisticResult({ torsoYawDeg: 25, yawDeg: 25, pitchDeg: 0 }),
      0,
      ASPECT,
    )!;
    const relTogether = pitchYawFromRot6d(turnedTogether.headRot6d!);
    expect(Math.abs(relTogether.pitchDeg)).toBeLessThan(1);
    expect(Math.abs(relTogether.yawDeg)).toBeLessThan(1);

    // 2. +30 deg downward nod relative to straight torso moves rigPose nose DOWN
    const nodRaw = rawFrame(
      makeHolisticResult({ pitchDeg: 30, yawDeg: 0 }),
      42,
      ASPECT,
    )!;
    const nodAngles = pitchYawFromRot6d(nodRaw.headRot6d!);
    expect(nodAngles.pitchDeg).toBeCloseTo(30, 1);

    const nodClip = normalizeHolisticFrames([nodRaw], {
      clipId: "nod",
      signLanguage: "hksl",
      provenance,
    });
    const nodRig = rigPose(nodClip.frames[0], nodClip.normalization);
    const nodNose = new Vector3(0, 0, 1).applyQuaternion(nodRig.rotation);
    expect(nodNose.y).toBeCloseTo(-Math.sin((30 * Math.PI) / 180), 2);
    expect(nodNose.z).toBeCloseTo(Math.cos((30 * Math.PI) / 180), 2);

    // 3. +30 deg yaw turn relative to straight torso
    const yawRaw = rawFrame(
      makeHolisticResult({ pitchDeg: 0, yawDeg: 30 }),
      84,
      ASPECT,
    )!;
    expect(pitchYawFromRot6d(yawRaw.headRot6d!).yawDeg).toBeCloseTo(30, 1);
  });

  it("falls back cleanly to body ear-to-eye head estimation when faceLandmarks are absent", () => {
    const noFace = rawFrame(
      makeHolisticResult({ includeFace: false }),
      0,
      ASPECT,
    )!;
    expect(noFace.headRot6d).toBeNull();

    const clip = normalizeHolisticFrames([noFace], {
      clipId: "fallback-head",
      signLanguage: "hksl",
      provenance,
    });
    const faceStream = unpackFrameVector(clip.frames[0].features).face;
    const { pitchDeg, yawDeg } = pitchYawFromRot6d(faceStream.slice(0, 6));
    expect(Math.abs(pitchDeg)).toBeLessThan(12);
    expect(Math.abs(yawDeg)).toBeLessThan(1);
  });

  it("preserves explicit high hand visibility and safely rejects missing or non-finite hands", () => {
    const highVis = rawFrame(
      makeHolisticResult({ handVisibility: 0.97, includeRightHand: false }),
      0,
      ASPECT,
    )!;
    expect(highVis.leftHand![0].confidence).toBeCloseTo(0.97, 5);
    expect(highVis.rightHand).toBeNull();

    const badResult = makeHolisticResult();
    badResult.leftHandWorldLandmarks[0][8].x = Number.NaN;
    const sanitized = rawFrame(badResult, 0, ASPECT)!;
    expect(sanitized.leftHand).toBeNull();
    expect(sanitized.rightHand).toHaveLength(21);
  });
});
