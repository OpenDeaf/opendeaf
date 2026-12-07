import {
  BODY_DIM,
  CANONICAL_FPS,
  FACE_DIM,
  FINGERTIP_INDICES,
  HAND_DIM,
  HAND_KEY_VELOCITY_INDICES,
  NUM_ARKIT_BLENDSHAPES,
  NUM_BODY_JOINTS,
  NUM_FACE_RATIOS,
  NUM_HAND_JOINTS,
  SCHEMA_VERSION,
  STREAM_SLICES,
  TOTAL_FRAME_DIM,
  type CanonicalPoseClip,
  type CanonicalPoseFrame,
  type ClipProvenance,
  type Landmark3D,
  type RawHolisticFrame,
  type SignLanguageCode,
  type SpokenLanguageCode,
  type Vec3,
  type WrittenScriptCode,
} from "./schema.js";

const EPS = 1e-6;

function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function add(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

function scaleVec(a: Vec3, s: number): Vec3 {
  return { x: a.x * s, y: a.y * s, z: a.z * s };
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function norm(a: Vec3): number {
  return Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

function normalizeVec(a: Vec3, fallback: Vec3): Vec3 {
  const n = norm(a);
  if (n < EPS) return fallback;
  return { x: a.x / n, y: a.y / n, z: a.z / n };
}

function dist(a: Vec3, b: Vec3): number {
  return norm(sub(a, b));
}

function median(values: number[], fallback: number): number {
  if (values.length === 0) return fallback;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
}

export interface Mat3 {
  /** Basis column vectors in world space: R^T * v projects world vector v into canonical frame. */
  ex: Vec3;
  ey: Vec3;
  ez: Vec3;
}

function projectToBasis(basis: Mat3, v: Vec3): Vec3 {
  return {
    x: dot(basis.ex, v),
    y: dot(basis.ey, v),
    z: dot(basis.ez, v),
  };
}

/**
 * 6D continuous rotation representation (Zhou et al., CVPR 2019):
 * first two columns of the relative rotation matrix [ex_rel, ey_rel].
 */
export function basisToRot6d(basis: Mat3): number[] {
  return [basis.ex.x, basis.ex.y, basis.ex.z, basis.ey.x, basis.ey.y, basis.ey.z];
}

/**
 * Computes orthonormal torso basis via Gram-Schmidt.
 * For 2D-only frames (has3d = false), rectifies in-plane shoulder roll and preserves z = 0.
 */
export function computeTorsoBasis(body: Landmark3D[], has3d: boolean): { origin: Vec3; basis: Mat3; shoulderWidth: number; torsoHeight: number } {
  const lSh = body[6] ?? { x: -0.2, y: 0, z: 0, confidence: 0 };
  const rSh = body[7] ?? { x: 0.2, y: 0, z: 0, confidence: 0 };
  const midHip = body[12] ?? { x: 0, y: -0.5, z: 0, confidence: 0 };

  const origin = scaleVec(add(lSh, rSh), 0.5);
  const shVec = has3d
    ? sub(rSh, lSh)
    : { x: rSh.x - lSh.x, y: rSh.y - lSh.y, z: 0 };
  const upVec = has3d
    ? sub(origin, midHip)
    : { x: origin.x - midHip.x, y: origin.y - midHip.y, z: 0 };

  const shoulderWidth = norm(shVec);
  const torsoHeight = norm(upVec);

  if (!has3d) {
    const ex = normalizeVec(shVec, { x: 1, y: 0, z: 0 });
    const ey = { x: -ex.y, y: ex.x, z: 0 };
    // Ensure ey points upward (same half-plane as upVec)
    const alignedEy = dot(ey, upVec) >= 0 ? ey : { x: -ey.x, y: -ey.y, z: 0 };
    const ez = normalizeVec(cross(ex, alignedEy), { x: 0, y: 0, z: 1 });
    return { origin, basis: { ex, ey: alignedEy, ez }, shoulderWidth, torsoHeight };
  }

  const ex = normalizeVec(shVec, { x: 1, y: 0, z: 0 });
  let ez = normalizeVec(cross(ex, upVec), { x: 0, y: 0, z: 1 });
  const ey = normalizeVec(cross(ez, ex), { x: 0, y: 1, z: 0 });
  // Re-orthogonalize ez
  ez = normalizeVec(cross(ex, ey), { x: 0, y: 0, z: 1 });
  return { origin, basis: { ex, ey, ez }, shoulderWidth, torsoHeight };
}

/**
 * Computes 15 pairwise contact distances:
 *   10 fingertip-to-fingertip pairs among [4, 8, 12, 16, 20]
 * +  5 fingertip-to-palm-center distances (palm center = mean of wrist[0], index_mcp[5], pinky_mcp[17]).
 */
export function computeHandContactDistances(palmCanonicalJoints: Vec3[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < FINGERTIP_INDICES.length; i++) {
    for (let j = i + 1; j < FINGERTIP_INDICES.length; j++) {
      out.push(dist(palmCanonicalJoints[FINGERTIP_INDICES[i]], palmCanonicalJoints[FINGERTIP_INDICES[j]]));
    }
  }
  const wrist = palmCanonicalJoints[0];
  const idxMcp = palmCanonicalJoints[5];
  const pinkyMcp = palmCanonicalJoints[17];
  const palmCenter = scaleVec(add(add(wrist, idxMcp), pinkyMcp), 1 / 3);
  for (const tipIdx of FINGERTIP_INDICES) {
    out.push(dist(palmCanonicalJoints[tipIdx], palmCenter));
  }
  return out; // length = 15
}

/**
 * Computes a wrist-centric, palm-canonical 21-joint set + 6D palm rotation relative to torso.
 * When `mirrorLeft` is true, reflects across sagittal x-plane BEFORE palm basis extraction so
 * Left and Right hands live in the exact same right-hand canonical space (enabling shared FSQ weights).
 */
export function normalizeHandInTorsoSpace(
  handTorso: Vec3[],
  palmScale: number,
  has3d: boolean,
  mirrorLeft: boolean,
): {
  palmRot6d: number[];
  palmCanonicalJoints: Vec3[];
  contactDists: number[];
} {
  const safeScale = Math.max(palmScale, EPS);
  const mirrored = mirrorLeft
    ? handTorso.map((p) => ({ x: -p.x, y: p.y, z: has3d ? p.z : 0 }))
    : handTorso.map((p) => ({ x: p.x, y: p.y, z: has3d ? p.z : 0 }));

  const wrist = mirrored[0];
  const rel = mirrored.map((p) => scaleVec(sub(p, wrist), 1 / safeScale));

  const vIndex = rel[5];
  const vMiddle = rel[9];
  const vPinky = rel[17];

  const ey = normalizeVec(vMiddle, { x: 0, y: 1, z: 0 });
  const sideHint = sub(vIndex, vPinky);
  let ez = has3d
    ? normalizeVec(cross(sideHint, ey), { x: 0, y: 0, z: 1 })
    : { x: 0, y: 0, z: 1 };
  const ex = normalizeVec(cross(ey, ez), { x: 1, y: 0, z: 0 });
  ez = normalizeVec(cross(ex, ey), { x: 0, y: 0, z: 1 });

  const palmBasis: Mat3 = { ex, ey, ez };
  const palmCanonicalJoints = rel.map((p) => {
    const proj = projectToBasis(palmBasis, p);
    return has3d ? proj : { x: proj.x, y: proj.y, z: 0 };
  });
  const contactDists = computeHandContactDistances(palmCanonicalJoints);
  const palmRot6d = basisToRot6d(palmBasis);
  return { palmRot6d, palmCanonicalJoints, contactDists };
}

/**
 * Estimates head 6D orientation in torso canonical space from eyes and ears
 * when no explicit headRot6d is supplied by the extractor.
 * Uses the horizontal anatomical ear-to-eye axis (not nose-to-eye, which pitches down ~53-76 deg).
 */
function estimateHeadRot6dFromBody(
  bodyCanonical: Vec3[],
  has3d: boolean,
  bodyConf?: number[],
): number[] {
  const lEye = bodyCanonical[2];
  const rEye = bodyCanonical[3];
  const lEar = bodyCanonical[4];
  const rEar = bodyCanonical[5];
  const ex = normalizeVec(sub(rEye, lEye), { x: 1, y: 0, z: 0 });
  const fallbackForward: Vec3 = { x: 0, y: 0, z: 1 };

  let forwardHint: Vec3 = fallbackForward;
  if (has3d) {
    const lEarOk = !bodyConf || (bodyConf[4] ?? 0) >= 0.05;
    const rEarOk = !bodyConf || (bodyConf[5] ?? 0) >= 0.05;
    if (lEarOk || rEarOk) {
      const eyeMid = scaleVec(add(lEye, rEye), 0.5);
      const earMid =
        lEarOk && rEarOk
          ? scaleVec(add(lEar, rEar), 0.5)
          : lEarOk
            ? lEar
            : rEar;
      const candidate = sub(eyeMid, earMid);
      const crossCand = cross(candidate, ex);
      if (norm(crossCand) >= EPS && crossCand.y >= 0) {
        forwardHint = candidate;
      }
    }
  }

  const ey = normalizeVec(cross(forwardHint, ex), { x: 0, y: 1, z: 0 });
  const ez = normalizeVec(cross(ex, ey), { x: 0, y: 0, z: 1 });
  return basisToRot6d({ ex, ey, ez });
}

function meanConfidence(landmarks?: Landmark3D[] | null): number {
  if (!landmarks || landmarks.length === 0) return 0;
  let sum = 0;
  for (const lm of landmarks) sum += Math.max(0, Math.min(1, lm.confidence));
  return sum / landmarks.length;
}

function isEligibleHand(hand?: Landmark3D[] | null): hand is Landmark3D[] {
  if (!hand || hand.length !== NUM_HAND_JOINTS) return false;
  for (const lm of hand) {
    if (
      !Number.isFinite(lm.x) ||
      !Number.isFinite(lm.y) ||
      !Number.isFinite(lm.z) ||
      !Number.isFinite(lm.confidence)
    ) {
      return false;
    }
  }
  return meanConfidence(hand) >= 0.05;
}

function handSpan(hand: Landmark3D[], has3d: boolean): number {
  if (has3d) return dist(hand[9], hand[0]);
  const dx = hand[9].x - hand[0].x;
  const dy = hand[9].y - hand[0].y;
  return Math.hypot(dx, dy);
}

export interface NormalizeClipOptions {
  clipId: string;
  signLanguage: SignLanguageCode;
  spokenLanguage?: SpokenLanguageCode;
  writtenScript?: WrittenScriptCode;
  handedness?: CanonicalPoseClip["handedness"];
  provenance: ClipProvenance;
}

/**
 * Converts a sequence of raw 24 FPS holistic frames into a versioned `CanonicalPoseClip`
 * with clip-level torso/palm scaling, torso-canonical coordinates, mirror-shared hand vectors,
 * fingertip contact distances, velocities, and confidence masks.
 */
export function normalizeHolisticFrames(
  rawFrames: RawHolisticFrame[],
  options: NormalizeClipOptions,
): CanonicalPoseClip {
  if (rawFrames.length === 0) {
    return {
      schemaVersion: SCHEMA_VERSION,
      clipId: options.clipId,
      fps: CANONICAL_FPS,
      signLanguage: options.signLanguage,
      spokenLanguage: options.spokenLanguage,
      writtenScript: options.writtenScript,
      handedness: options.handedness ?? "unknown",
      normalization: {
        origin: { x: 0, y: 0, z: 0 },
        scale: 1,
        leftPalmScale: 0.2,
        rightPalmScale: 0.2,
      },
      provenance: options.provenance,
      frames: [],
    };
  }

  // Pass 1: Clip-level median scales (prevents per-frame scale jitter & preserves forward leans)
  const shoulderWidths: number[] = [];
  const torsoHeights: number[] = [];
  const origins: Vec3[] = [];
  const leftPalmSpans: number[] = [];
  const rightPalmSpans: number[] = [];

  const frameBases = rawFrames.map((rf) => {
    const info = computeTorsoBasis(rf.body, rf.has3d);
    if (info.shoulderWidth > EPS) shoulderWidths.push(info.shoulderWidth);
    if (info.torsoHeight > EPS) torsoHeights.push(info.torsoHeight);
    origins.push(info.origin);
    return info;
  });

  const medShoulder = median(shoulderWidths, 0.35);
  const medTorso = median(torsoHeights, 0.5);
  // Side-turn fallback: if shoulders collapse below 0.35 * torso height, use 0.65 * torso length
  const clipScale = Math.max(
    medShoulder < 0.35 * medTorso ? 0.65 * medTorso : medShoulder,
    EPS,
  );
  const clipOrigin: Vec3 = {
    x: median(origins.map((o) => o.x), 0),
    y: median(origins.map((o) => o.y), 0),
    z: median(origins.map((o) => o.z), 0),
  };

  for (let i = 0; i < rawFrames.length; i++) {
    const rf = rawFrames[i];
    if (isEligibleHand(rf.leftHand)) {
      const span = handSpan(rf.leftHand, rf.has3d) / clipScale;
      if (span > EPS) leftPalmSpans.push(span);
    }
    if (isEligibleHand(rf.rightHand)) {
      const span = handSpan(rf.rightHand, rf.has3d) / clipScale;
      if (span > EPS) rightPalmSpans.push(span);
    }
  }

  const leftPalmScale = median(leftPalmSpans, 0.22);
  const rightPalmScale = median(rightPalmSpans, 0.22);

  // Pass 2: Per-frame canonicalization + first-order temporal velocities
  const canonicalFrames: CanonicalPoseFrame[] = [];
  let prevBodyPos: Vec3[] | null = null;
  let prevLeftKeyPos: Vec3[] | null = null;
  let prevRightKeyPos: Vec3[] | null = null;
  let prevHeadRot6d: number[] | null = null;

  for (let t = 0; t < rawFrames.length; t++) {
    const rf = rawFrames[t];
    const { origin, basis } = frameBases[t];

    // 1. Body canonical positions (39) + velocity (39) = 78
    const bodyCanonical: Vec3[] = [];
    for (let j = 0; j < NUM_BODY_JOINTS; j++) {
      const lm = rf.body[j] ?? { x: origin.x, y: origin.y, z: origin.z, confidence: 0 };
      const p = projectToBasis(basis, scaleVec(sub(lm, origin), 1 / clipScale));
      bodyCanonical.push(rf.has3d ? p : { x: p.x, y: p.y, z: 0 });
    }
    const bodyVec: number[] = [];
    for (let j = 0; j < NUM_BODY_JOINTS; j++) {
      bodyVec.push(bodyCanonical[j].x, bodyCanonical[j].y, bodyCanonical[j].z);
    }
    for (let j = 0; j < NUM_BODY_JOINTS; j++) {
      const prev = prevBodyPos ? prevBodyPos[j] : bodyCanonical[j];
      bodyVec.push(
        bodyCanonical[j].x - prev.x,
        bodyCanonical[j].y - prev.y,
        bodyCanonical[j].z - prev.z,
      );
    }

    // 2. Left Hand (102) & Right Hand (102)
    const buildHandVec = (
      hand: Landmark3D[] | null | undefined,
      palmScale: number,
      mirrorLeft: boolean,
      prevKeyPos: Vec3[] | null,
    ): { vec: number[]; keyPos: Vec3[] | null; present: boolean } => {
      if (!isEligibleHand(hand)) {
        return { vec: new Array<number>(HAND_DIM).fill(0), keyPos: null, present: false };
      }
      const handTorso = hand.map((lm) => {
        const p = projectToBasis(basis, scaleVec(sub(lm, origin), 1 / clipScale));
        return rf.has3d ? p : { x: p.x, y: p.y, z: 0 };
      });
      const { palmRot6d, palmCanonicalJoints, contactDists } = normalizeHandInTorsoSpace(
        handTorso,
        palmScale,
        rf.has3d,
        mirrorLeft,
      );

      // Key positions for velocity: index 0 uses torso-space wrist, others use palm-canonical fingertips/mcp
      const keyPos: Vec3[] = HAND_KEY_VELOCITY_INDICES.map((idx) =>
        idx === 0 ? handTorso[0] : palmCanonicalJoints[idx],
      );

      const vec: number[] = [...palmRot6d]; // 6
      for (let j = 1; j < NUM_HAND_JOINTS; j++) {
        vec.push(palmCanonicalJoints[j].x, palmCanonicalJoints[j].y, palmCanonicalJoints[j].z);
      } // +60 = 66
      vec.push(...contactDists); // +15 = 81
      for (let k = 0; k < keyPos.length; k++) {
        const prev = prevKeyPos ? prevKeyPos[k] : keyPos[k];
        vec.push(keyPos[k].x - prev.x, keyPos[k].y - prev.y, keyPos[k].z - prev.z);
      } // +21 = 102

      return { vec, keyPos, present: true };
    };

    const leftBuilt = buildHandVec(rf.leftHand, leftPalmScale, true, prevLeftKeyPos);
    const rightBuilt = buildHandVec(rf.rightHand, rightPalmScale, false, prevRightKeyPos);

    // 3. Face / NMM (74): headRot6d (6) + headRotVel (6) + 52 ARKit + 10 geometric ratios
    const bodyConfArr = Array.from(
      { length: NUM_BODY_JOINTS },
      (_, j) => rf.body[j]?.confidence ?? 0,
    );
    const headRot6d =
      rf.headRot6d && rf.headRot6d.length === 6
        ? [...rf.headRot6d]
        : estimateHeadRot6dFromBody(bodyCanonical, rf.has3d, bodyConfArr);
    const headRotVel = headRot6d.map((v, idx) => (prevHeadRot6d ? v - prevHeadRot6d[idx] : 0));
    const hasArkitFace = Boolean(rf.arkitBlendshapes && rf.arkitBlendshapes.length === NUM_ARKIT_BLENDSHAPES);
    const arkit = hasArkitFace
      ? rf.arkitBlendshapes!.map((v) => Math.max(0, Math.min(1, v)))
      : new Array<number>(NUM_ARKIT_BLENDSHAPES).fill(0);
    const hasFaceRatios = Boolean(rf.faceRatios && rf.faceRatios.length === NUM_FACE_RATIOS);
    const ratios = hasFaceRatios ? [...rf.faceRatios!] : new Array<number>(NUM_FACE_RATIOS).fill(0);

    const faceVec = [...headRot6d, ...headRotVel, ...arkit, ...ratios];

    const features = [...bodyVec, ...leftBuilt.vec, ...rightBuilt.vec, ...faceVec];
    if (features.length !== TOTAL_FRAME_DIM) {
      throw new Error(`Invalid packed canonical feature length: ${features.length} !== ${TOTAL_FRAME_DIM}`);
    }

    const bodyConf = meanConfidence(rf.body);
    const lhConf = leftBuilt.present ? meanConfidence(rf.leftHand) : 0;
    const rhConf = rightBuilt.present ? meanConfidence(rf.rightHand) : 0;
    const faceConf = hasArkitFace || hasFaceRatios ? Math.max(bodyConf, 0.8) : bodyConf;

    canonicalFrames.push({
      frameIndex: t,
      timestampMs: Math.round((t * 1000) / CANONICAL_FPS),
      features,
      confidence: {
        body: bodyConf,
        leftHand: lhConf,
        rightHand: rhConf,
        face: faceConf,
      },
      masks: {
        has3d: rf.has3d,
        hasLeftHand: leftBuilt.present,
        hasRightHand: rightBuilt.present,
        hasArkitFace,
        hasFaceRatios,
      },
    });

    prevBodyPos = bodyCanonical;
    prevLeftKeyPos = leftBuilt.keyPos;
    prevRightKeyPos = rightBuilt.keyPos;
    prevHeadRot6d = headRot6d;
  }

  return {
    schemaVersion: SCHEMA_VERSION,
    clipId: options.clipId,
    fps: CANONICAL_FPS,
    signLanguage: options.signLanguage,
    spokenLanguage: options.spokenLanguage,
    writtenScript: options.writtenScript,
    handedness: options.handedness ?? "unknown",
    normalization: {
      origin: clipOrigin,
      scale: clipScale,
      leftPalmScale,
      rightPalmScale,
    },
    provenance: options.provenance,
    frames: canonicalFrames,
  };
}

export interface UnpackedStreams {
  body: number[];
  leftHand: number[];
  rightHand: number[];
  face: number[];
}

export function unpackFrameVector(features: number[]): UnpackedStreams {
  if (features.length !== TOTAL_FRAME_DIM) {
    throw new Error(`Expected ${TOTAL_FRAME_DIM} features, received ${features.length}`);
  }
  return {
    body: features.slice(STREAM_SLICES.body[0], STREAM_SLICES.body[1]),
    leftHand: features.slice(STREAM_SLICES.leftHand[0], STREAM_SLICES.leftHand[1]),
    rightHand: features.slice(STREAM_SLICES.rightHand[0], STREAM_SLICES.rightHand[1]),
    face: features.slice(STREAM_SLICES.face[0], STREAM_SLICES.face[1]),
  };
}

export function packFrameVector(streams: UnpackedStreams): number[] {
  if (
    streams.body.length !== BODY_DIM ||
    streams.leftHand.length !== HAND_DIM ||
    streams.rightHand.length !== HAND_DIM ||
    streams.face.length !== FACE_DIM
  ) {
    throw new Error("Stream dimensions do not match opendeaf.pose.v1 contract");
  }
  return [...streams.body, ...streams.leftHand, ...streams.rightHand, ...streams.face];
}
