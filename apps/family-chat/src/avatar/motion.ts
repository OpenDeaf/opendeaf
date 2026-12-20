import {
  ARKIT_BLENDSHAPE_NAMES,
  type CanonicalPoseClip,
  type CanonicalPoseFrame,
} from "@opendeaf/pose";
import { Matrix4, Quaternion, Vector3 } from "three";

export const SPEEDS = [0.5, 0.75, 1, 1.25] as const;
export type PlaybackSpeed = (typeof SPEEDS)[number];
export function playbackTime(
  time: number,
  deltaMs: number,
  speed: PlaybackSpeed,
  duration: number,
) {
  return Math.min(duration, Math.max(0, time + Math.max(0, deltaMs) * speed));
}
export function durationMs(clip: CanonicalPoseClip) {
  return (clip.frames.length * 1000) / clip.fps;
}

/**
 * Mask-aware frame blending using shortest-arc quaternion SLERP for head and jointly observed
 * hand rotations, stepping cleanly across missing-hand boundaries. Reused for intra-clip
 * interpolation and Web clip-seam co-articulation (Patch #14).
 */
export function blendPoses(
  a: CanonicalPoseFrame,
  b: CanonicalPoseFrame,
  rawT: number,
  timestampMs?: number,
): CanonicalPoseFrame {
  const t = Math.max(0, Math.min(1, rawT));
  if (t <= 0) return timestampMs !== undefined ? { ...a, timestampMs } : a;
  if (t >= 1) return timestampMs !== undefined ? { ...b, timestampMs } : b;
  const base = t < 0.5 ? a : b;
  const features = a.features.map((v, j) => v + (b.features[j] - v) * t);
  const slerpRot6d = (offset: number) => {
    const qa = new Quaternion().setFromRotationMatrix(
      basis(a.features, offset),
    );
    const qb = new Quaternion().setFromRotationMatrix(
      basis(b.features, offset),
    );
    const matrix = new Matrix4().makeRotationFromQuaternion(
      qa.slerp(qb, t),
    ).elements;
    for (let k = 0; k < 3; k++) {
      features[offset + k] = matrix[k];
      features[offset + 3 + k] = matrix[4 + k];
    }
  };
  const handSlices: ReadonlyArray<
    readonly [number, "hasLeftHand" | "hasRightHand"]
  > = [
    [78, "hasLeftHand"],
    [180, "hasRightHand"],
  ];
  for (const [offset, maskKey] of handSlices) {
    const aHas = Boolean(a.masks?.[maskKey]);
    const bHas = Boolean(b.masks?.[maskKey]);
    if (aHas && bHas) {
      slerpRot6d(offset);
    } else {
      // Step/hold across missing-hand boundaries instead of lerping joints to zero or slerping palm to identity.
      for (let j = offset; j < offset + 102; j++) {
        features[j] = base.features[j];
      }
    }
  }
  slerpRot6d(282);
  return {
    ...base,
    timestampMs: timestampMs ?? base.timestampMs,
    features,
  };
}

export function interpolatePose(
  clip: CanonicalPoseClip,
  timeMs: number,
): CanonicalPoseFrame | null {
  if (!clip.frames.length) return null;
  const pos = Math.max(
    0,
    Math.min(clip.frames.length - 1, (timeMs * clip.fps) / 1000),
  );
  const i = Math.floor(pos),
    t = pos - i,
    a = clip.frames[i],
    b = clip.frames[Math.min(i + 1, clip.frames.length - 1)];
  if (!t) return a;
  return blendPoses(a, b, t, timeMs);
}
export function blendshapes(frame: CanonicalPoseFrame) {
  return Object.fromEntries(
    ARKIT_BLENDSHAPE_NAMES.map((key, i) => [
      key,
      frame.masks.hasArkitFace
        ? Math.max(0, Math.min(1, frame.features[294 + i]))
        : 0,
    ]),
  ) as Record<(typeof ARKIT_BLENDSHAPE_NAMES)[number], number>;
}
export function basis(f: number[], offset: number) {
  const x = new Vector3().fromArray(f, offset).normalize(),
    y = new Vector3().fromArray(f, offset + 3);
  y.addScaledVector(x, -x.dot(y)).normalize();
  if (x.lengthSq() < 0.5 || y.lengthSq() < 0.5) return new Matrix4();
  return new Matrix4().makeBasis(x, y, new Vector3().crossVectors(x, y));
}
const flipX = new Matrix4().makeScale(-1, 1, 1);
export function rigPose(
  frame: CanonicalPoseFrame,
  norm: CanonicalPoseClip["normalization"],
) {
  const f = frame.features;
  const body = Array.from(
    { length: 13 },
    (_, i) => new Vector3(-f[i * 3], f[i * 3 + 1], f[i * 3 + 2]),
  );
  function hand(left: boolean): Vector3[] | null {
    if (!(left ? frame.masks.hasLeftHand : frame.masks.hasRightHand))
      return null;
    const start = left ? 78 : 180,
      rotation = basis(f, start),
      wrist = body[left ? 10 : 11];
    const scale = left ? norm.leftPalmScale : norm.rightPalmScale;
    const joints = [wrist.clone()];
    for (let j = 0; j < 20; j++) {
      const v = new Vector3()
        .fromArray(f, start + 6 + j * 3)
        .applyMatrix4(rotation)
        .multiplyScalar(scale);
      // Undo the schema's left-hand reflection, then orient anatomical right to the viewer's left.
      if (!left) v.x = -v.x;
      joints.push(v.add(wrist));
    }
    return joints;
  }
  return {
    body,
    left: hand(true),
    right: hand(false),
    rotation: new Quaternion().setFromRotationMatrix(
      flipX.clone().multiply(basis(f, 282)).multiply(flipX),
    ),
    face: blendshapes(frame),
  };
}
export type RigPose = ReturnType<typeof rigPose>;

export function minimumJerk(t: number): number {
  const u = Math.min(1, Math.max(0, t));
  return u * u * u * (10 + u * (-15 + 6 * u));
}

function normalizeHandSpanInPlace(
  joints: Vector3[] | null,
  wrist: Vector3,
  wristDelta: Vector3,
  shoulderWidth: number,
) {
  if (!joints || joints.length !== 21) return;
  for (const j of joints) j.add(wristDelta);
  let maxSpan = 0;
  for (let idx = 1; idx < 21; idx++) {
    const d = joints[idx].distanceTo(wrist);
    if (Number.isFinite(d) && d > maxSpan) maxSpan = d;
  }
  const hiSpan = 0.24 * shoulderWidth;
  const loSpan = 0.08 * shoulderWidth;
  const targetCollapsedSpan = 0.28 * shoulderWidth;
  if (maxSpan > 1e-4 && maxSpan < hiSpan) {
    const u = Math.min(1, Math.max(0, (hiSpan - maxSpan) / Math.max(1e-5, hiSpan - loSpan)));
    const s = u * u * (3 - 2 * u);
    const desiredSpan = maxSpan * (1 - s) + targetCollapsedSpan * s;
    const gain = desiredSpan / maxSpan;
    for (let idx = 1; idx < 21; idx++) {
      joints[idx].sub(wrist).multiplyScalar(gain).add(wrist);
    }
  }
  joints[0].copy(wrist);
}

export interface ArmLengths {
  leftUpper: number;
  leftLower: number;
  rightUpper: number;
  rightLower: number;
}

/**
 * Clamps head rotation to physiologically natural human neck bounds (pitch ±26°, yaw ±42°, roll ±18°),
 * preventing 2D planar noise or uncalibrated neural rotations from snapping the head unnaturally.
 */
export function clampHeadRotation(q: Quaternion): Quaternion {
  const nq =
    Number.isFinite(q.x) &&
    Number.isFinite(q.y) &&
    Number.isFinite(q.z) &&
    Number.isFinite(q.w) &&
    q.lengthSq() > 1e-8
      ? q.clone().normalize()
      : new Quaternion();
  const m = new Matrix4().makeRotationFromQuaternion(nq).elements;
  // Column-major Three.js Matrix4: col0=[0,1,2], col1=[4,5,6], col2=[8,9,10]
  const sinPitch = Math.min(1, Math.max(-1, -m[9]));
  const rawPitch = Math.asin(sinPitch);
  const cosPitch = Math.cos(rawPitch);
  let rawYaw: number;
  let rawRoll: number;
  if (Math.abs(cosPitch) > 1e-4) {
    rawYaw = Math.atan2(m[8], m[10]);
    rawRoll = Math.atan2(m[1], m[5]);
  } else {
    rawYaw = Math.atan2(-m[2], m[0]);
    rawRoll = 0;
  }
  const DEG = Math.PI / 180;
  const pitch = Math.min(26 * DEG, Math.max(-26 * DEG, rawPitch));
  const yaw = Math.min(42 * DEG, Math.max(-42 * DEG, rawYaw));
  const roll = Math.min(18 * DEG, Math.max(-18 * DEG, rawRoll));

  const qYaw = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), yaw);
  const qPitch = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), pitch);
  const qRoll = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), roll);
  return qYaw.multiply(qPitch).multiply(qRoll).normalize();
}

function projectOutsideBodyVolume(
  point: Vector3,
  shoulderCenter: Vector3,
  sw: number,
): Vector3 {
  const p = point.clone();
  const relX = p.x - shoulderCenter.x;
  const relY = p.y - shoulderCenter.y;
  const relZ = p.z - shoulderCenter.z;

  if (relY >= 0.28 * sw) {
    const hx = 0.44 * sw;
    const hy = 0.48 * sw;
    const hz = 0.48 * sw;
    const dy = relY - 0.56 * sw;
    const nx = relX / hx;
    const ny = dy / hy;
    const radial2 = nx * nx + ny * ny;
    if (radial2 < 1.0) {
      const surfaceZ = 0.04 * sw + hz * Math.sqrt(Math.max(0, 1 - Math.min(0.96, radial2)));
      const minZ = Math.max(0.36 * sw, surfaceZ);
      if (relZ < minZ) p.z = shoulderCenter.z + minZ;
    }
    return p;
  }

  const rx = 0.64 * sw;
  const waistT = Math.min(1, Math.max(0, (-relY - 0.2 * sw) / (0.6 * sw)));
  const waistSmooth = waistT * waistT * (3 - 2 * waistT);
  const rz = (0.435 + 0.145 * waistSmooth) * sw;
  const nx = relX / rx;
  if (Math.abs(relX) < rx) {
    const inUpperSigningZone = relY > -0.58 * sw;
    const frontSurfaceZ = rz * Math.sqrt(Math.max(0, 1 - Math.min(0.95, nx * nx)));
    if (inUpperSigningZone || Math.abs(relX) < 0.48 * sw) {
      const minFrontZ = Math.max(0.36 * sw, frontSurfaceZ);
      if (relZ < minFrontZ) p.z = shoulderCenter.z + minFrontZ;
    } else if (relZ < Math.max(0.24 * sw, frontSurfaceZ)) {
      const signX = relX >= 0 ? 1 : -1;
      p.x = shoulderCenter.x + signX * Math.max(Math.abs(relX), 0.68 * sw);
      p.z = Math.max(p.z, shoulderCenter.z + 0.16 * sw);
    }
  } else if (relZ < -0.1 * sw) {
    p.z = shoulderCenter.z - 0.1 * sw;
  }
  return p;
}

function projectPerpUnit(vec: Vector3, axis: Vector3, side: number): Vector3 {
  const ortho = vec.clone().addScaledVector(axis, -vec.dot(axis));
  if (ortho.lengthSq() > 1e-8) return ortho.normalize();
  const fb1 = new Vector3().crossVectors(axis, new Vector3(0, 0, 1));
  if (fb1.lengthSq() > 1e-8) return fb1.normalize();
  const fb2 = new Vector3().crossVectors(axis, new Vector3(0, 1, 0));
  if (fb2.lengthSq() > 1e-8) return fb2.normalize();
  return new Vector3(side === 0 ? 1 : -1, 0, 0);
}

function solveTwoBoneArm(
  shoulder: Vector3,
  rawElbow: Vector3,
  targetWrist: Vector3,
  upperLen: number,
  lowerLen: number,
  shoulderCenter: Vector3,
  sw: number,
  side: number,
): { elbow: Vector3; wrist: Vector3 } {
  const toWrist = targetWrist.clone().sub(shoulder);
  const rawDist = toWrist.length();
  const minDist = Math.max(Math.abs(upperLen - lowerLen) * 1.03, 0.14 * sw);
  const reachDist = Math.min(
    Math.max(rawDist, minDist),
    (upperLen + lowerLen) * 0.992,
  );
  const reachDir =
    rawDist > 1e-4
      ? toWrist.divideScalar(rawDist)
      : new Vector3(side === 0 ? 0.12 : -0.12, -0.94, 0.32).normalize();
  const clampedWrist = shoulder.clone().addScaledVector(reachDir, reachDist);

  const cosShoulder = Math.min(
    1,
    Math.max(
      -1,
      (upperLen * upperLen + reachDist * reachDist - lowerLen * lowerLen) /
        Math.max(1e-5, 2 * upperLen * reachDist),
    ),
  );
  const sinShoulder = Math.sqrt(Math.max(0, 1 - cosShoulder * cosShoulder));
  const obsArm = rawElbow.clone().sub(shoulder);
  const obsLen = obsArm.length();
  const obsDir = obsLen > 1e-4 ? obsArm.divideScalar(obsLen) : new Vector3(0, -1, 0);
  const pole = new Vector3(side === 0 ? 0.42 : -0.42, -0.86, -0.14).normalize();
  const hintRaw = obsDir.multiplyScalar(0.62).addScaledVector(pole, 0.38);
  const hint = hintRaw.lengthSq() > 1e-8 ? hintRaw.normalize() : pole;
  const baseBendDir = projectPerpUnit(hint, reachDir, side);

  const elbow = shoulder
    .clone()
    .addScaledVector(reachDir, upperLen * cosShoulder)
    .addScaledVector(baseBendDir, upperLen * sinShoulder);

  const outwardX = side === 0 ? 1 : -1;
  const elbowRelX = elbow.x - shoulderCenter.x;
  const elbowRelZ = elbow.z - shoulderCenter.z;
  const midForearm = elbow.clone().add(clampedWrist).multiplyScalar(0.5);
  const midRelX = midForearm.x - shoulderCenter.x;
  const midRelZ = midForearm.z - shoulderCenter.z;

  const mElbow = Math.min(
    (0.44 * sw - elbowRelX * outwardX) / sw,
    (0.36 * sw - elbowRelZ) / sw,
  );
  const mForearm = Math.min(
    (0.48 * sw - Math.abs(midRelX)) / sw,
    (0.32 * sw - midRelZ) / sw,
  );
  const signedMargin = Math.max(mElbow, mForearm);
  const bandLo = -0.06;
  const bandHi = 0.08;
  const u = Math.min(1, Math.max(0, (signedMargin - bandLo) / (bandHi - bandLo)));
  const blend = u * u * (3 - 2 * u);

  if (blend > 1e-6) {
    const safePole = new Vector3(outwardX * 0.72, -0.58, 0.38).normalize();
    const safeBendDir = projectPerpUnit(safePole, reachDir, side);
    const basisU = baseBendDir;
    const basisV = new Vector3().crossVectors(reachDir, basisU).normalize();
    const cosA = Math.min(1, Math.max(-1, safeBendDir.dot(basisU)));
    const sinA = safeBendDir.dot(basisV);
    let deltaAngle = Math.atan2(sinA, cosA);
    if (Math.abs(cosA + 1) < 1e-5 && Math.abs(sinA) < 1e-5) {
      deltaAngle = outwardX > 0 ? Math.PI : -Math.PI;
    }
    const stepAngle = deltaAngle * blend;
    const blendedBend = basisU
      .clone()
      .multiplyScalar(Math.cos(stepAngle))
      .addScaledVector(basisV, Math.sin(stepAngle))
      .normalize();
    elbow
      .copy(shoulder)
      .addScaledVector(reachDir, upperLen * cosShoulder)
      .addScaledVector(blendedBend, upperLen * sinShoulder);
  }

  return { elbow, wrist: clampedWrist };
}

/**
 * Projects arm segments onto stable biomechanical lengths, prevents hand/forearm/chest/head
 * interpenetration, clamps head rotation to physiological limits, and ensures small neural
 * finger spans scale cleanly to readable proportions.
 */
export function enforceBiomechanics(pose: RigPose, armLengths?: ArmLengths): RigPose {
  const body = pose.body;
  if (body.length !== 13) return pose;
  const shoulderCenter = body[6].clone().lerp(body[7], 0.5);
  const shoulderWidth = Math.max(0.32, body[6].distanceTo(body[7]));

  for (let side = 0; side < 2; side++) {
    const shoulder = body[6 + side];
    const rawElbow = body[8 + side];
    const rawWrist = body[10 + side];
    const upperLen = armLengths
      ? shoulderWidth *
        Math.min(
          Math.max(side === 0 ? armLengths.leftUpper : armLengths.rightUpper, 0.42),
          1.05,
        )
      : Math.min(
          Math.max(rawElbow.distanceTo(shoulder), 0.42 * shoulderWidth),
          0.88 * shoulderWidth,
        );
    const lowerLen = armLengths
      ? shoulderWidth *
        Math.min(
          Math.max(side === 0 ? armLengths.leftLower : armLengths.rightLower, 0.34),
          0.98,
        )
      : Math.min(
          Math.max(rawWrist.distanceTo(rawElbow), 0.34 * shoulderWidth),
          0.82 * shoulderWidth,
        );

    const targetWrist = projectOutsideBodyVolume(rawWrist, shoulderCenter, shoulderWidth);
    let solved = solveTwoBoneArm(
      shoulder,
      rawElbow,
      targetWrist,
      upperLen,
      lowerLen,
      shoulderCenter,
      shoulderWidth,
      side,
    );

    const hand = side === 0 ? pose.left : pose.right;
    if (hand && hand.length === 21) {
      const wristDelta = solved.wrist.clone().sub(rawWrist);
      normalizeHandSpanInPlace(hand, solved.wrist, wristDelta, shoulderWidth);
      const maxCorr = new Vector3();
      for (let idx = 1; idx < 21; idx++) {
        const cleared = projectOutsideBodyVolume(hand[idx], shoulderCenter, shoulderWidth);
        const dx = cleared.x - hand[idx].x;
        const dy = cleared.y - hand[idx].y;
        const dz = cleared.z - hand[idx].z;
        if (Math.abs(dx) > Math.abs(maxCorr.x)) maxCorr.x = dx;
        if (Math.abs(dy) > Math.abs(maxCorr.y)) maxCorr.y = dy;
        if (dz > maxCorr.z) maxCorr.z = dz;
      }
      const corrMag = maxCorr.length();
      if (corrMag > 0.01 * shoulderWidth) {
        const maxShift = 0.45 * shoulderWidth;
        if (corrMag > maxShift) maxCorr.multiplyScalar(maxShift / corrMag);
        const retryWrist = projectOutsideBodyVolume(
          solved.wrist.clone().add(maxCorr),
          shoulderCenter,
          shoulderWidth,
        );
        solved = solveTwoBoneArm(
          shoulder,
          rawElbow,
          retryWrist,
          upperLen,
          lowerLen,
          shoulderCenter,
          shoulderWidth,
          side,
        );
        const delta2 = solved.wrist.clone().sub(hand[0]);
        for (const pt of hand) pt.add(delta2);
      }
    }

    body[8 + side].copy(solved.elbow);
    body[10 + side].copy(solved.wrist);
  }
  pose.rotation.copy(clampHeadRotation(pose.rotation));
  return pose;
}
