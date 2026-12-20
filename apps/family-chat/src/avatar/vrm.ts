import * as T from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import {
  VRM,
  VRMExpressionMorphTargetBind,
  VRMLoaderPlugin,
  VRMUtils,
  type VRMHumanBoneName,
} from "@pixiv/three-vrm";
import {
  ARKIT_BLENDSHAPE_NAMES,
  motionQuaternionSlerp,
  motionRotationMatrix,
  type EyeSource,
  type ForearmTwistOwner,
  type MotionFrame,
  type ProvenanceMessage,
  type ThumbIndexRelation,
} from "@opendeaf/pose";
import type { ArmLengths, RigPose } from "./motion.js";

/** Exact wire-order humanoid bone list for `opensign.vrm55.v1` (indices 0..54). */
export const VRM55_BONE_NAMES: readonly VRMHumanBoneName[] = [
  "hips",
  "spine",
  "chest",
  "upperChest",
  "neck",
  "head",
  "leftShoulder",
  "leftUpperArm",
  "leftLowerArm",
  "leftHand",
  "rightShoulder",
  "rightUpperArm",
  "rightLowerArm",
  "rightHand",
  "leftUpperLeg",
  "leftLowerLeg",
  "leftFoot",
  "leftToes",
  "rightUpperLeg",
  "rightLowerLeg",
  "rightFoot",
  "rightToes",
  "leftEye",
  "rightEye",
  "jaw",
  "leftThumbMetacarpal",
  "leftThumbProximal",
  "leftThumbDistal",
  "leftIndexProximal",
  "leftIndexIntermediate",
  "leftIndexDistal",
  "leftMiddleProximal",
  "leftMiddleIntermediate",
  "leftMiddleDistal",
  "leftRingProximal",
  "leftRingIntermediate",
  "leftRingDistal",
  "leftLittleProximal",
  "leftLittleIntermediate",
  "leftLittleDistal",
  "rightThumbMetacarpal",
  "rightThumbProximal",
  "rightThumbDistal",
  "rightIndexProximal",
  "rightIndexIntermediate",
  "rightIndexDistal",
  "rightMiddleProximal",
  "rightMiddleIntermediate",
  "rightMiddleDistal",
  "rightRingProximal",
  "rightRingIntermediate",
  "rightRingDistal",
  "rightLittleProximal",
  "rightLittleIntermediate",
  "rightLittleDistal",
];

/** Exact parent indices in `opensign.vrm55.v1` (`-1` for `hips`). */
export const VRM55_PARENTS: readonly number[] = [
  -1, 0, 1, 2, 3, 4,
  3, 6, 7, 8,
  3, 10, 11, 12,
  0, 14, 15, 16,
  0, 18, 19, 20,
  5, 5, 5,
  9, 25, 26,
  9, 28, 29,
  9, 31, 32,
  9, 34, 35,
  9, 37, 38,
  13, 40, 41,
  13, 43, 44,
  13, 46, 47,
  13, 49, 50,
  13, 52, 53,
];

const IDENTITY_ROT6D: readonly number[] = [1, 0, 0, 0, 1, 0];
const DEG = Math.PI / 180;
const X_AXIS = new T.Vector3(1, 0, 0);
const FORWARD = new T.Vector3(0, 0, 1);
export const LEGACY_VRM_SHA256 = "c78e995bff78e573c4b7677d893afa8d2b69138257541e72dd8f431e2d541448";
export const OPENDEAF_RIG_V2_SHA256 = "4fea45ab475cf2406e0f89452c6cfe1a6a72c0c656d00a409bff3fcba758ef73";

export const BUILTIN_RIG_CERTIFICATES: readonly RigCapabilityManifest[] = [
  {
    sha256: OPENDEAF_RIG_V2_SHA256,
    boundBones: 55,
    hasJawBone: true,
    jawDriverMode: "articulated_55",
    tongueDriverMode: "scalar_portal_v3",
    calibrationVersion: "openDeaf-rig-v2.0",
    destinationJawGainRad: 0.25,
  },
];

export interface RigCapabilityManifest {
  readonly sha256: string | null;
  readonly boundBones: number;
  readonly hasJawBone: boolean;
  readonly jawDriverMode: "articulated_55" | "morph_54_teeth_synced" | "legacy_54_welded_teeth" | "rejected_incomplete_55";
  readonly tongueDriverMode: "scalar_portal_v3" | "none";
  readonly calibrationVersion?: string;
  readonly destinationJawGainRad?: number;
  readonly pinchCalibrations?: readonly PinchCalibration[];
}

type QuaternionVector = readonly [number, number, number, number];
interface PinchCalibration {
  readonly side: 0 | 1;
  readonly reference: readonly QuaternionVector[];
  readonly corrected: readonly QuaternionVector[];
}

export interface VrmMotionProvenance {
  readonly perEyeSource?: readonly [EyeSource, EyeSource];
  readonly forearmTwistOwner?: readonly [ForearmTwistOwner, ForearmTwistOwner];
  readonly pinchIntentActive?: readonly [boolean, boolean];
  readonly thumbIndexRelation?: readonly [ThumbIndexRelation, ThumbIndexRelation];
  readonly sourceJawEncoding?: ProvenanceMessage["source_jaw_encoding"];
  readonly sourceJawGainRad?: number;
}

type MotionProvenance = VrmMotionProvenance | ProvenanceMessage;

function motionProvenance(input?: MotionProvenance): VrmMotionProvenance {
  if (!input) return {};
  if (!("per_eye_source" in input)) return input;
  return {
    perEyeSource: input.per_eye_source,
    forearmTwistOwner: input.forearm_twist_owner,
    pinchIntentActive: input.pinch_intent_active,
    thumbIndexRelation: input.thumb_index_relation,
    sourceJawEncoding: input.source_jaw_encoding,
    sourceJawGainRad: input.source_jaw_gain_rad,
  };
}

function unitWeight(value: number | undefined): number {
  return value !== undefined && Number.isFinite(value) ? T.MathUtils.clamp(value, 0, 1) : 0;
}

const STANDARD_EXPRESSION_FALLBACKS: ReadonlyArray<{
  preset: string;
  arkitKeys: ReadonlyArray<keyof RigPose["face"]>;
}> = [
  { preset: "blinkLeft", arkitKeys: ["eyeBlinkLeft"] },
  { preset: "blinkRight", arkitKeys: ["eyeBlinkRight"] },
  { preset: "aa", arkitKeys: ["jawOpen"] },
  { preset: "ou", arkitKeys: ["mouthPucker"] },
  { preset: "happy", arkitKeys: ["mouthSmileLeft", "mouthSmileRight"] },
  { preset: "surprised", arkitKeys: ["browInnerUp"] },
  { preset: "angry", arkitKeys: ["browDownLeft", "browDownRight"] },
];

function rot6dToQuaternion(rot6d: readonly number[], out = new T.Quaternion()): T.Quaternion {
  const rows = motionRotationMatrix(rot6d);
  const m = new T.Matrix4().set(
    rows[0][0], rows[0][1], rows[0][2], 0,
    rows[1][0], rows[1][1], rows[1][2], 0,
    rows[2][0], rows[2][1], rows[2][2], 0,
    0, 0, 0, 1,
  );
  return out.setFromRotationMatrix(m).normalize();
}

function quaternionToRot6d(q: T.Quaternion): number[] {
  const e = new T.Matrix4().makeRotationFromQuaternion(q).elements;
  return [e[0], e[1], e[2], e[4], e[5], e[6]];
}

type RawBone = (name: VRMHumanBoneName) => T.Object3D | null | undefined;

function jawMeshRole(mesh: T.Mesh) {
  const material = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
  const region = [mesh.userData.opendeaf_region, mesh.parent?.userData.opendeaf_region];
  const names = [mesh.name, mesh.parent?.name, ...material.map((m) => m.name), ...region].join(" ").toLowerCase();
  if (/(teeth.?down|lower.?teeth|teeth.?lower|mandible.?teeth)/.test(names)) return "lower";
  if (/(teeth.?up|upper.?teeth|teeth.?upper|maxilla.?teeth)/.test(names)) return "upper";
  if (/(teeth|tooth|tongue|eye|gland|lash|brow)/.test(names)) return "other";
  return "face";
}

function jawMorphTravel(expression: ReturnType<NonNullable<VRM["expressionManager"]>["getExpression"]>, meshes: readonly T.Mesh[]) {
  const travel = new T.Vector3();
  let max = 0;
  for (const mesh of meshes) {
    const morphs = (expression?.binds ?? [])
      .filter((bind): bind is VRMExpressionMorphTargetBind =>
        bind instanceof VRMExpressionMorphTargetBind && bind.primitives.includes(mesh) && bind.weight > 0);
    const position = mesh.geometry.getAttribute("position");
    const linear = new T.Matrix3().setFromMatrix4(mesh.matrixWorld);
    for (let i = 0; morphs.length && i < position.count; i++) {
      travel.set(0, 0, 0);
      for (const bind of morphs) {
        const target = mesh.geometry.morphAttributes.position?.[bind.index];
        if (!target) continue;
        const delta = new T.Vector3().fromBufferAttribute(target, i);
        if (!mesh.geometry.morphTargetsRelative) delta.sub(new T.Vector3().fromBufferAttribute(position, i));
        travel.addScaledVector(delta, bind.weight);
      }
      max = Math.max(max, travel.applyMatrix3(linear).length());
    }
  }
  return max;
}

function jawSkinTravel(scene: T.Object3D, jaw: T.Object3D, meshes: readonly T.Mesh[]) {
  const rest = jaw.quaternion.clone();
  const restCoordinates = new Map<T.Mesh, Float64Array>();
  const vertex = new T.Vector3();
  const restVertex = new T.Vector3();
  const maxTravel = new Map<T.Mesh, number>();
  let jawWeighted = false;
  const worldVertex = (mesh: T.Mesh, position: T.BufferAttribute | T.InterleavedBufferAttribute, i: number) => {
    vertex.fromBufferAttribute(position, i);
    if (mesh instanceof T.SkinnedMesh) mesh.applyBoneTransform(i, vertex);
    return vertex.applyMatrix4(mesh.matrixWorld);
  };
  for (const mesh of meshes) {
    const joints = mesh.geometry.getAttribute("skinIndex");
    const weights = mesh.geometry.getAttribute("skinWeight");
    const position = mesh.geometry.getAttribute("position");
    const jawIndex = mesh instanceof T.SkinnedMesh ? mesh.skeleton.bones.indexOf(jaw as T.Bone) : -1;
    const coords = new Float64Array(position.count * 3);
    for (let i = 0; i < position.count; i++) {
      if (mesh === meshes[0] && jawIndex >= 0 && joints && weights) {
        let weight = 0;
        for (let slot = 0; slot < 4; slot++) {
          if (joints.getComponent(i, slot) === jawIndex) weight += weights.getComponent(i, slot);
        }
        jawWeighted ||= weight > 0.01;
      }
      worldVertex(mesh, position, i).toArray(coords, 3 * i);
    }
    restCoordinates.set(mesh, coords);
  }

  const localAxis = X_AXIS.clone().applyQuaternion(jaw.getWorldQuaternion(new T.Quaternion()).invert());
  try {
    jaw.quaternion.multiply(new T.Quaternion().setFromAxisAngle(localAxis, 0.25));
    scene.updateMatrixWorld(true);
    for (const mesh of meshes) {
      let max = 0;
      const coords = restCoordinates.get(mesh)!;
      const position = mesh.geometry.getAttribute("position");
      for (let i = 0; i < position.count; i++) {
        max = Math.max(max, worldVertex(mesh, position, i).distanceTo(restVertex.fromArray(coords, 3 * i)));
      }
      maxTravel.set(mesh, max);
    }
  } finally {
    jaw.quaternion.copy(rest);
    scene.updateMatrixWorld(true);
  }
  return { jawWeighted, maxTravel };
}

function classifyVrm(
  model: VRM,
  rawBone: RawBone,
  sha256: string | null,
  certificates: readonly RigCapabilityManifest[],
): RigCapabilityManifest {
  const boundBones = VRM55_BONE_NAMES.filter((name) => rawBone(name)).length;
  const jaw = rawBone("jaw");
  const baseline = { sha256, boundBones, hasJawBone: Boolean(jaw) };
  const manifest = (jawDriverMode: RigCapabilityManifest["jawDriverMode"], tongue = false): RigCapabilityManifest =>
    ({ ...baseline, jawDriverMode, tongueDriverMode: tongue ? "scalar_portal_v3" : "none" });
  const tongue = model.expressionManager?.getExpression("tongueOut");
  const hasTongueMorph = Boolean(tongue?.binds?.some((bind) =>
    bind instanceof VRMExpressionMorphTargetBind && bind.weight > 0 &&
    bind.primitives.some((mesh) => mesh.geometry.morphAttributes.position?.[bind.index])));
  const complete = boundBones === (jaw ? 55 : 54);
  if (!complete) return manifest("rejected_incomplete_55");

  const legacy = manifest("legacy_54_welded_teeth");
  if (sha256 === LEGACY_VRM_SHA256 && !jaw) {
    const certified = certificates.find((entry) =>
      entry.sha256 === sha256 && entry.boundBones === 54 && !entry.hasJawBone &&
      entry.jawDriverMode === "legacy_54_welded_teeth" && entry.calibrationVersion === "legacy_valid_v1");
    return { ...legacy, calibrationVersion: "legacy_valid_v1", pinchCalibrations: certified?.pinchCalibrations };
  }
  const allCertificates = [...certificates, ...BUILTIN_RIG_CERTIFICATES];
  const certified = sha256 && allCertificates.find((entry) =>
    entry.sha256 === sha256 && entry.boundBones === boundBones && entry.hasJawBone === Boolean(jaw) &&
    entry.jawDriverMode === (jaw ? "articulated_55" : "morph_54_teeth_synced"));
  if (certified) {
    return {
      ...manifest(certified.jawDriverMode, certified.tongueDriverMode === "scalar_portal_v3" && hasTongueMorph),
      calibrationVersion: certified.calibrationVersion,
      destinationJawGainRad: certified.destinationJawGainRad,
    };
  }

  const lower: T.Mesh[] = [], upper: T.Mesh[] = [], faces: T.Mesh[] = [];
  model.scene.updateMatrixWorld(true);
  model.scene.traverse((node) => {
    if (!(node instanceof T.Mesh) || !node.geometry.getAttribute("position")) return;
    const role = jawMeshRole(node);
    if (role === "lower") lower.push(node);
    else if (role === "upper") upper.push(node);
    else if (role === "face") faces.push(node);
  });
  faces.sort((a, b) =>
    (b.geometry.morphAttributes.position?.length ?? 0) - (a.geometry.morphAttributes.position?.length ?? 0) ||
    b.geometry.getAttribute("position").count - a.geometry.getAttribute("position").count);
  const [face] = faces;
  if (!face || !lower.length || !upper.length) return jaw ? manifest("rejected_incomplete_55") : legacy;
  if (jaw) {
    const { jawWeighted, maxTravel } = jawSkinTravel(model.scene, jaw, [face, ...lower, ...upper]);
    const lowerTravel = Math.max(...lower.map((mesh) => maxTravel.get(mesh)!));
    const upperTravel = Math.max(...upper.map((mesh) => maxTravel.get(mesh)!));
    return jawWeighted && maxTravel.get(face)! >= 0.005 && lowerTravel >= 0.012 && upperTravel < 0.0001
      ? manifest("articulated_55", hasTongueMorph)
      : manifest("rejected_incomplete_55");
  }

  const jawOpen = model.expressionManager?.getExpression("jawOpen") ?? null;
  return jawMorphTravel(jawOpen, [face]) >= 0.005 && jawMorphTravel(jawOpen, lower) >= 0.012 &&
    jawMorphTravel(jawOpen, upper) < 0.0001 ? manifest("morph_54_teeth_synced", hasTongueMorph) : legacy;
}

/**
 * Shortest-arc SLERP interpolation between two 30 Hz `opendeaf.motion.v3` frames for 60 Hz display.
 * Missing bones/face channels step cleanly without blending toward identity or zero.
 */
export function interpolateMotionV3Frame(
  a: MotionFrame,
  b: MotionFrame,
  rawT: number,
): MotionFrame {
  const t = Math.max(0, Math.min(1, rawT));
  if (t <= 0) return a;
  if (t >= 1) return b;
  const base = t < 0.5 ? a : b;
  const root = [
    a.root[0] + (b.root[0] - a.root[0]) * t,
    a.root[1] + (b.root[1] - a.root[1]) * t,
    a.root[2] + (b.root[2] - a.root[2]) * t,
  ];
  const qa = new T.Quaternion();
  const qb = new T.Quaternion();
  const qm = new T.Quaternion();
  const rotations = Array.from({ length: 55 }, (_, i) => {
    const bit = 1n << BigInt(i);
    if ((a.boneMask & bit) !== 0n && (b.boneMask & bit) !== 0n) {
      rot6dToQuaternion(a.rotations[i], qa);
      rot6dToQuaternion(b.rotations[i], qb);
      const s = motionQuaternionSlerp([qa.x, qa.y, qa.z, qa.w], [qb.x, qb.y, qb.z, qb.w], t);
      qm.set(s[0], s[1], s[2], s[3]).normalize();
      return quaternionToRot6d(qm);
    }
    return [...(base.rotations[i] ?? IDENTITY_ROT6D)];
  });
  const face = Array.from({ length: 52 }, (_, i) => {
    const bit = 1n << BigInt(i);
    if ((a.faceMask & bit) !== 0n && (b.faceMask & bit) !== 0n) {
      const va = a.face[i] ?? 0;
      const vb = b.face[i] ?? 0;
      return Math.max(0, Math.min(1, va + (vb - va) * t));
    }
    return base.face[i] ?? 0;
  });
  return {
    root,
    rotations,
    face,
    contactWord: base.contactWord,
    boneMask: base.boneMask,
    faceMask: base.faceMask,
  };
}

/**
 * Exact 50/50 forearm pronation/supination twist distribution along canonical longitudinal axis X.
 * Preserves global hand orientation (`D_lower' * D_hand' === D_lower * D_hand`) and wrist/tip positions.
 */
export function splitForearmTwistV3(
  lowerDelta: T.Quaternion,
  handDelta: T.Quaternion,
  alpha = 0.5,
): { lower: T.Quaternion; hand: T.Quaternion } {
  const qh = handDelta.clone().normalize();
  if (qh.w < 0) qh.set(-qh.x, -qh.y, -qh.z, -qh.w);
  const r = Math.hypot(qh.x, qh.w);
  if (r <= 1e-6) {
    return { lower: lowerDelta.clone().normalize(), hand: qh };
  }
  const phi = 2 * Math.atan2(qh.x, qh.w);
  return redistributeForearmTwist(lowerDelta, qh, alpha * phi);
}

function redistributeForearmTwist(lowerDelta: T.Quaternion, qh: T.Quaternion, angle: number) {
  const qHalf = new T.Quaternion().setFromAxisAngle(X_AXIS, angle);
  const lowerOut = lowerDelta.clone().multiply(qHalf).normalize();
  const handOut = qHalf.clone().invert().multiply(qh).normalize();
  return { lower: lowerOut, hand: handOut };
}

function unwrapNear(angle: number, reference: number) {
  const turn = 2 * Math.PI;
  return angle + turn * Math.round((reference - angle) / turn);
}

/** Track the wrist phase before redistributing or clipping its contribution. */
export class ForearmTwistTracker {
  private owner: ForearmTwistOwner = "none";
  private acceptedPhase?: number;
  private candidate?: number;
  private candidateCount = 0;
  private applied = 0;

  get phase() { return this.acceptedPhase; }

  reset() {
    this.acceptedPhase = this.candidate = undefined;
    this.applied = this.candidateCount = 0;
  }

  observe(hand: T.Quaternion | undefined, owner: ForearmTwistOwner): number {
    if (owner !== this.owner) this.reset();
    this.owner = owner;
    if (owner !== "renderer") return 0;
    const r = hand ? Math.hypot(hand.x, hand.w) : 0;
    if (!hand || !Number.isFinite(r) || r < 0.05) {
      this.candidate = undefined;
      this.candidateCount = 0;
      return this.applied;
    }
    const raw = 2 * Math.atan2(hand.x, hand.w);
    let next = unwrapNear(raw, this.acceptedPhase ?? 0);
    if (this.acceptedPhase !== undefined && Math.abs(next - this.acceptedPhase) > 90 * DEG) {
      const candidatePhase = unwrapNear(raw, this.candidate ?? next);
      if (this.candidate !== undefined && Math.abs(candidatePhase - this.candidate) <= 30 * DEG) {
        this.candidateCount++;
        next = candidatePhase;
      } else {
        this.candidateCount = 1;
      }
      this.candidate = next;
      if (this.candidateCount < 4) return this.applied;
    }
    this.candidate = undefined;
    this.candidateCount = 0;
    this.acceptedPhase = next;
    const alpha = 0.5 * r * r / (r * r + 0.05 ** 2);
    this.applied = T.MathUtils.clamp(alpha * next, -100 * DEG, 100 * DEG);
    return this.applied;
  }
}

/** Minimum swing from +Z, using the anatomical cone for generated gaze. */
export function listingEyeDelta(direction: T.Vector3): T.Quaternion {
  const distance = direction.length();
  if (!Number.isFinite(distance) || distance < 1e-6) return new T.Quaternion();
  const yaw = T.MathUtils.clamp(Math.atan2(direction.x, direction.z), -30 * DEG, 30 * DEG);
  const pitch = T.MathUtils.clamp(Math.asin(direction.y / distance), -20 * DEG, 20 * DEG);
  return new T.Quaternion(
    -Math.sin(pitch), Math.sin(yaw) * Math.cos(pitch), 0, 1 + Math.cos(yaw) * Math.cos(pitch),
  ).normalize();
}

function smoothPortal(t: number): number {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return 1 / (1 + Math.exp(1 / t - 1 / (1 - t)));
}

/** Portal dimensions in millimeters for the v3 scalar mouth controls. */
export function tongueClearance(
  manifest: Pick<RigCapabilityManifest, "jawDriverMode" | "tongueDriverMode">,
  jawOpen: number,
  mouthClose: number,
  mouthPucker: number,
): number {
  if (manifest.tongueDriverMode !== "scalar_portal_v3" ||
      (manifest.jawDriverMode !== "articulated_55" && manifest.jawDriverMode !== "morph_54_teeth_synced")) return 0;

  const open = unitWeight(jawOpen);
  const incisor = smoothPortal((12 * open - 2) / 4);
  const unpursed = 1 - unitWeight(mouthPucker);
  const halfWidth = 20 * unpursed;
  const halfHeight = 12 * open * (1 - unitWeight(mouthClose)) * unpursed;
  if (halfWidth === 0 || halfHeight === 0) return 0;
  // A 4 mm × 1 mm tongue tip (semi-axes) must fit within the lip ellipse.
  const lipClearance = 1 - (4 / halfWidth) ** 2 - (1 / halfHeight) ** 2;
  return incisor * smoothPortal(lipClearance / 0.4);
}

/** Extract jaw fallback weights from canonical `jaw` delta quaternion `D[24]` (YXZ Euler). */
export function jawFallbackWeightsFromDelta(jawDelta: T.Quaternion, openGain = 0.4887): {
  jawOpen: number;
  jawLeft: number;
  jawRight: number;
} {
  const m = new T.Matrix4().makeRotationFromQuaternion(jawDelta.clone().normalize()).elements;
  const sinPitch = Math.min(1, Math.max(-1, -m[9]));
  const thetaX = Math.asin(sinPitch);
  const cosPitch = Math.cos(thetaX);
  const thetaY = Math.abs(cosPitch) > 1e-4 ? Math.atan2(m[8], m[10]) : Math.atan2(-m[2], m[0]);
  return {
    jawOpen: unitWeight(thetaX / openGain),
    jawLeft: Math.min(1, Math.max(0, thetaY / 0.2094)),
    jawRight: Math.min(1, Math.max(0, -thetaY / 0.2094)),
  };
}

function usableGain(gain: number | undefined, fallback: number): number {
  return gain && Number.isFinite(gain) && gain > 0 ? gain : fallback;
}

function retargetPinch(
  frame: MotionFrame,
  rotations: T.Quaternion[],
  side: 0 | 1,
  provenance: VrmMotionProvenance,
  manifest: RigCapabilityManifest | undefined,
) {
  const start = side === 0 ? 25 : 40;
  const wrist = side === 0 ? 9 : 13;
  if (manifest?.jawDriverMode !== "legacy_54_welded_teeth" || manifest.calibrationVersion !== "legacy_valid_v1" ||
      !provenance.pinchIntentActive?.[side] || provenance.thumbIndexRelation?.[side] === "observed_separation" ||
      ((frame.boneMask >> BigInt(start)) & 0x3fn) !== 0x3fn || !observed(frame, wrist)) return;

  for (const entry of manifest.pinchCalibrations ?? []) {
    if (entry.side !== side || entry.reference.length !== 6 || entry.corrected.length !== 6) continue;
    const valid = (q: QuaternionVector) => q.length === 4 && Math.abs(Math.hypot(...q) - 1) < 1e-3;
    if (!entry.reference.every(valid) || !entry.corrected.every(valid)) continue;
    const reference = new T.Quaternion();
    if (entry.reference.every((q, i) => Math.abs(rotations[start + i].dot(reference.fromArray([...q]).normalize())) >= 1 - 1e-6)) {
      entry.corrected.forEach((q, i) => rotations[start + i].set(...q).normalize());
      return;
    }
  }
}

function observed(frame: MotionFrame, i: number): boolean {
  return (frame.boneMask & (1n << BigInt(i))) !== 0n && Boolean(frame.rotations[i]);
}

function faceWeight(frame: MotionFrame, i: number): number | undefined {
  return (frame.faceMask & (1n << BigInt(i))) !== 0n ? unitWeight(frame.face[i]) : undefined;
}

function weakEyeDirection(frame: MotionFrame, side: 0 | 1, out: T.Vector3): boolean {
  if (((frame.faceMask >> BigInt(10 + side)) & 0x55n) === 0n) return false;
  const down = faceWeight(frame, 10 + side) ?? 0;
  const inward = faceWeight(frame, 12 + side) ?? 0;
  const outward = faceWeight(frame, 14 + side) ?? 0;
  const up = faceWeight(frame, 16 + side) ?? 0;
  const yaw = (inward - outward) * (side === 0 ? -30 : 30) * DEG;
  const pitch = (up - down) * 20 * DEG;
  out.set(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch));
  return true;
}

export interface BoundV3Bone {
  wireIndex: number;
  name: VRMHumanBoneName;
  node: T.Object3D;
  restLocal: T.Quaternion;
  preQuat: T.Quaternion;
  postQuat: T.Quaternion;
  missingAncestors: number[];
}

export interface MotionV3Retargeter {
  readonly boundBones: readonly BoundV3Bone[];
  readonly hasJawBone: boolean;
  readonly thumbCalibration: ReadonlyMap<number, T.Quaternion>;
  resetToBind(): void;
  resetFrameHistory(): void;
  applyFrame(frame: MotionFrame, options?: {
    provenance?: MotionProvenance;
    gazeTarget?: T.Vector3;
    minGazeDistance?: number;
    dt?: number;
  }): {
    eyesObserved: boolean;
    eyeSources: readonly [EyeSource, EyeSource];
    jawDelta: T.Quaternion;
    jawOpen: number;
  };
}

/**
 * Builds the exact bind-frame `P_j · D_j^eff · S_j` retargeter on any raw glTF humanoid hierarchy
 * (including intermediate helper nodes like `LeftFingerBase`/`RightFingerBase` and 45 deg thumb rest).
 */
export function buildMotionV3Retargeter(
  group: T.Object3D,
  getRawBoneNode: RawBone,
  manifest?: RigCapabilityManifest,
): MotionV3Retargeter {
  group.updateMatrixWorld(true);
  const groupInv = group.getWorldQuaternion(new T.Quaternion()).invert();
  const stageQuat = (node: T.Object3D) =>
    node.getWorldQuaternion(new T.Quaternion()).premultiply(groupInv).normalize();
  const stagePos = (node: T.Object3D) => {
    const p = node.getWorldPosition(new T.Vector3());
    return group.worldToLocal(p);
  };

  const present = new Map<number, T.Object3D>();
  for (let i = 0; i < 55; i++) {
    const n = getRawBoneNode(VRM55_BONE_NAMES[i]);
    if (n) present.set(i, n);
  }

  // Dynamic 36.87 deg -> avatar bind thumb rest calibration (all 3 thumb bones per side).
  const thumbCal = new Map<number, T.Quaternion>();
  const thumbSides: ReadonlyArray<{
    indices: readonly [number, number, number];
    canonDir: T.Vector3;
  }> = [
    { indices: [25, 26, 27], canonDir: new T.Vector3(0.8, 0, 0.6).normalize() },
    { indices: [40, 41, 42], canonDir: new T.Vector3(-0.8, 0, 0.6).normalize() },
  ];
  for (const { indices, canonDir } of thumbSides) {
    const n0 = present.get(indices[0]);
    const n1 = present.get(indices[1]);
    const n2 = present.get(indices[2]);
    const v =
      n0 && n1
        ? stagePos(n1).sub(stagePos(n0))
        : n1 && n2
          ? stagePos(n2).sub(stagePos(n1))
          : null;
    if (v && v.lengthSq() > 1e-8) {
      const c = new T.Quaternion().setFromUnitVectors(v.normalize(), canonDir);
      for (const idx of indices) thumbCal.set(idx, c);
    }
  }

  const ident = new T.Quaternion();
  const boundBones: BoundV3Bone[] = [];
  for (let i = 0; i < 55; i++) {
    const node = present.get(i);
    if (!node) continue;
    const missingAncestors: number[] = [];
    let p = VRM55_PARENTS[i];
    while (p >= 0 && !present.has(p)) {
      missingAncestors.push(p);
      p = VRM55_PARENTS[p];
    }
    missingAncestors.reverse();
    const L = node.quaternion.clone().normalize();
    const W = stageQuat(node);
    const Ca = (p >= 0 ? thumbCal.get(p) : undefined) ?? ident;
    const Cj = thumbCal.get(i) ?? ident;
    const preQuat = L.clone()
      .multiply(W.clone().invert())
      .multiply(Ca.clone().invert())
      .normalize();
    const postQuat = Cj.clone().multiply(W).normalize();
    boundBones.push({
      wireIndex: i,
      name: VRM55_BONE_NAMES[i],
      node,
      restLocal: L,
      preQuat,
      postQuat,
      missingAncestors,
    });
  }

  // Hips translation reference in hips.parent local units.
  const hipsNode = present.get(0) ?? null;
  const hipsRestPos = hipsNode ? hipsNode.position.clone() : new T.Vector3();
  const hipsParentStageInv =
    hipsNode?.parent
      ? stageQuat(hipsNode.parent).invert()
      : new T.Quaternion();
  const lUp = present.get(7);
  const rUp = present.get(11);
  let hipsRootScale = 1.0;
  if (hipsNode?.parent && lUp && rUp) {
    const lPos = hipsNode.parent.worldToLocal(lUp.getWorldPosition(new T.Vector3()));
    const rPos = hipsNode.parent.worldToLocal(rUp.getWorldPosition(new T.Vector3()));
    const avatarSw = lPos.distanceTo(rPos);
    if (avatarSw > 1e-4) hipsRootScale = avatarSw / 0.36;
  }

  let rootRef: T.Vector3 | null = null;
  const dQuats = Array.from({ length: 55 }, () => new T.Quaternion());
  const dEff = new T.Quaternion();
  const rootDelta = new T.Vector3();
  const twist = [new ForearmTwistTracker(), new ForearmTwistTracker()];
  const derivedEyes: [T.Quaternion | undefined, T.Quaternion | undefined] = [undefined, undefined];
  const eyes = [boundBones.find((b) => b.wireIndex === 22), boundBones.find((b) => b.wireIndex === 23)];
  const head = present.get(5);
  const headBindStageInv = head && stageQuat(head).invert();
  const bindHeadInv = new T.Quaternion();
  const eyePositions = [new T.Vector3(), new T.Vector3()];
  const gaze = new T.Vector3();
  const midpoint = new T.Vector3();
  const direction = new T.Vector3();
  const resetFrameHistory = () => {
    twist.forEach((tracker) => tracker.reset());
    derivedEyes.fill(undefined);
  };
  const writeBone = (b: BoundV3Bone) => {
    dEff.identity();
    for (const m of b.missingAncestors) dEff.multiply(dQuats[m]);
    dEff.multiply(dQuats[b.wireIndex]);
    b.node.quaternion.copy(b.preQuat).multiply(dEff).multiply(b.postQuat).normalize();
  };

  return {
    boundBones,
    hasJawBone: present.has(24),
    thumbCalibration: thumbCal,
    resetFrameHistory,
    resetToBind() {
      rootRef = null;
      resetFrameHistory();
      for (const b of boundBones) {
        b.node.quaternion.copy(b.restLocal);
      }
      if (hipsNode) hipsNode.position.copy(hipsRestPos);
      group.updateMatrixWorld(true);
    },
    applyFrame(frame: MotionFrame, { provenance: input, gazeTarget, minGazeDistance = 0.35, dt = 0 } = {}) {
      const provenance = motionProvenance(input);
      for (let i = 0; i < 55; i++) {
        if (observed(frame, i)) {
          rot6dToQuaternion(frame.rotations[i], dQuats[i]);
        } else {
          dQuats[i].identity();
        }
      }

      for (const side of [0, 1] as const) {
        const loIdx = side === 0 ? 8 : 12;
        const handIdx = loIdx + 1;
        // Older motion streams leave redistribution to the renderer.
        const owner = provenance.forearmTwistOwner?.[side] ?? "renderer";
        const supported = observed(frame, loIdx) && observed(frame, handIdx) &&
          present.has(loIdx) && present.has(handIdx);
        const angle = twist[side].observe(supported ? dQuats[handIdx] : undefined, owner);
        if (!supported || angle === 0) continue;
        const split = redistributeForearmTwist(dQuats[loIdx], dQuats[handIdx], angle);
        dQuats[loIdx].copy(split.lower);
        dQuats[handIdx].copy(split.hand);
      }
      retargetPinch(frame, dQuats, 0, provenance, manifest);
      retargetPinch(frame, dQuats, 1, provenance, manifest);

      const jawDelta = dQuats[24].clone();
      const jawOpenFace = faceWeight(frame, 24);
      const jawObserved = observed(frame, 24);
      const sourceGain = usableGain(provenance.sourceJawGainRad, 0.4887);
      const jawOpenBone = jawFallbackWeightsFromDelta(jawDelta, sourceGain).jawOpen;
      const articulated = manifest?.jawDriverMode === "articulated_55";
      let jawOpen = Math.max(jawOpenFace ?? 0, jawOpenBone);
      if (articulated) {
        const gain = usableGain(manifest.destinationJawGainRad, 0.25);
        if (!jawObserved || provenance.sourceJawEncoding === "scalar_derived") {
          jawOpen = jawOpenFace ?? jawOpenBone;
          dQuats[24].setFromAxisAngle(X_AXIS, jawOpen * gain);
        } else {
          jawOpen = jawFallbackWeightsFromDelta(jawDelta, gain).jawOpen;
        }
      } else {
        dQuats[24].identity();
      }

      // Hips root translation relative to first observed root.
      if (hipsNode && (frame.boneMask & 1n) !== 0n) {
        const curRoot = new T.Vector3(frame.root[0], frame.root[1], frame.root[2]);
        if (!rootRef) rootRef = curRoot.clone();
        rootDelta
          .copy(curRoot)
          .sub(rootRef)
          .multiplyScalar(hipsRootScale)
          .applyQuaternion(hipsParentStageInv);
        hipsNode.position.copy(hipsRestPos).add(rootDelta);
      }

      for (const b of boundBones) if (b.wireIndex !== 22 && b.wireIndex !== 23) writeBone(b);
      const eyeSources: [EyeSource, EyeSource] = ["unobserved", "unobserved"];
      const eyeBits = [observed(frame, 22), observed(frame, 23)];
      const eyesObserved = eyeBits.some(Boolean);
      const ownsEyes = eyesObserved || provenance.perEyeSource?.includes("derived_listing");
      if (ownsEyes && gazeTarget) {
        for (const side of [0, 1] as const) {
          (eyes[side] ?? eyes[1 - side])?.node.getWorldPosition(eyePositions[side]);
        }
        midpoint.copy(eyePositions[0]).lerp(eyePositions[1], 0.5);
        gaze.copy(gazeTarget).sub(midpoint);
        if (gaze.lengthSq() > 1e-12) gaze.setLength(Math.max(minGazeDistance, gaze.length()));
        gaze.add(midpoint);
        if (head && headBindStageInv) head.getWorldQuaternion(bindHeadInv).multiply(headBindStageInv).invert();
      }
      for (const side of [0, 1] as const) {
        const bone = eyes[side];
        const delta = dQuats[22 + side];
        const fromFace = !eyeBits[side] && ownsEyes && bone && weakEyeDirection(frame, side, direction);
        if (eyeBits[side] && provenance.perEyeSource?.[side] !== "derived_listing") {
          eyeSources[side] = "native_arkit";
          derivedEyes[side] = undefined;
        } else if (eyeBits[side] || fromFace || (ownsEyes && bone && gazeTarget)) {
          eyeSources[side] = "derived_listing";
          if (eyeBits[side]) direction.copy(FORWARD).applyQuaternion(delta);
          else if (!fromFace) {
            direction.copy(gaze).sub(eyePositions[side]).applyQuaternion(bindHeadInv);
          }
          const listing = listingEyeDelta(direction);
          const previous = derivedEyes[side];
          // Both endpoints lie in Listing's plane, so the shortest arc stays in that plane.
          delta.copy(previous && dt > 0 ? previous.rotateTowards(listing, 400 * DEG * dt) : listing);
          derivedEyes[side] = delta.clone();
        } else {
          derivedEyes[side] = undefined;
        }
        if (bone) writeBone(bone);
      }
      group.updateMatrixWorld(true);
      return { eyesObserved, eyeSources, jawDelta, jawOpen };
    },
  };
}

export function bindVrm(model: VRM) {
  return bindVrmAsset(model);
}

function bindVrmAsset(
  model: VRM,
  asset?: { sha256: string; certificates?: readonly RigCapabilityManifest[] },
) {
  VRMUtils.rotateVRM0(model);
  const rawBone: RawBone = (name) => typeof model.humanoid.getRawBoneNode === "function"
    ? model.humanoid.getRawBoneNode(name)
    : model.humanoid.getNormalizedBoneNode(name);
  const rigCapabilityManifest = classifyVrm(model, rawBone, asset?.sha256 ?? null, asset?.certificates ?? []);
  const unsafeJaw = rigCapabilityManifest.hasJawBone &&
    rigCapabilityManifest.jawDriverMode === "rejected_incomplete_55";
  const group = new T.Group();
  group.add(model.scene);
  const bone = (name: VRMHumanBoneName) =>
    model.humanoid.getNormalizedBoneNode(name);
  const world = (node: T.Object3D) => node.getWorldPosition(new T.Vector3());
  const l = world(bone("leftUpperArm")!),
    r = world(bone("rightUpperArm")!);
  const s = 1 / Math.max(0.01, l.distanceTo(r));
  group.scale.setScalar(s);
  group.position.copy(l).lerp(r, 0.5).multiplyScalar(-s);
  group.updateMatrixWorld(true);

  const groupBindWorldInv = group.getWorldQuaternion(new T.Quaternion()).invert();
  const v3Retargeter = buildMotionV3Retargeter(group, rawBone, rigCapabilityManifest);

  const head = bone("head");
  const headRestWorld = head
    ? head.getWorldQuaternion(new T.Quaternion())
    : null;
  const spine = bone("spine");
  const spineRestLocal = spine ? spine.quaternion.clone() : null;
  const shoulders = (["left", "right"] as const).map((side) => {
    const node = bone(`${side}Shoulder`);
    return node
      ? {
          node,
          restLocal: node.quaternion.clone(),
          restStageWorld: node
            .getWorldQuaternion(new T.Quaternion())
            .premultiply(groupBindWorldInv)
            .normalize(),
        }
      : null;
  });
  const luNode = bone("leftUpperArm"),
    llNode = bone("leftLowerArm"),
    lhNode = bone("leftHand"),
    ruNode = bone("rightUpperArm"),
    rlNode = bone("rightLowerArm"),
    rhNode = bone("rightHand");
  const armLengths: ArmLengths | undefined =
    luNode && llNode && lhNode && ruNode && rlNode && rhNode
      ? {
          leftUpper: world(llNode).distanceTo(world(luNode)),
          leftLower: world(lhNode).distanceTo(world(llNode)),
          rightUpper: world(rlNode).distanceTo(world(ruNode)),
          rightLower: world(rhNode).distanceTo(world(rlNode)),
        }
      : undefined;
  let elapsed = 0;
  let activeDriver: "v1" | "v3" = "v1";

  function aim(
    name: VRMHumanBoneName,
    child: VRMHumanBoneName | null,
    tipAxis: T.Vector3,
  ) {
    const node = bone(name),
      next = child && bone(child);
    if (!node || !node.parent) return (_: T.Vector3) => {};
    const restLocalQuat = node.quaternion.clone();
    const restParentWorldInv = node.parent
      .getWorldQuaternion(new T.Quaternion())
      .invert();
    const rawRestDir = next ? world(next).sub(world(node)) : tipAxis.clone();
    const restWorldDir = (
      rawRestDir.lengthSq() >= 1e-6 ? rawRestDir : tipAxis.clone()
    ).normalize();
    const localRestDir = restWorldDir
      .clone()
      .applyQuaternion(restParentWorldInv)
      .normalize();
    const currParentInv = new T.Quaternion();
    const localDir = new T.Vector3();
    const delta = new T.Quaternion();
    return (direction: T.Vector3) => {
      if (direction.lengthSq() < 1e-6) return;
      node.parent!.getWorldQuaternion(currParentInv).invert();
      localDir
        .copy(direction)
        .normalize()
        .applyQuaternion(currParentInv)
        .normalize();
      delta.setFromUnitVectors(localRestDir, localDir);
      node.quaternion.copy(delta).multiply(restLocalQuat);
      node.updateWorldMatrix(false, false);
    };
  }
  const arms = (["left", "right"] as const).map((side) => {
    const outward = new T.Vector3(side === "left" ? 1 : -1, 0, 0);
    const upper = aim(`${side}UpperArm`, `${side}LowerArm`, outward),
      lower = aim(`${side}LowerArm`, `${side}Hand`, outward);
    const hand = bone(`${side}Hand`)!;
    const restPalm = hand.getWorldQuaternion(new T.Quaternion());
    function palmBasis(
      w: T.Vector3,
      index: T.Vector3,
      middle: T.Vector3,
      pinky: T.Vector3,
    ): T.Quaternion | null {
      const y = middle.clone().sub(w);
      if (y.lengthSq() < 1e-6) return null;
      y.normalize();
      const z = index.clone().sub(pinky).cross(y);
      if (z.lengthSq() < 1e-6) return null;
      z.normalize();
      const x = y.clone().cross(z).normalize();
      return new T.Quaternion().setFromRotationMatrix(
        new T.Matrix4().makeBasis(x, y, z),
      );
    }
    const knuckles = (["Index", "Middle", "Little"] as const).map((f) =>
      bone(`${side}${f}Proximal`),
    );
    const restPalmBasis = knuckles.every(Boolean)
      ? palmBasis(
          world(hand),
          world(knuckles[0]!),
          world(knuckles[1]!),
          world(knuckles[2]!),
        )
      : null;
    const restBasis = restPalmBasis ? restPalmBasis.clone().invert() : null;
    const restFingers: { node: T.Object3D; rotation: T.Quaternion }[] = [
      { node: hand, rotation: hand.quaternion.clone() },
    ];
    const fingers = ["Thumb", "Index", "Middle", "Ring", "Little"].map(
      (finger) => {
        const names = (
          finger === "Thumb"
            ? ["Metacarpal", "Proximal", "Distal"]
            : ["Proximal", "Intermediate", "Distal"]
        ).map((j) => (side + finger + j) as VRMHumanBoneName);
        for (const name of names) {
          const node = bone(name);
          if (node)
            restFingers.push({ node, rotation: node.quaternion.clone() });
        }
        const last = bone(names[2]),
          prev = bone(names[1]);
        const tip =
          last && prev ? world(last).sub(world(prev)).normalize() : outward;
        return names.map((name, i) => aim(name, names[i + 1] ?? null, tip));
      },
    );
    return (p: RigPose) => {
      const i = side === "left" ? 0 : 1,
        b = p.body;
      upper(b[8 + i].clone().sub(b[6 + i]));
      lower(b[10 + i].clone().sub(b[8 + i]));
      const points = p[side];
      if (!points) {
        for (const rest of restFingers) {
          rest.node.quaternion.copy(rest.rotation);
          rest.node.updateWorldMatrix(false, false);
        }
        return;
      }
      if (restBasis) {
        const targetPalm = palmBasis(
          points[0],
          points[5],
          points[9],
          points[17],
        );
        if (targetPalm) {
          hand.quaternion.copy(
            hand
              .parent!.getWorldQuaternion(new T.Quaternion())
              .invert()
              .multiply(targetPalm)
              .multiply(restBasis)
              .multiply(restPalm),
          );
        }
      }
      hand.updateWorldMatrix(false, false);
      fingers.forEach((finger, k) =>
        finger.forEach((apply, j) => {
          const n = 1 + k * 4 + j;
          apply(points[n + 1].clone().sub(points[n]));
        }),
      );
    };
  });

  const stageShrugQuat = new T.Quaternion();
  const currGroupInv = new T.Quaternion();
  const parentStageInv = new T.Quaternion();
  const targetStageQuat = new T.Quaternion();

  const ownedExpressionKeys = new Set<string>();
  const gazePoint = new T.Vector3();
  let suspendedLookAt: { target: T.Object3D | null; autoUpdate: boolean } | undefined;
  const lookAtPresets = ["lookUp", "lookDown", "lookLeft", "lookRight"];
  const manager = model.expressionManager;

  function applyOwnedWeights(weights: ReadonlyMap<string, number>) {
    if (!manager) return;
    for (const key of ownedExpressionKeys) {
      if (!weights.has(key)) manager.setValue(key, 0);
    }
    ownedExpressionKeys.clear();
    for (const [key, value] of weights) {
      if (!manager.getExpression(key)) continue;
      manager.setValue(key, unitWeight(value));
      ownedExpressionKeys.add(key);
    }
  }

  function expressionWeights(arkit: ReadonlyMap<string, number>, v3 = false) {
    const weights = new Map(arkit);
    for (const { preset, arkitKeys } of STANDARD_EXPRESSION_FALLBACKS) {
      if (arkitKeys.some((key) => manager?.getExpression(key)) ||
          !arkitKeys.some((key) => arkit.has(key))) continue;
      const value = arkitKeys.reduce((sum, key) => sum + (arkit.get(key) ?? 0), 0) / arkitKeys.length;
      const gain = v3 && preset === "aa" ? 0.75 : v3 && preset === "ou" ? 0.7 : 1;
      weights.set(preset, value * gain);
    }
    return weights;
  }

  function autoBlink(): number {
    const cycle = elapsed > 0 ? elapsed % 3.8 : 99;
    return cycle < 0.14 ? Math.sin((cycle / 0.14) * Math.PI) : 0;
  }

  function restoreLookAt() {
    const lookAt = model.lookAt;
    if (!lookAt || !suspendedLookAt) return;
    if (!lookAt.target) lookAt.target = suspendedLookAt.target;
    lookAt.autoUpdate = suspendedLookAt.autoUpdate;
    suspendedLookAt = undefined;
  }

  function updateModel(dt: number, ownsGaze: boolean) {
    const lookAt = model.lookAt;
    if (!lookAt || !ownsGaze) {
      restoreLookAt();
      model.update(dt);
      return;
    }
    suspendedLookAt ??= { target: lookAt.target ?? null, autoUpdate: lookAt.autoUpdate };
    if (lookAt.target) suspendedLookAt.target = lookAt.target;
    lookAt.target = null;
    lookAt.autoUpdate = false;
    // autoUpdate only disables target tracking. The applier still consumes queued yaw/pitch.
    const update = lookAt.update;
    lookAt.update = () => {};
    try {
      model.update(dt);
    } finally {
      lookAt.update = update;
    }
  }

  return {
    group,
    rigCapabilityManifest,
    armLengths,
    v3Retargeter,
    update(p: RigPose, dt: number) {
      if (activeDriver !== "v1") {
        activeDriver = "v1";
        v3Retargeter.resetToBind();
        model.humanoid.autoUpdateHumanBones = true;
      }
      if (dt > 0) elapsed += dt;
      if (spine && spineRestLocal && dt > 0) {
        const breath = Math.sin(elapsed * 1.45) * 0.012;
        const breathQuat = new T.Quaternion().setFromAxisAngle(
          new T.Vector3(1, 0, 0),
          breath,
        );
        spine.quaternion.copy(spineRestLocal).multiply(breathQuat);
        spine.updateWorldMatrix(false, false);
      }
      currGroupInv.copy(group.getWorldQuaternion(currGroupInv)).invert();
      arms.forEach((apply, idx) => {
        const sh = shoulders[idx];
        if (sh) {
          const shoulderPt = p.body[6 + idx];
          const elbowPt = p.body[8 + idx];
          const lift = Math.max(0, Math.min(1, (elbowPt.y - shoulderPt.y + 0.35) * 1.1));
          // Patch #13: positive stage-Z shrug on left (idx===0), negative stage-Z on right (idx===1),
          // converted back through current parent world orientation so rotated rigs lift accurately.
          const shrugAngle = (idx === 0 ? 1 : -1) * 0.08 * lift;
          stageShrugQuat.setFromAxisAngle(new T.Vector3(0, 0, 1), shrugAngle);
          targetStageQuat.copy(stageShrugQuat).multiply(sh.restStageWorld);
          if (sh.node.parent) {
            sh.node.parent.getWorldQuaternion(parentStageInv).premultiply(currGroupInv).invert();
            sh.node.quaternion.copy(parentStageInv).multiply(targetStageQuat).normalize();
          } else {
            sh.node.quaternion.copy(targetStageQuat).normalize();
          }
          sh.node.updateWorldMatrix(false, false);
        }
        apply(p);
      });
      if (head && headRestWorld) {
        const targetWorld = p.rotation.clone().multiply(headRestWorld);
        if (head.parent) {
          head.quaternion.copy(
            head.parent
              .getWorldQuaternion(new T.Quaternion())
              .invert()
              .multiply(targetWorld),
          );
        } else {
          head.quaternion.copy(targetWorld);
        }
        head.updateWorldMatrix(false, false);
      }
      const arkit = new Map(Object.entries(p.face));
      if (unsafeJaw) {
        for (const name of ["jawOpen", "jawLeft", "jawRight"]) arkit.delete(name);
      }
      const blink = autoBlink();
      const leftBlink = arkit.get("eyeBlinkLeft") ?? 0;
      const rightBlink = arkit.get("eyeBlinkRight") ?? 0;
      if (blink > 0 && leftBlink < 0.15 && rightBlink < 0.15) {
        arkit.set("eyeBlinkLeft", Math.max(leftBlink, blink));
        arkit.set("eyeBlinkRight", Math.max(rightBlink, blink));
      }
      if (arkit.has("tongueOut")) {
        arkit.set("tongueOut", unitWeight(arkit.get("tongueOut")) * tongueClearance(
          rigCapabilityManifest, p.face.jawOpen, p.face.mouthClose, p.face.mouthPucker,
        ));
      }
      applyOwnedWeights(expressionWeights(arkit));
      updateModel(dt, false);
    },
    /** Direct 55-bone motion drive in the destination's calibrated bind frame. */
    updateMotionV3(frame: MotionFrame, dt: number, input?: MotionProvenance) {
      if (activeDriver !== "v3") {
        activeDriver = "v3";
        v3Retargeter.resetToBind();
      } else if (dt === 0) {
        v3Retargeter.resetFrameHistory();
      }
      if (dt > 0) elapsed += dt;
      // Disable normalized-rig overwrite while the raw glTF bones own motion.
      model.humanoid.autoUpdateHumanBones = false;
      const provenance = motionProvenance(input);
      const target = model.lookAt?.target ?? suspendedLookAt?.target;
      const { eyesObserved, eyeSources, jawDelta, jawOpen } = v3Retargeter.applyFrame(frame, {
        provenance,
        gazeTarget: target?.getWorldPosition(gazePoint),
        minGazeDistance: 0.35 * s,
        dt,
      });
      const ownsGaze = eyesObserved || eyeSources.some((source) => source !== "unobserved");
      const arkit = new Map<string, number>();
      for (let i = 0; i < ARKIT_BLENDSHAPE_NAMES.length; i++) {
        const name = ARKIT_BLENDSHAPE_NAMES[i];
        const weight = faceWeight(frame, i);
        if (weight !== undefined && !(ownsGaze && name.startsWith("eyeLook"))) arkit.set(name, weight);
      }

      if (!ownsGaze && !arkit.has("eyeBlinkLeft") && !arkit.has("eyeBlinkRight")) {
        const blink = autoBlink();
        if (blink > 0) {
          arkit.set("eyeBlinkLeft", blink);
          arkit.set("eyeBlinkRight", blink);
        }
      }

      // The articulated jaw drives the opening; the legacy and synchronized rigs use morphs.
      if (unsafeJaw || rigCapabilityManifest.jawDriverMode === "articulated_55") {
        for (const name of ["jawOpen", "jawLeft", "jawRight"]) arkit.delete(name);
      } else if (observed(frame, 24)) {
        const gain = usableGain(provenance.sourceJawGainRad, 0.4887);
        for (const [name, value] of Object.entries(jawFallbackWeightsFromDelta(jawDelta, gain))) {
          arkit.set(name, Math.max(arkit.get(name) ?? 0, value));
        }
      }

      if (arkit.has("tongueOut")) {
        arkit.set("tongueOut", unitWeight(arkit.get("tongueOut")) * tongueClearance(
          rigCapabilityManifest, jawOpen, arkit.get("mouthClose") ?? 0, arkit.get("mouthPucker") ?? 0,
        ));
      }
      const weights = expressionWeights(arkit, true);
      if (ownsGaze) {
        for (const preset of lookAtPresets) weights.set(preset, 0);
        for (const name of ARKIT_BLENDSHAPE_NAMES) {
          if (name.startsWith("eyeLook")) weights.set(name, 0);
        }
      }
      applyOwnedWeights(weights);
      updateModel(dt, ownsGaze);
    },
    dispose() {
      VRMUtils.deepDispose(model.scene);
    },
  };
}

export async function loadVrmFromBuffer(
  buffer: ArrayBuffer,
  certificates: readonly RigCapabilityManifest[] = [],
) {
  // Use the same owned bytes for hashing and loading, even if the caller reuses its input.
  const assetBytes = buffer.slice(0);
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new Error("VRM verification requires SHA-256 in a secure context.");
  const digest = await subtle.digest("SHA-256", assetBytes);
  const sha256 = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
  const loader = new GLTFLoader().register(
    (parser) => new VRMLoaderPlugin(parser),
  );
  const gltf = await loader.parseAsync(assetBytes, "");
  const model = gltf.userData.vrm as VRM | undefined;
  if (!model) {
    VRMUtils.deepDispose(gltf.scene);
    throw new Error("Choose a VRM humanoid model.");
  }
  // A certificate for the GLB digest cannot attest to referenced external geometry.
  const buffers: ReadonlyArray<{ uri?: string }> = gltf.parser.json.buffers ?? [];
  const selfContained = buffers.every(({ uri }) => uri === undefined || uri.startsWith("data:"));
  const controller = bindVrmAsset(model, { sha256, certificates: selfContained ? certificates : [] });
  const { jawDriverMode, hasJawBone } = controller.rigCapabilityManifest;
  if (hasJawBone && jawDriverMode === "rejected_incomplete_55") {
    controller.dispose();
    throw new Error("This VRM jaw lacks verified chin and dental articulation.");
  }
  return controller;
}

export async function loadVrmFromUrl(
  url: string,
  signal?: AbortSignal,
  certificates?: readonly RigCapabilityManifest[],
) {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`Failed to fetch VRM (${res.status})`);
  return loadVrmFromBuffer(await res.arrayBuffer(), certificates);
}

export async function loadVrm(file: File, certificates?: readonly RigCapabilityManifest[]) {
  return loadVrmFromBuffer(await file.arrayBuffer(), certificates);
}
