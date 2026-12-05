/**
 * OpenDeaf Canonical 24 FPS Holistic Pose Contract (`opendeaf.pose.v1`).
 *
 * Shared across:
 *   - Horizon 1 browser capture (MediaPipe Tasks), local DTW phrase matching, and 3D VRM playback
 *   - Horizon 2 Python data pipelines (SignVerse-2M / CSL-News / HKSL), FSQ-VAE tokenizer, and OpenDeaf-BiLM
 *
 * Layout per frame (356 floats total):
 *   Body       [0..78)    : 13 upper-body joints * 3D canonical coords (39) + velocity (39)
 *   Left Hand  [78..180)  : 6D palm rot (6) + 20 mirrored palm-local joints * 3 (60) + 15 contact dists (15) + 7 key velocities * 3 (21)
 *   Right Hand [180..282) : 6D palm rot (6) + 20 palm-local joints * 3 (60) + 15 contact dists (15) + 7 key velocities * 3 (21)
 *   Face / NMM [282..356) : 6D head rot (6) + 6D head rot vel (6) + 52 ARKit blendshapes (52) + 10 geometric face ratios (10)
 */

export const SCHEMA_VERSION = "opendeaf.pose.v1" as const;
export const CANONICAL_FPS = 24;

export const BODY_JOINT_NAMES = [
  "nose",
  "neck",
  "left_eye",
  "right_eye",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "mid_hip",
] as const;

export const HAND_JOINT_NAMES = [
  "wrist",
  "thumb_cmc",
  "thumb_mcp",
  "thumb_ip",
  "thumb_tip",
  "index_mcp",
  "index_pip",
  "index_dip",
  "index_tip",
  "middle_mcp",
  "middle_pip",
  "middle_dip",
  "middle_tip",
  "ring_mcp",
  "ring_pip",
  "ring_dip",
  "ring_tip",
  "pinky_mcp",
  "pinky_pip",
  "pinky_dip",
  "pinky_tip",
] as const;

export const FINGERTIP_INDICES = [4, 8, 12, 16, 20] as const;
export const HAND_KEY_VELOCITY_INDICES = [0, 4, 8, 12, 16, 20, 9] as const;

export const GEOMETRIC_FACE_RATIO_NAMES = [
  "left_brow_height",
  "right_brow_height",
  "brow_furrow",
  "left_eye_open",
  "right_eye_open",
  "mouth_width",
  "mouth_open",
  "mouth_aspect",
  "lip_pucker",
  "lip_corner_asym",
] as const;

export const ARKIT_BLENDSHAPE_NAMES = [
  "browDownLeft",
  "browDownRight",
  "browInnerUp",
  "browOuterUpLeft",
  "browOuterUpRight",
  "cheekPuff",
  "cheekSquintLeft",
  "cheekSquintRight",
  "eyeBlinkLeft",
  "eyeBlinkRight",
  "eyeLookDownLeft",
  "eyeLookDownRight",
  "eyeLookInLeft",
  "eyeLookInRight",
  "eyeLookOutLeft",
  "eyeLookOutRight",
  "eyeLookUpLeft",
  "eyeLookUpRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "eyeWideLeft",
  "eyeWideRight",
  "jawForward",
  "jawLeft",
  "jawOpen",
  "jawRight",
  "mouthClose",
  "mouthDimpleLeft",
  "mouthDimpleRight",
  "mouthFrownLeft",
  "mouthFrownRight",
  "mouthFunnel",
  "mouthLeft",
  "mouthLowerDownLeft",
  "mouthLowerDownRight",
  "mouthPressLeft",
  "mouthPressRight",
  "mouthPucker",
  "mouthRight",
  "mouthRollLower",
  "mouthRollUpper",
  "mouthShrugLower",
  "mouthShrugUpper",
  "mouthSmileLeft",
  "mouthSmileRight",
  "mouthStretchLeft",
  "mouthStretchRight",
  "mouthUpperUpLeft",
  "mouthUpperUpRight",
  "noseSneerLeft",
  "noseSneerRight",
  "tongueOut",
] as const;

export const NUM_BODY_JOINTS = 13;
export const NUM_HAND_JOINTS = 21;
export const NUM_CONTACT_DISTS = 15;
export const NUM_ARKIT_BLENDSHAPES = 52;
export const NUM_FACE_RATIOS = 10;

export const BODY_DIM = 78;
export const HAND_DIM = 102;
export const FACE_DIM = 74;
export const TOTAL_FRAME_DIM = BODY_DIM + HAND_DIM + HAND_DIM + FACE_DIM; // 356

export const STREAM_SLICES = {
  body: [0, BODY_DIM] as const,
  leftHand: [BODY_DIM, BODY_DIM + HAND_DIM] as const,
  rightHand: [BODY_DIM + HAND_DIM, BODY_DIM + HAND_DIM * 2] as const,
  face: [BODY_DIM + HAND_DIM * 2, TOTAL_FRAME_DIM] as const,
} as const;

export type SignLanguageCode =
  | "hksl"
  | "csl"
  | "asl"
  | "tsl"
  | "bsl"
  | "dgs"
  | "jsl"
  | "ksl"
  | "family"
  | string;

export type SpokenLanguageCode = "yue" | "zh" | "en" | string;
export type WrittenScriptCode = "zh-Hant-HK" | "zh-Hans" | "en" | string;

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Landmark3D extends Vec3 {
  /** Detection confidence in [0, 1]. Missing joints must have confidence = 0. */
  confidence: number;
}

export interface RawHolisticFrame {
  /** Timestamp in milliseconds from clip start. */
  timestampMs: number;
  /** 13 upper-body joints matching BODY_JOINT_NAMES order. */
  body: Landmark3D[];
  /** Optional 21 left-hand landmarks matching HAND_JOINT_NAMES order. */
  leftHand?: Landmark3D[] | null;
  /** Optional 21 right-hand landmarks matching HAND_JOINT_NAMES order. */
  rightHand?: Landmark3D[] | null;
  /** Optional 52 ARKit blendshapes matching ARKIT_BLENDSHAPE_NAMES order. */
  arkitBlendshapes?: number[] | null;
  /** Optional 10 geometric face ratios matching GEOMETRIC_FACE_RATIO_NAMES order. */
  faceRatios?: number[] | null;
  /** Optional head orientation as 6D continuous rotation relative to camera/world. */
  headRot6d?: number[] | null;
  /** Whether z coordinates represent measured/inferred 3D depth vs 2D z=0. */
  has3d: boolean;
}

export interface StreamConfidence {
  body: number;
  leftHand: number;
  rightHand: number;
  face: number;
}

export interface CanonicalPoseFrame {
  /** Index at CANONICAL_FPS (24 FPS). */
  frameIndex: number;
  /** Canonical timestamp in ms (frameIndex * 1000 / 24). */
  timestampMs: number;
  /** Packed 356-float canonical feature vector. */
  features: number[];
  /** Stream-level average confidence in [0, 1]. */
  confidence: StreamConfidence;
  /** Binary observation availability flags. */
  masks: {
    has3d: boolean;
    hasLeftHand: boolean;
    hasRightHand: boolean;
    hasArkitFace: boolean;
    hasFaceRatios: boolean;
  };
}

export interface ClipProvenance {
  source: "mediapipe-web" | "dwpose-wilor" | "signverse-2m" | "csl-news" | "hksl" | "how2sign" | "synthetic" | string;
  extractorVersion: string;
  license: "private-local" | "apache-2.0" | "cc-by-4.0" | "cc-by-nc-4.0" | "research-only" | string;
  allowPublicTraining: boolean;
  allowCommercialRedistribution: boolean;
  consentNote?: string;
}

export interface CanonicalPoseClip {
  schemaVersion: typeof SCHEMA_VERSION;
  clipId: string;
  fps: number;
  signLanguage: SignLanguageCode;
  spokenLanguage?: SpokenLanguageCode;
  writtenScript?: WrittenScriptCode;
  handedness: "right" | "left" | "ambidextrous" | "unknown";
  /** Clip-level torso origin and scale before normalization (for auditing / inverse retargeting). */
  normalization: {
    origin: Vec3;
    scale: number;
    leftPalmScale: number;
    rightPalmScale: number;
  };
  provenance: ClipProvenance;
  frames: CanonicalPoseFrame[];
}
