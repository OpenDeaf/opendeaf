import Foundation
import simd

/// Biomechanical smoothing, analytic 2-bone arm IK, chest-collision clearance,
/// and minimum-jerk co-articulation inspired by PIDiffSign (arXiv:2607.14836)
/// and Kara Technologies' co-articulated sign transitions.
public enum MotionRefiner {

  /// Quintic minimum-jerk easing curve: zero velocity & acceleration at endpoints.
  public static func minimumJerk(_ t: Float) -> Float {
    let u = min(1, max(0, t))
    return u * u * u * (10 + u * (-15 + 6 * u))
  }

  /// Composes multiple canonical sign clips with smooth minimum-jerk bridge frames
  /// so hands glide naturally from the end of one sign into the anticipation of the next.
  public static func composeWithCoArticulation(
    _ clips: [CanonicalClip],
    bridgeFrames: Int = 7,
    id: String,
    signLanguage: String,
    writtenScript: String,
    source: String = "illustrative-starter"
  ) -> CanonicalClip {
    let nonEmpty = clips.filter { !$0.frames.isEmpty }
    guard let first = nonEmpty.first else {
      return .init(
        id: id, signLanguage: signLanguage, writtenScript: writtenScript, frames: [], source: source
      )
    }
    if nonEmpty.count == 1 {
      return .init(
        id: id, fps: first.fps, signLanguage: signLanguage, writtenScript: writtenScript,
        leftPalmScale: first.leftPalmScale, rightPalmScale: first.rightPalmScale,
        frames: first.frames, source: source)
    }

    var merged = [PoseFrame]()
    let count = max(0, bridgeFrames)

    for (idx, clip) in nonEmpty.enumerated() {
      if idx > 0, let a = merged.last, let b = clip.frames.first,
        a.features.count == 356, b.features.count == 356, count > 0
      {
        for step in 1...count {
          let t = Float(step) / Float(count + 1)
          let s = minimumJerk(t)
          merged.append(blendFrames(a: a, b: b, t: s))
        }
      }
      merged.append(contentsOf: clip.frames)
    }

    return .init(
      id: id, fps: first.fps, signLanguage: signLanguage, writtenScript: writtenScript,
      leftPalmScale: first.leftPalmScale, rightPalmScale: first.rightPalmScale,
      frames: merged, source: source)
  }

  /// Applies a 1-Euro velocity-adaptive low-pass filter over body joints and head/palm rotations
  /// so neural predictions hold steadily without damping crisp signing strokes.
  public static func smoothClip(_ clip: CanonicalClip) -> CanonicalClip {
    guard clip.frames.count >= 3, clip.fps.isFinite, clip.fps > 0 else { return clip }
    let dt = Float(1.0 / clip.fps)
    let minCutoff: Float = 2.6
    let beta: Float = 0.045
    let dCutoff: Float = 1.0

    func alpha(_ cutoff: Float) -> Float {
      let tau = 1.0 / (2.0 * Float.pi * max(0.01, cutoff))
      return 1.0 / (1.0 + tau / max(1e-4, dt))
    }

    var out = clip.frames
    guard var prev = out.first, prev.features.count == 356, prev.features.allSatisfy(\.isFinite) else {
      return clip
    }
    var prevDeriv = [Float](repeating: 0, count: 39)
    let aDeriv = alpha(dCutoff)

    for idx in 1..<out.count {
      var cur = out[idx]
      guard cur.features.count == 356, cur.features.allSatisfy(\.isFinite) else { continue }
      var next = cur.features

      // 1-Euro filter on the 13 body xyz coordinates (indices 0..<39).
      for j in 0..<39 {
        let raw = cur.features[j]
        let dx = (raw - prev.features[j]) / dt
        prevDeriv[j] = prevDeriv[j] + (dx - prevDeriv[j]) * aDeriv
        let cutoff = minCutoff + beta * abs(prevDeriv[j])
        let a = alpha(cutoff)
        next[j] = prev.features[j] + (raw - prev.features[j]) * a
      }

      // Smooth rot6d frames on head & active hands via quaternion slerp.
      for start in [78, 180, 282] {
        let active: Bool
        switch start {
        case 78: active = prev.hasLeftHand && cur.hasLeftHand
        case 180: active = prev.hasRightHand && cur.hasRightHand
        default: active = true
        }
        guard active else { continue }
        let qa = simd_quatf(CanonicalPoseMath.basis(features: prev.features, offset: start))
        let qb = simd_quatf(CanonicalPoseMath.basis(features: cur.features, offset: start))
        let m = simd_float3x3(simd_slerp(qa, qb, 0.55))
        CanonicalPoseMath.put(m.columns.0, &next, start)
        CanonicalPoseMath.put(m.columns.1, &next, start + 3)
      }

      cur.features = next
      out[idx] = cur
      prev = cur
    }

    var updated = clip
    updated.frames = out
    return updated
  }

  /// Projects arms onto stable anatomical proportions, prevents hand-chest interpenetration,
  /// and guarantees readable hand/finger proportions across starter, captured, and neural clips.
  public static func enforceBiomechanics(_ pose: RigPoseSwift) -> RigPoseSwift {
    guard pose.body.count == 13, pose.body.allSatisfy({ simd_length_squared($0).isFinite }) else {
      return pose
    }

    var body = pose.body
    var left = pose.left
    var right = pose.right

    let shoulderCenter = (body[6] + body[7]) * 0.5
    let shoulderWidth = max(0.32, simd_length(body[6] - body[7]))

    for side in 0..<2 {
      let shoulder = body[6 + side]
      let rawElbow = body[8 + side]
      let rawWrist = body[10 + side]

      let upperLen = min(max(simd_length(rawElbow - shoulder), 0.42 * shoulderWidth), 0.88 * shoulderWidth)
      let lowerLen = min(max(simd_length(rawWrist - rawElbow), 0.34 * shoulderWidth), 0.82 * shoulderWidth)

      // 1. Elliptical volumetric torso-chest clearance & front signing-plane projection.
      // Neural BiLM wrist Z can drift negative (-0.35*sw), which would otherwise tuck arms behind the back.
      var targetWrist = rawWrist
      let rx = 0.62 * shoulderWidth
      let rz = 0.52 * shoulderWidth
      let relX = targetWrist.x - shoulderCenter.x
      let relY = targetWrist.y - shoulderCenter.y
      let relZ = targetWrist.z - shoulderCenter.z
      if relY > -0.88 * shoulderWidth && relY < 0.25 * shoulderWidth {
        let inUpperSigningZone = relY > -0.52 * shoulderWidth
        let nx = relX / rx
        let nz = max(Float(0), relZ) / rz
        let ellip = nx * nx + nz * nz
        if relZ > -0.65 * shoulderWidth && (ellip < 1.0 || inUpperSigningZone) {
          if (inUpperSigningZone && abs(relX) < 0.60 * shoulderWidth) || relZ > 0.28 * shoulderWidth {
            // Signing in front of chest/mouth: project into front signing space clear of shirt/sternum.
            let minFrontZ = rz * sqrt(max(0, 1 - min(0.95, nx * nx)))
            targetWrist.z = max(targetWrist.z, shoulderCenter.z + max(0.32 * shoulderWidth, minFrontZ))
          } else {
            // Low resting hands near hips: clear lateral shirt boundary smoothly without tucking behind back.
            let signX: Float = relX >= 0 ? 1 : -1
            let minSideX = rx * sqrt(max(0, 1 - min(0.95, nz * nz)))
            targetWrist.x = shoulderCenter.x + signX * max(abs(relX), minSideX)
            targetWrist.z = max(targetWrist.z, shoulderCenter.z + 0.08 * shoulderWidth)
          }
        }
      } else if abs(relX) < 0.68 * shoulderWidth && relZ < 0.26 * shoulderWidth {
        // Clamp waist-low resting arms cleanly outside polo shirt hem rather than tucking behind ribs/hips.
        let signX: Float = relX >= 0 ? 1 : -1
        targetWrist.x = shoulderCenter.x + signX * max(abs(relX), 0.70 * shoulderWidth)
        targetWrist.z = max(targetWrist.z, shoulderCenter.z + 0.14 * shoulderWidth)
      }

      // 2. Clamp reach within anatomical 2-bone arm envelope.
      let toWrist = targetWrist - shoulder
      let rawDist = simd_length(toWrist)
      let minDist = max(abs(upperLen - lowerLen) * 1.02, 0.12 * shoulderWidth)
      let maxDist = (upperLen + lowerLen) * 0.992
      let reachDist = min(max(rawDist, minDist), maxDist)
      let reachDir =
        rawDist > 1e-4 ? toWrist / rawDist : PosePoint(side == 0 ? 0.1 : -0.1, -0.95, 0.28)
      let clampedWrist = shoulder + reachDir * reachDist

      // 3. Analytic 2-bone IK (Law of Cosines) with downward/outward elbow pole hint.
      let cosShoulder = min(
        1,
        max(
          -1,
          (upperLen * upperLen + reachDist * reachDist - lowerLen * lowerLen)
            / max(1e-5, 2 * upperLen * reachDist)))
      let sinShoulder = sqrt(max(0, 1 - cosShoulder * cosShoulder))

      let observedArm = rawElbow - shoulder
      let obsLen = simd_length(observedArm)
      let obsDir = obsLen > 1e-4 ? observedArm / obsLen : PosePoint(0, -1, 0)
      // Blend anatomical gravity/outward pole so neural Z-noise doesn't flip elbows upward.
      let anatomicalPole = simd_normalize(
        PosePoint(side == 0 ? 0.30 : -0.30, -0.90, -0.22))
      let hint = simd_normalize(obsDir * 0.72 + anatomicalPole * 0.28)
      let ortho = hint - reachDir * simd_dot(hint, reachDir)
      let bendDir: PosePoint
      if simd_length_squared(ortho) > 1e-6 {
        bendDir = simd_normalize(ortho)
      } else {
        let fallback = cross(reachDir, PosePoint(0, 0, 1))
        bendDir =
          simd_length_squared(fallback) > 1e-6
          ? simd_normalize(fallback) : PosePoint(side == 0 ? 1 : -1, 0, 0)
      }

      body[8 + side] = shoulder + reachDir * (upperLen * cosShoulder) + bendDir * (upperLen * sinShoulder)
      body[10 + side] = clampedWrist

      // 4. Lock hand root onto clamped wrist and ensure neural fingers remain clearly readable.
      let wristDelta = clampedWrist - rawWrist
      if side == 0, var lHand = left, lHand.count == 21 {
        lHand = normalizeHandSpan(
          lHand.map { $0 + wristDelta }, wrist: clampedWrist, shoulderWidth: shoulderWidth)
        left = lHand
      } else if side == 1, var rHand = right, rHand.count == 21 {
        rHand = normalizeHandSpan(
          rHand.map { $0 + wristDelta }, wrist: clampedWrist, shoulderWidth: shoulderWidth)
        right = rHand
      }
    }

    return RigPoseSwift(
      body: body, left: left, right: right, head: simd_normalize(pose.head), face: pose.face)
  }

  /// Extracts per-key ARKit blendshape weights in 0...1 when `frame.hasArkitFace` is true.
  public static func arkitWeights(from frame: PoseFrame) -> [String: Float] {
    guard frame.hasArkitFace, frame.features.count >= 346 else { return [:] }
    var result = [String: Float]()
    result.reserveCapacity(arkitBlendshapeNames.count)
    for (i, name) in arkitBlendshapeNames.enumerated() {
      let v = frame.features[294 + i]
      if v.isFinite && v > 0.001 {
        result[name] = min(1, max(0, v))
      }
    }
    return result
  }

  private static func normalizeHandSpan(
    _ joints: [PosePoint], wrist: PosePoint, shoulderWidth: Float
  ) -> [PosePoint] {
    guard joints.count == 21 else { return joints }
    var maxSpan: Float = 0
    for idx in 1..<21 {
      let d = simd_length(joints[idx] - wrist)
      if d.isFinite { maxSpan = max(maxSpan, d) }
    }
    let minReadable = 0.14 * shoulderWidth
    guard maxSpan > 1e-4, maxSpan < minReadable else {
      var fixed = joints
      fixed[0] = wrist
      return fixed
    }
    let targetSpan = 0.34 * shoulderWidth
    let gain = targetSpan / maxSpan
    return [wrist] + (1..<21).map { wrist + (joints[$0] - wrist) * gain }
  }

  private static func blendFrames(a: PoseFrame, b: PoseFrame, t: Float) -> PoseFrame {
    var base = t < 0.5 ? a : b
    var f = zip(a.features, b.features).map { $0 + ($1 - $0) * t }
    for start in [78, 180, 282] {
      if (start == 78 && !(a.hasLeftHand && b.hasLeftHand))
        || (start == 180 && !(a.hasRightHand && b.hasRightHand))
      {
        let r = start..<start + 102
        f.replaceSubrange(r, with: base.features[r])
      } else {
        let qa = simd_quatf(CanonicalPoseMath.basis(features: a.features, offset: start))
        let qb = simd_quatf(CanonicalPoseMath.basis(features: b.features, offset: start))
        let m = simd_float3x3(simd_slerp(qa, qb, t))
        CanonicalPoseMath.put(m.columns.0, &f, start)
        CanonicalPoseMath.put(m.columns.1, &f, start + 3)
      }
    }
    base.features = f
    return base
  }
}
