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
        frames: first.frames, source: source, origin: first.origin)
    }

    var merged = [PoseFrame]()
    let count = max(0, bridgeFrames)

    for (idx, clip) in nonEmpty.enumerated() {
      let frames = clip.frames.map { rebaseHands($0, from: clip, leftScale: first.leftPalmScale, rightScale: first.rightPalmScale) }
      if idx > 0, let a = merged.last, let b = frames.first,
        a.features.count == 356, b.features.count == 356, count > 0
      {
        for step in 1...count {
          let t = Float(step) / Float(count + 1)
          let s = minimumJerk(t)
          merged.append(CanonicalPoseMath.blend(a, b, fraction: s))
        }
      }
      merged.append(contentsOf: frames)
    }

    for index in merged.indices {
      merged[index].timestampSeconds = Double(index) / first.fps
      let previous = index > 0 ? merged[index - 1] : nil
      merged[index] = recomputeVelocities(merged[index], previous: previous, fps: first.fps)
    }
    return .init(
      id: id, fps: first.fps, signLanguage: signLanguage, writtenScript: writtenScript,
      leftPalmScale: first.leftPalmScale, rightPalmScale: first.rightPalmScale,
      frames: merged, source: source, origin: source == "illustrative-starter" ? .diagnostic : .generated)
  }

  static func rebaseHands(_ frame: PoseFrame, from clip: CanonicalClip,
                          leftScale: Float, rightScale: Float) -> PoseFrame {
    guard frame.features.count == 356 else { return frame }
    var result = frame
    for (start, oldScale, newScale) in [(78, clip.leftPalmScale, leftScale), (180, clip.rightPalmScale, rightScale)] {
      guard oldScale.isFinite, newScale.isFinite, oldScale > 0, newScale > 0, oldScale != newScale else { continue }
      let factor = oldScale / newScale
      for offset in (start + 6)..<(start + 81) { result.features[offset] *= factor }
      for offset in (start + 84)..<(start + 102) { result.features[offset] *= factor }
    }
    return result
  }

  /// Pose v1 velocities are deltas per canonical tick. Normalize elapsed time to the clip tick.
  static func recomputeVelocities(_ frame: PoseFrame, previous: PoseFrame?, fps: Double) -> PoseFrame {
    guard frame.features.count == 356 else { return frame }
    let before = previous?.features.count == 356 ? previous : nil
    var result = frame
    let tickDelta: Float
    if let timestamp = frame.timestampSeconds, let previousTimestamp = before?.timestampSeconds {
      tickDelta = Float((timestamp - previousTimestamp) * fps)
    } else {
      tickDelta = 1
    }
    func delta(position: Int, target: Int, supported: Bool = true) {
      guard let before, supported, tickDelta.isFinite, tickDelta > 0,
        CanonicalPoseMath.supports(position, in: frame), CanonicalPoseMath.supports(position, in: before) else {
        result.features[target] = 0
        return
      }
      result.features[target] = (frame.features[position] - before.features[position]) / tickDelta
    }
    for index in 0..<39 { delta(position: index, target: 39 + index) }
    for side in 0..<2 {
      let start = 78 + 102 * side
      for (index, joint) in CanonicalPoseMath.handVelocityJoints.enumerated() {
        let position = joint == 0 ? 30 + 3 * side : start + 6 + 3 * (joint - 1)
        let target = start + 81 + 3 * index
        let supported = before.map {
          CanonicalPoseMath.supports(target, in: frame) && CanonicalPoseMath.supports(target, in: $0)
        } ?? false
        for axis in 0..<3 { delta(position: position + axis, target: target + axis, supported: supported) }
      }
    }
    for index in 0..<6 { delta(position: 282 + index, target: 288 + index) }
    return result
  }

  /// Applies a 1-Euro velocity-adaptive low-pass filter over body joints and head/palm rotations
  /// so neural predictions hold steadily without damping crisp signing strokes.
  public static func smoothClip(_ clip: CanonicalClip) -> CanonicalClip {
    guard !clip.frames.isEmpty, clip.fps.isFinite, clip.fps > 0 else { return clip }
    let minCutoff: Float = 2.6
    let beta: Float = 0.045
    let dCutoff: Float = 1.0

    func alpha(_ cutoff: Float, dt: Float) -> Float {
      let tau = 1.0 / (2.0 * Float.pi * max(0.01, cutoff))
      return 1.0 / (1.0 + tau / max(1e-4, dt))
    }

    var out = clip.frames
    guard var prev = out.first, prev.features.count == 356, prev.features.allSatisfy(\.isFinite) else {
      return clip
    }
    var prevDeriv = [Float](repeating: 0, count: 39)
    for idx in 1..<out.count {
      var cur = out[idx]
      guard cur.features.count == 356, cur.features.allSatisfy(\.isFinite) else { continue }
      var next = cur.features
      let dt = Float((cur.timestampSeconds ?? Double(idx) / clip.fps)
        - (prev.timestampSeconds ?? Double(idx - 1) / clip.fps))
      let aDeriv = alpha(dCutoff, dt: dt)

      // 1-Euro filter on the 13 body xyz coordinates (indices 0..<39).
      for j in 0..<39 {
        guard dt.isFinite, dt > 0, CanonicalPoseMath.supports(j, in: cur),
          CanonicalPoseMath.supports(j, in: prev) else { prevDeriv[j] = 0; continue }
        let raw = cur.features[j]
        let dx = (raw - prev.features[j]) / dt
        prevDeriv[j] = prevDeriv[j] + (dx - prevDeriv[j]) * aDeriv
        let cutoff = minCutoff + beta * abs(prevDeriv[j])
        let a = alpha(cutoff, dt: dt)
        next[j] = prev.features[j] + (raw - prev.features[j]) * a
      }

      // Smooth rot6d frames on head & active hands via quaternion slerp.
      for start in [78, 180, 282] {
        guard CanonicalPoseMath.supports(start, in: prev), CanonicalPoseMath.supports(start, in: cur)
        else { continue }
        let qa = simd_quatf(CanonicalPoseMath.basis(features: prev.features, offset: start))
        let qb = simd_quatf(CanonicalPoseMath.basis(features: cur.features, offset: start))
        // Guard against sudden >110° single-frame palm/head flip noise by damping large jumps.
        let dotVal = abs(simd_dot(qa.vector, qb.vector))
        let slerpAlpha: Float = dotVal < 0.57 ? 0.22 : 0.55
        let m = simd_float3x3(simd_slerp(qa, qb, slerpAlpha))
        CanonicalPoseMath.put(m.columns.0, &next, start)
        CanonicalPoseMath.put(m.columns.1, &next, start + 3)
      }

      cur.features = next
      out[idx] = cur
      prev = cur
    }

    var updated = clip
    updated.frames = out.enumerated().map { index, frame in
      recomputeVelocities(frame, previous: index > 0 ? out[index - 1] : nil, fps: clip.fps)
    }
    return updated
  }

  /// Optional physical arm lengths (in shoulder-width units) measured directly from the VRM rig.
  public struct ArmLengths: Sendable {
    public let leftUpper: Float
    public let leftLower: Float
    public let rightUpper: Float
    public let rightLower: Float

    public init(leftUpper: Float, leftLower: Float, rightUpper: Float, rightLower: Float) {
      self.leftUpper = leftUpper
      self.leftLower = leftLower
      self.rightUpper = rightUpper
      self.rightLower = rightLower
    }
  }

  /// Clamps head rotation to physiologically natural human neck bounds (pitch ±26°, yaw ±42°, roll ±18°),
  /// preventing 2D planar noise or uncalibrated neural rotations from snapping the head unnaturally.
  public static func clampHeadRotation(_ q: simd_quatf) -> simd_quatf {
    let nq = simd_length_squared(q.vector) > 1e-8 && q.vector.x.isFinite && q.vector.y.isFinite
      && q.vector.z.isFinite && q.vector.w.isFinite
      ? simd_normalize(q)
      : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let m = simd_float3x3(nq)
    // Intrinsic YXZ decomposition (m = R_y(yaw) * R_x(pitch) * R_z(roll)):
    // col2.y = -sin(pitch), col2.x = sin(yaw)*cos(pitch), col2.z = cos(yaw)*cos(pitch)
    // col0.y = sin(roll)*cos(pitch), col1.y = cos(roll)*cos(pitch)
    let sinPitch = min(1, max(-1, -m.columns.2.y))
    let rawPitch = asin(sinPitch)
    let cosPitch = cos(rawPitch)
    let rawYaw: Float
    let rawRoll: Float
    if abs(cosPitch) > 1e-4 {
      rawYaw = atan2(m.columns.2.x, m.columns.2.z)
      rawRoll = atan2(m.columns.0.y, m.columns.1.y)
    } else {
      rawYaw = atan2(-m.columns.0.z, m.columns.0.x)
      rawRoll = 0
    }

    let maxPitch: Float = 26.0 * .pi / 180.0
    let maxYaw: Float = 42.0 * .pi / 180.0
    let maxRoll: Float = 18.0 * .pi / 180.0
    let pitch = min(maxPitch, max(-maxPitch, rawPitch))
    let yaw = min(maxYaw, max(-maxYaw, rawYaw))
    let roll = min(maxRoll, max(-maxRoll, rawRoll))

    let qYaw = simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0))
    let qPitch = simd_quatf(angle: pitch, axis: SIMD3<Float>(1, 0, 0))
    let qRoll = simd_quatf(angle: roll, axis: SIMD3<Float>(0, 0, 1))
    return simd_normalize(qYaw * qPitch * qRoll)
  }

  /// Signed-distance clearance projecting any wrist/hand point cleanly outside the torso, chest,
  /// neck, and head collision volumes — with no negative-Z escape hatch.
  private static func projectOutsideBodyVolume(
    _ point: PosePoint,
    shoulderCenter: PosePoint,
    shoulderWidth sw: Float
  ) -> PosePoint {
    var p = point
    let relX = p.x - shoulderCenter.x
    let relY = p.y - shoulderCenter.y
    let relZ = p.z - shoulderCenter.z

    if relY >= 0.26 * sw {
      // Head & neck ellipsoid calibrated against OpenDeafHuman.vrm actual mesh (+0.507*sw nose/face).
      let hx = 0.46 * sw
      let hy = 0.50 * sw
      let hz = 0.56 * sw
      let dy = relY - 0.56 * sw
      let nx = relX / hx
      let ny = dy / hy
      let radial2 = nx * nx + ny * ny
      if radial2 < 1.0 {
        let surfaceZ = 0.06 * sw + hz * sqrt(max(0, 1 - min(0.96, radial2)))
        let minHeadZ = max(0.54 * sw, surfaceZ)
        if relZ < minHeadZ {
          p.z = shoulderCenter.z + minHeadZ
        }
      }
      return p
    }

    // Calibrated upper-torso, belly & hip elliptic cylinder aligned to OpenDeafHuman.vrm actual mesh:
    // Upper chest mesh reaches +0.491*sw, lower chest/belly reaches +0.586*sw; add ~0.08*sw hand clearance
    // so wrists, palms, and curled fingers are NEVER buried inside or covered by the polo shirt.
    let rx = 0.72 * sw
    let waistT = min(1, max(0, (-relY - 0.15 * sw) / (0.60 * sw)))
    let waistSmooth = waistT * waistT * (3 - 2 * waistT)
    let rz = (0.68 + 0.10 * waistSmooth) * sw
    let nx = relX / rx
    if abs(relX) < rx {
      let inSigningTorsoZone = relY > -0.95 * sw
      let frontSurfaceZ = rz * sqrt(max(0, 1 - min(0.92, nx * nx)))
      if inSigningTorsoZone || abs(relX) < 0.58 * sw {
        // Signing in front of chest/belly: keep wrist + curled fingertips strictly clear of polo shirt.
        let minFrontZ = max(0.65 * sw, frontSurfaceZ)
        if relZ < minFrontZ {
          p.z = shoulderCenter.z + minFrontZ
        }
      } else if relZ < max(0.42 * sw, frontSurfaceZ) {
        // Low resting hands near outer hips: smoothly clear outside shorts/polo hem laterally & forward.
        let signX: Float = relX >= 0 ? 1 : -1
        p.x = shoulderCenter.x + signX * max(abs(relX), 0.75 * sw)
        p.z = max(p.z, shoulderCenter.z + 0.40 * sw)
      }
    } else if relZ < 0.14 * sw {
      // Keep arms comfortably in front of the coronal torso plane so hands never swing behind the body.
      p.z = shoulderCenter.z + 0.14 * sw
    }
    return p
  }

  /// Deterministic unit vector perpendicular to `axis` in the solution plane.
  private static func projectPerpUnit(_ vec: PosePoint, axis: PosePoint, side: Int) -> PosePoint {
    let ortho = vec - axis * simd_dot(vec, axis)
    if simd_length_squared(ortho) > 1e-8 {
      return simd_normalize(ortho)
    }
    let fb1 = simd_cross(axis, PosePoint(0, 0, 1))
    if simd_length_squared(fb1) > 1e-8 {
      return simd_normalize(fb1)
    }
    let fb2 = simd_cross(axis, PosePoint(0, 1, 0))
    if simd_length_squared(fb2) > 1e-8 {
      return simd_normalize(fb2)
    }
    return PosePoint(side == 0 ? 1 : -1, 0, 0)
  }

  /// Analytic 2-bone IK solver with continuous smoothstep elbow-pole stabilization and torso clearance.
  private static func solveTwoBoneArm(
    shoulder: PosePoint,
    rawElbow: PosePoint,
    targetWrist: PosePoint,
    upperLen: Float,
    lowerLen: Float,
    shoulderCenter: PosePoint,
    shoulderWidth sw: Float,
    side: Int
  ) -> (elbow: PosePoint, wrist: PosePoint) {
    let toWrist = targetWrist - shoulder
    let rawDist = simd_length(toWrist)
    let minDist = max(abs(upperLen - lowerLen) * 1.03, 0.14 * sw)
    let maxDist = (upperLen + lowerLen) * 0.992
    let reachDist = min(max(rawDist, minDist), maxDist)
    let reachDir =
      rawDist > 1e-4 ? toWrist / rawDist : simd_normalize(PosePoint(side == 0 ? 0.12 : -0.12, -0.94, 0.32))
    let clampedWrist = shoulder + reachDir * reachDist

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
    // Outward-downward anatomical elbow pole keeps elbows naturally clear of the ribcage.
    let anatomicalPole = simd_normalize(
      PosePoint(side == 0 ? 0.42 : -0.42, -0.86, -0.14))
    let hintRaw = obsDir * 0.62 + anatomicalPole * 0.38
    let hint = simd_length_squared(hintRaw) > 1e-8 ? simd_normalize(hintRaw) : anatomicalPole
    let baseBendDir = projectPerpUnit(hint, axis: reachDir, side: side)

    var elbow = shoulder + reachDir * (upperLen * cosShoulder) + baseBendDir * (upperLen * sinShoulder)

    // Continuous smoothstep pole blend on signed clearance margins (replaces binary pole switch).
    let outwardX: Float = side == 0 ? 1 : -1
    let elbowRelX = elbow.x - shoulderCenter.x
    let elbowRelZ = elbow.z - shoulderCenter.z
    let midForearm = (elbow + clampedWrist) * 0.5
    let midRelX = midForearm.x - shoulderCenter.x
    let midRelZ = midForearm.z - shoulderCenter.z

    let mElbow = min((0.50 * sw - elbowRelX * outwardX) / sw, (0.50 * sw - elbowRelZ) / sw)
    let mForearm = min((0.56 * sw - abs(midRelX)) / sw, (0.50 * sw - midRelZ) / sw)
    let signedMargin = max(mElbow, mForearm)

    let bandLo: Float = -0.06
    let bandHi: Float = 0.08
    let u = min(1, max(0, (signedMargin - bandLo) / (bandHi - bandLo)))
    let blend = u * u * (3 - 2 * u)

    if blend > 1e-6 {
      let safePole = simd_normalize(PosePoint(outwardX * 0.72, -0.58, 0.38))
      let safeBendDir = projectPerpUnit(safePole, axis: reachDir, side: side)
      // Geodesic angular blend on the unit circle perpendicular to reachDir (guarantees exact 2-bone lengths).
      let basisU = baseBendDir
      let basisV = simd_normalize(simd_cross(reachDir, basisU))
      let cosA = min(1, max(-1, simd_dot(safeBendDir, basisU)))
      let sinA = simd_dot(safeBendDir, basisV)
      var deltaAngle = atan2(sinA, cosA)
      if abs(cosA + 1) < 1e-5 && abs(sinA) < 1e-5 {
        deltaAngle = outwardX > 0 ? .pi : -.pi
      }
      let stepAngle = deltaAngle * blend
      let blendedBend = simd_normalize(basisU * cos(stepAngle) + basisV * sin(stepAngle))
      elbow = shoulder + reachDir * (upperLen * cosShoulder) + blendedBend * (upperLen * sinShoulder)
    }

    return (elbow, clampedWrist)
  }

  /// Projects arms onto stable anatomical proportions, prevents hand/forearm/chest/head
  /// interpenetration, clamps head rotation to physiological limits, and guarantees readable
  /// hand/finger proportions across starter, captured, and neural clips.
  public static func enforceBiomechanics(
    _ pose: RigPoseSwift,
    armLengths: ArmLengths? = nil
  ) -> RigPoseSwift {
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

      let upperLen: Float
      let lowerLen: Float
      if let lens = armLengths {
        let uRatio = side == 0 ? lens.leftUpper : lens.rightUpper
        let lRatio = side == 0 ? lens.leftLower : lens.rightLower
        upperLen = shoulderWidth * min(max(uRatio, 0.42), 1.05)
        lowerLen = shoulderWidth * min(max(lRatio, 0.34), 0.98)
      } else {
        upperLen = min(max(simd_length(rawElbow - shoulder), 0.42 * shoulderWidth), 0.88 * shoulderWidth)
        lowerLen = min(max(simd_length(rawWrist - rawElbow), 0.34 * shoulderWidth), 0.82 * shoulderWidth)
      }

      // 1. Volumetric torso/chest/head SDF clearance for target wrist (no negative-Z escape hatch).
      let targetWrist = projectOutsideBodyVolume(
        rawWrist, shoulderCenter: shoulderCenter, shoulderWidth: shoulderWidth)

      // 2. Analytic 2-bone IK with continuous smoothstep elbow & forearm torso-core clearance.
      var solved = solveTwoBoneArm(
        shoulder: shoulder,
        rawElbow: rawElbow,
        targetWrist: targetWrist,
        upperLen: upperLen,
        lowerLen: lowerLen,
        shoulderCenter: shoulderCenter,
        shoulderWidth: shoulderWidth,
        side: side)

      // 3. Attach hand to solved wrist, smoothly recover collapsed span, and apply full XYZ penetration retry.
      let rawHand = side == 0 ? left : right
      if let hand = rawHand, hand.count == 21 {
        let wristDelta = solved.wrist - rawWrist
        var placed = normalizeHandSpan(
          hand.map { $0 + wristDelta }, wrist: solved.wrist, shoulderWidth: shoulderWidth)
        var maxCorr = PosePoint.zero
        for pt in placed.dropFirst() {
          let cleared = projectOutsideBodyVolume(
            pt, shoulderCenter: shoulderCenter, shoulderWidth: shoulderWidth)
          let diff = cleared - pt
          if abs(diff.x) > abs(maxCorr.x) { maxCorr.x = diff.x }
          if abs(diff.y) > abs(maxCorr.y) { maxCorr.y = diff.y }
          if diff.z > maxCorr.z { maxCorr.z = diff.z }
        }
        let corrMag = simd_length(maxCorr)
        if corrMag > 0.01 * shoulderWidth {
          let maxShift = 0.45 * shoulderWidth
          let shift = corrMag > maxShift ? maxCorr * (maxShift / corrMag) : maxCorr
          let retryWrist = projectOutsideBodyVolume(
            solved.wrist + shift, shoulderCenter: shoulderCenter, shoulderWidth: shoulderWidth)
          solved = solveTwoBoneArm(
            shoulder: shoulder,
            rawElbow: rawElbow,
            targetWrist: retryWrist,
            upperLen: upperLen,
            lowerLen: lowerLen,
            shoulderCenter: shoulderCenter,
            shoulderWidth: shoulderWidth,
            side: side)
          let delta2 = solved.wrist - placed[0]
          placed = placed.map { $0 + delta2 }
        }
        if side == 0 { left = placed } else { right = placed }
      }

      body[8 + side] = solved.elbow
      body[10 + side] = solved.wrist
    }

    return RigPoseSwift(
      body: body,
      left: left,
      right: right,
      head: clampHeadRotation(pose.head),
      face: pose.face)
  }

  /// Extracts per-key ARKit blendshape weights in 0...1 when `frame.hasArkitFace` is true.
  public static func arkitWeights(from frame: PoseFrame) -> [String: Float] {
    guard frame.hasArkitFace, frame.features.count >= 346 else { return [:] }
    var result = [String: Float]()
    result.reserveCapacity(arkitBlendshapeNames.count)
    for (i, name) in arkitBlendshapeNames.enumerated() {
      let v = frame.features[294 + i]
      if v.isFinite && CanonicalPoseMath.supports(294 + i, in: frame) {
        result[name] = min(1, max(0, v))
      }
    }
    return result
  }

  /// Continuously blends collapsed tiny tracking spans without introducing a jump across 0.14*sw.
  private static func normalizeHandSpan(
    _ joints: [PosePoint], wrist: PosePoint, shoulderWidth: Float
  ) -> [PosePoint] {
    guard joints.count == 21 else { return joints }
    var maxSpan: Float = 0
    for idx in 1..<21 {
      let d = simd_length(joints[idx] - wrist)
      if d.isFinite { maxSpan = max(maxSpan, d) }
    }
    let hiSpan = 0.24 * shoulderWidth
    let loSpan = 0.08 * shoulderWidth
    let targetCollapsedSpan = 0.28 * shoulderWidth
    guard maxSpan > 1e-4, maxSpan < hiSpan else {
      var fixed = joints
      fixed[0] = wrist
      return fixed
    }
    let u = min(1, max(0, (hiSpan - maxSpan) / max(1e-5, hiSpan - loSpan)))
    let s = u * u * (3 - 2 * u)
    let desiredSpan = maxSpan * (1 - s) + targetCollapsedSpan * s
    let gain = desiredSpan / maxSpan
    return [wrist] + (1..<21).map { wrist + (joints[$0] - wrist) * gain }
  }

}
