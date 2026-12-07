import Foundation
import simd

public typealias PosePoint = SIMD3<Float>
public struct FaceExpressionSwift {
  public let brow: SIMD2<Float>, eye: SIMD2<Float>
  public let mouthWidth: Float, mouthOpen: Float, mouthTilt: Float
}
public struct RigPoseSwift {
  public let body: [PosePoint], left: [PosePoint]?, right: [PosePoint]?
  public let head: simd_quatf
  public let face: FaceExpressionSwift
}
public enum CanonicalPoseMath {
  static func point(_ features: [Float], _ offset: Int) -> PosePoint {
    PosePoint(features[offset], features[offset + 1], features[offset + 2])
  }
  static func put(_ p: PosePoint, _ f: inout [Float], _ i: Int) {
    f[i] = p.x
    f[i + 1] = p.y
    f[i + 2] = p.z
  }
  public static func basis(features f: [Float], offset: Int) -> simd_float3x3 {
    guard offset >= 0, offset <= f.count - 6 else { return matrix_identity_float3x3 }
    let a = point(f, offset)
    let b = point(f, offset + 3)
    guard simd_length(a) > 1e-7 else { return matrix_identity_float3x3 }
    let x = simd_normalize(a)
    let residual = b - x * simd_dot(x, b)
    guard simd_length(residual) > 1e-7 else { return matrix_identity_float3x3 }
    let y = simd_normalize(residual)
    return simd_float3x3(columns: (x, y, simd_cross(x, y)))
  }
  static let handVelocityJoints = [0, 4, 8, 12, 16, 20, 9]
  static let handDistancePairs: [(Int, Int)] = {
    let tips = Array(handVelocityJoints[1...5])
    return tips.enumerated().flatMap { index, tip in tips.dropFirst(index + 1).map { (tip, $0) } }
  }()

  static func supports(_ feature: Int, in frame: PoseFrame) -> Bool {
    let metadata = frame.measurementSupport
    func joint(_ entries: [MeasurementSupport]?, _ index: Int) -> Bool {
      guard let entries else { return metadata == nil }
      return entries.indices.contains(index) && entries[index].isSupported
    }
    switch feature {
    case 0..<78: return joint(metadata?.bodyJoints, (feature % 39) / 3)
    case 78..<282:
      let left = feature < 180
      guard left ? frame.hasLeftHand : frame.hasRightHand else { return false }
      let hand = left ? metadata?.leftHandJoints : metadata?.rightHandJoints
      let offset = feature - (left ? 78 : 180)
      if offset < 6 { return joint(hand, 0) && joint(hand, 9) }
      if offset < 66 { return joint(hand, 1 + (offset - 6) / 3) }
      if offset < 76 {
        let pair = handDistancePairs[offset - 66]
        return joint(hand, pair.0) && joint(hand, pair.1)
      }
      if offset < 81 {
        return joint(hand, 5) && joint(hand, 17) && joint(hand, handVelocityJoints[offset - 75])
      }
      return joint(hand, handVelocityJoints[(offset - 81) / 3])
    case 282..<294: return metadata?.head.isSupported ?? true
    case 294..<346: return frame.hasArkitFace && joint(metadata?.arkitFace, feature - 294)
    case 346..<356: return joint(metadata?.geometricFace, feature - 346)
    default: return false
    }
  }

  static func blend(_ a: PoseFrame, _ b: PoseFrame, fraction t: Float) -> PoseFrame {
    if t <= 0 { return a }
    if t >= 1 { return b }
    var frame = t < 0.5 ? a : b
    for index in frame.features.indices where supports(index, in: a) && supports(index, in: b) {
      frame.features[index] = a.features[index] + (b.features[index] - a.features[index]) * t
    }
    for start in [78, 180, 282] where supports(start, in: a) && supports(start, in: b) {
      let qa = simd_quatf(basis(features: a.features, offset: start))
      let qb = simd_quatf(basis(features: b.features, offset: start))
      let m = simd_float3x3(simd_slerp(qa, qb, t))
      put(m.columns.0, &frame.features, start)
      put(m.columns.1, &frame.features, start + 3)
    }
    if let start = a.timestampSeconds, let end = b.timestampSeconds {
      frame.timestampSeconds = start + (end - start) * Double(t)
    }
    frame.measurementSupport = frame.measurementSupport?.derived()
    return frame
  }

  public static func interpolatePose(clip: CanonicalClip, timeMs: Double) -> PoseFrame? {
    guard !clip.frames.isEmpty, timeMs.isFinite, clip.fps.isFinite, clip.fps > 0 else { return nil }
    let pos = min(Double(clip.frames.count - 1), max(0, timeMs * clip.fps / 1000))
    let i = Int(pos)
    let a = clip.frames[i]
    let b = clip.frames[min(i + 1, clip.frames.count - 1)]
    guard a.features.count == 356, b.features.count == 356 else { return nil }
    return blend(a, b, fraction: Float(pos - Double(i)))
  }

  public static func rigPose(frame: PoseFrame, clip: CanonicalClip) -> RigPoseSwift? {
    let f = frame.features
    guard f.count == 356, f.allSatisfy(\.isFinite) else { return nil }
    let flip = PosePoint(-1, 1, 1)
    let body = (0..<13).map { point(f, $0 * 3) * flip }
    func hand(_ left: Bool) -> [PosePoint]? {
      guard left ? frame.hasLeftHand : frame.hasRightHand else { return nil }
      let wrist = body[left ? 10 : 11]
      let start = left ? 78 : 180
      let rotation = basis(features: f, offset: start)
      return [wrist]
        + (0..<20).map {
          let v = rotation * point(f, start + 6 + 3 * $0)
          return wrist + v
            * (left ? PosePoint(repeating: clip.leftPalmScale) : flip * clip.rightPalmScale)
        }
    }
    func unit(_ n: Float) -> Float { min(1, max(0, n)) }
    func ar(_ i: Int) -> Float { supports(294 + i, in: frame) ? unit(f[294 + i]) : 0 }
    func g(_ i: Int) -> Float { unit(f[346 + i]) }
    let geo = f[346..<356].contains { abs($0) > 0.00001 }
    func brow(_ side: Int) -> Float {
      frame.hasArkitFace ? ar(2) + ar(3 + side) - ar(side) : g(side) * 2 - g(2)
    }
    func eye(_ side: Int) -> Float {
      frame.hasArkitFace
        ? 1 - 0.92 * ar(8 + side) + 0.45 * ar(20 + side) : (geo ? 0.25 + 2 * g(3 + side) : 1)
    }
    let face = FaceExpressionSwift(
      brow: .init(brow(0), brow(1)), eye: .init(eye(0), eye(1)),
      mouthWidth: frame.hasArkitFace
        ? 1 + 0.4 * (ar(43) + ar(44)) - 0.55 * ar(37) : 1 + g(5) * 0.5 - g(8) * 0.6,
      mouthOpen: frame.hasArkitFace
        ? ar(24) * (1 - ar(26)) + 0.3 * ar(37) : unit(g(6) * 2 + g(7) * 0.4),
      mouthTilt: frame.hasArkitFace ? ar(43) - ar(44) : max(-1, min(1, f[355])))
    let mirror = simd_float3x3(diagonal: flip)
    return .init(
      body: body, left: hand(true), right: hand(false),
      head: simd_quatf(mirror * basis(features: f, offset: 282) * mirror), face: face)
  }
}

public enum StarterClips {
  public static let hello = make("hello")
  public static let eatDinner = make("eatDinner")
  public static let drinkWater = make("drinkWater")
  public static let downstairs = make("downstairs")
  public static let yes = make("yes")

  private static func make(_ name: String) -> CanonicalClip {
    var frames = [PoseFrame]()
    for i in 0..<72 {
      let t = Float(i) / 71
      let phase = t * 2 * Float.pi
      let reach = pow(sin(t * Float.pi), 2)
      let beat = sin(phase * 2)
      var f = [Float](repeating: 0, count: 356)
      var wrist = PosePoint(0.37, -0.55, 0.19)
      var support = PosePoint(-0.38, -0.51, 0.16)
      var target = PosePoint(0.31, -0.08, 0.38)
      var curl: Float = 0.2
      switch name {
      case "hello": target = PosePoint(0.59 + 0.14 * beat, 0.48, 0.21)
      case "eatDinner":
        target = PosePoint(0.07 + 0.09 * beat, 0.20 + 0.13 * beat, 0.34)
        curl = 0.82
        support += reach * PosePoint(0.20, 0.36, 0.22)
      case "drinkWater":
        target = PosePoint(0.09, 0.22 + beat * 0.04, 0.34)
        curl = 0.9
      case "downstairs":
        target = PosePoint(0.13, -0.35 + beat * 0.16, 0.44)
        support += reach * PosePoint(0.20, 0.21 - beat * 0.10, 0.18)
        curl = 0.6
      default:
        target = PosePoint(0.23, -0.04 + beat * 0.11, 0.39)
        curl = 1
      }
      wrist += reach * (target - wrist)
      let sway = sin(phase) * 0.025
      let body: [PosePoint] = [
        .init(sway, 0.46, 0.21), .init(0, 0.15, 0), .init(-0.08 + sway, 0.52, 0.18),
        .init(0.08 + sway, 0.52, 0.18), .init(-0.21, 0.49, 0), .init(0.21, 0.49, 0),
        .init(-0.5, 0, 0), .init(0.5, 0, 0), .init(-0.56, -0.40 + reach * 0.15, 0.05),
        .init(0.58 + reach * 0.07, -0.4 + reach * 0.31, 0.09), support, wrist,
        .init(0, -1.06, -0.04),
      ]
      for j in body.indices {
        CanonicalPoseMath.put(body[j], &f, j * 3)
        if let last = frames.last {
          CanonicalPoseMath.put(
            body[j] - CanonicalPoseMath.point(last.features, j * 3), &f, 39 + j * 3)
        }
      }
      for offset in [78, 180, 282] {
        let angle: Float =
          offset == 282
          ? (name == "yes" ? beat * 0.21 : sway * 2)
          : reach * (offset == 78 ? -0.44 : 0.34 + 0.35 * beat)
        let axis: PosePoint = offset == 282 ? .init(1, 0, 0) : .init(0, 0, 1)
        let m = simd_float3x3(simd_quatf(angle: angle, axis: axis))
        CanonicalPoseMath.put(m.columns.0, &f, offset)
        CanonicalPoseMath.put(m.columns.1, &f, offset + 3)
        guard offset != 282 else { continue }
        for digit in 0..<5 {
          for segment in 0..<4 {
            let d = Float(digit)
            let s = Float(segment) / 3
            let bend = offset == 180 ? curl * reach : 0.25 + 0.28 * reach
            let x = (d - 2) * 0.17 * (1 + 0.55 * s) - (digit == 0 ? 0.22 * s : 0)
            let length: Float = digit == 0 ? 0.60 : 1.13 - abs(d - 2) * 0.12
            let y = (digit == 0 ? 0.23 : 0.70) + s * length * (1 - bend * s)
            CanonicalPoseMath.put(
              .init(x, y, bend * s * 0.95), &f, offset + 6 + (digit * 4 + segment) * 3)
          }
        }
      }
      f[296] = reach * 0.5
      f[318] = reach * (0.2 + 0.15 * beat)
      f[337] = reach * 0.55
      f[338] = reach * 0.55
      frames.append(.init(features: f, hasArkitFace: true))
    }
    return .init(
      id: "starter-" + name, signLanguage: "hksl", writtenScript: "zh-Hant-HK", frames: frames,
      source: "illustrative-starter", origin: .diagnostic)
  }
}
