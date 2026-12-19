import CryptoKit
import Foundation
import simd

/// The opendeaf.motion.v3 binary contract. All byte offsets are relative to the Data slice.
public enum MotionWireV3 {
  public static let schemaID = "opendeaf.motion.v3"
  public static let rigID = "opensign.vrm55.v1"
  public static let rigHash = "b879a2ad1a7405ee5ff22e4da811a7b67e0d48468c55419d5bceb7c95849e6de"
  public static let fps = 30
  public static let frameSize = 800
  public static let headerSize = 40
  private static let boneCount = 55
  private static let faceCount = 52

  public enum WireError: Error, Equatable {
    case invalidHeader, invalidSize, invalidFrameRange, invalidMask, nonzeroPadding
    case invalidRotation, invalidRoot, invalidFace, invalidMaskedValue, invalidInterpolation
    case invalidControlMessage
  }

  public struct Rotation6D: Equatable, Sendable {
    public let first: SIMD3<Double>
    public let second: SIMD3<Double>

    public init(_ first: SIMD3<Double>, _ second: SIMD3<Double>) {
      self.first = first
      self.second = second
    }

    public static let identity = Self(.init(1, 0, 0), .init(0, 1, 0))

    private static func norm(_ v: SIMD3<Double>) -> Double { hypot(hypot(v.x, v.y), v.z) }

    /// Columns x, y, z; cross(z, x) is the normalized Gram-Schmidt residual.
    public func matrix() throws -> simd_double3x3 {
      let a = Self.norm(first), b = Self.norm(second)
      guard a.isFinite, b.isFinite, a > 0, b > 0 else { throw WireError.invalidRotation }
      let x = first / a
      let normal = simd_cross(x, second / b)
      let sine = Self.norm(normal)
      guard sine > 1e-6 else { throw WireError.invalidRotation }
      let z = normal / sine
      return .init(columns: (x, simd_cross(z, x), z))
    }
  }

  public struct Frame: Equatable, Sendable {
    public var root: SIMD3<Float>
    public var rotations: [Rotation6D]
    public var face: [Double]
    public var contactWord: UInt16
    public var boneMask: UInt64
    public var faceMask: UInt64

    public init(root: SIMD3<Float> = .zero, rotations: [Rotation6D] = .init(repeating: .identity, count: 55),
                face: [Double] = .init(repeating: 0, count: 52), contactWord: UInt16 = 0,
                boneMask: UInt64 = 0, faceMask: UInt64 = 0) {
      self.root = root
      self.rotations = rotations
      self.face = face
      self.contactWord = contactWord
      self.boneMask = boneMask
      self.faceMask = faceMask
    }
  }

  public struct Chunk: Equatable, Sendable {
    public var streamID: UUID
    public var firstFrameIndex: UInt32
    public var metadataRevision: UInt32
    public var final: Bool
    public var frames: [Frame]

    public init(streamID: UUID, firstFrameIndex: UInt32, metadataRevision: UInt32,
                final: Bool, frames: [Frame]) {
      self.streamID = streamID
      self.firstFrameIndex = firstFrameIndex
      self.metadataRevision = metadataRevision
      self.final = final
      self.frames = frames
    }
  }

  public static func frameTimeUs(t0Us: UInt64, frameIndex: UInt32) throws -> UInt64 {
    guard t0Us <= (1 << 53) - 1 else { throw WireError.invalidFrameRange }
    return t0Us + UInt64(frameIndex) * 1_000_000 / UInt64(fps)
  }

  public static func slerp(_ a: simd_quatd, _ b: simd_quatd, t: Double) throws -> simd_quatd {
    func unit(_ vector: SIMD4<Double>) throws -> SIMD4<Double> {
      let n = hypot(hypot(vector.x, vector.y), hypot(vector.z, vector.w))
      guard n.isFinite, n > 0 else { throw WireError.invalidInterpolation }
      return vector / n
    }
    guard (0...1).contains(t) else { throw WireError.invalidInterpolation }
    let qa = try unit(a.vector)
    var qb = try unit(b.vector)
    var dot = simd_dot(qa, qb)
    if dot < 0 { qb = -qb; dot = -dot }
    if dot > 0.9995 { return simd_quatd(vector: try unit(qa + t * (qb - qa))) }
    let angle = acos(dot)
    let mixed = sin((1 - t) * angle) * qa + sin(t * angle) * qb
    return simd_quatd(vector: try unit(mixed))
  }

  private static func integer<T: FixedWidthInteger>(_ type: T.Type, _ data: UnsafeRawBufferPointer,
                                                     _ offset: Int) -> T {
    T(littleEndian: data.loadUnaligned(fromByteOffset: offset, as: T.self))
  }

  private static func put<T: FixedWidthInteger>(_ v: T, _ data: UnsafeMutableRawBufferPointer,
                                                 _ offset: Int) {
    data.storeBytes(of: v.littleEndian, toByteOffset: offset, as: T.self)
  }

  private static func checkMasks(_ bone: UInt64, _ face: UInt64) throws {
    guard bone >> boneCount == 0, face >> faceCount == 0 else { throw WireError.invalidMask }
  }

  private static func observed(_ mask: UInt64, _ index: Int) -> Bool {
    mask & (UInt64(1) << index) != 0
  }

  private static func readRotation(_ data: UnsafeRawBufferPointer, _ offset: Int) -> Rotation6D {
    func half(_ k: Int) -> Double {
      Double(Float16(bitPattern: integer(UInt16.self, data, offset + 2 * k)))
    }
    return Rotation6D(.init(half(0), half(1), half(2)), .init(half(3), half(4), half(5)))
  }

  fileprivate static func readFrame(_ data: UnsafeRawBufferPointer, _ start: Int) throws -> Frame {
    var frame: Frame? = Frame()
    try validateFrame(data, start, output: &frame)
    guard let frame else { throw WireError.invalidSize }
    return frame
  }

  fileprivate static func validateFrame(_ data: UnsafeRawBufferPointer, _ start: Int, output: inout Frame?) throws {
    let boneMask = integer(UInt64.self, data, start + 784)
    let faceMask = integer(UInt64.self, data, start + 792)
    try checkMasks(boneMask, faceMask)
    guard data[(start + 778)..<(start + 784)].allSatisfy({ $0 == 0 }) else { throw WireError.nonzeroPadding }
    var root = SIMD3<Float>.zero
    for i in 0..<3 {
      root[i] = Float(bitPattern: integer(UInt32.self, data, start + i * 4))
      guard root[i].isFinite else { throw WireError.invalidRoot }
    }
    for i in 0..<boneCount {
      let offset = start + 12 + 12 * i
      if observed(boneMask, i) {
        let rotation = readRotation(data, offset)
        _ = try rotation.matrix()
        output?.rotations[i] = rotation
      } else {
        for k in 0..<6 {
          let expected: UInt16 = (k == 0 || k == 4) ? 0x3c00 : 0
          guard integer(UInt16.self, data, offset + 2*k) == expected else { throw WireError.invalidMaskedValue }
        }
      }
    }
    for i in 0..<faceCount {
      let bits = integer(UInt16.self, data, start + 672 + 2*i)
      let v = Double(Float16(bitPattern: bits))
      guard (0...1).contains(v) else { throw WireError.invalidFace }
      guard observed(faceMask, i) || bits == 0 else { throw WireError.invalidMaskedValue }
      output?.face[i] = v
    }
    output?.root = root
    output?.contactWord = integer(UInt16.self, data, start + 776)
    output?.boneMask = boneMask
    output?.faceMask = faceMask
  }

  private static func writeFrame(_ frame: Frame, _ data: UnsafeMutableRawBufferPointer, _ start: Int) throws {
    try checkMasks(frame.boneMask, frame.faceMask)
    guard frame.rotations.count == boneCount, frame.face.count == faceCount else { throw WireError.invalidSize }
    for i in 0..<3 {
      guard frame.root[i].isFinite else { throw WireError.invalidRoot }
      put(frame.root[i].bitPattern, data, start + 4*i)
    }
    for (i, rotation) in frame.rotations.enumerated() {
      let valid = observed(frame.boneMask, i)
      if valid { _ = try rotation.matrix() }
      let offset = start + 12 + 12*i
      for k in 0..<6 {
        let v = k < 3 ? rotation.first[k] : rotation.second[k-3]
        guard v.isFinite else { throw WireError.invalidRotation }
        let fill: Double = (k == 0 || k == 4) ? 1 : 0
        let half = Float16(valid ? v : fill)
        guard half.isFinite else { throw WireError.invalidRotation }
        put(half.bitPattern, data, offset + k*2)
      }
      if valid { _ = try readRotation(UnsafeRawBufferPointer(data), offset).matrix() }
    }
    for (i, v) in frame.face.enumerated() {
      guard (0...1).contains(v) else { throw WireError.invalidFace }
      put(Float16(observed(frame.faceMask, i) ? v : 0).bitPattern, data, start + 672 + i*2)
    }
    put(frame.contactWord, data, start + 776)
    put(frame.boneMask, data, start + 784)
    put(frame.faceMask, data, start + 792)
  }

  public static func decodeFrame(_ bytes: Data) throws -> Frame {
    guard bytes.count == frameSize else { throw WireError.invalidSize }
    return try bytes.withUnsafeBytes { try readFrame($0, 0) }
  }

  public static func encodeFrame(_ frame: Frame) throws -> Data {
    var out = Data(count: frameSize)
    try out.withUnsafeMutableBytes { try writeFrame(frame, $0, 0) }
    return out
  }

  private static func checkRange(_ first: UInt32, _ count: Int) throws {
    guard count <= Int(UInt16.max), UInt64(first) + UInt64(count) <= (1 << 32) else {
      throw WireError.invalidFrameRange
    }
  }

  public struct RawChunk: Sendable {
    public let streamID: UUID
    public let firstFrameIndex, metadataRevision: UInt32
    public let frameCount: Int
    public let final: Bool
    fileprivate let bytes: Data

    public init(_ bytes: Data) throws {
      guard bytes.count >= headerSize else { throw WireError.invalidSize }
      let header = try bytes.withUnsafeBytes { (data: UnsafeRawBufferPointer) in
        let flags = integer(UInt16.self, data, 6)
        guard data[0..<4].elementsEqual("OD3M".utf8), integer(UInt16.self, data, 4) == 3, flags <= 1,
          integer(UInt16.self, data, 30) == UInt16(frameSize), integer(UInt32.self, data, 36) == 0
        else { throw WireError.invalidHeader }
        let count = Int(integer(UInt16.self, data, 28))
        let first = integer(UInt32.self, data, 24)
        try checkRange(first, count)
        guard bytes.count == headerSize + count * frameSize else { throw WireError.invalidSize }
        let id = UUID(uuid: data.loadUnaligned(fromByteOffset: 8, as: uuid_t.self))
        return (id, first, integer(UInt32.self, data, 32), count, flags == 1)
      }
      (streamID, firstFrameIndex, metadataRevision, frameCount, final) = header
      self.bytes = bytes
    }
  }

  public static func decodeChunk(_ bytes: Data) throws -> Chunk {
    let packet = try RawChunk(bytes)
    let frames = try bytes.withUnsafeBytes { data in
      try (0..<packet.frameCount).map { try readFrame(data, headerSize + $0 * frameSize) }
    }
    return Chunk(streamID: packet.streamID, firstFrameIndex: packet.firstFrameIndex,
                 metadataRevision: packet.metadataRevision, final: packet.final, frames: frames)
  }

  public static func encodeChunk(_ chunk: Chunk) throws -> Data {
    try checkRange(chunk.firstFrameIndex, chunk.frames.count)
    var out = Data(count: headerSize + frameSize * chunk.frames.count)
    try out.withUnsafeMutableBytes { (data: UnsafeMutableRawBufferPointer) in
      for (i, b) in "OD3M".utf8.enumerated() { data[i] = b }
      put(UInt16(3), data, 4)
      put(UInt16(chunk.final ? 1 : 0), data, 6)
      withUnsafeBytes(of: chunk.streamID.uuid) {
        UnsafeMutableRawBufferPointer(rebasing: data[8..<24]).copyMemory(from: $0)
      }
      put(chunk.firstFrameIndex, data, 24)
      put(UInt16(chunk.frames.count), data, 28)
      put(UInt16(frameSize), data, 30)
      put(chunk.metadataRevision, data, 32)
      for (i, frame) in chunk.frames.enumerated() {
        try writeFrame(frame, data, headerSize + frameSize * i)
      }
    }
    return out
  }

  // MARK: - 60 Hz Frame Interpolation

  /// Interpolates two `opendeaf.motion.v3` frames at `t ∈ [0, 1]` using shortest-arc quaternion SLERP
  /// on jointly observed bones, stepping across missing-bone/face boundaries without inventing motion.
  public static func interpolateFrame(_ a: Frame, _ b: Frame, t rawT: Double) -> Frame {
    let t = min(1.0, max(0.0, rawT))
    if t <= 0 { return a }
    if t >= 1 { return b }
    let base = t < 0.5 ? a : b
    let tf = Float(t)
    let root = a.root + (b.root - a.root) * tf

    var rotations = [Rotation6D]()
    rotations.reserveCapacity(boneCount)
    for i in 0..<boneCount {
      let aObs = observed(a.boneMask, i)
      let bObs = observed(b.boneMask, i)
      if aObs && bObs,
         let ma = try? a.rotations[i].matrix(),
         let mb = try? b.rotations[i].matrix(),
         let q = try? slerp(simd_quatd(ma), simd_quatd(mb), t: t)
      {
        let m = simd_double3x3(q)
        rotations.append(Rotation6D(m.columns.0, m.columns.1))
      } else {
        rotations.append(i < base.rotations.count ? base.rotations[i] : .identity)
      }
    }

    var face = [Double]()
    face.reserveCapacity(faceCount)
    for i in 0..<faceCount {
      let aObs = observed(a.faceMask, i)
      let bObs = observed(b.faceMask, i)
      if aObs && bObs {
        let va = i < a.face.count ? a.face[i] : 0
        let vb = i < b.face.count ? b.face[i] : 0
        face.append(min(1.0, max(0.0, va + (vb - va) * t)))
      } else {
        face.append(i < base.face.count ? base.face[i] : 0)
      }
    }

    return Frame(
      root: root,
      rotations: rotations,
      face: face,
      contactWord: base.contactWord,
      boneMask: base.boneMask,
      faceMask: base.faceMask
    )
  }

  // MARK: - Bind-Frame VRM Retargeting Math (Section 3 of v4.0 Spec)

  /// Exact parent indices in `opensign.vrm55.v1` (`-1` for `hips`).
  public static let parentIndices: [Int] = [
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
  ]

  public enum ForearmTwistOwner: String, Codable, Sendable {
    case producer, renderer, none
  }

  /// Phase is unwrapped before confidence weighting and output limiting.
  public struct ForearmTwistTracker {
    public private(set) var phase: Float?
    public private(set) var appliedTwist: Float = 0
    private var resyncCandidate: Float?
    private var resyncCount = 0
    private var owner: ForearmTwistOwner?

    public init() {}

    private func unwrap(_ angle: Float, near reference: Float) -> Float {
      let turn: Float = 2 * .pi
      return angle + turn * ((reference - angle) / turn).rounded()
    }

    public mutating func observe(_ hand: simd_quatf?, owner: ForearmTwistOwner) -> Float {
      if self.owner != owner {
        self = Self()
        self.owner = owner
      }
      guard owner == .renderer else { return 0 }
      guard let hand else {
        resyncCandidate = nil
        resyncCount = 0
        return appliedTwist
      }
      let wrist = simd_normalize(hand)
      let r = hypot(wrist.imag.x, wrist.real)
      guard r >= 0.05 else {
        resyncCandidate = nil
        resyncCount = 0
        return appliedTwist
      }
      let rawPhase = 2 * atan2(wrist.imag.x, wrist.real)
      var next = unwrap(rawPhase, near: phase ?? 0)
      if let phase, abs(next - phase) > .pi / 2 {
        if let candidate = resyncCandidate, abs(unwrap(rawPhase, near: candidate) - candidate) <= .pi / 6 {
          next = unwrap(rawPhase, near: candidate)
          resyncCount += 1
        } else {
          resyncCount = 1
        }
        resyncCandidate = next
        guard resyncCount >= 4 else { return appliedTwist }
      }
      resyncCandidate = nil
      resyncCount = 0
      phase = next
      let alpha: Float = 0.5 * r * r / (r * r + 0.05 * 0.05)
      let limit: Float = 100 * .pi / 180
      appliedTwist = min(limit, max(-limit, alpha * next))
      return appliedTwist
    }
  }

  /// Applies complementary rotations so lower' × hand' equals lower × hand.
  public static func redistributeForearmTwist(
    lower: simd_quatf, hand: simd_quatf, angle: Float
  ) -> (lower: simd_quatf, hand: simd_quatf) {
    guard angle != 0 else { return (lower, hand) }
    let twist = simd_quatf(angle: angle, axis: SIMD3<Float>(1, 0, 0))
    return (simd_normalize(lower * twist), simd_normalize(twist.inverse * hand))
  }

  /// Canonical `opensign.vrm55.v1` upper-body rest offsets (indices 0..13, meters, Y-up +Z-forward).
  public static let canonicalUpperRestOffsets: [SIMD3<Float>] = [
    SIMD3<Float>(0.0, 0.0, 0.0),      // 0 hips
    SIMD3<Float>(0.0, 0.10, 0.0),     // 1 spine
    SIMD3<Float>(0.0, 0.14, 0.0),     // 2 chest
    SIMD3<Float>(0.0, 0.13, 0.0),     // 3 upperChest
    SIMD3<Float>(0.0, 0.11, 0.0),     // 4 neck
    SIMD3<Float>(0.0, 0.09, 0.0),     // 5 head
    SIMD3<Float>(0.05, 0.075, 0.0),   // 6 leftShoulder
    SIMD3<Float>(0.13, 0.0, 0.0),     // 7 leftUpperArm
    SIMD3<Float>(0.28, 0.0, 0.0),     // 8 leftLowerArm
    SIMD3<Float>(0.25, 0.0, 0.0),     // 9 leftHand
    SIMD3<Float>(-0.05, 0.075, 0.0),  // 10 rightShoulder
    SIMD3<Float>(-0.13, 0.0, 0.0),    // 11 rightUpperArm
    SIMD3<Float>(-0.28, 0.0, 0.0),    // 12 rightLowerArm
    SIMD3<Float>(-0.25, 0.0, 0.0),    // 13 rightHand
  ]

  /// Evaluates canonical upper-body world positions (indices 0..13) from local bone delta quaternions.
  public static func canonicalUpperBodyPositions(rotations: [simd_quatf]) -> [SIMD3<Float>] {
    let ident = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    var pos = [SIMD3<Float>](repeating: .zero, count: 14)
    var wrot = [simd_quatf](repeating: ident, count: 14)
    wrot[0] = rotations.isEmpty ? ident : rotations[0]
    for j in 1..<14 {
      let p = parentIndices[j]
      pos[j] = pos[p] + wrot[p].act(canonicalUpperRestOffsets[j])
      let local = j < rotations.count ? rotations[j] : ident
      wrot[j] = simd_normalize(wrot[p] * local)
    }
    return pos
  }

  /// Closed-form 2-bone analytic arm IK in stage space.
  /// Returns `(upperDelta, lowerDelta)` stage-space swing quaternions moving `wrist` to `targetWrist`
  /// while preserving the natural elbow plane and keeping world hand orientation invariant.
  public static func solveTwoBoneArmIK(
    shoulder: SIMD3<Float>,
    elbow: SIMD3<Float>,
    wrist: SIMD3<Float>,
    targetWrist: SIMD3<Float>
  ) -> (upperDelta: simd_quatf, lowerDelta: simd_quatf)? {
    let uVec = elbow - shoulder
    let lVec = wrist - elbow
    let l1 = simd_length(uVec)
    let l2 = simd_length(lVec)
    guard l1 > 1e-4, l2 > 1e-4 else { return nil }

    let vec = targetWrist - shoulder
    let dRaw = simd_length(vec)
    guard dRaw > 1e-4 else { return nil }
    let minD = abs(l1 - l2) + 0.02 * (l1 + l2)
    let maxD = (l1 + l2) * 0.992
    let d = min(max(dRaw, minD), maxD)
    let dirSW = vec / dRaw
    let clampedTarget = shoulder + dirSW * d

    // Keep natural elbow swivel plane from the posed elbow (fallback down/back if nearly collinear)
    var proj = uVec - simd_dot(uVec, dirSW) * dirSW
    var pn = simd_length(proj)
    if pn < 1e-4 {
      let fallback = SIMD3<Float>(0, -1, -0.3)
      proj = fallback - simd_dot(fallback, dirSW) * dirSW
      pn = simd_length(proj)
    }
    guard pn > 1e-5 else { return nil }
    let bendDir = proj / pn

    let cosA = min(1, max(-1, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)))
    let sinA = sqrt(max(0, 1 - cosA * cosA))
    let newElbow = shoulder + (l1 * cosA) * dirSW + (l1 * sinA) * bendDir

    let uOld = simd_normalize(uVec)
    let uNew = simd_normalize(newElbow - shoulder)
    let qUp = simd_normalize(simd_quatf(from: uOld, to: uNew))

    let lOld = simd_normalize(lVec)
    let lNew = simd_normalize(clampedTarget - newElbow)
    let qLo = simd_normalize(simd_quatf(from: lOld, to: lNew))
    return (qUp, qLo)
  }

  /// Minimal-arc world-space thumb rest calibration mapping avatar's bind thumb axis onto
  /// canonical `opensign.vrm55.v1` `(±0.8, 0, 0.6)` (`36.8699°`, e.g., `+8.1301°` on OpenDeafHuman.vrm).
  public static func thumbCalibrationQuaternion(
    avatarThumbDir: SIMD3<Float>, isLeft: Bool
  ) -> simd_quatf {
    guard simd_length_squared(avatarThumbDir) > 1e-8 else {
      return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    }
    let canonDir = simd_normalize(SIMD3<Float>(isLeft ? 0.8 : -0.8, 0, 0.6))
    return simd_normalize(simd_quatf(from: simd_normalize(avatarThumbDir), to: canonDir))
  }

  /// Precomputes constant bind-frame conjugation factors `P_j = L_j * W_j^-1 * C_a^-1` and
  /// `S_j = C_j * W_j` so per-frame retargeting is `normalize(P_j * D_j^eff * S_j)` even across
  /// intermediate unposed helper nodes such as `LeftFingerBase` / `RightFingerBase`.
  public static func prePostBindQuaternions(
    restLocal: simd_quatf,
    restStage: simd_quatf,
    parentCal: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
    boneCal: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
  ) -> (pre: simd_quatf, post: simd_quatf) {
    let pre = simd_normalize(restLocal * restStage.inverse * parentCal.inverse)
    let post = simd_normalize(boneCal * restStage)
    return (pre, post)
  }

  /// Minimum swing from bind forward (+Z) to an inferred head-local gaze direction.
  public static func listingEyeDelta(direction: SIMD3<Float>) -> simd_quatf {
    let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    guard simd_length_squared(direction).isFinite, simd_length_squared(direction) > 1e-8 else {
      return identity
    }
    let d = simd_normalize(direction)
    let yaw = min(30 * .pi / 180, max(-30 * .pi / 180, atan2(d.x, d.z)))
    let pitch = min(20 * .pi / 180, max(-20 * .pi / 180, asin(min(1, max(-1, d.y)))))
    let target = SIMD3<Float>(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch))
    return simd_normalize(simd_quatf(ix: -target.y, iy: target.x, iz: 0, r: 1 + target.z))
  }

  public static func eyeDelta(observed: simd_quatf?, inferredDirection: SIMD3<Float>) -> simd_quatf {
    observed ?? listingEyeDelta(direction: inferredDirection)
  }

  static func stageOwnsEyes(boneMask: UInt64, faceMask: UInt64) -> Bool {
    (boneMask >> 22) & 3 != 0 || (faceMask >> 10) & 0xff != 0
  }

  static func allowsSyntheticBlink(faceMask: UInt64) -> Bool { (faceMask >> 8) & 3 == 0 }

  /// Projects canonical `jaw` delta quaternion `D[24]` into ARKit expression fallback weights
  /// when the loaded VRM lacks a humanoid `jaw` bone (such as `OpenDeafHuman.vrm`).
  public static func jawFallbackWeights(from jawDelta: simd_quatf, sourceGain: Float = 0.25) -> (
    jawOpen: Float, jawLeft: Float, jawRight: Float
  ) {
    guard sourceGain.isFinite, sourceGain > 0 else { return (0, 0, 0) }
    let nq = simd_length_squared(jawDelta.vector) > 1e-8
      ? simd_normalize(jawDelta)
      : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let m = simd_float3x3(nq)
    let sinPitch = min(1, max(-1, -m.columns.2.y))
    let thetaX = asin(sinPitch)
    let cosPitch = cos(thetaX)
    let thetaY = abs(cosPitch) > 1e-4 ? atan2(m.columns.2.x, m.columns.2.z) : atan2(-m.columns.0.z, m.columns.0.x)
    return (
      jawOpen: min(1, max(0, thetaX / sourceGain)),
      jawLeft: min(1, max(0, thetaY / 0.2094)),
      jawRight: min(1, max(0, -thetaY / 0.2094))
    )
  }

  /// A digest-bound legacy profile can supply display corrections for certified contact poses.
  /// Reference and corrected rotations are canonical quaternion vectors [x, y, z, w].
  struct PinchCalibration: Decodable {
    let side: Int
    let reference: [[Float]]
    let corrected: [[Float]]
  }

  static func retargetPinch(
    frame: Frame, rotations: inout [simd_quatf], side: Int, provenance: ProvenanceMessage?,
    calibrationVersion: String, calibration: [PinchCalibration]
  ) {
    guard provenance?.allowsPinch(side: side, boneMask: frame.boneMask,
                                  destinationCalibration: calibrationVersion) == true else { return }
    let start = side == 0 ? 25 : 40
    let chain = start..<(start + 6)
    guard rotations.count >= chain.upperBound else { return }

    func quaternion(_ vector: [Float]) -> simd_quatf? {
      guard vector.count == 4 else { return nil }
      let q = SIMD4(vector[0], vector[1], vector[2], vector[3])
      let length = simd_length(q)
      guard length.isFinite, abs(length - 1) < 1e-3 else { return nil }
      return simd_quatf(vector: q / length)
    }

    for entry in calibration where entry.side == side && entry.reference.count == 6 && entry.corrected.count == 6 {
      let reference = entry.reference.compactMap(quaternion)
      let correction = entry.corrected.compactMap(quaternion)
      guard reference.count == 6, correction.count == 6,
        zip(rotations[chain], reference).allSatisfy({ abs(simd_dot($0.vector, $1.vector)) >= 1 - 1e-6 })
      else { continue }
      rotations.replaceSubrange(chain, with: correction)
      return
    }
  }

  /// Decodes tri-state contact relation `channel ∈ 0..<8` (`nil` = unknown, `false` = observed separation, `true` = observed contact).
  public static func contactState(word: UInt16, channel: Int) -> Bool? {
    guard (0..<8).contains(channel) else { return nil }
    let known = (word & (UInt16(1) << (channel + 8))) != 0
    guard known else { return nil }
    return (word & (UInt16(1) << channel)) != 0
  }

  /// Canonical `opensign.vrm55.v1` parent-local anatomical finger rotation `B_j · R_anat · B_j^T`
  /// for flexion (positive toward palm `-Y`), radial/ulnar abduction, and thumb CMC opposition.
  public static func canonicalFingerDelta(
    isLeft: Bool, isThumb: Bool, flex: Float, abd: Float = 0, opp: Float = 0
  ) -> simd_quatf {
    let s: Float = isLeft ? 1 : -1
    let d: SIMD3<Float> = isThumb ? SIMD3(0.8 * s, 0, 0.6) : SIMD3(s, 0, 0)
    let ey = SIMD3<Float>(0, 1, 0)
    let eflex = simd_cross(d, SIMD3<Float>(0, -1, 0))
    let basis = simd_float3x3(columns: (eflex, ey, d))
    let qFlex = simd_quatf(angle: flex, axis: SIMD3<Float>(1, 0, 0))
    let qAbd = simd_quatf(angle: -s * abd, axis: SIMD3<Float>(0, 1, 0))
    let qOpp = simd_quatf(angle: s * opp, axis: SIMD3<Float>(0, 0, 1))
    let r = basis * simd_float3x3(simd_normalize(qFlex * qAbd * qOpp)) * basis.transpose
    return simd_normalize(simd_quatf(r))
  }

  /// Extracts strictly physiological 15-bone canonical finger deltas (wire indices `25..39` left,
  /// `40..54` right) from 21 stage-space hand keypoints and the raw palm delta `rawHandDelta`
  /// (the rotation matching `pts`, NOT a wrist-clamped hand rotation).
  ///
  /// Uses SO(3)- and chirality-flip-invariant extension ratios (`‖tip - mcp‖ / Σseg`) blended
  /// with signed 3D flexion whenever genuine 3D palmar depth exists. Enforces 1-DOF PIP/DIP flexion
  /// hinges, gentle anatomical fan splay, and safe thumb opposition so even noisy 2D DWPose clips
  /// with flipped palm normals can never corkscrew, hyperextend, or splay fingers wildly.
  public static func extractAnatomicalFingerDeltas(
    points pts: [SIMD3<Float>], isLeft: Bool, handDelta rawHandDelta: simd_quatf
  ) -> [Int: simd_quatf] {
    guard pts.count == 21 else { return [:] }
    let invHand = simd_length_squared(rawHandDelta.vector) > 1e-8
      ? simd_normalize(rawHandDelta).inverse
      : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let s: Float = isLeft ? 1 : -1
    let baseWire = isLeft ? 25 : 40
    var out = [Int: simd_quatf]()
    out.reserveCapacity(15)

    // Detect whether palm points have reliable 3D palmar orientation (thumb base on +Z radial side
    // and non-planar palmar curl) vs flat/flipped 2D DWPose predictions.
    let thumbBaseCanon = invHand.act(pts[1] - pts[0])
    let pinkyBaseCanon = invHand.act(pts[17] - pts[0])
    let chiralityValid = (thumbBaseCanon.z - pinkyBaseCanon.z) > 0.01

    func segDir(_ a: Int, _ b: Int, fallback: SIMD3<Float>) -> SIMD3<Float> {
      let raw = pts[b] - pts[a]
      let len = simd_length(raw)
      guard len.isFinite, len > 1e-5 else { return fallback }
      let v = invHand.act(raw / len)
      return simd_length_squared(v) > 1e-8 ? simd_normalize(v) : fallback
    }

    // Natural relaxed anatomical finger fan (index slightly radial, little slightly ulnar).
    let fanBias: [Float] = [0.06, 0.01, -0.03, -0.08]
    for fi in 1...4 {
      let b0 = 1 + fi * 4
      let defaultDir = SIMD3<Float>(s, 0, 0)
      let u0 = segDir(b0, b0 + 1, fallback: defaultDir)
      let u1 = segDir(b0 + 1, b0 + 2, fallback: u0)

      // 1. Chirality- and rotation-invariant straightness / curl ratio from intrinsic segment geometry!
      let l0 = simd_length(pts[b0 + 1] - pts[b0])
      let l1 = simd_length(pts[b0 + 2] - pts[b0 + 1])
      let l2 = simd_length(pts[b0 + 3] - pts[b0 + 2])
      let totalLen = max(1e-5, l0 + l1 + l2)
      let tipDist = simd_length(pts[b0 + 3] - pts[b0])
      let extRatio = min(1.0, max(0.0, tipDist / totalLen))
      // Map extRatio: >=0.93 -> 0 (straight open), 0.30 -> 1 (closed fist).
      let invCurl = min(1.0, max(0.0, (0.93 - extRatio) / 0.63))

      // 2. Also incorporate clean 3D palmar flexion ONLY when chirality is valid and curl is genuinely palmar (-Y).
      let has3DPalmarCurl = chiralityValid && (u0.y < -0.10 || u1.y < -0.15)
      let mcpFlex: Float
      let pipFlex: Float
      let dipFlex: Float
      if has3DPalmarCurl {
        let flex3D = atan2(-u0.y, max(0.08, hypot(s * u0.x, u0.z)))
        mcpFlex = min(1.28, max(0.02, 0.70 * max(0, flex3D) + 0.30 * (invCurl * 1.15)))
        let dMCPTmp = canonicalFingerDelta(isLeft: isLeft, isThumb: false, flex: mcpFlex)
        let u1Rel = dMCPTmp.inverse.act(u1)
        let pip3D = max(0, atan2(-u1Rel.y, max(0.08, s * u1Rel.x)))
        pipFlex = min(1.55, max(0.04, 0.70 * pip3D + 0.30 * (invCurl * 1.45)))
        dipFlex = min(1.05, max(0.02, 0.65 * pipFlex))
      } else {
        // Flip-invariant physiological curl curve (smooth C-curve from open hand -> half curl -> fist).
        mcpFlex = 0.05 + invCurl * 1.10   // 3° -> 66°
        pipFlex = 0.06 + invCurl * 1.38   // 3.5° -> 82°
        dipFlex = 0.04 + invCurl * 0.90   // 2.3° -> 54°
      }

      // 3. MCP splay: gentle natural fan when chirality is valid, strict natural fan otherwise (never crosses adjacent fingers!).
      let mcpAbd: Float
      if chiralityValid && s * u0.x > 0.40 {
        let rawSplay = atan2(u0.z, max(0.40, s * u0.x))
        let deltaSplay = min(0.09, max(-0.09, rawSplay - fanBias[fi - 1]))
        mcpAbd = fanBias[fi - 1] + deltaSplay * 0.35
      } else {
        mcpAbd = fanBias[fi - 1]
      }

      let wireBase = baseWire + 3 + (fi - 1) * 3
      out[wireBase + 0] = canonicalFingerDelta(isLeft: isLeft, isThumb: false, flex: mcpFlex, abd: mcpAbd)
      out[wireBase + 1] = canonicalFingerDelta(isLeft: isLeft, isThumb: false, flex: pipFlex)
      out[wireBase + 2] = canonicalFingerDelta(isLeft: isLeft, isThumb: false, flex: dipFlex)
    }

    // Thumb curl derives from the measured thumb chain.
    let tl0 = simd_length(pts[2] - pts[1])
    let tl1 = simd_length(pts[3] - pts[2])
    let tl2 = simd_length(pts[4] - pts[3])
    let tTotal = max(1e-5, tl0 + tl1 + tl2)
    let tExt = min(1.0, max(0.0, simd_length(pts[4] - pts[1]) / tTotal))
    let tCurl = min(1.0, max(0.0, (0.94 - tExt) / 0.55))

    let thFlex = 0.08 + 0.25 * tCurl
    let thAbd: Float = 0.16
    let thOpp: Float = 0.10
    let thMCP = 0.08 + 0.50 * tCurl
    let thIP = 0.06 + 0.58 * tCurl

    out[baseWire + 0] = canonicalFingerDelta(
      isLeft: isLeft, isThumb: true, flex: thFlex, abd: thAbd, opp: thOpp)
    out[baseWire + 1] = canonicalFingerDelta(isLeft: isLeft, isThumb: true, flex: thMCP)
    out[baseWire + 2] = canonicalFingerDelta(isLeft: isLeft, isThumb: true, flex: thIP)
    return out
  }

  // MARK: - JSON Control Messages (start / loci)

  private struct DynamicKey: CodingKey {
    var stringValue: String
    var intValue: Int?
    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { nil }
  }

  private static func isLowercaseHyphenatedUUID(_ s: String) -> Bool {
    guard s.utf8.count == 36 else { return false }
    let bytes = Array(s.utf8)
    for (idx, b) in bytes.enumerated() {
      if idx == 8 || idx == 13 || idx == 18 || idx == 23 {
        if b != 0x2d { return false }  // '-'
      } else {
        let isDigit = (0x30...0x39).contains(b)
        let isLowerHex = (0x61...0x66).contains(b)
        if !isDigit && !isLowerHex { return false }
      }
    }
    return true
  }

  private static func decodeLowercaseUUID<K: CodingKey>(
    from container: KeyedDecodingContainer<K>, forKey key: K
  ) throws -> UUID {
    let raw = try container.decode(String.self, forKey: key)
    guard isLowercaseHyphenatedUUID(raw), let id = UUID(uuidString: raw) else {
      throw WireError.invalidControlMessage
    }
    return id
  }

  private static func decodeStrictUInt64<K: CodingKey>(
    from container: KeyedDecodingContainer<K>, forKey key: K, max: UInt64
  ) throws -> UInt64 {
    if (try? container.decode(Bool.self, forKey: key)) != nil {
      throw WireError.invalidControlMessage
    }
    guard let val = try? container.decode(UInt64.self, forKey: key), val <= max else {
      throw WireError.invalidControlMessage
    }
    return val
  }

  private static func decodeStrictAnchor<K: CodingKey>(
    from container: KeyedDecodingContainer<K>, forKey key: K
  ) throws -> SIMD3<Double>? {
    if try container.decodeNil(forKey: key) { return nil }
    var unkeyed = try container.nestedUnkeyedContainer(forKey: key)
    var vals = [Double]()
    vals.reserveCapacity(3)
    while !unkeyed.isAtEnd {
      if (try? unkeyed.decode(Bool.self)) != nil {
        throw WireError.invalidControlMessage
      }
      let v = try unkeyed.decode(Double.self)
      guard v.isFinite else { throw WireError.invalidControlMessage }
      vals.append(v)
    }
    guard vals.count == 3 else { throw WireError.invalidControlMessage }
    return SIMD3<Double>(vals[0], vals[1], vals[2])
  }

  private static func encodeAnchor<K: CodingKey>(
    _ anchor: SIMD3<Double>?, to container: inout KeyedEncodingContainer<K>, forKey key: K,
    encodeNil: Bool
  ) throws {
    if let a = anchor {
      guard a.x.isFinite && a.y.isFinite && a.z.isFinite else {
        throw WireError.invalidControlMessage
      }
      try container.encode([a.x, a.y, a.z], forKey: key)
    } else if encodeNil {
      try container.encodeNil(forKey: key)
    }
  }

  public struct LociAnchors: Equatable, Sendable, Codable {
    public var locL: SIMD3<Double>?
    public var locR: SIMD3<Double>?
    public var locCenter: SIMD3<Double>?
    public var locTop: SIMD3<Double>?
    /// Preserves explicit null vs omitted for optional extended loci during JSON round-trips.
    public var includeNullCenter: Bool
    public var includeNullTop: Bool

    public init(
      locL: SIMD3<Double>? = nil,
      locR: SIMD3<Double>? = nil,
      locCenter: SIMD3<Double>? = nil,
      locTop: SIMD3<Double>? = nil,
      includeNullCenter: Bool = false,
      includeNullTop: Bool = false
    ) {
      self.locL = locL
      self.locR = locR
      self.locCenter = locCenter
      self.locTop = locTop
      self.includeNullCenter = includeNullCenter
      self.includeNullTop = includeNullTop
    }

    private enum CodingKeys: String, CodingKey {
      case locL = "LOC_L"
      case locR = "LOC_R"
      case locCenter = "LOC_CENTER"
      case locTop = "LOC_TOP"
    }

    private static let allowedKeys: Set<String> = ["LOC_L", "LOC_R", "LOC_CENTER", "LOC_TOP"]

    public init(from decoder: Decoder) throws {
      let raw = try decoder.container(keyedBy: DynamicKey.self)
      for key in raw.allKeys where !Self.allowedKeys.contains(key.stringValue) {
        throw WireError.invalidControlMessage
      }
      let c = try decoder.container(keyedBy: CodingKeys.self)
      guard c.contains(.locL), c.contains(.locR) else {
        throw WireError.invalidControlMessage
      }
      self.locL = try MotionWireV3.decodeStrictAnchor(from: c, forKey: .locL)
      self.locR = try MotionWireV3.decodeStrictAnchor(from: c, forKey: .locR)
      if c.contains(.locCenter) {
        self.locCenter = try MotionWireV3.decodeStrictAnchor(from: c, forKey: .locCenter)
        self.includeNullCenter = self.locCenter == nil
      } else {
        self.locCenter = nil
        self.includeNullCenter = false
      }
      if c.contains(.locTop) {
        self.locTop = try MotionWireV3.decodeStrictAnchor(from: c, forKey: .locTop)
        self.includeNullTop = self.locTop == nil
      } else {
        self.locTop = nil
        self.includeNullTop = false
      }
    }

    public func encode(to encoder: Encoder) throws {
      var c = encoder.container(keyedBy: CodingKeys.self)
      try MotionWireV3.encodeAnchor(locL, to: &c, forKey: .locL, encodeNil: true)
      try MotionWireV3.encodeAnchor(locR, to: &c, forKey: .locR, encodeNil: true)
      try MotionWireV3.encodeAnchor(locCenter, to: &c, forKey: .locCenter, encodeNil: includeNullCenter)
      try MotionWireV3.encodeAnchor(locTop, to: &c, forKey: .locTop, encodeNil: includeNullTop)
    }
  }

  public struct StartMessage: Equatable, Sendable, Codable {
    public var schemaID: String
    public var streamID: UUID
    public var metadataRevision: UInt32
    public var rigID: String
    public var rigHash: String
    public var fps: Int
    public var t0Us: UInt64

    public init(
      streamID: UUID,
      metadataRevision: UInt32 = 0,
      t0Us: UInt64,
      schemaID: String = MotionWireV3.schemaID,
      rigID: String = MotionWireV3.rigID,
      rigHash: String = MotionWireV3.rigHash,
      fps: Int = MotionWireV3.fps
    ) {
      self.schemaID = schemaID
      self.streamID = streamID
      self.metadataRevision = metadataRevision
      self.rigID = rigID
      self.rigHash = rigHash
      self.fps = fps
      self.t0Us = t0Us
    }

    private enum CodingKeys: String, CodingKey {
      case type
      case schemaID = "schema_id"
      case streamID = "stream_id"
      case metadataRevision = "metadata_revision"
      case rigID = "rig_id"
      case rigHash = "rig_hash"
      case fps
      case t0Us = "t0_us"
    }

    private static let allowedKeys: Set<String> = [
      "type", "schema_id", "stream_id", "metadata_revision", "rig_id", "rig_hash", "fps", "t0_us",
    ]

    public init(from decoder: Decoder) throws {
      let raw = try decoder.container(keyedBy: DynamicKey.self)
      for key in raw.allKeys where !Self.allowedKeys.contains(key.stringValue) {
        throw WireError.invalidControlMessage
      }
      let c = try decoder.container(keyedBy: CodingKeys.self)
      let type = try c.decode(String.self, forKey: .type)
      let schema = try c.decode(String.self, forKey: .schemaID)
      let rigID = try c.decode(String.self, forKey: .rigID)
      let rigHash = try c.decode(String.self, forKey: .rigHash)
      guard type == "start", schema == MotionWireV3.schemaID,
            rigID == MotionWireV3.rigID, rigHash == MotionWireV3.rigHash
      else { throw WireError.invalidControlMessage }
      let streamID = try MotionWireV3.decodeLowercaseUUID(from: c, forKey: .streamID)
      let rev = try MotionWireV3.decodeStrictUInt64(from: c, forKey: .metadataRevision, max: UInt64(UInt32.max))
      let fpsVal = try MotionWireV3.decodeStrictUInt64(from: c, forKey: .fps, max: UInt64(MotionWireV3.fps))
      guard fpsVal == UInt64(MotionWireV3.fps) else { throw WireError.invalidControlMessage }
      let t0 = try MotionWireV3.decodeStrictUInt64(from: c, forKey: .t0Us, max: (UInt64(1) << 53) - 1)
      self.schemaID = schema
      self.streamID = streamID
      self.metadataRevision = UInt32(rev)
      self.rigID = rigID
      self.rigHash = rigHash
      self.fps = Int(fpsVal)
      self.t0Us = t0
    }

    public func encode(to encoder: Encoder) throws {
      guard schemaID == MotionWireV3.schemaID, rigID == MotionWireV3.rigID,
            rigHash == MotionWireV3.rigHash, fps == MotionWireV3.fps,
            t0Us <= (UInt64(1) << 53) - 1
      else { throw WireError.invalidControlMessage }
      var c = encoder.container(keyedBy: CodingKeys.self)
      try c.encode("start", forKey: .type)
      try c.encode(schemaID, forKey: .schemaID)
      try c.encode(streamID.uuidString.lowercased(), forKey: .streamID)
      try c.encode(metadataRevision, forKey: .metadataRevision)
      try c.encode(rigID, forKey: .rigID)
      try c.encode(rigHash, forKey: .rigHash)
      try c.encode(fps, forKey: .fps)
      try c.encode(t0Us, forKey: .t0Us)
    }
  }

  public struct LociMessage: Equatable, Sendable, Codable {
    public var schemaID: String
    public var streamID: UUID
    public var metadataRevision: UInt32
    public var anchors: LociAnchors
    public var sourceSpanIDs: [String]

    public init(
      streamID: UUID,
      metadataRevision: UInt32,
      anchors: LociAnchors,
      sourceSpanIDs: [String] = [],
      schemaID: String = MotionWireV3.schemaID
    ) {
      self.schemaID = schemaID
      self.streamID = streamID
      self.metadataRevision = metadataRevision
      self.anchors = anchors
      self.sourceSpanIDs = sourceSpanIDs
    }

    private enum CodingKeys: String, CodingKey {
      case type
      case schemaID = "schema_id"
      case streamID = "stream_id"
      case metadataRevision = "metadata_revision"
      case anchors
      case sourceSpanIDs = "source_span_ids"
    }

    private static let allowedKeys: Set<String> = [
      "type", "schema_id", "stream_id", "metadata_revision", "anchors", "source_span_ids",
    ]

    public init(from decoder: Decoder) throws {
      let raw = try decoder.container(keyedBy: DynamicKey.self)
      for key in raw.allKeys where !Self.allowedKeys.contains(key.stringValue) {
        throw WireError.invalidControlMessage
      }
      let c = try decoder.container(keyedBy: CodingKeys.self)
      let type = try c.decode(String.self, forKey: .type)
      let schema = try c.decode(String.self, forKey: .schemaID)
      guard type == "loci", schema == MotionWireV3.schemaID else {
        throw WireError.invalidControlMessage
      }
      let streamID = try MotionWireV3.decodeLowercaseUUID(from: c, forKey: .streamID)
      let rev = try MotionWireV3.decodeStrictUInt64(from: c, forKey: .metadataRevision, max: UInt64(UInt32.max))
      let anchors = try c.decode(LociAnchors.self, forKey: .anchors)
      let spans = try c.decode([String].self, forKey: .sourceSpanIDs)
      guard spans.allSatisfy({ !$0.isEmpty }) else { throw WireError.invalidControlMessage }
      self.schemaID = schema
      self.streamID = streamID
      self.metadataRevision = UInt32(rev)
      self.anchors = anchors
      self.sourceSpanIDs = spans
    }

    public func encode(to encoder: Encoder) throws {
      guard schemaID == MotionWireV3.schemaID, sourceSpanIDs.allSatisfy({ !$0.isEmpty }) else {
        throw WireError.invalidControlMessage
      }
      var c = encoder.container(keyedBy: CodingKeys.self)
      try c.encode("loci", forKey: .type)
      try c.encode(schemaID, forKey: .schemaID)
      try c.encode(streamID.uuidString.lowercased(), forKey: .streamID)
      try c.encode(metadataRevision, forKey: .metadataRevision)
      try c.encode(anchors, forKey: .anchors)
      try c.encode(sourceSpanIDs, forKey: .sourceSpanIDs)
    }
  }

  public struct ProvenanceMessage: Equatable, Sendable, Codable {
    public enum StreamKind: String, Codable, Sendable {
      case captureGoldMultiview = "capture_gold_multiview"
      case captureBroadcastLift = "capture_broadcast_lift"
      case capturePhone2D = "capture_phone_2d"
      case generatedRender = "generated_render"
      case diagnosticSample = "diagnostic_sample"
    }

    public enum EyeSource: String, Codable, Sendable {
      case nativeARKit = "native_arkit"
      case derivedListing = "derived_listing"
      case unobserved
    }

    public enum JawEncoding: String, Codable, Sendable {
      case measuredRotation = "measured_rotation"
      case scalarDerived = "scalar_derived"
    }

    public enum ThumbIndexRelation: String, Codable, Sendable {
      case unknown, contact
      case observedSeparation = "observed_separation"
    }

    public static let schema = "opendeaf.provenance.v1"
    private let type: String
    public let schemaID: String
    public let streamID: UUID
    public let metadataRevision: UInt32
    public let streamKind: StreamKind
    public let sampleFallback: Bool
    public let rootAxisSupport: [Bool]
    public let perEyeSource: [EyeSource]
    public let forearmTwistOwner: [ForearmTwistOwner]
    public let sourceJawEncoding: JawEncoding
    public let sourceJawGainRad: Float
    public let calibrationVersion: String
    public let controlsApplied: [String]
    public let pinchIntentActive: [Bool]
    public let thumbIndexRelation: [ThumbIndexRelation]
    public let sourceID: String?
    public let lineage: String?
    public let measurementSupport: SourceMeasurement?

    public enum SourceMeasurement: String, Codable, Sendable {
      case measured, derived, generated, unknown
    }

    public init(
      streamID: UUID,
      metadataRevision: UInt32 = 0,
      streamKind: StreamKind = .generatedRender,
      sampleFallback: Bool = false,
      rootAxisSupport: [Bool] = [true, true, true],
      perEyeSource: [EyeSource] = [.derivedListing, .derivedListing],
      forearmTwistOwner: [ForearmTwistOwner] = [.renderer, .renderer],
      sourceJawEncoding: JawEncoding = .scalarDerived,
      sourceJawGainRad: Float = 0.25,
      calibrationVersion: String = "openDeaf-rig-v2.0",
      controlsApplied: [String] = [],
      pinchIntentActive: [Bool] = [false, false],
      thumbIndexRelation: [ThumbIndexRelation] = [.unknown, .unknown],
      sourceID: String? = nil,
      lineage: String? = nil,
      measurementSupport: SourceMeasurement? = .generated
    ) {
      self.type = "provenance"
      self.schemaID = Self.schema
      self.streamID = streamID
      self.metadataRevision = metadataRevision
      self.streamKind = streamKind
      self.sampleFallback = sampleFallback
      self.rootAxisSupport = rootAxisSupport.count == 3 ? rootAxisSupport : [true, true, true]
      self.perEyeSource = perEyeSource.count == 2 ? perEyeSource : [.derivedListing, .derivedListing]
      self.forearmTwistOwner = forearmTwistOwner.count == 2 ? forearmTwistOwner : [.renderer, .renderer]
      self.sourceJawEncoding = sourceJawEncoding
      self.sourceJawGainRad = sourceJawGainRad.isFinite && sourceJawGainRad >= 0 ? sourceJawGainRad : 0.25
      self.calibrationVersion = calibrationVersion.isEmpty ? "openDeaf-rig-v2.0" : calibrationVersion
      self.controlsApplied = controlsApplied.filter { !$0.isEmpty }
      self.pinchIntentActive = pinchIntentActive.count == 2 ? pinchIntentActive : [false, false]
      self.thumbIndexRelation = thumbIndexRelation.count == 2 ? thumbIndexRelation : [.unknown, .unknown]
      self.sourceID = sourceID?.isEmpty == true ? nil : sourceID
      self.lineage = lineage?.isEmpty == true ? nil : lineage
      self.measurementSupport = measurementSupport
    }

    private enum CodingKeys: String, CodingKey, CaseIterable {
      case type
      case schemaID = "schema_id"
      case streamID = "stream_id"
      case metadataRevision = "metadata_revision"
      case streamKind = "stream_kind"
      case sampleFallback = "sample_fallback"
      case rootAxisSupport = "root_axis_support"
      case perEyeSource = "per_eye_source"
      case forearmTwistOwner = "forearm_twist_owner"
      case sourceJawEncoding = "source_jaw_encoding"
      case sourceJawGainRad = "source_jaw_gain_rad"
      case calibrationVersion = "calibration_version"
      case controlsApplied = "controls_applied"
      case pinchIntentActive = "pinch_intent_active"
      case thumbIndexRelation = "thumb_index_relation"
      case sourceID = "source_id"
      case lineage
      case measurementSupport = "measurement_support"
    }

    public init(from decoder: Decoder) throws {
      let raw = try decoder.container(keyedBy: DynamicKey.self)
      let keys = Set(CodingKeys.allCases.map(\.rawValue))
      guard raw.allKeys.allSatisfy({ keys.contains($0.stringValue) }) else { throw WireError.invalidControlMessage }
      let c = try decoder.container(keyedBy: CodingKeys.self)
      type = try c.decode(String.self, forKey: .type)
      schemaID = try c.decode(String.self, forKey: .schemaID)
      streamID = try decodeLowercaseUUID(from: c, forKey: .streamID)
      metadataRevision = UInt32(try decodeStrictUInt64(from: c, forKey: .metadataRevision, max: UInt64(UInt32.max)))
      streamKind = try c.decode(StreamKind.self, forKey: .streamKind)
      sampleFallback = try c.decode(Bool.self, forKey: .sampleFallback)
      rootAxisSupport = try c.decode([Bool].self, forKey: .rootAxisSupport)
      perEyeSource = try c.decode([EyeSource].self, forKey: .perEyeSource)
      forearmTwistOwner = try c.decode([ForearmTwistOwner].self, forKey: .forearmTwistOwner)
      sourceJawEncoding = try c.decode(JawEncoding.self, forKey: .sourceJawEncoding)
      sourceJawGainRad = try c.decode(Float.self, forKey: .sourceJawGainRad)
      calibrationVersion = try c.decode(String.self, forKey: .calibrationVersion)
      controlsApplied = try c.decode([String].self, forKey: .controlsApplied)
      pinchIntentActive = try c.decode([Bool].self, forKey: .pinchIntentActive)
      thumbIndexRelation = try c.decode([ThumbIndexRelation].self, forKey: .thumbIndexRelation)
      sourceID = try c.decodeIfPresent(String.self, forKey: .sourceID)
      lineage = try c.decodeIfPresent(String.self, forKey: .lineage)
      measurementSupport = try c.decodeIfPresent(SourceMeasurement.self, forKey: .measurementSupport)
      guard type == "provenance", schemaID == Self.schema,
        sourceJawGainRad.isFinite, sourceJawGainRad >= 0, !calibrationVersion.isEmpty,
        sourceID?.isEmpty != true, lineage?.isEmpty != true, controlsApplied.allSatisfy({ !$0.isEmpty }),
        rootAxisSupport.count == 3, perEyeSource.count == 2, forearmTwistOwner.count == 2,
        pinchIntentActive.count == 2, thumbIndexRelation.count == 2
      else { throw WireError.invalidControlMessage }
    }

    public func encode(to encoder: Encoder) throws {
      var c = encoder.container(keyedBy: CodingKeys.self)
      try c.encode(type, forKey: .type)
      try c.encode(schemaID, forKey: .schemaID)
      try c.encode(streamID.uuidString.lowercased(), forKey: .streamID)
      try c.encode(metadataRevision, forKey: .metadataRevision)
      try c.encode(streamKind, forKey: .streamKind)
      try c.encode(sampleFallback, forKey: .sampleFallback)
      try c.encode(rootAxisSupport, forKey: .rootAxisSupport)
      try c.encode(perEyeSource, forKey: .perEyeSource)
      try c.encode(forearmTwistOwner, forKey: .forearmTwistOwner)
      try c.encode(sourceJawEncoding, forKey: .sourceJawEncoding)
      try c.encode(sourceJawGainRad, forKey: .sourceJawGainRad)
      try c.encode(calibrationVersion, forKey: .calibrationVersion)
      try c.encode(controlsApplied, forKey: .controlsApplied)
      try c.encode(pinchIntentActive, forKey: .pinchIntentActive)
      try c.encode(thumbIndexRelation, forKey: .thumbIndexRelation)
      try c.encodeIfPresent(sourceID, forKey: .sourceID)
      try c.encodeIfPresent(lineage, forKey: .lineage)
      try c.encodeIfPresent(measurementSupport, forKey: .measurementSupport)
    }

    func allowsPinch(side: Int, boneMask: UInt64, destinationCalibration: String?) -> Bool {
      guard (0..<2).contains(side), destinationCalibration == "legacy_valid_v1",
        pinchIntentActive[side], thumbIndexRelation[side] != .observedSeparation
      else { return false }
      let fingerStart = side == 0 ? 25 : 40
      let wrist = side == 0 ? 9 : 13
      return (boneMask >> fingerStart) & 0x3f == 0x3f && observed(boneMask, wrist)
    }
  }

  public enum ControlMessage: Equatable, Sendable, Codable {
    case start(StartMessage)
    case loci(LociMessage)
    case provenance(ProvenanceMessage)

    private enum DiscriminatorKeys: String, CodingKey { case type }

    public init(from decoder: Decoder) throws {
      let c = try decoder.container(keyedBy: DiscriminatorKeys.self)
      let type = try c.decode(String.self, forKey: .type)
      switch type {
      case "start": self = .start(try StartMessage(from: decoder))
      case "loci": self = .loci(try LociMessage(from: decoder))
      case "provenance": self = .provenance(try ProvenanceMessage(from: decoder))
      default: throw WireError.invalidControlMessage
      }
    }

    public func encode(to encoder: Encoder) throws {
      switch self {
      case .start(let m): try m.encode(to: encoder)
      case .loci(let m): try m.encode(to: encoder)
      case .provenance(let m): try m.encode(to: encoder)
      }
    }
  }

  public static func decodeControlMessage(_ data: Data) throws -> ControlMessage {
    do {
      return try JSONDecoder().decode(ControlMessage.self, from: data)
    } catch let err as WireError {
      throw err
    } catch {
      throw WireError.invalidControlMessage
    }
  }

  public static func encodeControlMessage(_ message: ControlMessage) throws -> Data {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    do {
      return try encoder.encode(message)
    } catch let err as WireError {
      throw err
    } catch {
      throw WireError.invalidControlMessage
    }
  }
}

/// The producer and renderer use this ledger on the main actor. Only the requested playback
/// window is decoded to pose arrays. Frame bytes stay in the same allocation for the stream.
@MainActor
public final class MotionStreamLedger {
  public nonisolated static let maxFrames = 9_000

  public enum LedgerError: Error, Equatable {
    case wrongStream, outOfBounds, unknownRevision, metadataConflict, replayConflict, finalConflict
  }

  public let start: MotionWireV3.StartMessage
  public let capacity: Int
  public private(set) var finalEnd: Int?
  public private(set) var contiguousCount = 0
  public private(set) var provenance = [UInt32: MotionWireV3.ProvenanceMessage]()
  public private(set) var loci = [UInt32: MotionWireV3.LociMessage]()
  private var slab: Data
  private var revisions: [UInt32]
  private var occupied: [UInt64]
  private var fingerprints: Data
  private var evictedBefore = 0
  private var highestEnd = 0
  private var latestMetadataRevision: UInt32
  private var usedRevisions = Set<UInt32>()
  private let requiresProvenance: Bool

  public var isComplete: Bool { finalEnd == contiguousCount }

  public init(start: MotionWireV3.StartMessage, maxFrames: Int = MotionStreamLedger.maxFrames,
              requiresProvenance: Bool = false) throws {
    guard (1...Self.maxFrames).contains(maxFrames) else { throw LedgerError.outOfBounds }
    self.start = start
    latestMetadataRevision = start.metadataRevision
    capacity = maxFrames
    self.requiresProvenance = requiresProvenance
    slab = Data(count: maxFrames * MotionWireV3.frameSize)
    revisions = .init(repeating: 0, count: maxFrames)
    occupied = .init(repeating: 0, count: (maxFrames + 63) / 64)
    fingerprints = Data(count: maxFrames * SHA256.Digest.byteCount)
  }

  public func register(_ snapshot: MotionWireV3.ProvenanceMessage) throws {
    try register(snapshot, streamID: snapshot.streamID, revision: snapshot.metadataRevision, in: &provenance)
  }

  public func register(_ snapshot: MotionWireV3.LociMessage) throws {
    try register(snapshot, streamID: snapshot.streamID, revision: snapshot.metadataRevision, in: &loci)
  }

  private func register<T: Equatable>(_ snapshot: T, streamID: UUID, revision: UInt32,
                                      in snapshots: inout [UInt32: T]) throws {
    guard streamID == start.streamID else { throw LedgerError.wrongStream }
    if let previous = snapshots[revision] {
      guard previous == snapshot else { throw LedgerError.metadataConflict }
      return
    }
    guard revision >= latestMetadataRevision, !usedRevisions.contains(revision), snapshots.count <= capacity
    else { throw LedgerError.metadataConflict }
    snapshots[revision] = snapshot
    latestMetadataRevision = revision
  }

  private func contains(_ index: Int) -> Bool {
    occupied[index >> 6] & (UInt64(1) << (index & 63)) != 0
  }

  public func commit(_ packet: MotionWireV3.RawChunk) throws {
    guard packet.streamID == start.streamID else { throw LedgerError.wrongStream }
    let first = Int(packet.firstFrameIndex)
    let end = first + packet.frameCount
    guard end <= capacity, packet.frameCount > 0 || packet.final else { throw LedgerError.outOfBounds }
    let revision = packet.metadataRevision
    guard provenance[revision] != nil || (!requiresProvenance &&
        (loci[revision] != nil || revision == start.metadataRevision)) else { throw LedgerError.unknownRevision }
    if let finalEnd, end > finalEnd || (packet.final && end != finalEnd) { throw LedgerError.finalConflict }
    if packet.final, end < highestEnd { throw LedgerError.finalConflict }

    let stride = MotionWireV3.frameSize
    try packet.bytes.withUnsafeBytes { (incoming: UnsafeRawBufferPointer) in
      try slab.withUnsafeBytes { (resident: UnsafeRawBufferPointer) in
        try fingerprints.withUnsafeBytes { (digests: UnsafeRawBufferPointer) in
          for index in first..<end {
            let offset = MotionWireV3.headerSize + (index - first) * stride
            let raw = UnsafeRawBufferPointer(rebasing: incoming[offset..<(offset + stride)])
            if contains(index) {
              guard revisions[index] == revision else { throw LedgerError.replayConflict }
              let equal = index < evictedBefore
                ? Self.digest(raw).withUnsafeBytes { $0.elementsEqual(Self.fingerprint(digests, index: index)) }
                : raw.elementsEqual(resident[(index * stride)..<((index + 1) * stride)])
              guard equal else { throw LedgerError.replayConflict }
            } else {
              var output: MotionWireV3.Frame?
              try MotionWireV3.validateFrame(raw, 0, output: &output)
            }
          }
        }
      }

      slab.withUnsafeMutableBytes { (resident: UnsafeMutableRawBufferPointer) in
        for index in first..<end where !contains(index) {
          let offset = MotionWireV3.headerSize + (index - first) * stride
          let target = index * stride
          UnsafeMutableRawBufferPointer(rebasing: resident[target..<(target + stride)])
            .copyMemory(from: UnsafeRawBufferPointer(rebasing: incoming[offset..<(offset + stride)]))
          revisions[index] = revision
          occupied[index >> 6] |= UInt64(1) << (index & 63)
        }
      }
    }

    usedRevisions.insert(revision)
    if packet.frameCount > 0 { highestEnd = max(highestEnd, end) }
    if packet.final { finalEnd = end }
    while contiguousCount < highestEnd && contains(contiguousCount) { contiguousCount += 1 }
  }

  public func revision(at index: Int) -> UInt32? {
    guard (0..<capacity).contains(index), contains(index) else { return nil }
    return revisions[index]
  }

  public func frame(at index: Int) -> MotionWireV3.Frame? {
    guard index >= evictedBefore, revision(at: index) != nil else { return nil }
    return try? slab.withUnsafeBytes { try MotionWireV3.readFrame($0, index * MotionWireV3.frameSize) }
  }

  public func evict(before index: Int) {
    let end = min(index, contiguousCount)
    guard end > evictedBefore else { return }
    let stride = MotionWireV3.frameSize
    slab.withUnsafeMutableBytes { (frames: UnsafeMutableRawBufferPointer) in
      fingerprints.withUnsafeMutableBytes { (digests: UnsafeMutableRawBufferPointer) in
        for index in evictedBefore..<end {
          let offset = index * stride
          let frame = UnsafeMutableRawBufferPointer(rebasing: frames[offset..<(offset + stride)])
          let digest = Self.digest(UnsafeRawBufferPointer(frame))
          let fingerprintOffset = index * SHA256.Digest.byteCount
          digest.withUnsafeBytes {
            UnsafeMutableRawBufferPointer(rebasing: digests[fingerprintOffset..<(fingerprintOffset + $0.count)])
              .copyMemory(from: $0)
          }
          frame.initializeMemory(as: UInt8.self, repeating: 0)
        }
      }
    }
    evictedBefore = end
  }

  private static func digest(_ bytes: UnsafeRawBufferPointer) -> SHA256.Digest {
    var hasher = SHA256()
    hasher.update(bufferPointer: bytes)
    return hasher.finalize()
  }

  private static func fingerprint(_ digests: UnsafeRawBufferPointer, index: Int) -> UnsafeRawBufferPointer {
    let offset = index * SHA256.Digest.byteCount
    return UnsafeRawBufferPointer(rebasing: digests[offset..<(offset + SHA256.Digest.byteCount)])
  }

  var slabAddress: UInt { slab.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) } }
}
