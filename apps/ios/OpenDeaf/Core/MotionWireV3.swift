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

  private static func readFrame(_ data: UnsafeRawBufferPointer, _ start: Int) throws -> Frame {
    let boneMask = integer(UInt64.self, data, start + 784)
    let faceMask = integer(UInt64.self, data, start + 792)
    try checkMasks(boneMask, faceMask)
    guard data[(start + 778)..<(start + 784)].allSatisfy({ $0 == 0 }) else { throw WireError.nonzeroPadding }
    var root = SIMD3<Float>.zero
    for i in 0..<3 {
      root[i] = Float(bitPattern: integer(UInt32.self, data, start + i * 4))
      guard root[i].isFinite else { throw WireError.invalidRoot }
    }
    var rotations = [Rotation6D]()
    rotations.reserveCapacity(boneCount)
    for i in 0..<boneCount {
      let offset = start + 12 + 12 * i
      let rot = readRotation(data, offset)
      if observed(boneMask, i) {
        _ = try rot.matrix()
      } else {
        for k in 0..<6 {
          let expected: UInt16 = (k == 0 || k == 4) ? 0x3c00 : 0
          guard integer(UInt16.self, data, offset + 2*k) == expected else { throw WireError.invalidMaskedValue }
        }
      }
      rotations.append(rot)
    }
    let face = try (0..<faceCount).map { i -> Double in
      let bits = integer(UInt16.self, data, start + 672 + 2*i)
      let v = Double(Float16(bitPattern: bits))
      guard (0...1).contains(v) else { throw WireError.invalidFace }
      guard observed(faceMask, i) || bits == 0 else { throw WireError.invalidMaskedValue }
      return v
    }
    return .init(root: root, rotations: rotations, face: face,
                 contactWord: integer(UInt16.self, data, start + 776), boneMask: boneMask, faceMask: faceMask)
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

  public static func decodeChunk(_ bytes: Data) throws -> Chunk {
    guard bytes.count >= headerSize else { throw WireError.invalidSize }
    return try bytes.withUnsafeBytes { (data: UnsafeRawBufferPointer) in
      let flags = integer(UInt16.self, data, 6)
      guard data[0..<4].elementsEqual("OD3M".utf8), integer(UInt16.self, data, 4) == 3, flags <= 1,
            integer(UInt16.self, data, 30) == UInt16(frameSize), integer(UInt32.self, data, 36) == 0
      else { throw WireError.invalidHeader }
      let count = Int(integer(UInt16.self, data, 28))
      let first = integer(UInt32.self, data, 24)
      try checkRange(first, count)
      guard bytes.count == headerSize + count * frameSize else { throw WireError.invalidSize }
      let id = UUID(uuid: data.loadUnaligned(fromByteOffset: 8, as: uuid_t.self))
      let frames = try (0..<count).map { try readFrame(data, headerSize + $0 * frameSize) }
      return Chunk(streamID: id, firstFrameIndex: first, metadataRevision: integer(UInt32.self, data, 32),
                   final: flags == 1, frames: frames)
    }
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

  /// Exact 50/50 forearm pronation/supination twist distribution along canonical longitudinal axis X.
  /// Preserves global hand orientation (`lower' * hand' == lower * hand`) and wrist/tip positions.
  public static func splitForearmTwist(
    lower: simd_quatf, hand: simd_quatf, alpha: Float = 0.5
  ) -> (lower: simd_quatf, hand: simd_quatf) {
    var qh = simd_normalize(hand)
    if qh.real < 0 { qh = -qh }
    let r = hypot(qh.imag.x, qh.real)
    guard r > 1e-6 else { return (simd_normalize(lower), qh) }
    let phi = 2.0 * atan2(qh.imag.x, qh.real)
    let halfAngle = 0.5 * alpha * phi
    let qHalf = simd_quatf(ix: sin(halfAngle), iy: 0, iz: 0, r: cos(halfAngle))
    return (
      simd_normalize(lower * qHalf),
      simd_normalize(qHalf.inverse * qh)
    )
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

  /// Clamps eyeball delta rotations to physiological `±25°` yaw, `±18°` pitch, `0°` roll.
  public static func clampEyeDelta(_ q: simd_quatf) -> simd_quatf {
    let nq = simd_length_squared(q.vector) > 1e-8 ? simd_normalize(q) : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let m = simd_float3x3(nq)
    let sinPitch = min(1, max(-1, -m.columns.2.y))
    let rawPitch = asin(sinPitch)
    let cosPitch = cos(rawPitch)
    let rawYaw = abs(cosPitch) > 1e-4 ? atan2(m.columns.2.x, m.columns.2.z) : atan2(-m.columns.0.z, m.columns.0.x)
    let deg: Float = .pi / 180
    let pitch = min(18 * deg, max(-18 * deg, rawPitch))
    let yaw = min(25 * deg, max(-25 * deg, rawYaw))
    let qYaw = simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0))
    let qPitch = simd_quatf(angle: pitch, axis: SIMD3<Float>(1, 0, 0))
    return simd_normalize(qYaw * qPitch)
  }

  /// Projects canonical `jaw` delta quaternion `D[24]` into ARKit expression fallback weights
  /// when the loaded VRM lacks a humanoid `jaw` bone (such as `OpenDeafHuman.vrm`).
  public static func jawFallbackWeights(from jawDelta: simd_quatf) -> (
    jawOpen: Float, jawLeft: Float, jawRight: Float
  ) {
    let nq = simd_length_squared(jawDelta.vector) > 1e-8
      ? simd_normalize(jawDelta)
      : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let m = simd_float3x3(nq)
    let sinPitch = min(1, max(-1, -m.columns.2.y))
    let thetaX = asin(sinPitch)
    let cosPitch = cos(thetaX)
    let thetaY = abs(cosPitch) > 1e-4 ? atan2(m.columns.2.x, m.columns.2.z) : atan2(-m.columns.0.z, m.columns.0.x)
    return (
      jawOpen: min(1, max(0, thetaX / 0.4887)),
      jawLeft: min(1, max(0, thetaY / 0.2094)),
      jawRight: min(1, max(0, -thetaY / 0.2094))
    )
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
  /// `40..54` right) from 21 stage-space hand keypoints and the posed palm delta `handDelta`.
  /// Enforces 1-DOF PIP/DIP flexion hinges, clamped MCP splay, and anatomical thumb ROM so noisy
  /// 2D DWPose neural hand predictions can never corkscrew, hyperextend, or fly apart.
  public static func extractAnatomicalFingerDeltas(
    points pts: [SIMD3<Float>], isLeft: Bool, handDelta: simd_quatf
  ) -> [Int: simd_quatf] {
    guard pts.count == 21 else { return [:] }
    let invHand = simd_length_squared(handDelta.vector) > 1e-8
      ? simd_normalize(handDelta).inverse
      : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let s: Float = isLeft ? 1 : -1
    let baseWire = isLeft ? 25 : 40
    var out = [Int: simd_quatf]()
    out.reserveCapacity(15)

    func segDir(_ a: Int, _ b: Int, fallback: SIMD3<Float>) -> SIMD3<Float> {
      let raw = pts[b] - pts[a]
      let len = simd_length(raw)
      guard len.isFinite, len > 1e-5 else { return fallback }
      let v = invHand.act(raw / len)
      return simd_length_squared(v) > 1e-8 ? simd_normalize(v) : fallback
    }

    let fanBias: [Float] = [0.06, 0.01, -0.04, -0.09]
    for fi in 1...4 {
      let b0 = 1 + fi * 4
      let defaultDir = SIMD3<Float>(s, 0, 0)
      let u0 = segDir(b0, b0 + 1, fallback: defaultDir)
      let u1 = segDir(b0 + 1, b0 + 2, fallback: u0)
      let u2 = segDir(b0 + 2, b0 + 3, fallback: u1)

      let rawSplay = atan2(u0.z, max(0.30, s * u0.x))
      let mcpAbd = min(0.24, max(-0.24, rawSplay * 0.45 + fanBias[fi - 1] * 0.55))

      let flex3D = atan2(-u0.y, max(0.08, hypot(s * u0.x, u0.z)))
      let forwardProj = min(1, max(-1, s * u0.x))
      let rawCurlFromShorten: Float =
        abs(u0.y) < 0.18 && forwardProj < 0.88 ? min(0.95, acos(forwardProj) * 0.65) : 0
      let mcpFlex = min(1.30, max(-0.10, max(flex3D, rawCurlFromShorten)))

      let dMCP = canonicalFingerDelta(isLeft: isLeft, isThumb: false, flex: mcpFlex, abd: mcpAbd)
      let u1Rel = dMCP.inverse.act(u1)
      let flexPip3D = atan2(-u1Rel.y, max(0.08, s * u1Rel.x))
      let bend01 = acos(min(1, max(-1, simd_dot(u0, u1))))
      let pipFlex: Float = flexPip3D > 0.08 ? min(1.65, flexPip3D) : min(1.25, bend01 * 0.60)
      let clampedPip = max(0, pipFlex)
      let dPIP = canonicalFingerDelta(isLeft: isLeft, isThumb: false, flex: clampedPip)

      let bend12 = acos(min(1, max(-1, simd_dot(u1, u2))))
      let dipFlex = min(1.15, max(0, 0.65 * clampedPip + 0.20 * min(1.1, bend12)))
      let dDIP = canonicalFingerDelta(isLeft: isLeft, isThumb: false, flex: dipFlex)

      let wireBase = baseWire + 3 + (fi - 1) * 3
      out[wireBase + 0] = dMCP
      out[wireBase + 1] = dPIP
      out[wireBase + 2] = dDIP
    }

    let dTh = SIMD3<Float>(0.8 * s, 0, 0.6)
    let efTh = simd_cross(dTh, SIMD3<Float>(0, -1, 0))
    let ut0 = segDir(1, 2, fallback: dTh)
    let ut1 = segDir(2, 3, fallback: ut0)
    let ut2 = segDir(3, 4, fallback: ut1)

    let cLong = simd_dot(ut0, dTh)
    let cPalm = -ut0.y
    let cLat = simd_dot(ut0, efTh)
    let thFlex = min(0.75, max(-0.15, atan2(cPalm, max(0.20, cLong))))
    let thAbd = min(0.45, max(-0.30, atan2(-s * cLat, max(0.25, cLong)) * 0.55))
    let thOpp = min(0.85, max(-0.10, max(0, thFlex) * 0.70))
    let bendT1 = acos(min(1, max(-1, simd_dot(ut0, ut1))))
    let bendT2 = acos(min(1, max(-1, simd_dot(ut1, ut2))))
    let thMCP = min(0.85, max(0, bendT1 * 0.55))
    let thIP = min(0.95, max(0, bendT2 * 0.50))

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

  public enum ControlMessage: Equatable, Sendable, Codable {
    case start(StartMessage)
    case loci(LociMessage)

    private enum DiscriminatorKeys: String, CodingKey { case type }

    public init(from decoder: Decoder) throws {
      let c = try decoder.container(keyedBy: DiscriminatorKeys.self)
      let type = try c.decode(String.self, forKey: .type)
      switch type {
      case "start": self = .start(try StartMessage(from: decoder))
      case "loci": self = .loci(try LociMessage(from: decoder))
      default: throw WireError.invalidControlMessage
      }
    }

    public func encode(to encoder: Encoder) throws {
      switch self {
      case .start(let m): try m.encode(to: encoder)
      case .loci(let m): try m.encode(to: encoder)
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
