import CoreML
import Foundation
import simd

// MARK: - Safetensors Latent Stats Reader (`latent_stats.safetensors`)

/// Pure-Swift reader for `latent_stats.safetensors` (`latent_mean` & `latent_std`, 112 × Float32).
public struct OfflineLatentStats: Equatable, Sendable {
  public static let expectedLatentDim = 112

  public let latentMean: [Float]
  public let latentStd: [Float]

  public init(latentMean: [Float], latentStd: [Float]) {
    self.latentMean = latentMean
    self.latentStd = latentStd
  }

  public static var identity: OfflineLatentStats {
    OfflineLatentStats(
      latentMean: [Float](repeating: 0, count: expectedLatentDim),
      latentStd: [Float](repeating: 1, count: expectedLatentDim)
    )
  }

  public var isValid: Bool {
    latentMean.count == Self.expectedLatentDim
      && latentStd.count == Self.expectedLatentDim
      && latentMean.allSatisfy(\.isFinite)
      && latentStd.allSatisfy({ $0.isFinite && $0 > 0 })
  }

  public enum ParseError: LocalizedError, Equatable, Sendable {
    case truncatedFile
    case invalidHeaderJSON
    case missingTensor(String)
    case unsupportedDType(String)
    case invalidByteRange(String)
    case nonFiniteValues(String)

    public var errorDescription: String? {
      switch self {
      case .truncatedFile: return "latent_stats.safetensors is truncated"
      case .invalidHeaderJSON: return "latent_stats.safetensors header is not valid JSON"
      case .missingTensor(let name): return "Missing tensor '\(name)' in latent_stats.safetensors"
      case .unsupportedDType(let dtype): return "Unsupported safetensors dtype '\(dtype)' (expected F32)"
      case .invalidByteRange(let name): return "Invalid byte range for tensor '\(name)'"
      case .nonFiniteValues(let name): return "Non-finite values in tensor '\(name)'"
      }
    }
  }

  public static func load(from url: URL) throws -> OfflineLatentStats {
    let data = try Data(contentsOf: url)
    return try parse(data: data)
  }

  public static func parse(data: Data) throws -> OfflineLatentStats {
    guard data.count >= 8 else { throw ParseError.truncatedFile }
    let headerLen: UInt64 = data.withUnsafeBytes { raw in
      UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self))
    }
    let headerEnd = 8 + Int(headerLen)
    guard headerLen > 0, headerEnd <= data.count else { throw ParseError.truncatedFile }

    let headerData = data.subdata(in: 8..<headerEnd)
    guard let headerObj = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
      throw ParseError.invalidHeaderJSON
    }

    func readFloat32Tensor(_ name: String) throws -> [Float] {
      guard let meta = headerObj[name] as? [String: Any],
            let dtype = meta["dtype"] as? String,
            let offsets = meta["data_offsets"] as? [Int],
            offsets.count == 2
      else {
        throw ParseError.missingTensor(name)
      }
      guard dtype == "F32" else { throw ParseError.unsupportedDType(dtype) }
      let byteStart = headerEnd + offsets[0]
      let byteEnd = headerEnd + offsets[1]
      guard offsets[0] >= 0, byteEnd >= byteStart, byteEnd <= data.count,
            (byteEnd - byteStart) % MemoryLayout<Float>.size == 0
      else {
        throw ParseError.invalidByteRange(name)
      }
      let count = (byteEnd - byteStart) / MemoryLayout<Float>.size
      var values = [Float](repeating: 0, count: count)
      data.withUnsafeBytes { raw in
        for i in 0..<count {
          let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: byteStart + i * 4, as: UInt32.self))
          values[i] = Float(bitPattern: bits)
        }
      }
      guard values.allSatisfy(\.isFinite) else { throw ParseError.nonFiniteValues(name) }
      return values
    }

    let mean = try readFloat32Tensor("latent_mean")
    let std = try readFloat32Tensor("latent_std")
    return OfflineLatentStats(latentMean: mean, latentStd: std)
  }
}

// MARK: - CoreML Motion Synthesis Result & Errors

public enum OfflineMotionSynthesizerError: LocalizedError, Sendable {
  case noLexiconMatch
  case missingCFMModel
  case missingVAEModel
  case missingOutputFeature(String)
  case invalidTensorShape(feature: String, expectedRank: Int, actual: [Int])
  case nonFiniteModelOutput(stage: String, nanCount: Int)
  case invalidPlanDimension(feature: String, expected: Int, actual: Int)

  public var errorDescription: String? {
    switch self {
    case .noLexiconMatch:
      return "No matching sign in the installed lexicon."
    case .missingCFMModel:
      return "MotionCFMStep CoreML model is not loaded."
    case .missingVAEModel:
      return "MotionVAEDecode CoreML model is not loaded."
    case .missingOutputFeature(let name):
      return "CoreML model did not return expected output '\(name)'."
    case .invalidTensorShape(let feature, let rank, let actual):
      return "Unexpected tensor shape for '\(feature)': got \(actual), expected rank \(rank)."
    case .nonFiniteModelOutput(let stage, let nanCount):
      return "Non-finite output (\(nanCount) NaN/Inf values) during \(stage)."
    case .invalidPlanDimension(let feature, let expected, let actual):
      return "Offline plan dimension mismatch for '\(feature)': expected \(expected), got \(actual)."
    }
  }
}

/// Verified neural 3D HKSL output produced 100% on-device via CoreML `MotionCFMStep` + `MotionVAEDecode`.
public struct OfflineMotionSynthesisResult: Sendable {
  public let streamID: UUID
  public let plan: OfflineSignPlan
  public let modelName: String
  public let startMessage: MotionWireV3.StartMessage
  public let provenance: MotionWireV3.ProvenanceMessage
  public let chunk: MotionWireV3.Chunk
  public let rawChunk: MotionWireV3.RawChunk
  public let frameCount: Int
  public let rawDecodedFrameCount: Int
  public let rootXYZShape: [Int]
  public let rot6dShape: [Int]
  public let faceWeightShape: [Int]
  public let nanCount: Int
  public let validRotationCount: Int
  public let totalBoneRotations: Int
  public let cfmLatencyMs: Double
  public let vaeLatencyMs: Double
  public let totalLatencyMs: Double

  /// Builds a ready-to-render `MotionStreamLedger` verified against the full `opendeaf.motion.v3` contract.
  @MainActor
  public func makeMotionLedger() throws -> MotionStreamLedger {
    guard frameCount > 0, chunk.final, chunk.frames.count == frameCount else { throw URLError(.zeroByteResource) }
    let ledger = try MotionStreamLedger(
      start: startMessage,
      maxFrames: max(1, frameCount),
      requiresProvenance: true
    )
    try ledger.register(provenance)
    try ledger.commit(rawChunk)
    guard ledger.isComplete, ledger.contiguousCount == frameCount else { throw URLError(.cannotDecodeContentData) }
    return ledger
  }

  /// Convenience helper converting directly into `MotionPlayback` for `VRMAvatarStageView`.
  @MainActor
  public func makeMotionPlayback(generation: UUID = UUID()) throws -> MotionPlayback {
    let ledger = try makeMotionLedger()
    return MotionPlayback(generation: generation, ledger: ledger)
  }
}

// MARK: - On-Device CoreML 3D Motion Synthesizer

/// Real on-device Apple Neural Engine + GPU 3D sign language synthesizer for Airplane Mode.
///
/// Pipeline (100% local, zero network calls):
/// 1. Validates `.opendeaf` bundle manifest + SHA-256 (`OfflineBundleManager.verifyBundle`).
/// 2. Loads `MotionCFMStep.mlpackage` (FP16 shortcut CFM velocity network) and
///    `MotionVAEDecode.mlpackage` (FP32 exact-geometry 55-bone + 52-ARKit decoder) via CoreML.
/// 3. Runs the 4-step Euler shortcut ODE (`step_size = 0.25`, `t = [0.0, 0.25, 0.5, 0.75]`)
///    in standardized 112D latent space using zero-initialized, ANE-stride-safe `MLMultiArray` buffers.
/// 4. Decodes `(1, T, 112)` -> `root_xyz (1, T, 3)`, `rot6d (1, T, 55, 6)`, `face_weights (1, T, 52)`.
/// 5. Orthonormalizes all 55 bone 6D rotations via Gram-Schmidt, applies authentic Sze (2022) HKSL
///    non-manual cues (strictly zero headshake), and emits a wire-validated `MotionWireV3.Chunk`.
public actor OfflineMotionSynthesizer {
  public static let fullBoneMask55: UInt64 = (UInt64(1) << 55) - 1
  public static let fullFaceMask52: UInt64 = (UInt64(1) << 52) - 1
  public static let defaultSteps = 4

  public struct ModelSpec: Equatable, Sendable {
    public let frames: Int
    public let latentDim: Int
    public let condLen: Int
    public let condDim: Int
    public let discourseDim: Int
    public let numSteps: Int
    public let vaeUnscalesInternally: Bool

    public init(
      frames: Int = 90,
      latentDim: Int = 112,
      condLen: Int = 64,
      condDim: Int = 2560,
      discourseDim: Int = 128,
      numSteps: Int = 4,
      vaeUnscalesInternally: Bool = true
    ) {
      self.frames = frames
      self.latentDim = latentDim
      self.condLen = condLen
      self.condDim = condDim
      self.discourseDim = discourseDim
      self.numSteps = max(1, numSteps)
      self.vaeUnscalesInternally = vaeUnscalesInternally
    }
  }

  private let cfmModel: MLModel?
  private let vaeModel: MLModel
  public let manifest: OfflineBundleManifest?
  public let bundleURL: URL?
  public let latentStats: OfflineLatentStats
  public let lexiconBank: OfflineLexiconBank?
  public let spec: ModelSpec

  public init(
    cfmModel: MLModel,
    vaeModel: MLModel,
    manifest: OfflineBundleManifest? = nil,
    bundleURL: URL? = nil,
    latentStats: OfflineLatentStats = .identity,
    lexiconBank: OfflineLexiconBank? = nil,
    vaeUnscalesInternally: Bool = true
  ) {
    self.cfmModel = cfmModel
    self.vaeModel = vaeModel
    self.manifest = manifest
    self.bundleURL = bundleURL
    self.latentStats = latentStats
    self.lexiconBank = lexiconBank ?? bundleURL.flatMap { OfflineLexiconBank.loadIfPresent(fromBundleAt: $0) }
    self.spec = Self.inspectModelSpec(
      cfmModel: cfmModel,
      manifest: manifest,
      vaeUnscalesInternally: vaeUnscalesInternally
    )
  }

  /// Creates a synthesizer from an already-loaded `LoadedOfflineCoreMLModels` bundle handle.
  public init(
    loadedModels: LoadedOfflineCoreMLModels,
    manifest: OfflineBundleManifest? = nil,
    bundleURL: URL? = nil,
    latentStats: OfflineLatentStats? = nil,
    lexiconBank: OfflineLexiconBank? = nil
  ) throws {
    let bank = try lexiconBank ?? bundleURL.flatMap { try OfflineLexiconBank.openIfPresent(fromBundleAt: $0) }
    guard let vae = loadedModels.vaeModel else {
      throw OfflineMotionSynthesizerError.missingVAEModel
    }
    let resolvedStats: OfflineLatentStats
    if let latentStats {
      resolvedStats = latentStats
    } else if let bundleURL {
      let statsURL = bundleURL.appendingPathComponent(
        manifest?.components.latentStats.weightsFile ?? "latent_stats.safetensors"
      )
      resolvedStats = (try? OfflineLatentStats.load(from: statsURL)) ?? .identity
    } else {
      resolvedStats = .identity
    }
    self.cfmModel = loadedModels.cfmModel
    self.vaeModel = vae
    self.manifest = manifest
    self.bundleURL = bundleURL
    self.latentStats = resolvedStats
    self.lexiconBank = bank
    if let bank {
      let shape = vae.modelDescription.inputDescriptionsByName["z"]?.multiArrayConstraint?.shape.map(\.intValue)
      guard let shape, shape.count == 3, shape[1] > 0, shape[2] == bank.latentDim else {
        throw OfflineMotionSynthesizerError.invalidTensorShape(feature: "z", expectedRank: 3, actual: shape ?? [])
      }
      self.spec = ModelSpec(frames: shape[1], latentDim: shape[2])
    } else if let cfm = loadedModels.cfmModel {
      self.spec = Self.inspectModelSpec(cfmModel: cfm, manifest: manifest, vaeUnscalesInternally: true)
    } else {
      throw OfflineMotionSynthesizerError.missingCFMModel
    }
  }

  /// Verifies an `.opendeaf` bundle (optional SHA-256 verification), reads `bundle_manifest.json`
  /// & `latent_stats.safetensors`, and compiles/loads the Core ML models.
  public static func load(
    fromBundleAt bundleURL: URL,
    verifySHA256: Bool = true
  ) async throws -> OfflineMotionSynthesizer {
    let manifest: OfflineBundleManifest
    let digest: String?
    if verifySHA256 {
      let verified = try OfflineBundleManager.verifyBundle(at: bundleURL)
      manifest = verified.manifest
      digest = verified.manifestSHA256
    } else {
      digest = nil
      manifest = try OfflineBundleManager.decodeManifest(at: bundleURL)
    }

    let statsURL = bundleURL.appendingPathComponent(manifest.components.latentStats.weightsFile)
    let stats = (try? OfflineLatentStats.load(from: statsURL)) ?? .identity
    let loaded = try await OfflineBundleManager.loadCoreMLModels(from: bundleURL, manifest: manifest, verifiedDigest: digest)
    return try OfflineMotionSynthesizer(
      loadedModels: loaded,
      manifest: manifest,
      bundleURL: bundleURL,
      latentStats: stats
    )
  }

  /// Runs on-device 3D HKSL synthesis:
  /// - **Primary path (Real 4,235-Sign HKSL Lexicon + CoreML MotionVAEDecode)**:
  ///   Retrieves real standardized 112D HKSL sign latents from the memory-mapped local lexicon bank,
  ///   stitches them at calm readable pacing (`40–56` frames/sign + `10`-frame minimum-jerk transitions
  ///   + `14`-frame clause pauses), decodes zero-truncation overlapping 90-frame windows via CoreML
  ///   `MotionVAEDecode.mlpackage` (~6 ms/window), blends overlaps with exact SO(3) quaternion SLERP,
  ///   applies authentic Sze (2022) HKSL non-manuals, and runs calm SO(3) smoothing + angular velocity barrier.
  /// - **Fallback path**: Used only when no `hksl_lexicon_v3.{json,bin}` bank is installed in the bundle.
  public func synthesize(
    plan: OfflineSignPlan,
    trimToTargetFrames: Bool = true,
    applyHKSLNMMReinforcement: Bool = true
  ) throws -> OfflineMotionSynthesisResult {
    let totalT0 = CFAbsoluteTimeGetCurrent()
    if let bank = lexiconBank {
      return try synthesizeFromRealLexicon(
        bank: bank,
        plan: plan,
        applyHKSLNMMReinforcement: applyHKSLNMMReinforcement,
        totalT0: totalT0
      )
    }

    guard let cfmModel else { throw OfflineMotionSynthesizerError.missingCFMModel }
    let T = spec.frames
    let D = spec.latentDim
    let L = spec.condLen
    let C = spec.condDim
    let discD = spec.discourseDim
    let numSteps = spec.numSteps

    guard plan.discourseState128.count == discD else {
      throw OfflineMotionSynthesizerError.invalidPlanDimension(
        feature: "discourse_state", expected: discD, actual: plan.discourseState128.count
      )
    }
    guard plan.condTokens64x2560.count == L * C else {
      throw OfflineMotionSynthesizerError.invalidPlanDimension(
        feature: "cond_tokens", expected: L * C, actual: plan.condTokens64x2560.count
      )
    }

    // 1. Allocate explicitly zero-initialized MLMultiArray inputs (CoreML does NOT zero-fill buffers!).
    let xT = try Self.makeZeroedFloat32Array(shape: [1, T, D])
    let tArr = try Self.makeZeroedFloat32Array(shape: [1])
    let condArr = try Self.makeZeroedFloat32Array(shape: [1, L, C])
    let durArr = try Self.makeZeroedFloat32Array(shape: [1])
    let discArr = try Self.makeZeroedFloat32Array(shape: [1, discD])
    let stepArr = try Self.makeZeroedFloat32Array(shape: [1])

    // Seeded Box-Muller standard normal prior x_0 ~ N(0, 1)
    let priorSeed = OfflineDiscourseEncoder.fnv1a64(
      "opendeaf.prior.v2|\(plan.signLanguage.rawValue)|\(plan.status6.rawValue)|\(plan.sourceText)"
    )
    var rng = SplitMix64(seed: priorSeed)
    let xPtr = xT.dataPointer.assumingMemoryBound(to: Float.self)
    let xs1 = xT.strides[1].intValue
    let xs2 = xT.strides[2].intValue
    for f in 0..<T {
      var d = 0
      while d < D {
        let (g0, g1) = rng.nextGaussianPair()
        xPtr[f * xs1 + d * xs2] = g0
        if d + 1 < D {
          xPtr[f * xs1 + (d + 1) * xs2] = g1
        }
        d += 2
      }
    }

    // Fill conditioning tokens (1, L, C) respecting strides
    let cPtr = condArr.dataPointer.assumingMemoryBound(to: Float.self)
    let cs1 = condArr.strides[1].intValue
    let cs2 = condArr.strides[2].intValue
    for tok in 0..<L {
      let srcBase = tok * C
      let dstBase = tok * cs1
      for ch in 0..<C {
        cPtr[dstBase + ch * cs2] = plan.condTokens64x2560[srcBase + ch]
      }
    }

    // Fill discourse_state (1, 128) respecting strides
    let dPtr = discArr.dataPointer.assumingMemoryBound(to: Float.self)
    let ds1 = discArr.strides[1].intValue
    for i in 0..<discD {
      dPtr[i * ds1] = plan.discourseState128[i]
    }

    let effectiveDuration = Float(max(15, min(T, plan.targetFrameCount)))
    durArr.dataPointer.assumingMemoryBound(to: Float.self)[0] = effectiveDuration
    let dt = Float(1.0 / Double(numSteps))
    stepArr.dataPointer.assumingMemoryBound(to: Float.self)[0] = dt

    // 2. 4-step Euler shortcut ODE loop (t = 0.0, 0.25, 0.5, 0.75; step_size = 0.25).
    let cfmT0 = CFAbsoluteTimeGetCurrent()
    let tPtr = tArr.dataPointer.assumingMemoryBound(to: Float.self)
    for stepIdx in 0..<numSteps {
      tPtr[0] = Float(stepIdx) * dt
      let inputs = try MLDictionaryFeatureProvider(dictionary: [
        "x_t": MLFeatureValue(multiArray: xT),
        "t": MLFeatureValue(multiArray: tArr),
        "cond_tokens": MLFeatureValue(multiArray: condArr),
        "duration_frames": MLFeatureValue(multiArray: durArr),
        "discourse_state": MLFeatureValue(multiArray: discArr),
        "step_size": MLFeatureValue(multiArray: stepArr),
      ])
      let output = try cfmModel.prediction(from: inputs)
      guard let velocity = output.featureValue(for: "velocity")?.multiArrayValue else {
        throw OfflineMotionSynthesizerError.missingOutputFeature("velocity")
      }
      guard velocity.shape.count == 3 else {
        throw OfflineMotionSynthesizerError.invalidTensorShape(
          feature: "velocity", expectedRank: 3, actual: velocity.shape.map(\.intValue)
        )
      }
      let vs1 = velocity.strides[1].intValue
      let vs2 = velocity.strides[2].intValue
      var stepNaNs = 0

      switch velocity.dataType {
      case .float16:
        let vPtr = velocity.dataPointer.assumingMemoryBound(to: Float16.self)
        for f in 0..<T {
          let xRow = f * xs1
          let vRow = f * vs1
          for d in 0..<D {
            let v = Float(vPtr[vRow + d * vs2])
            if v.isFinite {
              xPtr[xRow + d * xs2] += dt * v
            } else {
              stepNaNs += 1
            }
          }
        }
      case .float32:
        let vPtr = velocity.dataPointer.assumingMemoryBound(to: Float.self)
        for f in 0..<T {
          let xRow = f * xs1
          let vRow = f * vs1
          for d in 0..<D {
            let v = vPtr[vRow + d * vs2]
            if v.isFinite {
              xPtr[xRow + d * xs2] += dt * v
            } else {
              stepNaNs += 1
            }
          }
        }
      default:
        for f in 0..<T {
          for d in 0..<D {
            let v = velocity[[0, NSNumber(value: f), NSNumber(value: d)]].floatValue
            if v.isFinite {
              xPtr[f * xs1 + d * xs2] += dt * v
            } else {
              stepNaNs += 1
            }
          }
        }
      }

      if stepNaNs > 0 {
        throw OfflineMotionSynthesizerError.nonFiniteModelOutput(stage: "CFM step \(stepIdx)", nanCount: stepNaNs)
      }
    }
    let cfmLatencyMs = (CFAbsoluteTimeGetCurrent() - cfmT0) * 1000.0

    // Optional external latent unscaling (only when using a raw VAE without baked-in unscaling).
    if !spec.vaeUnscalesInternally && latentStats.isValid {
      for f in 0..<T {
        let xRow = f * xs1
        for d in 0..<D {
          xPtr[xRow + d * xs2] = xPtr[xRow + d * xs2] * latentStats.latentStd[d] + latentStats.latentMean[d]
        }
      }
    }

    // 3. MotionVAEDecode: (1, T, 112) -> root_xyz (1, T, 3), rot6d (1, T, 55, 6), face_weights (1, T, 52).
    let vaeT0 = CFAbsoluteTimeGetCurrent()
    let vaeOutput = try vaeModel.prediction(
      from: try MLDictionaryFeatureProvider(dictionary: ["z": MLFeatureValue(multiArray: xT)])
    )
    let vaeLatencyMs = (CFAbsoluteTimeGetCurrent() - vaeT0) * 1000.0

    guard let rootArr = vaeOutput.featureValue(for: "root_xyz")?.multiArrayValue else {
      throw OfflineMotionSynthesizerError.missingOutputFeature("root_xyz")
    }
    guard let rotArr = vaeOutput.featureValue(for: "rot6d")?.multiArrayValue else {
      throw OfflineMotionSynthesizerError.missingOutputFeature("rot6d")
    }
    guard let faceArr = vaeOutput.featureValue(for: "face_weights")?.multiArrayValue else {
      throw OfflineMotionSynthesizerError.missingOutputFeature("face_weights")
    }

    let rootShape = rootArr.shape.map(\.intValue)
    let rotShape = rotArr.shape.map(\.intValue)
    let faceShape = faceArr.shape.map(\.intValue)

    guard rootShape.count == 3, rootShape[2] == 3 else {
      throw OfflineMotionSynthesizerError.invalidTensorShape(feature: "root_xyz", expectedRank: 3, actual: rootShape)
    }
    guard rotShape.count == 4, rotShape[2] == 55, rotShape[3] == 6 else {
      throw OfflineMotionSynthesizerError.invalidTensorShape(feature: "rot6d", expectedRank: 4, actual: rotShape)
    }
    guard faceShape.count == 3, faceShape[2] == 52 else {
      throw OfflineMotionSynthesizerError.invalidTensorShape(feature: "face_weights", expectedRank: 3, actual: faceShape)
    }

    let decodedFrames = min(rootShape[1], min(rotShape[1], faceShape[1]))
    let emitFrames = trimToTargetFrames
      ? max(15, min(decodedFrames, plan.targetFrameCount))
      : decodedFrames

    // 4. Convert strided CoreML outputs -> Gram-Schmidt orthonormalized MotionWireV3 frames.
    let rS1 = rootArr.strides[1].intValue
    let rS2 = rootArr.strides[2].intValue
    let rotS1 = rotArr.strides[1].intValue
    let rotS2 = rotArr.strides[2].intValue
    let rotS3 = rotArr.strides[3].intValue
    let fS1 = faceArr.strides[1].intValue
    let fS2 = faceArr.strides[2].intValue

    var nanCount = 0
    var validRotationCount = 0
    var frames = [MotionWireV3.Frame]()
    frames.reserveCapacity(emitFrames)

    for f in 0..<emitFrames {
      let rx = Self.readFloat(rootArr, offset: f * rS1 + 0 * rS2)
      let ry = Self.readFloat(rootArr, offset: f * rS1 + 1 * rS2)
      let rz = Self.readFloat(rootArr, offset: f * rS1 + 2 * rS2)
      if !rx.isFinite || !ry.isFinite || !rz.isFinite {
        nanCount += 1
      }
      let root = SIMD3<Float>(
        rx.isFinite ? rx : 0,
        ry.isFinite ? ry : 0,
        rz.isFinite ? rz : 0
      )

      var rotations = [MotionWireV3.Rotation6D]()
      rotations.reserveCapacity(55)
      let rotFrameBase = f * rotS1
      for b in 0..<55 {
        let boneBase = rotFrameBase + b * rotS2
        let v0 = Self.readFloat(rotArr, offset: boneBase + 0 * rotS3)
        let v1 = Self.readFloat(rotArr, offset: boneBase + 1 * rotS3)
        let v2 = Self.readFloat(rotArr, offset: boneBase + 2 * rotS3)
        let v3 = Self.readFloat(rotArr, offset: boneBase + 3 * rotS3)
        let v4 = Self.readFloat(rotArr, offset: boneBase + 4 * rotS3)
        let v5 = Self.readFloat(rotArr, offset: boneBase + 5 * rotS3)
        if !v0.isFinite || !v1.isFinite || !v2.isFinite || !v3.isFinite || !v4.isFinite || !v5.isFinite {
          nanCount += 1
          rotations.append(.identity)
          continue
        }
        let (orthonormal, ok) = Self.orthonormalizeRotation6D(
          SIMD3<Double>(Double(v0), Double(v1), Double(v2)),
          SIMD3<Double>(Double(v3), Double(v4), Double(v5))
        )
        if ok { validRotationCount += 1 }
        rotations.append(orthonormal)
      }

      var face = [Double](repeating: 0, count: 52)
      let faceFrameBase = f * fS1
      for c in 0..<52 {
        let fv = Self.readFloat(faceArr, offset: faceFrameBase + c * fS2)
        if fv.isFinite {
          face[c] = min(1.0, max(0.0, Double(fv)))
        } else {
          nanCount += 1
          face[c] = 0.0
        }
      }

      if applyHKSLNMMReinforcement {
        Self.applyAuthenticHKSLNMMReinforcement(
          frameIndex: f,
          totalFrames: emitFrames,
          nmm: plan.nmmControls,
          rotations: &rotations,
          face: &face
        )
      }

      frames.append(
        MotionWireV3.Frame(
          root: root,
          rotations: rotations,
          face: face,
          contactWord: 0,
          boneMask: Self.fullBoneMask55,
          faceMask: Self.fullFaceMask52
        )
      )
    }

    if nanCount > 0 {
      throw OfflineMotionSynthesizerError.nonFiniteModelOutput(stage: "MotionVAEDecode", nanCount: nanCount)
    }

    let streamID = UUID()
    let startMessage = MotionWireV3.StartMessage(
      streamID: streamID,
      metadataRevision: 0,
      t0Us: 0
    )
    let provenance = MotionWireV3.ProvenanceMessage(
      streamID: streamID,
      metadataRevision: 0,
      streamKind: .generatedRender,
      sampleFallback: false,
      rootAxisSupport: [true, true, true],
      perEyeSource: [.derivedListing, .derivedListing],
      forearmTwistOwner: [.renderer, .renderer],
      sourceJawEncoding: .scalarDerived,
      sourceJawGainRad: 0.25,
      calibrationVersion: "openDeaf-rig-v2.0",
      controlsApplied: plan.controlTags,
      pinchIntentActive: [false, false],
      thumbIndexRelation: [.unknown, .unknown],
      sourceID: manifest?.modelName ?? "OpenDeaf1-0.8B-v2",
      lineage: "offline-coreml-ane",
      measurementSupport: .generated
    )
    let chunk = MotionWireV3.Chunk(
      streamID: streamID,
      firstFrameIndex: 0,
      metadataRevision: 0,
      final: true,
      frames: frames
    )
    let encodedBytes = try MotionWireV3.encodeChunk(chunk)
    let rawChunk = try MotionWireV3.RawChunk(encodedBytes)
    let totalLatencyMs = (CFAbsoluteTimeGetCurrent() - totalT0) * 1000.0

    return OfflineMotionSynthesisResult(
      streamID: streamID,
      plan: plan,
      modelName: manifest?.modelName ?? "OpenDeaf1-0.8B-v2",
      startMessage: startMessage,
      provenance: provenance,
      chunk: chunk,
      rawChunk: rawChunk,
      frameCount: emitFrames,
      rawDecodedFrameCount: decodedFrames,
      rootXYZShape: rootShape,
      rot6dShape: rotShape,
      faceWeightShape: faceShape,
      nanCount: nanCount,
      validRotationCount: validRotationCount,
      totalBoneRotations: emitFrames * 55,
      cfmLatencyMs: cfmLatencyMs,
      vaeLatencyMs: vaeLatencyMs,
      totalLatencyMs: totalLatencyMs
    )
  }

  // MARK: - Primary Spark-Parity Real Lexicon + Overlapping CoreML MotionVAEDecode Pipeline

  private func synthesizeFromRealLexicon(
    bank: OfflineLexiconBank,
    plan: OfflineSignPlan,
    applyHKSLNMMReinforcement: Bool,
    totalT0: CFAbsoluteTime
  ) throws -> OfflineMotionSynthesisResult {
    let W = spec.frames  // 90 frames per CoreML MotionVAEDecode window
    let D = spec.latentDim  // 112D standardized VAE latent space
    let stitchT0 = CFAbsoluteTimeGetCurrent()
    let stitchedOpt = bank.stitchUtteranceLatents(
      text: plan.sourceText,
      status6: plan.status6,
      maxTotalFrames: 600
    )
    let stitchMs = (CFAbsoluteTimeGetCurrent() - stitchT0) * 1000.0

    guard let stitched = stitchedOpt, stitched.totalFrames > 0 else {
      // A neutral hold would falsely report that the phrase had been signed.
      throw OfflineMotionSynthesizerError.noLexiconMatch
    }

    let totalFrames = stitched.totalFrames
    let overlap = 16
    let hop = max(1, W - overlap)

    // Compute overlapping 90-frame window starts covering [0, totalFrames) with zero truncation
    var windowStarts: [Int] = [0]
    if totalFrames > W {
      var s = hop
      while s < totalFrames {
        let clampedStart = min(s, totalFrames - W)
        if clampedStart > (windowStarts.last ?? 0) {
          windowStarts.append(clampedStart)
        }
        if clampedStart + W >= totalFrames { break }
        s += hop
      }
    }

    let zArr = try Self.makeZeroedFloat32Array(shape: [1, W, D])
    let zPtr = zArr.dataPointer.assumingMemoryBound(to: Float.self)
    let zs1 = zArr.strides[1].intValue
    let zs2 = zArr.strides[2].intValue

    let vaeT0 = CFAbsoluteTimeGetCurrent()
    var combinedFrames: [MotionWireV3.Frame] = []
    combinedFrames.reserveCapacity(totalFrames)
    var totalNaNs = 0
    var validRotCount = 0

    for (winIdx, winStart) in windowStarts.enumerated() {
      // Fill [1, W, D] with real standardized 112D latents (pad tail with final frame if totalFrames < W)
      for f in 0..<W {
        let srcFrame = min(winStart + f, totalFrames - 1)
        let srcBase = srcFrame * D
        let dstBase = f * zs1
        for d in 0..<D {
          var v = stitched.latents[srcBase + d]
          if !spec.vaeUnscalesInternally && latentStats.isValid {
            v = v * latentStats.latentStd[d] + latentStats.latentMean[d]
          }
          zPtr[dstBase + d * zs2] = v
        }
      }

      let vaeOutput = try vaeModel.prediction(
        from: try MLDictionaryFeatureProvider(dictionary: ["z": MLFeatureValue(multiArray: zArr)])
      )
      guard let rootArr = vaeOutput.featureValue(for: "root_xyz")?.multiArrayValue else {
        throw OfflineMotionSynthesizerError.missingOutputFeature("root_xyz")
      }
      guard let rotArr = vaeOutput.featureValue(for: "rot6d")?.multiArrayValue else {
        throw OfflineMotionSynthesizerError.missingOutputFeature("rot6d")
      }
      guard let faceArr = vaeOutput.featureValue(for: "face_weights")?.multiArrayValue else {
        throw OfflineMotionSynthesizerError.missingOutputFeature("face_weights")
      }

      let decodedLen = min(W, totalFrames - winStart)
      let (winFrames, winNaNs, winValid) = Self.extractFramesFromVAEOutput(
        rootArr: rootArr,
        rotArr: rotArr,
        faceArr: faceArr,
        frameCount: decodedLen
      )
      totalNaNs += winNaNs
      validRotCount += winValid

      if winIdx == 0 {
        combinedFrames.append(contentsOf: winFrames)
      } else {
        let existingCount = combinedFrames.count
        let ovLen = max(0, existingCount - winStart)
        // Smooth cosine quaternion SLERP blend across the overlap region
        for k in 0..<min(ovLen, winFrames.count) {
          let dstIdx = winStart + k
          let u = Double(k + 1) / Double(ovLen + 1)
          let alpha = 0.5 - 0.5 * cos(Double.pi * u)
          combinedFrames[dstIdx] = Self.blendFramesSO3(
            combinedFrames[dstIdx],
            winFrames[k],
            alpha: alpha
          )
        }
        if ovLen < winFrames.count {
          combinedFrames.append(contentsOf: winFrames[ovLen...])
        }
      }
    }
    let vaeLatencyMs = (CFAbsoluteTimeGetCurrent() - vaeT0) * 1000.0

    if totalNaNs > 0 {
      throw OfflineMotionSynthesizerError.nonFiniteModelOutput(stage: "MotionVAEDecode", nanCount: totalNaNs)
    }

    // Apply Spark-matching calm SO(3) velocity barrier + 3-tap geodesic smoothing
    Self.applyCalmSigningFilterAndBarrier(&combinedFrames)

    // Apply authentic Sze (2022) HKSL non-manual reinforcement (zero lateral headshake)
    if applyHKSLNMMReinforcement {
      let n = combinedFrames.count
      for f in 0..<n {
        var rots = combinedFrames[f].rotations
        var face = combinedFrames[f].face
        Self.applyAuthenticHKSLNMMReinforcement(
          frameIndex: f,
          totalFrames: n,
          nmm: plan.nmmControls,
          rotations: &rots,
          face: &face
        )
        combinedFrames[f] = MotionWireV3.Frame(
          root: combinedFrames[f].root,
          rotations: rots,
          face: face,
          contactWord: combinedFrames[f].contactWord,
          boneMask: Self.fullBoneMask55,
          faceMask: Self.fullFaceMask52
        )
      }
    }

    let glossSummary = stitched.matchedUnits.map(\.matchedKey)
    let controls = plan.controlTags + ["[OFFLINE_LEXICON_4235]", "[GLOSSES:\(glossSummary.joined(separator: ","))]"]
    return try packageSynthesizedFrames(
      frames: combinedFrames,
      plan: plan,
      matchedControls: controls,
      modelLabel: "OpenDeaf1-0.8B-Offline-Lexicon4235",
      stage1Ms: stitchMs,
      vaeMs: vaeLatencyMs,
      totalT0: totalT0,
      validRotationCount: min(validRotCount, combinedFrames.count * 55)
    )
  }

  private func packageSynthesizedFrames(
    frames: [MotionWireV3.Frame],
    plan: OfflineSignPlan,
    matchedControls: [String],
    modelLabel: String,
    stage1Ms: Double,
    vaeMs: Double,
    totalT0: CFAbsoluteTime,
    validRotationCount: Int
  ) throws -> OfflineMotionSynthesisResult {
    let streamID = UUID()
    let startMessage = MotionWireV3.StartMessage(
      streamID: streamID,
      metadataRevision: 0,
      t0Us: 0
    )
    let provenance = MotionWireV3.ProvenanceMessage(
      streamID: streamID,
      metadataRevision: 0,
      streamKind: .generatedRender,
      sampleFallback: false,
      rootAxisSupport: [true, true, true],
      perEyeSource: [.derivedListing, .derivedListing],
      forearmTwistOwner: [.renderer, .renderer],
      sourceJawEncoding: .scalarDerived,
      sourceJawGainRad: 0.25,
      calibrationVersion: "openDeaf-rig-v2.0",
      controlsApplied: matchedControls,
      pinchIntentActive: [false, false],
      thumbIndexRelation: [.unknown, .unknown],
      sourceID: modelLabel,
      lineage: "offline-lexicon4235-coreml-vae",
      measurementSupport: .generated
    )
    let chunk = MotionWireV3.Chunk(
      streamID: streamID,
      firstFrameIndex: 0,
      metadataRevision: 0,
      final: true,
      frames: frames
    )
    let encodedBytes = try MotionWireV3.encodeChunk(chunk)
    let rawChunk = try MotionWireV3.RawChunk(encodedBytes)
    let totalLatencyMs = (CFAbsoluteTimeGetCurrent() - totalT0) * 1000.0
    let count = frames.count

    return OfflineMotionSynthesisResult(
      streamID: streamID,
      plan: plan,
      modelName: modelLabel,
      startMessage: startMessage,
      provenance: provenance,
      chunk: chunk,
      rawChunk: rawChunk,
      frameCount: count,
      rawDecodedFrameCount: count,
      rootXYZShape: [1, count, 3],
      rot6dShape: [1, count, 55, 6],
      faceWeightShape: [1, count, 52],
      nanCount: 0,
      validRotationCount: validRotationCount,
      totalBoneRotations: count * 55,
      cfmLatencyMs: stage1Ms,
      vaeLatencyMs: vaeMs,
      totalLatencyMs: totalLatencyMs
    )
  }

  private static func extractFramesFromVAEOutput(
    rootArr: MLMultiArray,
    rotArr: MLMultiArray,
    faceArr: MLMultiArray,
    frameCount: Int
  ) -> (frames: [MotionWireV3.Frame], nanCount: Int, validRotations: Int) {
    let rS1 = rootArr.strides[1].intValue
    let rS2 = rootArr.strides[2].intValue
    let rotS1 = rotArr.strides[1].intValue
    let rotS2 = rotArr.strides[2].intValue
    let rotS3 = rotArr.strides[3].intValue
    let fS1 = faceArr.strides[1].intValue
    let fS2 = faceArr.strides[2].intValue

    var nanCount = 0
    var validRot = 0
    var frames: [MotionWireV3.Frame] = []
    frames.reserveCapacity(frameCount)

    for f in 0..<frameCount {
      let rx = readFloat(rootArr, offset: f * rS1 + 0 * rS2)
      let ry = readFloat(rootArr, offset: f * rS1 + 1 * rS2)
      let rz = readFloat(rootArr, offset: f * rS1 + 2 * rS2)
      if !rx.isFinite || !ry.isFinite || !rz.isFinite { nanCount += 1 }
      let root = SIMD3<Float>(rx.isFinite ? rx : 0, ry.isFinite ? ry : 0, rz.isFinite ? rz : 0)

      var rotations: [MotionWireV3.Rotation6D] = []
      rotations.reserveCapacity(55)
      let rotBase = f * rotS1
      for b in 0..<55 {
        let boneBase = rotBase + b * rotS2
        let v0 = readFloat(rotArr, offset: boneBase + 0 * rotS3)
        let v1 = readFloat(rotArr, offset: boneBase + 1 * rotS3)
        let v2 = readFloat(rotArr, offset: boneBase + 2 * rotS3)
        let v3 = readFloat(rotArr, offset: boneBase + 3 * rotS3)
        let v4 = readFloat(rotArr, offset: boneBase + 4 * rotS3)
        let v5 = readFloat(rotArr, offset: boneBase + 5 * rotS3)
        if !v0.isFinite || !v1.isFinite || !v2.isFinite || !v3.isFinite || !v4.isFinite || !v5.isFinite {
          nanCount += 1
          rotations.append(.identity)
          continue
        }
        let (ortho, ok) = orthonormalizeRotation6D(
          SIMD3<Double>(Double(v0), Double(v1), Double(v2)),
          SIMD3<Double>(Double(v3), Double(v4), Double(v5))
        )
        if ok { validRot += 1 }
        rotations.append(ortho)
      }

      var face = [Double](repeating: 0, count: 52)
      let faceBase = f * fS1
      for c in 0..<52 {
        let fv = readFloat(faceArr, offset: faceBase + c * fS2)
        if fv.isFinite {
          face[c] = min(1.0, max(0.0, Double(fv)))
        } else {
          nanCount += 1
          face[c] = 0
        }
      }

      frames.append(
        MotionWireV3.Frame(
          root: root,
          rotations: rotations,
          face: face,
          contactWord: 0,
          boneMask: fullBoneMask55,
          faceMask: fullFaceMask52
        )
      )
    }
    return (frames, nanCount, validRot)
  }

  /// Exact SO(3) quaternion SLERP blend between two decoded frames for seamless window overlaps.
  private static func blendFramesSO3(
    _ a: MotionWireV3.Frame,
    _ b: MotionWireV3.Frame,
    alpha: Double
  ) -> MotionWireV3.Frame {
    let t = Float(alpha)
    let root = simd_mix(a.root, b.root, SIMD3<Float>(repeating: t))
    var rots: [MotionWireV3.Rotation6D] = []
    rots.reserveCapacity(55)
    for i in 0..<55 {
      if let qa = quatFromRotation6D(a.rotations[i]), let qb = quatFromRotation6D(b.rotations[i]) {
        let q = simd_slerp(qa, qb, alpha)
        rots.append(rotation6DFromQuat(q))
      } else {
        rots.append(alpha < 0.5 ? a.rotations[i] : b.rotations[i])
      }
    }
    var face = [Double](repeating: 0, count: 52)
    let oneMinus = 1.0 - alpha
    for c in 0..<52 {
      face[c] = a.face[c] * oneMinus + b.face[c] * alpha
    }
    return MotionWireV3.Frame(
      root: root,
      rotations: rots,
      face: face,
      contactWord: alpha < 0.5 ? a.contactWord : b.contactWord,
      boneMask: fullBoneMask55,
      faceMask: fullFaceMask52
    )
  }

  /// Spark-parity calm signing post-filter:
  /// 1. Per-bone angular velocity barrier (prevents any sudden snap/teleport between stitched clips)
  /// 2. Gentle 3-tap SO(3) geodesic low-pass smoothing (`[0.22, 0.56, 0.22]`) on torso/head/arms.
  private static func applyCalmSigningFilterAndBarrier(_ frames: inout [MotionWireV3.Frame]) {
    let n = frames.count
    guard n >= 3 else { return }

    // Convert to quaternion table [n][55] for exact geodesic operations
    var quats: [[simd_quatd]] = frames.map { frame in
      (0..<55).map { b in
        quatFromRotation6D(frame.rotations[b]) ?? simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
      }
    }

    // Step 1: Angular velocity barrier (calm torso/neck <= 0.08 rad/f, arms <= 0.28 rad/f, fingers <= 0.42 rad/f)
    for f in 1..<n {
      for b in 0..<55 {
        let maxStep: Double
        if b <= 5 {
          maxStep = 0.08  // hips, spine, chest, upperChest, neck, head (calm grounded torso)
        } else if b <= 13 {
          maxStep = 0.28  // shoulders, upper arms, forearms, hands
        } else {
          maxStep = 0.42  // finger joints (preserve crisp handshapes)
        }
        let qPrev = quats[f - 1][b]
        var qCur = quats[f][b]
        if simd_dot(qPrev.vector, qCur.vector) < 0 {
          qCur = simd_quatd(vector: -qCur.vector)
        }
        let dot = min(1.0, max(-1.0, simd_dot(qPrev.vector, qCur.vector)))
        let angle = 2.0 * acos(dot)
        if angle > maxStep && angle > 1e-6 {
          quats[f][b] = simd_slerp(qPrev, qCur, maxStep / angle)
        } else {
          quats[f][b] = qCur
        }
        _ = qPrev
      }
    }

    // Step 2: Gentle 3-tap geodesic smoothing on torso & arms (bones 0..13) + light smoothing on fingers
    var smoothed = quats
    for f in 1..<(n - 1) {
      for b in 0..<55 {
        let sideWeight: Double = (b <= 5) ? 0.28 : (b <= 13 ? 0.22 : 0.10)
        let qL = quats[f - 1][b]
        let qC = quats[f][b]
        let qR = quats[f + 1][b]
        let avgLR = simd_slerp(qL, qR, 0.5)
        smoothed[f][b] = simd_slerp(qC, avgLR, sideWeight * 2.0)
      }
    }

    // Write back smoothed rotations + smoothed root + smoothed face
    let origFrames = frames
    for f in 0..<n {
      let newRots = (0..<55).map { b in rotation6DFromQuat(smoothed[f][b]) }
      let newRoot: SIMD3<Float>
      let newFace: [Double]
      if f > 0 && f < n - 1 {
        let rPrev: SIMD3<Float> = origFrames[f - 1].root * Float(0.22)
        let rCurr: SIMD3<Float> = origFrames[f].root * Float(0.56)
        let rNext: SIMD3<Float> = origFrames[f + 1].root * Float(0.22)
        newRoot = rPrev + rCurr + rNext
        let fPrev = origFrames[f - 1].face
        let fCurr = origFrames[f].face
        let fNext = origFrames[f + 1].face
        var blendedFace = [Double](repeating: 0, count: 52)
        for c in 0..<52 {
          blendedFace[c] = fPrev[c] * 0.20 + fCurr[c] * 0.60 + fNext[c] * 0.20
        }
        newFace = blendedFace
      } else {
        newRoot = origFrames[f].root
        newFace = origFrames[f].face
      }
      frames[f] = MotionWireV3.Frame(
        root: newRoot,
        rotations: newRots,
        face: newFace,
        contactWord: origFrames[f].contactWord,
        boneMask: fullBoneMask55,
        faceMask: fullFaceMask52
      )
    }
  }

  @inline(__always)
  private static func quatFromRotation6D(_ r: MotionWireV3.Rotation6D) -> simd_quatd? {
    guard let m = try? r.matrix() else { return nil }
    return simd_quatd(m)
  }

  @inline(__always)
  private static func rotation6DFromQuat(_ q: simd_quatd) -> MotionWireV3.Rotation6D {
    let m = simd_double3x3(q)
    return MotionWireV3.Rotation6D(m.columns.0, m.columns.1)
  }

  // MARK: - Geometry & HKSL NMM Helpers

  /// Orthonormalizes a raw neural 6D rotation `(c0, c1)` into exact unit orthogonal columns `(x, y)`
  /// with every coordinate strictly in `[-1, 1]`, guaranteeing zero `Float16` overflow and valid SO(3).
  public static func orthonormalizeRotation6D(
    _ c0: SIMD3<Double>,
    _ c1: SIMD3<Double>
  ) -> (rotation: MotionWireV3.Rotation6D, valid: Bool) {
    let n0 = hypot(hypot(c0.x, c0.y), c0.z)
    let n1 = hypot(hypot(c1.x, c1.y), c1.z)
    guard n0.isFinite, n1.isFinite, n0 > 1e-6, n1 > 1e-6 else {
      return (.identity, false)
    }
    let x = c0 / n0
    let zRaw = simd_cross(x, c1 / n1)
    let zLen = hypot(hypot(zRaw.x, zRaw.y), zRaw.z)
    guard zLen.isFinite, zLen > 1e-6 else {
      return (.identity, false)
    }
    let z = zRaw / zLen
    let y = simd_cross(z, x)
    return (MotionWireV3.Rotation6D(x, y), true)
  }

  /// Applies gentle, anatomically safe Sze (2022) HKSL non-manual reinforcement on top of decoded motion:
  /// - `negBackwardTilt`: smooth clause-final backward head pitch (strictly zero yaw/headshake for HKSL!).
  /// - `polarBrowRaise` / `whBrowRaiseGaze` / `topicBrowRaise`: subtle brow-raise reinforcement in `[0, 1]`.
  /// - `conditionalBrowForward`: subtle forward head nod + brow raise on clause opening.
  private static func applyAuthenticHKSLNMMReinforcement(
    frameIndex: Int,
    totalFrames: Int,
    nmm: HKSLNMMControlsV2,
    rotations: inout [MotionWireV3.Rotation6D],
    face: inout [Double]
  ) {
    guard totalFrames > 1, rotations.count == 55, face.count == 52 else { return }
    let u = Double(frameIndex) / Double(totalFrames - 1)

    // Smooth raised-cosine envelope in [0, 1] over [start, end]
    func envelope(_ start: Double, _ end: Double) -> Double {
      guard u >= start, u <= end, end > start else { return 0 }
      let p = (u - start) / (end - start)
      return 0.5 - 0.5 * cos(2.0 * Double.pi * p)
    }

    var headPitchDeltaRad: Double = 0
    if nmm.negBackwardTilt {
      // HKSL clause-final negation: gentle backward head tilt (-X pitch = chin slightly up/back), NO headshake.
      headPitchDeltaRad -= 0.13 * envelope(0.55, 0.98)
    }
    if nmm.conditionalBrowForward {
      // Conditional protasis: slight forward head lean during opening clause.
      headPitchDeltaRad += 0.09 * envelope(0.05, 0.55)
    }

    if abs(headPitchDeltaRad) > 1e-5, let baseMat = try? rotations[5].matrix() {
      let c = cos(headPitchDeltaRad)
      let s = sin(headPitchDeltaRad)
      let rx = simd_double3x3(columns: (
        SIMD3<Double>(1, 0, 0),
        SIMD3<Double>(0, c, s),
        SIMD3<Double>(0, -s, c)
      ))
      let combined = baseMat * rx
      rotations[5] = MotionWireV3.Rotation6D(combined.columns.0, combined.columns.1)
    }

    let browEnv: Double
    if nmm.polarBrowRaise || nmm.whBrowRaiseGaze {
      browEnv = envelope(0.10, 0.95) * 0.28
    } else if nmm.conditionalBrowForward || nmm.topicBrowRaise {
      browEnv = envelope(0.05, 0.55) * 0.22
    } else {
      browEnv = 0
    }
    if browEnv > 1e-5 {
      // ARKit indices: 2=browInnerUp, 3=browOuterUpLeft, 4=browOuterUpRight
      for idx in [2, 3, 4] {
        face[idx] = min(1.0, max(face[idx], face[idx] * 0.65 + browEnv))
      }
    }
  }

  private static func inspectModelSpec(
    cfmModel: MLModel,
    manifest: OfflineBundleManifest?,
    vaeUnscalesInternally: Bool
  ) -> ModelSpec {
    let inputs = cfmModel.modelDescription.inputDescriptionsByName
    let xShape = inputs["x_t"]?.multiArrayConstraint?.shape.map(\.intValue) ?? [1, 90, 112]
    let condShape = inputs["cond_tokens"]?.multiArrayConstraint?.shape.map(\.intValue) ?? [1, 64, 2560]
    let discShape = inputs["discourse_state"]?.multiArrayConstraint?.shape.map(\.intValue) ?? [1, 128]

    let frames = xShape.count >= 2 ? xShape[1] : (manifest?.optionalExports?.coremlFp16?.sampleFrames ?? 90)
    let latDim = xShape.count >= 3 ? xShape[2] : 112
    let condLen = condShape.count >= 2 ? condShape[1] : (manifest?.optionalExports?.coremlFp16?.sampleCondLen ?? 64)
    let condDim = condShape.count >= 3 ? condShape[2] : 2560
    let discDim = discShape.count >= 2 ? discShape[1] : 128

    return ModelSpec(
      frames: frames,
      latentDim: latDim,
      condLen: condLen,
      condDim: condDim,
      discourseDim: discDim,
      numSteps: defaultSteps,
      vaeUnscalesInternally: vaeUnscalesInternally
    )
  }

  private static func makeZeroedFloat32Array(shape: [Int]) throws -> MLMultiArray {
    let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
    let totalCount = max(arr.count, allocatedElementCount(for: arr))
    memset(arr.dataPointer, 0, totalCount * MemoryLayout<Float>.stride)
    return arr
  }

  private static func allocatedElementCount(for arr: MLMultiArray) -> Int {
    guard !arr.shape.isEmpty, arr.shape.count == arr.strides.count else { return arr.count }
    var maxIndex = 0
    for (dim, stride) in zip(arr.shape, arr.strides) {
      let d = dim.intValue
      if d > 1 {
        maxIndex += (d - 1) * stride.intValue
      }
    }
    return max(arr.count, maxIndex + 1)
  }

  @inline(__always)
  private static func readFloat(_ arr: MLMultiArray, offset: Int) -> Float {
    switch arr.dataType {
    case .float32:
      return arr.dataPointer.assumingMemoryBound(to: Float.self)[offset]
    case .float16:
      return Float(arr.dataPointer.assumingMemoryBound(to: Float16.self)[offset])
    case .double:
      return Float(arr.dataPointer.assumingMemoryBound(to: Double.self)[offset])
    default:
      return arr[offset].floatValue
    }
  }
}
