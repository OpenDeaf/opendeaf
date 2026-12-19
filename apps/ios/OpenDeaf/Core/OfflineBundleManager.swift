import Combine
import CoreML
import CryptoKit
import Foundation

// MARK: - Edge Bundle Manifest Contract (`opendeaf.edge.bundle.v1`)

/// Disk budget breakdown written by `scripts/export_edge_offline_bundle.py`.
public struct OfflineDiskBudget: Codable, Equatable, Sendable {
  public let plannerInt4Mb: Double
  public let mlxInt4Mb: Double?
  public let cfmFp16Mb: Double
  public let vaeFp16Mb: Double
  public let latentStatsMb: Double?
  public let lexiconMb: Double
  public let edgeRuntimesMb: Double?
  public let coreComponentsSumMb: Double?
  public let uncompressedFp32Mb: Double?
  public let totalCompressionVsFp32: Double?
  public let budgetTargetMb: Double?
  public let totalBundleMb: Double
  public let withinBudget: Bool?

  private enum CodingKeys: String, CodingKey {
    case plannerInt4Mb = "planner_int4_mb"
    case mlxInt4Mb = "mlx_int4_mb"
    case cfmFp16Mb = "cfm_fp16_mb"
    case vaeFp16Mb = "vae_fp16_mb"
    case latentStatsMb = "latent_stats_mb"
    case lexiconMb = "lexicon_mb"
    case edgeRuntimesMb = "edge_runtimes_mb"
    case coreComponentsSumMb = "core_components_sum_mb"
    case uncompressedFp32Mb = "uncompressed_fp32_mb"
    case totalCompressionVsFp32 = "total_compression_vs_fp32"
    case budgetTargetMb = "budget_target_mb"
    case totalBundleMb = "total_bundle_mb"
    case withinBudget = "within_budget"
  }

  public init(
    plannerInt4Mb: Double,
    mlxInt4Mb: Double? = nil,
    cfmFp16Mb: Double,
    vaeFp16Mb: Double,
    latentStatsMb: Double? = nil,
    lexiconMb: Double,
    edgeRuntimesMb: Double? = nil,
    coreComponentsSumMb: Double? = nil,
    uncompressedFp32Mb: Double? = nil,
    totalCompressionVsFp32: Double? = nil,
    budgetTargetMb: Double? = 590.0,
    totalBundleMb: Double,
    withinBudget: Bool? = nil
  ) {
    self.plannerInt4Mb = plannerInt4Mb
    self.mlxInt4Mb = mlxInt4Mb
    self.cfmFp16Mb = cfmFp16Mb
    self.vaeFp16Mb = vaeFp16Mb
    self.latentStatsMb = latentStatsMb
    self.lexiconMb = lexiconMb
    self.edgeRuntimesMb = edgeRuntimesMb
    self.coreComponentsSumMb = coreComponentsSumMb
    self.uncompressedFp32Mb = uncompressedFp32Mb
    self.totalCompressionVsFp32 = totalCompressionVsFp32
    self.budgetTargetMb = budgetTargetMb
    self.totalBundleMb = totalBundleMb
    self.withinBudget = withinBudget
  }

  public var effectiveTargetMb: Double {
    budgetTargetMb ?? 590.0
  }

  public var isWithinBudget: Bool {
    withinBudget ?? (totalBundleMb <= effectiveTargetMb)
  }

  /// Displays `mlx_int4_mb` for Apple-native bundles, falling back to `planner_int4_mb`.
  public var effectivePlannerMb: Double {
    if let mlx = mlxInt4Mb, mlx > 0 { return mlx }
    return plannerInt4Mb
  }

  /// Displays CoreML runtime footprint (`edge_runtimes_mb`) when Apple-native, else `cfm + vae`.
  public var effectiveMotionRuntimeMb: Double {
    if let edge = edgeRuntimesMb, edge > 0 { return edge }
    return cfmFp16Mb + vaeFp16Mb
  }
}

public struct OfflinePlannerQuantizationSummary: Codable, Equatable, Sendable {
  public let format: String?
  public let totalFp32Bytes: Int?

  private enum CodingKeys: String, CodingKey {
    case format
    case totalFp32Bytes = "total_fp32_bytes"
  }
}

public struct OfflinePlannerComponent: Codable, Equatable, Sendable {
  public let dir: String
  public let weightsFile: String
  public let quantizationConfig: String?
  public let configFile: String
  public let tokenizerFiles: [String]
  public let stripVisual: Bool
  public let loraMerged: Bool
  public let loraSha256: String?
  public let quantization: OfflinePlannerQuantizationSummary?

  private enum CodingKeys: String, CodingKey {
    case dir
    case weightsFile = "weights_file"
    case quantizationConfig = "quantization_config"
    case configFile = "config_file"
    case tokenizerFiles = "tokenizer_files"
    case stripVisual = "strip_visual"
    case loraMerged = "lora_merged"
    case loraSha256 = "lora_sha256"
    case quantization
  }
}

public struct OfflineMotionComponent: Codable, Equatable, Sendable {
  public let weightsFile: String
  public let configFile: String?
  public let dtype: String

  private enum CodingKeys: String, CodingKey {
    case weightsFile = "weights_file"
    case configFile = "config_file"
    case dtype
  }
}

public struct OfflineLexiconComponent: Codable, Equatable, Sendable {
  public let bankFile: String?

  private enum CodingKeys: String, CodingKey {
    case bankFile = "bank_file"
  }
}

public struct OfflineBundleComponents: Codable, Equatable, Sendable {
  public let planner: OfflinePlannerComponent
  public let motionCfm: OfflineMotionComponent
  public let motionVae: OfflineMotionComponent
  public let latentStats: OfflineMotionComponent
  public let lexicon: OfflineLexiconComponent

  private enum CodingKeys: String, CodingKey {
    case planner
    case motionCfm = "motion_cfm"
    case motionVae = "motion_vae"
    case latentStats = "latent_stats"
    case lexicon
  }
}

public struct OfflineOptionalExportStatus: Codable, Equatable, Sendable {
  public let status: String
  public let dependency: String?
  public let precision: String?
  public let cfmPrecision: String?
  public let vaePrecision: String?
  public let sampleFrames: Int?
  public let sampleCondLen: Int?
  public let path: String?
  public let motionVaeDecode: String?
  public let motionCfmStep: String?
  public let sizeMb: Double?
  public let error: String?

  private enum CodingKeys: String, CodingKey {
    case status
    case dependency
    case precision
    case cfmPrecision = "cfm_precision"
    case vaePrecision = "vae_precision"
    case sampleFrames = "sample_frames"
    case sampleCondLen = "sample_cond_len"
    case path
    case motionVaeDecode = "motion_vae_decode"
    case motionCfmStep = "motion_cfm_step"
    case sizeMb = "size_mb"
    case error
  }

  public var isExported: Bool {
    status == "exported"
  }
}

public struct OfflineBundleOptionalExports: Codable, Equatable, Sendable {
  public let mlxInt4: OfflineOptionalExportStatus?
  public let onnxFp16: OfflineOptionalExportStatus?
  public let coremlFp16: OfflineOptionalExportStatus?

  private enum CodingKeys: String, CodingKey {
    case mlxInt4 = "mlx_int4"
    case onnxFp16 = "onnx_fp16"
    case coremlFp16 = "coreml_fp16"
  }
}

/// Top-level manifest schema `opendeaf.edge.bundle.v1` from `bundle_manifest.json`.
public struct OfflineBundleManifest: Codable, Equatable, Sendable {
  public static let expectedSchema = "opendeaf.edge.bundle.v1"

  public let schema: String
  public let modelName: String
  public let runtimeFormat: String?
  public let offline100Pct: Bool
  public let components: OfflineBundleComponents
  public let optionalExports: OfflineBundleOptionalExports?
  public let diskBudget: OfflineDiskBudget
  public let elapsedS: Double?

  private enum CodingKeys: String, CodingKey {
    case schema
    case modelName = "model_name"
    case runtimeFormat = "runtime_format"
    case offline100Pct = "offline_100pct"
    case components
    case optionalExports = "optional_exports"
    case diskBudget = "disk_budget"
    case elapsedS = "elapsed_s"
  }

  public var isAppleNativeBundle: Bool {
    runtimeFormat == "apple_mlx_coreml"
  }
}

// MARK: - Verification & CoreML Runtime Types

public enum OfflineBundleError: LocalizedError, Equatable, Sendable {
  case missingManifestJSON(String)
  case missingManifestSHA256(String)
  case malformedSHA256Line(lineNumber: Int, line: String)
  case unsupportedSchema(found: String, expected: String)
  case inventoryMismatch(missing: [String], extra: [String])
  case checksumMismatch(file: String, expected: String, actual: String)
  case coreMLModelNotFound(component: String)

  public var errorDescription: String? {
    switch self {
    case .missingManifestJSON(let path):
      return "Missing bundle_manifest.json in \(path)"
    case .missingManifestSHA256(let path):
      return "Missing MANIFEST.sha256 in \(path)"
    case .malformedSHA256Line(let lineNumber, _):
      return "Malformed entry in MANIFEST.sha256 at line \(lineNumber)"
    case .unsupportedSchema(let found, let expected):
      return "Unsupported bundle schema '\(found)' (expected '\(expected)')"
    case .inventoryMismatch(let missing, let extra):
      return "MANIFEST.sha256 file inventory mismatch (missing: \(missing.count), extra: \(extra.count))"
    case .checksumMismatch(let file, let expected, let actual):
      return "SHA-256 mismatch for \(file): expected \(expected.prefix(12))…, got \(actual.prefix(12))…"
    case .coreMLModelNotFound(let component):
      return "CoreML model not found in bundle for \(component)"
    }
  }
}

public struct OfflineBundleVerificationResult: Equatable, Sendable {
  public let bundleURL: URL
  public let manifest: OfflineBundleManifest
  public let verifiedFileCount: Int
  public let sha256ByRelativePath: [String: String]

  public var isWithinBudget: Bool {
    manifest.diskBudget.isWithinBudget
  }
}

public struct InstalledOfflineBundle: Identifiable, Equatable, Sendable {
  public let id: String
  public let name: String
  public let url: URL
  public let isAppBundled: Bool
  public let manifest: OfflineBundleManifest?
  public let verifiedFileCount: Int
  public let isVerified: Bool
  public let verificationError: String?
  public let hasCoreMLCFM: Bool
  public let hasCoreMLVAE: Bool
  public let hasMLXPlanner: Bool

  public init(
    id: String,
    name: String,
    url: URL,
    isAppBundled: Bool,
    manifest: OfflineBundleManifest?,
    verifiedFileCount: Int,
    isVerified: Bool,
    verificationError: String?,
    hasCoreMLCFM: Bool,
    hasCoreMLVAE: Bool,
    hasMLXPlanner: Bool = false
  ) {
    self.id = id
    self.name = name
    self.url = url
    self.isAppBundled = isAppBundled
    self.manifest = manifest
    self.verifiedFileCount = verifiedFileCount
    self.isVerified = isVerified
    self.verificationError = verificationError
    self.hasCoreMLCFM = hasCoreMLCFM
    self.hasCoreMLVAE = hasCoreMLVAE
    self.hasMLXPlanner = hasMLXPlanner
  }

  public var totalBundleMb: Double? {
    manifest?.diskBudget.totalBundleMb
  }

  public var canSynthesizeCoreML: Bool {
    isVerified && hasCoreMLCFM && hasCoreMLVAE
  }

  public var runtimeFormatLabel: String {
    if manifest?.isAppleNativeBundle == true || (hasCoreMLCFM && hasCoreMLVAE) {
      return hasMLXPlanner ? "Apple MLX + CoreML" : "CoreML ANE"
    }
    return "Offline Bundle"
  }
}

public enum OfflineBundleStatus: Equatable, Sendable {
  case notInstalled
  case scanning
  case verified(modelName: String, verifiedFiles: Int, totalMb: Double, withinBudget: Bool)
  case invalid(reason: String)

  public var isVerified: Bool {
    if case .verified = self { return true }
    return false
  }
}

public enum CoreMLRuntimeState: Equatable, Sendable {
  case notLoaded
  case loading
  case ready(cfmLoaded: Bool, vaeLoaded: Bool, computeUnitsLabel: String)
  case unavailable(reason: String)

  public var isReady: Bool {
    if case .ready(let cfm, let vae, _) = self {
      return cfm || vae
    }
    return false
  }
}

/// Holds loaded CoreML models configured for Apple Neural Engine + GPU (`.all`).
public final class LoadedOfflineCoreMLModels: @unchecked Sendable {
  public let cfmModel: MLModel?
  public let vaeModel: MLModel?
  public let cfmURL: URL?
  public let vaeURL: URL?
  public let computeUnits: MLComputeUnits

  public init(
    cfmModel: MLModel?,
    vaeModel: MLModel?,
    cfmURL: URL?,
    vaeURL: URL?,
    computeUnits: MLComputeUnits = .all
  ) {
    self.cfmModel = cfmModel
    self.vaeModel = vaeModel
    self.cfmURL = cfmURL
    self.vaeURL = vaeURL
    self.computeUnits = computeUnits
  }
}

// MARK: - Offline Bundle Manager

/// Phase 2 Airplane-Mode Offline Mobile Runtime Manager.
///
/// Discovers installed `.opendeaf` bundles in `Application Support/OpenDeaf/Bundles/` (and app resources),
/// verifies every file's SHA-256 digest against `MANIFEST.sha256` with Apple `CryptoKit`, reports exact
/// `<590 MB` disk budgets from `bundle_manifest.json`, and compiles/loads CoreML FP16 MotionCFM & MotionVAE
/// models targeting Apple Neural Engine + GPU (`.all`).
@MainActor
public final class OfflineBundleManager: ObservableObject {
  public static let offlineModeDefaultsKey = "OpenDeaf.offlineModeEnabled"

  @Published public var offlineModeEnabled: Bool {
    didSet {
      userDefaults.set(offlineModeEnabled, forKey: Self.offlineModeDefaultsKey)
    }
  }
  @Published public private(set) var installedBundles: [InstalledOfflineBundle] = []
  @Published public private(set) var activeBundle: InstalledOfflineBundle?
  @Published public private(set) var verificationState: OfflineBundleStatus = .notInstalled
  @Published public private(set) var coreMLState: CoreMLRuntimeState = .notLoaded
  @Published public private(set) var isBusy = false

  public private(set) var loadedCoreML: LoadedOfflineCoreMLModels?
  public private(set) var activeSynthesizer: OfflineMotionSynthesizer?

  private let userDefaults: UserDefaults
  private let searchDirectories: [URL]
  private let appBundle: Bundle

  public init(
    userDefaults: UserDefaults = .standard,
    searchDirectories: [URL]? = nil,
    appBundle: Bundle = .main,
    autoScan: Bool = true
  ) {
    self.userDefaults = userDefaults
    self.appBundle = appBundle
    self.offlineModeEnabled = userDefaults.bool(forKey: Self.offlineModeDefaultsKey)
    self.searchDirectories = searchDirectories ?? Self.defaultBundlesDirectories(appBundle: appBundle)
    if autoScan {
      scanInstalledBundles()
    }
  }

  /// Primary user-writable installation path: `Application Support/OpenDeaf/Bundles/`.
  public static var applicationSupportBundlesDirectory: URL {
    let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
      ?? FileManager.default.temporaryDirectory
    return base
      .appendingPathComponent("OpenDeaf", isDirectory: true)
      .appendingPathComponent("Bundles", isDirectory: true)
  }

  /// User-accessible Files app drop folder: `Documents/OpenDeaf/Bundles/`.
  public static var documentsBundlesDirectory: URL {
    let base = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
      ?? FileManager.default.temporaryDirectory
    return base
      .appendingPathComponent("OpenDeaf", isDirectory: true)
      .appendingPathComponent("Bundles", isDirectory: true)
  }

  public static func defaultBundlesDirectories(appBundle: Bundle = .main) -> [URL] {
    var dirs = [applicationSupportBundlesDirectory, documentsBundlesDirectory]
    if let resourceURL = appBundle.resourceURL {
      dirs.append(resourceURL)
      dirs.append(resourceURL.appendingPathComponent("Bundles", isDirectory: true))
    }
    return dirs
  }

  public var activeDiskBudget: OfflineDiskBudget? {
    activeBundle?.manifest?.diskBudget
  }

  /// True when a SHA-256 verified bundle containing both `MotionCFMStep` and `MotionVAEDecode` CoreML
  /// models is installed locally and ready to synthesize 3D HKSL in Airplane Mode.
  public var canSynthesizeOffline: Bool {
    activeBundle?.canSynthesizeCoreML == true
  }

  /// Creates an `MLXSwiftPlannerAdapter` pointed at the active verified bundle's `planner/mlx_int4/`
  /// directory (falling back seamlessly to `DeterministicOfflineHKSLPlanner` if MLXLLM isn't linked).
  public func makeActivePlanner() -> MLXSwiftPlannerAdapter {
    let mlxDir = activeBundle.flatMap { Self.discoverMLXPlannerDirectory(in: $0.url, manifest: $0.manifest) }
    return MLXSwiftPlannerAdapter(mlxModelDirectory: mlxDir)
  }

  /// Scans `Application Support/OpenDeaf/Bundles/` and app bundle resources for `.opendeaf` bundles
  /// and verifies each bundle's `bundle_manifest.json` + `MANIFEST.sha256`.
  public func scanInstalledBundles() {
    verificationState = .scanning
    let fm = FileManager.default
    var discoveredURLs = [URL]()
    var seenPaths = Set<String>()

    for root in searchDirectories {
      var isDir: ObjCBool = false
      guard fm.fileExists(atPath: root.path, isDirectory: &isDir), isDir.boolValue else { continue }

      // Direct bundle root check
      if fm.fileExists(atPath: root.appendingPathComponent("bundle_manifest.json").path) {
        let canonical = root.standardizedFileURL.path
        if seenPaths.insert(canonical).inserted {
          discoveredURLs.append(root)
        }
      }

      if let entries = try? fm.contentsOfDirectory(
        at: root,
        includingPropertiesForKeys: [.isDirectoryKey],
        options: [.skipsHiddenFiles]
      ) {
        for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
          guard (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { continue }
          let isOpenDeafExt = entry.pathExtension.lowercased() == "opendeaf"
          let hasManifest = fm.fileExists(atPath: entry.appendingPathComponent("bundle_manifest.json").path)
          guard isOpenDeafExt || hasManifest else { continue }
          let canonical = entry.standardizedFileURL.path
          if seenPaths.insert(canonical).inserted {
            discoveredURLs.append(entry)
          }
        }
      }
    }

    let resourceRootPath = appBundle.resourceURL?.standardizedFileURL.path
    var scanned = [InstalledOfflineBundle]()

    for url in discoveredURLs {
      let isAppBundled = resourceRootPath.map { url.standardizedFileURL.path.hasPrefix($0) } ?? false
      do {
        let verified = try Self.verifyBundle(at: url)
        let coreML = Self.discoverCoreMLArtifacts(in: url, manifest: verified.manifest)
        let hasMLX = Self.discoverMLXPlannerDirectory(in: url, manifest: verified.manifest) != nil
        scanned.append(
          InstalledOfflineBundle(
            id: url.standardizedFileURL.path,
            name: verified.manifest.modelName,
            url: url,
            isAppBundled: isAppBundled,
            manifest: verified.manifest,
            verifiedFileCount: verified.verifiedFileCount,
            isVerified: true,
            verificationError: nil,
            hasCoreMLCFM: coreML.cfmURL != nil,
            hasCoreMLVAE: coreML.vaeURL != nil,
            hasMLXPlanner: hasMLX
          )
        )
      } catch {
        let fallbackManifest = try? Self.decodeManifest(at: url)
        let coreML = Self.discoverCoreMLArtifacts(in: url, manifest: fallbackManifest)
        let hasMLX = Self.discoverMLXPlannerDirectory(in: url, manifest: fallbackManifest) != nil
        scanned.append(
          InstalledOfflineBundle(
            id: url.standardizedFileURL.path,
            name: fallbackManifest?.modelName ?? url.deletingPathExtension().lastPathComponent,
            url: url,
            isAppBundled: isAppBundled,
            manifest: fallbackManifest,
            verifiedFileCount: 0,
            isVerified: false,
            verificationError: error.localizedDescription,
            hasCoreMLCFM: coreML.cfmURL != nil,
            hasCoreMLVAE: coreML.vaeURL != nil,
            hasMLXPlanner: hasMLX
          )
        )
      }
    }

    installedBundles = scanned
    if let best = scanned.first(where: \.isVerified) ?? scanned.first {
      activeBundle = best
      if best.isVerified, let manifest = best.manifest {
        verificationState = .verified(
          modelName: manifest.modelName,
          verifiedFiles: best.verifiedFileCount,
          totalMb: manifest.diskBudget.totalBundleMb,
          withinBudget: manifest.diskBudget.isWithinBudget
        )
      } else {
        verificationState = .invalid(reason: best.verificationError ?? "Bundle verification failed")
      }
    } else {
      activeBundle = nil
      verificationState = .notInstalled
    }
  }

  /// Loads compiled (or compiles on-demand) CoreML FP16 `MotionCFM` and `MotionVAE` models
  /// from the active verified `.opendeaf` bundle using `.all` compute units (ANE + GPU + CPU).
  @discardableResult
  public func loadActiveBundleCoreMLModels() async -> CoreMLRuntimeState {
    guard let bundle = activeBundle, bundle.isVerified else {
      let state: CoreMLRuntimeState = .unavailable(reason: "尚未安裝已通過 SHA-256 驗證的 .opendeaf 離線模型包")
      coreMLState = state
      activeSynthesizer = nil
      return state
    }

    isBusy = true
    coreMLState = .loading
    defer { isBusy = false }

    do {
      let loaded = try await Self.loadCoreMLModels(from: bundle.url, manifest: bundle.manifest)
      loadedCoreML = loaded
      if loaded.cfmModel != nil && loaded.vaeModel != nil {
        activeSynthesizer = try OfflineMotionSynthesizer(
          loadedModels: loaded,
          manifest: bundle.manifest,
          bundleURL: bundle.url
        )
      } else {
        activeSynthesizer = nil
      }
      let state: CoreMLRuntimeState = .ready(
        cfmLoaded: loaded.cfmModel != nil,
        vaeLoaded: loaded.vaeModel != nil,
        computeUnitsLabel: "ANE + GPU (.all)"
      )
      coreMLState = state
      return state
    } catch {
      loadedCoreML = nil
      activeSynthesizer = nil
      let state: CoreMLRuntimeState = .unavailable(reason: error.localizedDescription)
      coreMLState = state
      return state
    }
  }

  /// Lazily compiles/loads CoreML models for the active verified bundle and returns the ready synthesizer.
  public func ensureSynthesizerReady() async throws -> OfflineMotionSynthesizer {
    if let existing = activeSynthesizer {
      return existing
    }
    let state = await loadActiveBundleCoreMLModels()
    if let ready = activeSynthesizer {
      return ready
    }
    switch state {
    case .unavailable(let reason):
      throw OfflineBundleError.coreMLModelNotFound(component: reason)
    default:
      throw OfflineBundleError.coreMLModelNotFound(component: "MotionCFMStep + MotionVAEDecode")
    }
  }

  public func unloadCoreMLModels() {
    loadedCoreML = nil
    activeSynthesizer = nil
    coreMLState = .notLoaded
  }

  // MARK: - Static CryptoKit SHA-256 Verifier (Matches `verify_edge_bundle_manifest`)

  /// Computes lowercase hex SHA-256 of any file using streaming reads (`CryptoKit.SHA256`)
  /// so large quantized weights (480+ MB) stay within tight iOS memory budgets.
  public nonisolated static func sha256Hex(of fileURL: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: fileURL)
    defer { try? handle.close() }
    var hasher = SHA256()
    while true {
      let chunk: Data? = try autoreleasepool {
        try handle.read(upToCount: 1_048_576)
      }
      guard let chunk, !chunk.isEmpty else { break }
      hasher.update(data: chunk)
    }
    let digest = hasher.finalize()
    return digest.map { String(format: "%02x", $0) }.joined()
  }

  /// Decodes and schema-validates `bundle_manifest.json` (`opendeaf.edge.bundle.v1`).
  public nonisolated static func decodeManifest(at bundleURL: URL) throws -> OfflineBundleManifest {
    let manifestURL = bundleURL.appendingPathComponent("bundle_manifest.json")
    guard FileManager.default.fileExists(atPath: manifestURL.path) else {
      throw OfflineBundleError.missingManifestJSON(bundleURL.path)
    }
    let data = try Data(contentsOf: manifestURL)
    let manifest = try JSONDecoder().decode(OfflineBundleManifest.self, from: data)
    guard manifest.schema == OfflineBundleManifest.expectedSchema else {
      throw OfflineBundleError.unsupportedSchema(
        found: manifest.schema,
        expected: OfflineBundleManifest.expectedSchema
      )
    }
    return manifest
  }

  /// Parses `MANIFEST.sha256` lines formatted as `<64-hex-sha256>  <relative-posix-path>`.
  public nonisolated static func parseManifestSHA256(_ content: String) throws -> [String: String] {
    var expected = [String: String]()
    let lines = content.components(separatedBy: .newlines)
    for (idx, rawLine) in lines.enumerated() {
      let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
      if line.isEmpty { continue }
      guard let range = line.range(of: "  ") else {
        throw OfflineBundleError.malformedSHA256Line(lineNumber: idx + 1, line: line)
      }
      let digest = String(line[..<range.lowerBound]).lowercased()
      let relPath = String(line[range.upperBound...])
      guard digest.count == 64,
            digest.allSatisfy({ ("0"..."9").contains($0) || ("a"..."f").contains($0) }),
            !relPath.isEmpty
      else {
        throw OfflineBundleError.malformedSHA256Line(lineNumber: idx + 1, line: line)
      }
      expected[relPath] = digest
    }
    return expected
  }

  /// Full integrity verification matching `scripts/export_edge_offline_bundle.py:verify_edge_bundle_manifest`.
  ///
  /// Checks:
  /// 1. Both `MANIFEST.sha256` and `bundle_manifest.json` exist.
  /// 2. Every regular file in the bundle (excluding `MANIFEST.sha256`) matches the exact inventory.
  /// 3. Every file's streaming `CryptoKit.SHA256` matches its digest in `MANIFEST.sha256`.
  /// 4. `bundle_manifest.json` decodes cleanly with `schema == "opendeaf.edge.bundle.v1"`.
  public nonisolated static func verifyBundle(at bundleURL: URL) throws -> OfflineBundleVerificationResult {
    let fm = FileManager.default
    let root = bundleURL.standardizedFileURL
    let shaURL = root.appendingPathComponent("MANIFEST.sha256")
    let manifestURL = root.appendingPathComponent("bundle_manifest.json")

    guard fm.fileExists(atPath: shaURL.path) else {
      throw OfflineBundleError.missingManifestSHA256(root.path)
    }
    guard fm.fileExists(atPath: manifestURL.path) else {
      throw OfflineBundleError.missingManifestJSON(root.path)
    }

    let shaText = try String(contentsOf: shaURL, encoding: .utf8)
    let expected = try parseManifestSHA256(shaText)

    // Enumerate all regular files relative to root (matching Python Path.rglob("*"), excluding MANIFEST.sha256).
    let actualFiles = try listRegularFilesRelative(under: root)
    let expectedSet = Set(expected.keys)
    let actualSet = Set(actualFiles)
    if expectedSet != actualSet {
      let missing = expectedSet.subtracting(actualSet).sorted()
      let extra = actualSet.subtracting(expectedSet).sorted()
      throw OfflineBundleError.inventoryMismatch(missing: missing, extra: extra)
    }

    for relPath in expected.keys.sorted() {
      let fileURL = root.appendingPathComponent(relPath)
      let got = try sha256Hex(of: fileURL)
      if got != expected[relPath] {
        throw OfflineBundleError.checksumMismatch(
          file: relPath,
          expected: expected[relPath] ?? "",
          actual: got
        )
      }
    }

    let manifest = try decodeManifest(at: root)
    return OfflineBundleVerificationResult(
      bundleURL: root,
      manifest: manifest,
      verifiedFileCount: expected.count,
      sha256ByRelativePath: expected
    )
  }

  private nonisolated static func listRegularFilesRelative(under root: URL) throws -> [String] {
    let fm = FileManager.default
    let rootPath = root.standardizedFileURL.resolvingSymlinksInPath().path
    let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"

    guard let enumerator = fm.enumerator(
      at: root,
      includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
      options: []
    ) else {
      return []
    }

    var results = [String]()
    for case let fileURL as URL in enumerator {
      let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey])
      guard values.isRegularFile == true else { continue }
      if fileURL.lastPathComponent == "MANIFEST.sha256" && fileURL.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath().path == rootPath {
        continue
      }
      let resolvedPath = fileURL.standardizedFileURL.resolvingSymlinksInPath().path
      if resolvedPath.hasPrefix(prefix) {
        let rel = String(resolvedPath.dropFirst(prefix.count))
        results.append(rel)
      }
    }
    return results.sorted()
  }

  // MARK: - CoreML & MLX Artifact Discovery + ANE+GPU Loading

  public nonisolated static func discoverMLXPlannerDirectory(
    in bundleURL: URL,
    manifest: OfflineBundleManifest? = nil
  ) -> URL? {
    let fm = FileManager.default
    var candidates = [URL]()
    if let weightsRel = manifest?.components.planner.weightsFile, !weightsRel.isEmpty {
      candidates.append(bundleURL.appendingPathComponent(weightsRel, isDirectory: true))
    }
    candidates.append(
      bundleURL
        .appendingPathComponent("planner", isDirectory: true)
        .appendingPathComponent("mlx_int4", isDirectory: true)
    )
    for dir in candidates {
      var isDir: ObjCBool = false
      guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else { continue }
      if fm.fileExists(atPath: dir.appendingPathComponent("model.safetensors").path),
         fm.fileExists(atPath: dir.appendingPathComponent("config.json").path)
      {
        return dir
      }
    }
    return nil
  }

  public nonisolated static func discoverCoreMLArtifacts(
    in bundleURL: URL,
    manifest: OfflineBundleManifest? = nil
  ) -> (cfmURL: URL?, vaeURL: URL?) {
    let fm = FileManager.default
    let coreMLDir = bundleURL
      .appendingPathComponent("edge_runtimes", isDirectory: true)
      .appendingPathComponent("coreml", isDirectory: true)

    var cfmCandidates = [String]()
    var vaeCandidates = [String]()
    if let explicitCfm = manifest?.optionalExports?.coremlFp16?.motionCfmStep, !explicitCfm.isEmpty {
      cfmCandidates.append(explicitCfm)
      let stem = (explicitCfm as NSString).deletingPathExtension
      cfmCandidates.append("\(stem).mlmodelc")
    }
    if let explicitVae = manifest?.optionalExports?.coremlFp16?.motionVaeDecode, !explicitVae.isEmpty {
      vaeCandidates.append(explicitVae)
      let stem = (explicitVae as NSString).deletingPathExtension
      vaeCandidates.append("\(stem).mlmodelc")
    }
    if let cfmWeights = manifest?.components.motionCfm.weightsFile,
       cfmWeights.hasSuffix(".mlpackage") || cfmWeights.hasSuffix(".mlmodelc")
    {
      cfmCandidates.append(cfmWeights)
    }
    if let vaeWeights = manifest?.components.motionVae.weightsFile,
       vaeWeights.hasSuffix(".mlpackage") || vaeWeights.hasSuffix(".mlmodelc")
    {
      vaeCandidates.append(vaeWeights)
    }

    // Prefer already-compiled .mlmodelc over .mlpackage; support both exporter names & short names.
    cfmCandidates.append(contentsOf: [
      "MotionCFMStep.mlmodelc", "MotionCFM.mlmodelc",
      "MotionCFMStep.mlpackage", "MotionCFM.mlpackage",
    ])
    vaeCandidates.append(contentsOf: [
      "MotionVAEDecode.mlmodelc", "MotionVAE.mlmodelc",
      "MotionVAEDecode.mlpackage", "MotionVAE.mlpackage",
    ])

    func firstExisting(names: [String]) -> URL? {
      for dir in [coreMLDir, bundleURL] {
        for name in names {
          let candidate = dir.appendingPathComponent(name)
          if fm.fileExists(atPath: candidate.path) {
            return candidate
          }
        }
      }
      return nil
    }

    return (
      cfmURL: firstExisting(names: cfmCandidates),
      vaeURL: firstExisting(names: vaeCandidates)
    )
  }

  /// Persistent cache directory outside the verified `.opendeaf` bundle so compiled `.mlmodelc`
  /// directories never mutate `MANIFEST.sha256` inventory.
  private nonisolated static func compiledCoreMLCacheURL(for sourceURL: URL) -> URL? {
    let fm = FileManager.default
    let cacheBase = fm.urls(for: .cachesDirectory, in: .userDomainMask).first
      ?? fm.temporaryDirectory
    let cacheRoot = cacheBase.appendingPathComponent("OpenDeafCoreMLCache", isDirectory: true)
    let stem = sourceURL.deletingPathExtension().lastPathComponent
    let mtime = (try? sourceURL.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate?.timeIntervalSince1970) ?? 0
    let fingerprint = SHA256.hash(data: Data("\(sourceURL.standardizedFileURL.path)|\(Int(mtime))".utf8))
      .prefix(8)
      .map { String(format: "%02x", $0) }
      .joined()
    return cacheRoot.appendingPathComponent("\(stem)-\(fingerprint).mlmodelc", isDirectory: true)
  }

  /// Compiles (if `.mlpackage`, caching compiled `.mlmodelc` in Caches) and loads CoreML models
  /// using `.all` compute units (Apple Neural Engine + GPU + CPU).
  public nonisolated static func loadCoreMLModels(
    from bundleURL: URL,
    manifest: OfflineBundleManifest? = nil
  ) async throws -> LoadedOfflineCoreMLModels {
    let artifacts = discoverCoreMLArtifacts(in: bundleURL, manifest: manifest)
    guard artifacts.cfmURL != nil || artifacts.vaeURL != nil else {
      throw OfflineBundleError.coreMLModelNotFound(component: "MotionCFM / MotionVAE")
    }

    let config = MLModelConfiguration()
    config.computeUnits = .all

    func compileAndLoad(_ url: URL?) async throws -> (MLModel?, URL?) {
      guard let url else { return (nil, nil) }
      let ext = url.pathExtension.lowercased()
      let compiledURL: URL
      if ext == "mlmodelc" {
        compiledURL = url
      } else if let cached = compiledCoreMLCacheURL(for: url),
                FileManager.default.fileExists(atPath: cached.path)
      {
        compiledURL = cached
      } else {
        let tempCompiled = try await MLModel.compileModel(at: url)
        if let cached = compiledCoreMLCacheURL(for: url) {
          let fm = FileManager.default
          try? fm.createDirectory(at: cached.deletingLastPathComponent(), withIntermediateDirectories: true)
          try? fm.removeItem(at: cached)
          do {
            try fm.moveItem(at: tempCompiled, to: cached)
            compiledURL = cached
          } catch {
            compiledURL = tempCompiled
          }
        } else {
          compiledURL = tempCompiled
        }
      }
      let model = try MLModel(contentsOf: compiledURL, configuration: config)
      return (model, compiledURL)
    }

    let (cfmModel, cfmCompiledURL) = try await compileAndLoad(artifacts.cfmURL)
    let (vaeModel, vaeCompiledURL) = try await compileAndLoad(artifacts.vaeURL)

    return LoadedOfflineCoreMLModels(
      cfmModel: cfmModel,
      vaeModel: vaeModel,
      cfmURL: cfmCompiledURL,
      vaeURL: vaeCompiledURL,
      computeUnits: .all
    )
  }
}
