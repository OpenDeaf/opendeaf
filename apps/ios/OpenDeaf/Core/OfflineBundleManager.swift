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
  public let manifestSHA256: String
  public let usedReceipt: Bool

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
  public let manifestSHA256: String?
  let mlxDirectory: URL?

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
    hasMLXPlanner: Bool = false,
    manifestSHA256: String? = nil,
    mlxDirectory: URL? = nil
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
    self.manifestSHA256 = manifestSHA256
    self.mlxDirectory = mlxDirectory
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
    if case .ready(_, let vae, _) = self {
      return vae
    }
    return false
  }
}

/// Immutable Core ML handles shared between the loader and the synthesis actor.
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
/// models with compute units selected per component.
@MainActor
public final class OfflineBundleManager: ObservableObject {
  public static let offlineModeDefaultsKey = "OpenDeaf.offlineModeEnabled"

  @Published public var offlineModeEnabled: Bool {
    didSet {
      userDefaults.set(offlineModeEnabled, forKey: Self.offlineModeDefaultsKey)
      if offlineModeEnabled { preloadIfNeeded() }
    }
  }
  @Published public private(set) var installedBundles: [InstalledOfflineBundle] = []
  @Published public private(set) var activeBundle: InstalledOfflineBundle?
  @Published public private(set) var verificationState: OfflineBundleStatus = .notInstalled
  @Published public private(set) var coreMLState: CoreMLRuntimeState = .notLoaded
  public var isBusy: Bool { verificationState == .scanning || coreMLState == .loading }
  public private(set) var loadDurationMs: Double = 0

  private var scanTask: Task<Void, Never>?
  private var loadTask: Task<Void, Never>?
  private var warmCFMTask: Task<Void, Never>?
  private var loadID = UUID()
  private var planner = MLXSwiftPlannerAdapter()
  private var startedAt: TimeInterval = 0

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
    planner
  }

  public func preloadIfNeeded() {
    guard !isBusy, activeSynthesizer == nil else { return }
    scanInstalledBundles()
  }

  func waitForScan() async {
    await scanTask?.value
  }

  public func scanInstalledBundles(forceVerification: Bool = false) {
    guard scanTask == nil else { return }
    unloadCoreMLModels()
    startedAt = ProcessInfo.processInfo.systemUptime
    verificationState = .scanning
    let roots = searchDirectories
    let resources = appBundle.resourceURL?.standardizedFileURL.path
    scanTask = Task { [weak self] in
      do {
        let scanned = try await Self.withDeadline {
          Self.discover(in: roots, resources: resources, forceVerification: forceVerification)
        }
        guard let self else { return }
        self.scanTask = nil
        self.install(scanned)
        if self.canSynthesizeOffline { self.startLoading(includingScan: true) }
      } catch {
        guard let self else { return }
        self.scanTask = nil
        self.install([])
        self.verificationState = .invalid(reason: error.localizedDescription)
      }
    }
  }

  private nonisolated static func discover(
    in searchDirectories: [URL], resources resourceRootPath: String?, forceVerification: Bool
  ) -> [InstalledOfflineBundle] {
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

    var scanned = [InstalledOfflineBundle]()

    for url in discoveredURLs {
      if Task.isCancelled { break }
      let isAppBundled = resourceRootPath.map { url.standardizedFileURL.path.hasPrefix($0) } ?? false
      do {
        let verified = try Self.verifyBundle(at: url, forceVerification: forceVerification)
        let coreML = Self.discoverCoreMLArtifacts(in: url, manifest: verified.manifest)
        let mlx = Self.discoverMLXPlannerDirectory(in: url, manifest: verified.manifest)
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
            hasMLXPlanner: mlx != nil,
            manifestSHA256: verified.manifestSHA256,
            mlxDirectory: mlx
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

    return scanned
  }

  private func install(_ scanned: [InstalledOfflineBundle]) {
    installedBundles = scanned
    if let best = scanned.first(where: \.canSynthesizeCoreML) ?? scanned.first(where: \.isVerified) ?? scanned.first {
      planner = MLXSwiftPlannerAdapter(mlxModelDirectory: best.mlxDirectory)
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
      planner = MLXSwiftPlannerAdapter()
      activeBundle = nil
      verificationState = .notInstalled
    }
  }

  /// A Core ML compile may ignore cancellation. Do not wait for it at a task-group
  /// scope boundary. Closing this one-shot stream also discards any late result.
  nonisolated static func withDeadline<T: Sendable>(
    timeout: Duration = .seconds(45), operation: @escaping @Sendable () async throws -> T
  ) async throws -> T {
    let (stream, continuation) = AsyncThrowingStream<T, Error>.makeStream()
    let worker = Task.detached(priority: .userInitiated) {
      do {
        continuation.yield(try await operation())
        continuation.finish()
      } catch { continuation.finish(throwing: error) }
    }
    let timer = Task.detached {
      do { try await Task.sleep(for: timeout) } catch { return }
      continuation.finish(throwing: URLError(.timedOut))
    }
    defer { timer.cancel(); worker.cancel() }
    for try await result in stream { return result }
    throw CancellationError()
  }

  private func startLoading(includingScan: Bool = false) {
    guard loadTask == nil, let bundle = activeBundle, bundle.canSynthesizeCoreML,
          let digest = bundle.manifestSHA256 else { return }
    if !includingScan { startedAt = ProcessInfo.processInfo.systemUptime }
    let id = UUID()
    loadID = id
    coreMLState = .loading
    let cfm = Task {
      try await Self.withDeadline {
        try await Self.loadComponent(.cfm, from: bundle.url, manifest: bundle.manifest, digest: digest)
      }
    }
    loadTask = Task { [weak self] in
      do {
        let (models, synthesizer) = try await Self.withDeadline {
          async let decoder = Self.loadComponent(.vae, from: bundle.url, manifest: bundle.manifest, digest: digest)
          async let bank = OfflineLexiconBank.openIfPresent(fromBundleAt: bundle.url)
          let (vae, lexicon) = try await (decoder, bank)
          // Real lexicon clips go straight to the decoder. Only the fallback path needs CFM.
          let velocity = lexicon == nil ? try await cfm.value : nil
          let models = Self.models(cfm: velocity, vae: vae)
          let synth = try OfflineMotionSynthesizer(loadedModels: models, manifest: bundle.manifest,
                                                   bundleURL: bundle.url, lexiconBank: lexicon)
          return (models, synth)
        }
        guard let self, self.loadID == id else { cfm.cancel(); return }
        self.loadedCoreML = models
        self.activeSynthesizer = synthesizer
        self.loadDurationMs = (ProcessInfo.processInfo.systemUptime - self.startedAt) * 1000
        self.coreMLState = .ready(cfmLoaded: models.cfmModel != nil, vaeLoaded: true,
                                  computeUnitsLabel: Self.unitsLabel(bundle.manifest))
        if models.cfmModel == nil {
          self.warmCFMTask = Task { [weak self] in
            guard let velocity = try? await cfm.value, let self, self.loadID == id else { return }
            self.loadedCoreML = LoadedOfflineCoreMLModels(cfmModel: velocity.model, vaeModel: models.vaeModel,
                                                         cfmURL: velocity.url, vaeURL: models.vaeURL)
            self.coreMLState = .ready(cfmLoaded: true, vaeLoaded: true,
                                      computeUnitsLabel: Self.unitsLabel(bundle.manifest))
          }
        }
        self.loadTask = nil
      } catch {
        cfm.cancel()
        guard let self, self.loadID == id else { return }
        self.coreMLState = .unavailable(reason: error.localizedDescription)
        self.loadTask = nil
      }
    }
  }

  @discardableResult
  public func loadActiveBundleCoreMLModels(reload: Bool = false) async -> CoreMLRuntimeState {
    if reload && !isBusy { scanInstalledBundles() }
    await waitForScan()
    guard canSynthesizeOffline else {
      coreMLState = .unavailable(reason: "MotionCFMStep + MotionVAEDecode")
      return coreMLState
    }
    if activeSynthesizer == nil && !reload { startLoading() }
    await loadTask?.value
    return coreMLState
  }

  public func ensureSynthesizerReady() async throws -> OfflineMotionSynthesizer {
    await waitForScan()
    if case .notLoaded = coreMLState { startLoading() }
    await loadTask?.value
    if let ready = activeSynthesizer { return ready }
    if case .unavailable(let reason) = coreMLState {
      throw OfflineBundleError.coreMLModelNotFound(component: reason)
    }
    throw OfflineBundleError.coreMLModelNotFound(component: "MotionCFMStep + MotionVAEDecode")
  }

  public func unloadCoreMLModels() {
    loadID = UUID()
    warmCFMTask?.cancel()
    warmCFMTask = nil
    loadTask?.cancel()
    loadTask = nil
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
      try Task.checkCancellation()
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
            digest.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
            !relPath.isEmpty
      else {
        throw OfflineBundleError.malformedSHA256Line(lineNumber: idx + 1, line: line)
      }
      expected[relPath] = digest
    }
    return expected
  }

  private struct FileStamp: Codable, Equatable {
    let bytes: Int
    let modified: UInt64
  }

  private struct Receipt: Codable, Equatable {
    let bundlePath: String
    let manifestSHA256: String
    let files: [String: FileStamp]
  }

  private nonisolated static func digest(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }

  /// A receipt only skips hashing unchanged payloads. Always read the checksum
  /// manifest and compare the complete inventory, including newly added files.
  public nonisolated static func verifyBundle(
    at bundleURL: URL, forceVerification: Bool = false
  ) throws -> OfflineBundleVerificationResult {
    let fm = FileManager.default
    let root = bundleURL.standardizedFileURL.resolvingSymlinksInPath()
    let shaURL = root.appendingPathComponent("MANIFEST.sha256")
    guard fm.fileExists(atPath: shaURL.path) else {
      throw OfflineBundleError.missingManifestSHA256(root.path)
    }
    guard fm.fileExists(atPath: root.appendingPathComponent("bundle_manifest.json").path) else {
      throw OfflineBundleError.missingManifestJSON(root.path)
    }
    let bytes = try Data(contentsOf: shaURL)
    guard let text = String(data: bytes, encoding: .utf8) else { throw CocoaError(.fileReadCorruptFile) }
    let expected = try parseManifestSHA256(text)
    let hash = digest(bytes)
    let files = try inventory(under: root)
    let expectedSet = Set(expected.keys)
    let actualSet = Set(files.keys)
    guard expectedSet == actualSet else {
      throw OfflineBundleError.inventoryMismatch(missing: expectedSet.subtracting(actualSet).sorted(),
                                                 extra: actualSet.subtracting(expectedSet).sorted())
    }
    let receipt = Receipt(bundlePath: root.path, manifestSHA256: hash, files: files)
    let receiptURL = cacheDirectory(hash).appendingPathComponent("verified-\(digest(Data(root.path.utf8))).json")
    let hit = !forceVerification && (try? JSONDecoder().decode(Receipt.self, from: Data(contentsOf: receiptURL))) == receipt
    if !hit {
      try? fm.removeItem(at: receiptURL)
      for (path, wanted) in expected {
        let actual = try sha256Hex(of: root.appendingPathComponent(path))
        guard actual == wanted else {
          throw OfflineBundleError.checksumMismatch(file: path, expected: wanted, actual: actual)
        }
      }
      guard try inventory(under: root) == files, try Data(contentsOf: shaURL) == bytes else {
        throw CocoaError(.fileReadCorruptFile)
      }
    }
    let manifest = try decodeManifest(at: root)
    if !hit {
      try? fm.createDirectory(at: receiptURL.deletingLastPathComponent(), withIntermediateDirectories: true)
      try? JSONEncoder().encode(receipt).write(to: receiptURL, options: .atomic)
    }
    return OfflineBundleVerificationResult(bundleURL: root, manifest: manifest, verifiedFileCount: expected.count,
                                           sha256ByRelativePath: expected, manifestSHA256: hash, usedReceipt: hit)
  }

  private nonisolated static func inventory(under root: URL) throws -> [String: FileStamp] {
    let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey, .contentModificationDateKey]
    var failure: Error?
    guard let entries = FileManager.default.enumerator(at: root, includingPropertiesForKeys: Array(keys),
      errorHandler: { _, error in failure = error; return false }) else { throw CocoaError(.fileReadUnknown) }
    var result = [String: FileStamp]()
    for case let file as URL in entries {
      let info = try file.resourceValues(forKeys: keys)
      guard info.isSymbolicLink != true else { throw CocoaError(.fileReadCorruptFile) }
      guard info.isRegularFile == true else { continue }
      // FileManager may expand /var or /tmp to /private/... in enumerated URLs.
      let path = file.pathComponents.suffix(entries.level).joined(separator: "/")
      if path == "MANIFEST.sha256" { continue }
      guard let size = info.fileSize, let mtime = info.contentModificationDate else {
        throw CocoaError(.fileReadUnknown)
      }
      result[path] = FileStamp(bytes: size, modified: mtime.timeIntervalSinceReferenceDate.bitPattern)
    }
    if let failure { throw failure }
    return result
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
          let candidate = dir.appendingPathComponent(name).standardizedFileURL
          guard candidate.path.hasPrefix(bundleURL.standardizedFileURL.path + "/") else { continue }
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

  private nonisolated static func cacheDirectory(_ digest: String) -> URL {
    let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
      ?? FileManager.default.temporaryDirectory
    return base.appendingPathComponent("OpenDeafCoreML", isDirectory: true)
      .appendingPathComponent(digest, isDirectory: true)
  }

  enum Component: String, Sendable { case cfm = "MotionCFMStep", vae = "MotionVAEDecode" }

  /// Publish only complete compiler output via a same-volume rename. An interrupted
  /// compile can never leave a half-written directory at the cache key.
  nonisolated static func compiledModel(
    at source: URL, component: Component, digest: String,
    compile: (URL) async throws -> URL = { try await MLModel.compileModel(at: $0) }
  ) async throws -> URL {
    if source.pathExtension.lowercased() == "mlmodelc" { return source }
    let fm = FileManager.default
    let folder = cacheDirectory(digest)
    let target = folder.appendingPathComponent(component.rawValue + ".mlmodelc", isDirectory: true)
    if fm.fileExists(atPath: target.path) { return target }
    let compiled = try await compile(source)
    do {
      try fm.createDirectory(at: folder, withIntermediateDirectories: true)
      try fm.moveItem(at: compiled, to: target)
      return target
    } catch {
      // Another task can win the rename. A read-only/full cache can still run in memory.
      if fm.fileExists(atPath: target.path) {
        try? fm.removeItem(at: compiled)
        return target
      }
      return compiled
    }
  }

  private struct ComponentModel: @unchecked Sendable {
    let model: MLModel
    let url: URL
  }

  private nonisolated static func isFloat32VAE(_ manifest: OfflineBundleManifest?) -> Bool {
    let format = manifest?.optionalExports?.coremlFp16?.vaePrecision ?? manifest?.components.motionVae.dtype
    return format?.lowercased().contains("32") ?? true
  }

  private nonisolated static func unitsLabel(_ manifest: OfflineBundleManifest?) -> String {
    isFloat32VAE(manifest) ? "VAE CPU + GPU · CFM .all" : ".all"
  }

  private nonisolated static func loadComponent(
    _ component: Component, from root: URL, manifest: OfflineBundleManifest?, digest: String?
  ) async throws -> ComponentModel {
    let artifacts = discoverCoreMLArtifacts(in: root, manifest: manifest)
    guard let source = component == .cfm ? artifacts.cfmURL : artifacts.vaeURL else {
      throw OfflineBundleError.coreMLModelNotFound(component: component.rawValue)
    }
    let config = MLModelConfiguration()
    config.computeUnits = component == .vae && isFloat32VAE(manifest) ? .cpuAndGPU : .all
    let compiled: URL
    if let digest {
      compiled = try await compiledModel(at: source, component: component, digest: digest)
    } else {
      // An explicitly unverified development bundle cannot seed the verified cache.
      compiled = source.pathExtension.lowercased() == "mlmodelc" ? source : try await MLModel.compileModel(at: source)
    }
    try Task.checkCancellation()
    do {
      return ComponentModel(model: try MLModel(contentsOf: compiled, configuration: config), url: compiled)
    } catch {
      // Recover once from a stale compiled format after an OS update. Never
      // remove a precompiled model supplied in the verified bundle.
      guard let digest, source.pathExtension.lowercased() != "mlmodelc",
            compiled.deletingLastPathComponent() == cacheDirectory(digest) else { throw error }
      try Task.checkCancellation()
      try FileManager.default.removeItem(at: compiled)
      let rebuilt = try await compiledModel(at: source, component: component, digest: digest)
      return ComponentModel(model: try MLModel(contentsOf: rebuilt, configuration: config), url: rebuilt)
    }
  }

  private nonisolated static func models(cfm: ComponentModel?, vae: ComponentModel) -> LoadedOfflineCoreMLModels {
    LoadedOfflineCoreMLModels(cfmModel: cfm?.model, vaeModel: vae.model, cfmURL: cfm?.url, vaeURL: vae.url)
  }

  public nonisolated static func loadCoreMLModels(
    from bundleURL: URL, manifest: OfflineBundleManifest? = nil, verifiedDigest hash: String? = nil
  ) async throws -> LoadedOfflineCoreMLModels {
    try await withDeadline {
      async let cfm = loadComponent(.cfm, from: bundleURL, manifest: manifest, digest: hash)
      async let vae = loadComponent(.vae, from: bundleURL, manifest: manifest, digest: hash)
      return try await models(cfm: cfm, vae: vae)
    }
  }
}
