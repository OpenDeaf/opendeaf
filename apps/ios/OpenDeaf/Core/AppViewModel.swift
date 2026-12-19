import AVFoundation
import Combine
import SwiftUI

/// Bundled 30 Hz `opendeaf.motion.v3` 55-bone diagnostic proof fixtures for the 3D Finger Lab.
public enum DiagnosticFixture3D: String, CaseIterable, Identifiable, Sendable {
  case openHands
  case indexPip100
  case thumbIndexPinch
  case palmTurnover

  public var id: String { rawValue }

  public var resourceName: String {
    switch self {
    case .openHands: return "diag_open_hands"
    case .indexPip100: return "diag_index_pip_100deg"
    case .thumbIndexPinch: return "diag_thumb_index_pinch"
    case .palmTurnover: return "diag_palm_turnover_fixed_elbow"
    }
  }

  public var shortTitle: String {
    switch self {
    case .openHands: return "Open"
    case .indexPip100: return "100° Index"
    case .thumbIndexPinch: return "Pinch"
    case .palmTurnover: return "Turnover"
    }
  }

  public var title: String {
    switch self {
    case .openHands: return "Open Hands"
    case .indexPip100: return "100° Index PIP"
    case .thumbIndexPinch: return "Thumb–Index Pinch"
    case .palmTurnover: return "Palm Turnover"
    }
  }

  public var subtitle: String {
    switch self {
    case .openHands: return "Rest spread & axes"
    case .indexPip100: return "Isolated 100° hinge"
    case .thumbIndexPinch: return "CMC opp + O-pinch"
    case .palmTurnover: return "50/50 forearm twist"
    }
  }

  public var systemImage: String {
    switch self {
    case .openHands: return "hand.raised.fingers.spread"
    case .indexPip100: return "hand.point.up"
    case .thumbIndexPinch: return "circle.circle"
    case .palmTurnover: return "arrow.triangle.2.circlepath"
    }
  }

  public func loadChunk(bundle: Bundle = .main) throws -> MotionWireV3.Chunk {
    let bundles = [bundle] + Bundle.allBundles.filter { $0 != bundle }
    for b in bundles {
      for dir in [nil, "Resources"] as [String?] {
        if let url = b.url(forResource: resourceName, withExtension: "od3m", subdirectory: dir) {
          let data = try Data(contentsOf: url)
          return try MotionWireV3.decodeChunk(data)
        }
      }
    }
    throw CocoaError(.fileNoSuchFile)
  }
}

public enum LiveQueueState: Equatable, Sendable {
  case idle
  case running
  case pausedAtCapacity
  case failed(sequence: Int, message: String)
  case cancelled
}

public struct PendingClause: Equatable, Sendable {
  public let sessionID: UInt64
  public let sequence: Int
  public let text: String
}

public struct ReadyClauseClip: Equatable, Sendable {
  public let sessionID: UInt64
  public let sequence: Int
  public let text: String
  public let clip: CanonicalClip
}

public enum PlaybackFinishReason: Equatable, Sendable {
  case displayedEnd, vrmFailure, stageDetached, initialEntityUnavailable, cleared, cancelled, interrupted
}

public struct MotionPlayback: Equatable {
  public let generation: UUID
  public let ledger: MotionStreamLedger
  public let frameCount: Int
  public let final: Bool

  @MainActor init(generation: UUID, ledger: MotionStreamLedger) {
    self.generation = generation
    self.ledger = ledger
    frameCount = ledger.contiguousCount
    final = ledger.isComplete
  }

  public static func == (lhs: Self, rhs: Self) -> Bool {
    lhs.generation == rhs.generation && lhs.frameCount == rhs.frameCount && lhs.final == rhs.final
  }
}

private struct MotionPlaybackInterrupted: LocalizedError {
  let underlying: Error
  var errorDescription: String? { underlying.localizedDescription }
}

@MainActor public final class AppViewModel: ObservableObject {
  public static let maxReadyQueueCapacity = 8
  public static let maxBiLMTicks = 120

  @Published public private(set) var inputText = ""
  @Published public private(set) var editedCaption: String?
  @Published public private(set) var signLanguage: SignLanguage = .hksl
  @Published public private(set) var spokenLanguage: SpokenLanguage = .yue
  @Published public private(set) var writtenScript: WrittenScript = .zhHantHK
  @Published public private(set) var selectedTier: PlaybackTier = .neuralBiLM
  @Published public private(set) var displayCaption = ""
  @Published public private(set) var llmSuggestion: String?
  @Published public private(set) var nmmTags = [String]()
  @Published public private(set) var fingerspellingSpans = [String]()
  @Published public private(set) var activeClip: CanonicalClip?
  @Published public private(set) var activeDiagnosticFixture: DiagnosticFixture3D?
  @Published public private(set) var activeBridgeSampleName: String?
  @Published public private(set) var activeMotionV3: MotionPlayback?
  @Published public private(set) var activeCivicReceipt: CivicReceiptMessage?
  @Published public private(set) var isUsingOfflineMotionV3 = false
  @Published public private(set) var lastOfflinePlan: OfflineSignPlan?
  @Published public private(set) var lastOfflineLatencyMs: Double?
  public let stageExportBridge = SignStageExportBridge()
  public let whatsappStickerStore = WhatsAppStickerPackStore()
  public let offlineBundleManager: OfflineBundleManager
  public let docTranslateClient: DocTranslateClient
  private let customOfflinePlanner: OfflineSemanticPlanner?

  public var activeOfflineBundleVersion: String? {
    offlineBundleManager.activeBundle?.manifest?.modelName
  }

  public var activeOfflinePlanner: OfflineSemanticPlanner {
    customOfflinePlanner ?? offlineBundleManager.makeActivePlanner()
  }
  @Published public var stageCameraYawDegrees: Float = 0
  @Published public var isPlaying = false {
    didSet {
      if oldValue && !isPlaying && playbackProgress >= 0.999 {
        if activeMotionV3 == nil {
          if let playbackGeneration { finishPlayback(generation: playbackGeneration, reason: .displayedEnd) }
          advanceLiveQueueIfNeeded()
        }
      }
    }
  }
  @Published public var playbackSpeed: PlaybackSpeed = .normal
  @Published public var playbackProgress = 0.0
  @Published public private(set) var isGeneratingNeural = false
  @Published public private(set) var isPlanPending = false
  @Published public private(set) var safetyReason = ""
  @Published public private(set) var serverURL: String
  @Published public private(set) var health = BridgeHealthStatus()
  @Published public private(set) var motionV3Status: MotionV3StatusResponse?
  @Published public private(set) var preferV3MotionStream = true
  @Published public private(set) var messages = [ChatMessage]()
  @Published public private(set) var pendingSltReview: PendingSltReview?
  @Published public private(set) var phrases: [PersonalPhrase]
  @Published public private(set) var isRecordingMic = false
  @Published public private(set) var micAudioLevel: CGFloat = 0
  @Published public private(set) var isRecordingSign = false
  @Published public private(set) var isRequestingSlt = false
  @Published public private(set) var liveOverlay = LivePoseOverlay()
  @Published public private(set) var liveQueueState: LiveQueueState = .idle
  @Published public private(set) var activeClauseSequence: Int?
  @Published public var statusBanner: String?
  @Published public var highContrastLightMode = UserDefaults.standard.bool(forKey: "OpenDeaf.light")
  {
    didSet { UserDefaults.standard.set(highContrastLightMode, forKey: "OpenDeaf.light") }
  }
  private var isSyncingGuardrail = false
  @Published public var strictGuardrailEnabled: Bool =
    UserDefaults.standard.bool(forKey: SafetyGuardrail.strictGuardrailDefaultsKey)
  {
    didSet {
      UserDefaults.standard.set(strictGuardrailEnabled, forKey: SafetyGuardrail.strictGuardrailDefaultsKey)
      guard !isSyncingGuardrail else { return }
      if !strictGuardrailEnabled { blockedSources.removeAll() }
      isSyncingGuardrail = true
      unrestrictedLiveMode = !strictGuardrailEnabled
      isSyncingGuardrail = false
      if !isMotionV3Preview { clearActiveMotionV3() }
      invalidateLiveSession(markCancelled: true)
      if !SafetyGuardrail.normalize(editedCaption ?? inputText).isEmpty {
        schedulePlan()
      } else {
        selectedTier = .neuralBiLM
        safetyReason = ""
      }
    }
  }
  @Published public var unrestrictedLiveMode: Bool =
    !UserDefaults.standard.bool(forKey: SafetyGuardrail.strictGuardrailDefaultsKey)
  {
    didSet {
      UserDefaults.standard.set(unrestrictedLiveMode, forKey: "OpenDeaf.unrestrictedLive")
      guard !isSyncingGuardrail else { return }
      if unrestrictedLiveMode && strictGuardrailEnabled {
        isSyncingGuardrail = true
        strictGuardrailEnabled = false
        isSyncingGuardrail = false
        blockedSources.removeAll()
      }
      if !isMotionV3Preview { clearActiveMotionV3() }
      invalidateLiveSession(markCancelled: true)
      if !SafetyGuardrail.normalize(editedCaption ?? inputText).isEmpty {
        schedulePlan()
      }
    }
  }
  @Published public var avatarStyle: AvatarRenderStyle = .realisticVRM
  {
    didSet {
      if avatarStyle != .realisticVRM { avatarStyle = .realisticVRM }
      UserDefaults.standard.set(AvatarRenderStyle.realisticVRM.rawValue, forKey: "OpenDeaf.avatarStyle")
    }
  }
  @Published public private(set) var customVrmURL: URL?
  @Published public private(set) var customVrmName: String?
  @Published public var selectedTab: AppTab = .signStage {
    didSet {
      guard selectedTab != oldValue else { return }
      if selectedTab == .signStage {
        ensureLiveConsumerRunning()
      } else if oldValue == .signStage {
        if let playbackGeneration { finishPlayback(generation: playbackGeneration, reason: .stageDetached) }
        motionConnection?.cancel()
        motionConnection = nil
      }
    }
  }
  public var previewSession: AVCaptureSession? { recorder.captureSession }
  public static let quickFamilyPhrases:
    [(title: String, phrase: String, lang: SignLanguage, script: WrittenScript)] = [
      ("食咗飯未", "食咗飯未", .hksl, .zhHantHK),
      ("唔使等我", "唔使等我", .hksl, .zhHantHK),
      ("飲水", "飲水", .hksl, .zhHantHK),
      ("我今日仲未食午飯", "我今日仲未食午飯", .hksl, .zhHantHK),
      ("多謝你", "多謝你", .hksl, .zhHantHK),
    ]

  public enum ActiveEngineMode: Equatable, Sendable {
    case onDevice
    case sparkPro
  }

  public var activeEngineMode: ActiveEngineMode {
    offlineBundleManager.offlineModeEnabled ? .onDevice : .sparkPro
  }

  public var activeCaptionText: String {
    (editedCaption ?? displayCaption).trimmingCharacters(in: .whitespacesAndNewlines)
  }

  /// True when the active phrase includes medical, dosage, financial, legal, or emergency details
  /// while strict guardrail blocking is OFF — displays a quiet amber reminder without blocking 3D signing.
  public var showsCriticalDetailsNotice: Bool {
    guard !strictGuardrailEnabled, !activeCaptionText.isEmpty else { return false }
    return SafetyGuardrail.requiresVerificationFootnote(activeCaptionText)
      || activeCivicReceipt?.safetyBannerRequired == true
      || lastOfflinePlan?.isHighStakes == true
  }

  public var hasPlayableMotion: Bool {
    (activeMotionV3 != nil || activeClip != nil)
      && !(strictGuardrailEnabled && selectedTier == .blockedHighStakes)
  }

  public func selectOnDeviceEngine() {
    statusBanner = nil
    offlineBundleManager.offlineModeEnabled = true
    if offlineBundleManager.activeBundle == nil {
      offlineBundleManager.scanInstalledBundles()
    }
    if offlineBundleManager.canSynthesizeOffline && !offlineBundleManager.coreMLState.isReady {
      Task { [weak self] in
        await self?.offlineBundleManager.loadActiveBundleCoreMLModels()
      }
    }
  }

  public func selectSparkProEngine() {
    statusBanner = nil
    offlineBundleManager.offlineModeEnabled = false
    refreshHealth()
    if !activeCaptionText.isEmpty && !isMotionV3Preview {
      schedulePlan(immediate: true)
    }
  }

  public func cyclePlaybackSpeed() {
    let all = PlaybackSpeed.allCases
    guard let idx = all.firstIndex(of: playbackSpeed) else {
      playbackSpeed = .normal
      return
    }
    playbackSpeed = all[(idx + 1) % all.count]
  }

  public func clearStage() {
    planTask?.cancel()
    clearMotionStage()
    invalidateLiveSession(markCancelled: false)
    inputText = ""
    editedCaption = nil
    displayCaption = ""
    activeClip = nil
    activeCivicReceipt = nil
    lastOfflinePlan = nil
    safetyReason = ""
    nmmTags = []
    llmSuggestion = nil
    fingerspellingSpans = []
    selectedTier = .neuralBiLM
    isPlanPending = false
    isGeneratingNeural = false
    playbackProgress = 0
    isPlaying = false
  }

  public func submitPhrase(_ text: String) {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return }
    statusBanner = nil
    if trimmed == inputText && editedCaption == nil && !isMotionV3Preview && hasPlayableMotion {
      replayCurrentClip()
      return
    }
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    inputText = trimmed
    editedCaption = nil
    schedulePlan(immediate: true)
  }

  private func friendlyErrorMessage(_ error: Error) -> String {
    if let streamError = error as? MotionV3StreamError {
      let msg = streamError.message.trimmingCharacters(in: .whitespacesAndNewlines)
      return msg.isEmpty ? "Spark couldn’t sign this phrase right now." : msg
    }
    if let wireError = error as? MotionWireV3.WireError {
      switch wireError {
      case .invalidControlMessage, .invalidHeader, .invalidSize:
        return "3D stream interrupted — tap replay or switch to On-Device 0.8B."
      default:
        return "Motion stream out of sync — tap replay to try again."
      }
    }
    if let interrupted = error as? MotionPlaybackInterrupted {
      return friendlyErrorMessage(interrupted.underlying)
    }
    if let urlError = error as? URLError {
      switch urlError.code {
      case .notConnectedToInternet, .networkConnectionLost:
        return "Connection lost — switch to On-Device 0.8B or retry."
      case .timedOut:
        return "Spark took too long to respond."
      case .cannotConnectToHost, .cannotFindHost, .dnsLookupFailed:
        return "Couldn’t reach Spark server — check the URL in the model menu."
      default:
        return "Network hiccup — tap replay to try again."
      }
    }
    let raw = error.localizedDescription
    if raw.contains("WireError") || raw.contains("OpenDeaf.") || raw.contains("error ") {
      return "Couldn’t complete 3D signing — tap replay or switch to On-Device 0.8B."
    }
    return raw
  }

  /// Observable queue diagnostics for unit testing and UI inspection.
  public var readyQueueCount: Int { readyClips.count }
  public var pendingClauseCount: Int { pendingClauses.count }
  public var currentLiveSessionID: UInt64 { liveSessionID }
  public var committedLiveText: String { committedTranscript }
  public var revisableLiveText: String { revisableTranscript }

  private let bridge: BridgeClient
  private let recorder = VisionPoseRecorder(), speech = SpeechEngine()
  private let store: PersonalPhraseStore
  private var subscriptions = Set<AnyCancellable>()
  private var planTask: Task<Void, Never>?, healthTask: Task<Void, Never>?,
    micTask: Task<Void, Never>?, sltTask: Task<Void, Never>?,
    liveFlushTask: Task<Void, Never>?, liveWorkerTask: Task<Void, Never>?
  private var pendingClauses = [PendingClause]()
  private var readyClips = [ReadyClauseClip]()
  private var livePlaybackWaiter: CheckedContinuation<Void, Never>?
  @Published private(set) var playbackGeneration: UUID?
  private(set) var playbackFinishReason: PlaybackFinishReason?
  private var motionConnection: MotionStream?
  private var rendererReadyGeneration: UUID?
  private var liveSessionID: UInt64 = 0
  private var nextClauseSequence = 0
  private var committedTranscript = ""
  private var revisableTranscript = ""
  private var flushedCurrentUtterance = false
  private var generation = PlanGeneration(key: "", gen: 0)
  private var settled: SettledPlanState?, neural: NeuralClipState?, plan: SignPlanResult?
  private var blockedSources = Set<String>()
  private var reviewVersion = 0
  private var confirmedForChat: PendingSltReview?
  private var chatTask: Task<Void, Never>?

  public init(
    bridge: BridgeClient = BridgeClient(),
    autoScheduleInitialPlan: Bool = true,
    offlineBundleManager: OfflineBundleManager? = nil,
    offlinePlanner: OfflineSemanticPlanner? = nil,
    docTranslateClient: DocTranslateClient = DocTranslateClient()
  ) {
    self.bridge = bridge
    self.offlineBundleManager = offlineBundleManager ?? OfflineBundleManager(autoScan: autoScheduleInitialPlan)
    self.customOfflinePlanner = offlinePlanner
    self.docTranslateClient = docTranslateClient
    store = PersonalPhraseStore()
    phrases = store.phrases
    serverURL =
      UserDefaults.standard.string(forKey: "OpenDeaf.bridge") ?? BridgeClient.defaultServerURL
    recorder.onLimitReached = { [weak self] in self?.stopSignCapture() }
    recorder.$isRecording.assign(to: &$isRecordingSign)
    recorder.$liveOverlay.assign(to: &$liveOverlay)
    recorder.$captureSession.sink { [weak self] _ in self?.objectWillChange.send() }.store(
      in: &subscriptions)
    speech.$isListening.assign(to: &$isRecordingMic)
    speech.$audioLevel.assign(to: &$micAudioLevel)
    self.offlineBundleManager.objectWillChange
      .sink { [weak self] _ in self?.objectWillChange.send() }
      .store(in: &subscriptions)
    self.offlineBundleManager.$offlineModeEnabled
      .dropFirst()
      .removeDuplicates()
      .sink { [weak self] enabled in
        guard let self else { return }
        if enabled {
          self.healthTask?.cancel()
          self.motionConnection?.cancel()
          self.motionConnection = nil
          self.health = BridgeHealthStatus(
            reachable: false,
            neuralAvailable: self.offlineBundleManager.canSynthesizeOffline,
            neuralBackend: self.offlineBundleManager.activeBundle?.isVerified == true
              ? "offline-bundle" : "airplane-mode",
            errorMessage: nil
          )
          if self.offlineBundleManager.canSynthesizeOffline && !self.offlineBundleManager.coreMLState.isReady {
            Task { [weak self] in
              await self?.offlineBundleManager.loadActiveBundleCoreMLModels()
            }
          }
          self.schedulePlan()
        } else {
          self.isUsingOfflineMotionV3 = false
          self.refreshHealth()
          self.schedulePlan()
        }
      }
      .store(in: &subscriptions)
    statusBanner = store.errorMessage
    loadSavedCustomVrm()
    if autoScheduleInitialPlan {
      if !SafetyGuardrail.normalize(inputText).isEmpty {
        schedulePlan()
      }
      refreshHealth()
    }
  }

  // MARK: - 3D Finger Lab Diagnostic Proofs

  public var isMotionV3Preview: Bool {
    activeDiagnosticFixture != nil || activeBridgeSampleName != nil
  }

  public func selectDiagnosticFixture(_ fixture: DiagnosticFixture3D?) {
    planTask?.cancel()
    clearMotionStage()
    guard let fixture else {
      schedulePlan()
      return
    }
    invalidateLiveSession(markCancelled: true)
    do {
      let chunk = try fixture.loadChunk()
      avatarStyle = .realisticVRM
      activeDiagnosticFixture = fixture
      let ledger = try MotionStreamLedger(start: .init(
        streamID: chunk.streamID, metadataRevision: chunk.metadataRevision, t0Us: 0),
        maxFrames: max(1, chunk.frames.count))
      try ledger.commit(MotionWireV3.RawChunk(MotionWireV3.encodeChunk(chunk)))
      activeMotionV3 = MotionPlayback(generation: beginPlayback(), ledger: ledger)
      selectedTier = .neuralBiLM
      displayCaption = "3D Proof · \(fixture.title)"
      safetyReason = ""
      playbackProgress = 0
      isPlaying = true
      selectedTab = .signStage
    } catch {
      statusBanner = "Could not load 3D proof: \(friendlyErrorMessage(error))"
    }
  }

  public func fetchMotionV3Samples() async throws -> [MotionV3SamplesResponse.Sample] {
    try await bridge.fetchMotionV3Samples(serverURL: serverURL).samples
  }

  public func previewBridgeSample(_ name: String) {
    planTask?.cancel()
    invalidateLiveSession(markCancelled: true)
    clearMotionStage()
    activeClip = nil
    activeBridgeSampleName = name
    displayCaption = name
    selectedTier = .neuralBiLM
    safetyReason = ""
    isPlanPending = false
    isGeneratingNeural = true
    selectedTab = .signStage
    planTask = Task { [weak self] in
      guard let self else { return }
      defer { if !Task.isCancelled { self.isGeneratingNeural = false } }
      do {
        try await self.playMotionV3(.sample(name: name))
      } catch is CancellationError {
        if !Task.isCancelled, self.activeBridgeSampleName == name { self.activeBridgeSampleName = nil }
      } catch {
        guard !Task.isCancelled else { return }
        if self.activeBridgeSampleName == name { self.activeBridgeSampleName = nil }
        self.statusBanner = "Couldn’t play sample: \(self.friendlyErrorMessage(error))"
      }
    }
  }

  public func toggleStageCameraAngle() {
    stageCameraYawDegrees = abs(stageCameraYawDegrees) < 1 ? 45 : 0
  }

  private func clearMotionStage() {
    guard isMotionV3Preview || activeMotionV3 != nil || motionConnection != nil else { return }
    activeDiagnosticFixture = nil
    activeBridgeSampleName = nil
    stageCameraYawDegrees = 0
    clearActiveMotionV3()
  }

  private func clearActiveMotionV3() {
    motionConnection?.cancel()
    motionConnection = nil
    isUsingOfflineMotionV3 = false
    guard let generation = activeMotionV3?.generation else { return }
    finishPlayback(generation: generation, reason: .cleared)
    activeMotionV3 = nil
    playbackProgress = 0
    isPlaying = false
  }

  @discardableResult
  func beginPlayback() -> UUID {
    if let playbackGeneration, playbackFinishReason == nil {
      finishPlayback(generation: playbackGeneration, reason: .cleared)
    }
    let next = UUID()
    playbackGeneration = next
    playbackFinishReason = nil
    rendererReadyGeneration = nil
    return next
  }

  func playbackReady(generation: UUID) {
    guard playbackGeneration == generation, playbackFinishReason == nil else { return }
    rendererReadyGeneration = generation
  }

  func playbackDisplayedEnd(generation: UUID) {
    guard rendererReadyGeneration == generation else { return }
    finishPlayback(generation: generation, reason: .displayedEnd)
  }

  public func finishPlayback(generation: UUID, reason: PlaybackFinishReason) {
    guard playbackGeneration == generation, playbackFinishReason == nil else { return }
    playbackFinishReason = reason
    let waiter = livePlaybackWaiter
    livePlaybackWaiter = nil

    if activeMotionV3?.generation == generation {
      if reason == .displayedEnd {
        playbackProgress = 1
        isPlaying = false
      } else {
        motionConnection?.cancel()
        motionConnection = nil
        playbackProgress = 0
        isPlaying = false
        activeMotionV3 = nil
        activeDiagnosticFixture = nil
        activeBridgeSampleName = nil
        if reason == .vrmFailure || reason == .initialEntityUnavailable || reason == .interrupted {
          selectedTier = .captionOnly
          safetyReason = "3D motion could not be displayed."
        }
      }
    }

    waiter?.resume()
  }

  private func playMotionV3(_ request: MotionV3StreamRequest, onStart: () -> Void = {}) async throws {
    let requestID = UUID()
    let supported = ["provenance_v1", "clause_plan_v1", "incremental_commits_v1"]
    var capabilities = supported.filter { motionV3Status?.capabilities.contains($0) == true }
    if strictGuardrailEnabled && !capabilities.contains("civic_receipt_v1") {
      capabilities.append("civic_receipt_v1")
    }
    let retryDelays = [150, 300, 600]
    for attempt in 0...retryDelays.count {
      try Task.checkCancellation()
      let connection = try bridge.streamMotionV3(serverURL: serverURL, request: request,
                                                capabilities: capabilities, requestID: requestID)
      motionConnection?.cancel()
      motionConnection = connection
      defer {
        connection.cancel()
        if motionConnection === connection { motionConnection = nil }
      }

      var accepted: UUID?
      do {
        for try await event in connection {
          try Task.checkCancellation()
          guard motionConnection === connection else { throw CancellationError() }
          switch event {
          case .start(let message):
            guard accepted == nil else { throw MotionWireV3.WireError.invalidControlMessage }
            let ledger = try MotionStreamLedger(start: message, requiresProvenance: capabilities.contains("provenance_v1"))
            // Begin the new generation without closing the socket carrying its accepted start.
            if let playbackGeneration, playbackFinishReason == nil {
              motionConnection = nil
              finishPlayback(generation: playbackGeneration, reason: .cleared)
              motionConnection = connection
            }
            let generation = beginPlayback()
            accepted = generation
            onStart()
            activeClip = nil
            activeCivicReceipt = nil
            isUsingOfflineMotionV3 = false
            activeMotionV3 = MotionPlayback(generation: generation, ledger: ledger)
            selectedTier = .neuralBiLM
            safetyReason = ""
            playbackProgress = 0
            isPlaying = true
          case .terminalError(let error):
            throw error
          case .loci(let message):
            guard let activeMotionV3, accepted == activeMotionV3.generation else {
              throw MotionWireV3.WireError.invalidControlMessage
            }
            try activeMotionV3.ledger.register(message)
          case .provenance(let message):
            guard let activeMotionV3, accepted == activeMotionV3.generation,
                  capabilities.contains("provenance_v1") else {
              throw MotionWireV3.WireError.invalidControlMessage
            }
            try activeMotionV3.ledger.register(message)
          case .civicReceipt(let receipt):
            activeCivicReceipt = receipt
          case .chunk(let chunk):
            guard let playback = activeMotionV3, accepted == playback.generation else {
              throw MotionWireV3.WireError.invalidControlMessage
            }
            try playback.ledger.commit(chunk)
            activeMotionV3 = MotionPlayback(generation: playback.generation, ledger: playback.ledger)
            if playback.ledger.contiguousCount > 0 { isGeneratingNeural = false }
            if playback.ledger.isComplete {
              guard playback.ledger.contiguousCount > 0 else { throw URLError(.zeroByteResource) }
              return
            }
          }
        }
        throw URLError(.networkConnectionLost)
      } catch {
        if let accepted {
          if playbackGeneration == accepted, playbackFinishReason != nil { return }
          finishPlayback(generation: accepted, reason: Task.isCancelled ? .cancelled : .interrupted)
          try Task.checkCancellation()
          throw MotionPlaybackInterrupted(underlying: error)
        }
        guard motionConnection === connection else { throw CancellationError() }
        try Task.checkCancellation()
        guard let failure = error as? MotionV3StreamError, failure.code == "v3_model_busy",
              attempt < retryDelays.count else { throw error }
        connection.cancel()
        let delay = retryDelays[attempt]
        try await Task.sleep(for: .milliseconds(delay + Int.random(in: -(delay / 10)...(delay / 10))))
        guard motionConnection === connection else { throw CancellationError() }
      }
    }
  }

  private var canStreamV3: Bool {
    preferV3MotionStream && (motionV3Status?.canSynthesize == true || motionV3Status?.v3ModelReady == true)
  }

  /// Runs 100% on-device offline planning (`OfflinePlannerBridge`) and CoreML 3D synthesis
  /// (`OfflineMotionSynthesizer`) into `activeMotionV3` with zero network calls.
  @discardableResult
  public func tryOfflineMotionV3Synthesis(
    _ text: String,
    signLanguage: SignLanguage,
    nmmTags explicitNMMTags: [String] = [],
    onStart: () -> Void = {}
  ) async -> Bool {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return false }

    let effectiveLang: SignLanguage = signLanguage == .family ? .hksl : signLanguage
    let offlinePlan = await activeOfflinePlanner.plan(
      text: trimmed,
      signLanguage: effectiveLang,
      explicitNMMTags: explicitNMMTags
    )
    guard !Task.isCancelled else { return false }

    lastOfflinePlan = offlinePlan
    if !offlinePlan.nmmTags.isEmpty {
      var merged = nmmTags
      for tag in offlinePlan.nmmTags where !merged.contains(tag) {
        merged.append(tag)
      }
      nmmTags = merged
    }

    guard offlineBundleManager.canSynthesizeOffline else {
      return false
    }

    do {
      let synthesizer = try await offlineBundleManager.ensureSynthesizerReady()
      try Task.checkCancellation()
      let result = try await synthesizer.synthesize(plan: offlinePlan)
      try Task.checkCancellation()

      motionConnection?.cancel()
      motionConnection = nil
      let generation = beginPlayback()
      let playback = try result.makeMotionPlayback(generation: generation)
      onStart()
      activeClip = nil
      activeCivicReceipt = nil
      isUsingOfflineMotionV3 = true
      lastOfflineLatencyMs = result.totalLatencyMs
      activeMotionV3 = playback
      selectedTier = .neuralBiLM
      safetyReason = ""
      playbackProgress = 0
      isPlaying = true
      return true
    } catch is CancellationError {
      return false
    } catch {
      if !Task.isCancelled {
        statusBanner = "On-device synthesis unavailable — \(friendlyErrorMessage(error))"
      }
      return false
    }
  }

  private func tryMotionV3Synthesis(
    _ text: String, signLanguage: SignLanguage, nmmTags: [String] = [],
    onStart: () -> Void = {}
  ) async throws -> Bool {
    guard !offlineBundleManager.offlineModeEnabled else { return false }
    if motionV3Status == nil {
      if let fetched = try? await bridge.fetchMotionV3Status(serverURL: serverURL) {
        motionV3Status = fetched
      }
    }
    guard canStreamV3 else { return false }
    do {
      try await playMotionV3(
        .synthesize(
          text: text, signLanguage: signLanguage, nmmTags: nmmTags),
        onStart: onStart)
      return true
    } catch let error as MotionV3StreamError {
      try Task.checkCancellation()
      switch error.code {
      case "v3_model_unavailable":
        motionV3Status = nil
        return false
      case "safety_blocked", "blocked_high_stakes", "civic_verification_failed":
        if strictGuardrailEnabled {
          clearActiveMotionV3()
          activeClip = nil
          playbackProgress = 0
          isPlaying = false
          selectedTier = .blockedHighStakes
          safetyReason = error.message
          blockedSources.insert(sourceKey)
          return true
        }
        // Strict guardrail is OFF ("no limit" default): let caller fall through to on-device 3D signing.
        return false
      case "caption_only", "input_too_long", "unsupported_language":
        if strictGuardrailEnabled {
          clearActiveMotionV3()
          activeClip = nil
          playbackProgress = 0
          isPlaying = false
          selectedTier = .captionOnly
          safetyReason = error.message
          return true
        }
        return false
      default:
        statusBanner = friendlyErrorMessage(error)
        throw error
      }
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      if !Task.isCancelled { statusBanner = friendlyErrorMessage(error) }
      throw error
    }
  }

  // MARK: - Text & Language Controls

  public func updateText(_ text: String) {
    updateText(text, cancelLiveSession: true)
  }

  private func updateText(_ text: String, cancelLiveSession: Bool) {
    guard text != inputText || isMotionV3Preview else { return }
    clearMotionStage()
    if cancelLiveSession { invalidateLiveSession(markCancelled: true) }
    inputText = text
    editedCaption = nil
    schedulePlan()
  }
  public func updateEditedCaption(_ text: String) {
    guard text != editedCaption || isMotionV3Preview else { return }
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    editedCaption = text
    schedulePlan()
  }
  public func applyLlmSuggestion() { if let s = llmSuggestion { updateEditedCaption(s) } }
  public func applyQuickPhrase(_ text: String, language: SignLanguage, script: WrittenScript) {
    statusBanner = nil
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    signLanguage = language
    writtenScript = script
    inputText = text
    editedCaption = nil
    schedulePlan(immediate: true)
  }

  /// Sends a verified `ClausePlanV2` clause from the Document Translator straight to the 3D sign stage.
  public func playDocumentClause(_ clause: DocClausePlanV2, signLanguageCode: String) {
    let targetLang: SignLanguage
    switch signLanguageCode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
    case "hksl": targetLang = .hksl
    case "csl": targetLang = .csl
    case "asl": targetLang = .asl
    default: targetLang = .hksl
    }

    planTask?.cancel()
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)

    let clauseText = clause.text.trimmingCharacters(in: .whitespacesAndNewlines)
    let tags = (clause.streamPayload?.nmmTags ?? []).map(SafetyGuardrail.normalizeTag)
    signLanguage = targetLang
    inputText = clauseText
    editedCaption = nil
    displayCaption = clauseText
    nmmTags = tags
    llmSuggestion = nil
    fingerspellingSpans = []
    selectedTab = .signStage

    guard !clauseText.isEmpty else { return }

    if strictGuardrailEnabled || !unrestrictedLiveMode {
      schedulePlan()
      return
    }

    let key = [
      inputText, "", signLanguage.rawValue, writtenScript.rawValue,
      spokenLanguage.rawValue, serverURL, "doc-clause-\(clause.clauseId)",
    ].joined(separator: "\u{1f}")
    generation = generation.next(key: key)
    let ticket = generation
    isPlanPending = false
    isGeneratingNeural = true
    render()

    planTask = Task { [weak self] in
      guard let self else { return }
      defer { if self.generation == ticket && !Task.isCancelled { self.isGeneratingNeural = false } }
      if self.offlineBundleManager.offlineModeEnabled {
        let ok = await self.tryOfflineMotionV3Synthesis(clauseText, signLanguage: targetLang, nmmTags: tags)
        guard self.generation == ticket, !Task.isCancelled else { return }
        self.settled = .init(generation: ticket, offline: true)
        if !ok { self.render() }
        return
      }
      do {
        if try await self.tryMotionV3Synthesis(clauseText, signLanguage: targetLang, nmmTags: tags) {
          self.settled = .init(generation: ticket, offline: false)
          return
        }
        if await self.tryOfflineMotionV3Synthesis(clauseText, signLanguage: targetLang, nmmTags: tags) {
          self.settled = .init(generation: ticket, offline: true)
          return
        }
        self.statusBanner = "OpenSign V3 is warming up or unreachable."
        self.settled = .init(generation: ticket, offline: false)
        self.render()
      } catch {
        guard self.generation == ticket, !Task.isCancelled else { return }
        if await self.tryOfflineMotionV3Synthesis(clauseText, signLanguage: targetLang, nmmTags: tags) {
          self.settled = .init(generation: ticket, offline: true)
          return
        }
        self.settled = .init(generation: ticket, offline: true)
        self.render()
      }
    }
  }
  public func selectSignLanguage(_ value: SignLanguage) {
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    signLanguage = value
    schedulePlan()
  }
  public func selectSpokenLanguage(_ value: SpokenLanguage) {
    spokenLanguage = value
    schedulePlan()
  }
  public func selectWrittenScript(_ value: WrittenScript) {
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    writtenScript = value
    schedulePlan()
  }
  public func replayCurrentClip() {
    guard activeClip != nil || activeMotionV3 != nil else { return }
    if let motion = activeMotionV3, playbackFinishReason != nil {
      activeMotionV3 = MotionPlayback(generation: beginPlayback(), ledger: motion.ledger)
    }
    playbackProgress = 0
    isPlaying = true
  }
  public func togglePlayback() {
    guard activeClip != nil || activeMotionV3 != nil else { return }
    if playbackProgress >= 1 { replayCurrentClip() } else { isPlaying.toggle() }
  }

  /// Explicitly completes the current clip (mirrors natural playback completion at `progress == 1.0`).
  public func completeCurrentClipPlayback() {
    if let motion = activeMotionV3 {
      guard motion.final else { return }
      playbackProgress = 1
      return
    }
    playbackProgress = 1.0
    isPlaying = false
  }

  private var sourceKey: String { SafetyGuardrail.normalize(inputText).lowercased() }
  private var exactPhrase: PersonalPhrase? {
    let found = phrases.filter {
      $0.signLanguage == signLanguage && PersonalPhraseStore.textMatches(displayCaption, phrase: $0)
    }
    return found.count == 1 ? found[0] : nil
  }
  private func eligibility() -> SafetyEligibility {
    let flaggedLabel = phrases.contains { phrase in
      phrase.isHighStakes && phrase.signLanguage == signLanguage
        && (PersonalPhraseStore.textMatches(inputText, phrase: phrase)
          || PersonalPhraseStore.textMatches(displayCaption, phrase: phrase))
    }
    return SafetyGuardrail.evaluateSourceAndCaptionEligibility(
      text: inputText, caption: displayCaption, llmSuggestion: llmSuggestion,
      planIsHighStakes: plan?.isHighStakes == true || flaggedLabel,
      stickyBlocked: blockedSources.contains(sourceKey), signLanguage: signLanguage,
      nmmTags: nmmTags,
      supportedSignLanguages: health.supportedSignLanguages,
      maxTextTokens: min(47, health.maxTextTokens))
  }
  private func render() {
    if isMotionV3Preview || activeMotionV3 != nil {
      selectedTier = .neuralBiLM
      safetyReason = ""
      return
    }
    if unrestrictedLiveMode && !strictGuardrailEnabled {
      let clips = exactPhrase?.clips ?? []
      let personal = clips.last { $0.source == "vision-camera" || $0.source == "personal" }
      let generated = neural?.clip(for: generation)
      safetyReason = ""
      if let personal {
        selectedTier = .personalClip
        if personal.id != activeClip?.id {
          activeClip = personal
          playbackProgress = 0
          isPlaying = true
        }
        return
      }
      if let generated {
        selectedTier = .neuralBiLM
        if generated.id != activeClip?.id {
          activeClip = generated
          playbackProgress = 0
          isPlaying = true
        }
        return
      }
      // Keep the current VRM digital human signing or breathing smoothly while the next clip generates.
      selectedTier = activeClip?.source == "illustrative-starter" ? .composedPreview : .neuralBiLM
      if activeClip == nil, !SafetyGuardrail.normalize(displayCaption).isEmpty,
        let starter = composedClipUnrestricted() ?? clips.last
      {
        selectedTier = .composedPreview
        activeClip = starter
        playbackProgress = 0
        isPlaying = true
      }
      return
    }

    let e = eligibility()
    if e.isHighStakes { blockedSources.insert(sourceKey) }
    let clips = exactPhrase?.clips ?? []
    let personal = clips.last { $0.source == "vision-camera" || $0.source == "personal" }
    let synthetic = clips.last ?? composedClip(for: e)
    let generated = neural?.clip(for: generation)
    selectedTier = SafetyGuardrail.selectPlaybackTier(
      isHighStakes: e.isHighStakes, planResolved: settled?.matches(generation) == true,
      eligibility: e, personalClip: personal, neuralClip: generated, composedPreview: synthetic)
    safetyReason = e.reason
    let next: CanonicalClip?
    switch selectedTier {
    case .personalClip: next = personal
    case .neuralBiLM: next = generated
    case .composedPreview: next = synthetic
    default: next = nil
    }
    if next?.id != activeClip?.id {
      activeClip = next
      playbackProgress = 0
      isPlaying = next != nil
    }
  }
  private func composedClipUnrestricted() -> CanonicalClip? {
    let caption = SafetyGuardrail.normalize(displayCaption).lowercased()
    let concepts: [(String, CanonicalClip)] = [
      (#"你好|您好|多謝|謝謝|唔該|\b(?:hi|hello|thanks?)\b"#, StarterClips.hello),
      (#"食飯|吃饭|吃飯|食咗飯|午飯|晚飯|早餐|\b(?:eat|dinner|lunch|meal)\b"#, StarterClips.eatDinner),
      (#"飲水|喝水|\b(?:drink|water)\b"#, StarterClips.drinkWater),
      (#"落樓|下楼|下樓|等我|\bdownstairs\b"#, StarterClips.downstairs),
      (#"^好[!.。！]?$|\byes\b"#, StarterClips.yes),
    ]
    let matches = concepts.compactMap { pattern, clip -> (String.Index, CanonicalClip)? in
      guard let range = caption.range(of: pattern, options: .regularExpression) else { return nil }
      return (range.lowerBound, clip)
    }.sorted { $0.0 < $1.0 }
    guard !matches.isEmpty else { return nil }
    return MotionRefiner.composeWithCoArticulation(
      matches.map(\.1),
      bridgeFrames: 7,
      id: "illustration-\(generation.gen)",
      signLanguage: signLanguage.rawValue,
      writtenScript: writtenScript.rawValue,
      source: "illustrative-starter")
  }
  private func composedClip(for eligibility: SafetyEligibility) -> CanonicalClip? {
    guard eligibility.isEverydaySafe, !eligibility.isHighStakes,
      settled?.matches(generation) == true
    else { return nil }
    // These authored motions are illustrative previews for recognizable everyday concepts.
    return composedClipUnrestricted()
  }

  // MARK: - Patch #12: Long-Sentence Budget, Token-Safe Clause Splitting & Transition Bridging

  /// Retains crisp short-phrase budgets while lifting the long-clause ceiling up to 120 ticks (20 s @ 6 Hz)
  /// so complete long sentences rely on the model's learned stop head instead of cutting off at 4.67 s.
  public static func adaptiveSignSteps(for text: String) -> Int {
    let nonSpaceCount = text.unicodeScalars.filter {
      !CharacterSet.whitespacesAndNewlines.contains($0)
    }.count
    if nonSpaceCount <= 5 { return 12 }
    if nonSpaceCount <= 12 { return 16 }
    if nonSpaceCount <= 24 { return 22 }
    if nonSpaceCount <= 40 { return 36 }
    if nonSpaceCount <= 64 { return 56 }
    if nonSpaceCount <= 96 { return 84 }
    return maxBiLMTicks
  }

  /// Conservative token estimate (including EOS and language-prompt overhead) keeping unrestricted BiLM
  /// requests safely below the 256-token truncation window so final negations and qualifiers survive.
  public static func estimatedBiLMTokens(for text: String) -> Int {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return 0 }
    var hanCount = 0
    var latinRun = 0
    var latinTokens = 0
    var otherTokens = 0
    for scalar in trimmed.unicodeScalars {
      if (0x3400...0x9FFF).contains(scalar.value) || (0xF900...0xFAFF).contains(scalar.value) {
        if latinRun > 0 { latinTokens += (latinRun + 3) / 4; latinRun = 0 }
        hanCount += 1
      } else if CharacterSet.alphanumerics.contains(scalar) {
        latinRun += 1
      } else {
        if latinRun > 0 { latinTokens += (latinRun + 3) / 4; latinRun = 0 }
        if !CharacterSet.whitespacesAndNewlines.contains(scalar) { otherTokens += 1 }
      }
    }
    if latinRun > 0 { latinTokens += (latinRun + 3) / 4 }
    // +4 accounts for language prompt prefix + EOS token.
    return (3 * hanCount + 1) / 2 + latinTokens + otherTokens + 4
  }

  /// Splits oversized text along clause boundaries (`。！？!?；;\n`, then `，,、`, then spaces)
  /// so every clause stays below `maxEstimatedTokens` and the final qualifier/negation is never dropped.
  public static func splitOversizedText(_ text: String, maxEstimatedTokens: Int = 180) -> [String] {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return [] }
    let limit = max(12, maxEstimatedTokens)
    if estimatedBiLMTokens(for: trimmed) <= limit {
      return [trimmed]
    }

    func splitByDelimiters(_ s: String, delimiters: Set<Character>) -> [String] {
      var parts = [String]()
      var current = ""
      for ch in s {
        current.append(ch)
        if delimiters.contains(ch) {
          let piece = current.trimmingCharacters(in: .whitespacesAndNewlines)
          if !piece.isEmpty { parts.append(piece) }
          current = ""
        }
      }
      let rem = current.trimmingCharacters(in: .whitespacesAndNewlines)
      if !rem.isEmpty { parts.append(rem) }
      return parts
    }

    func splitLongPiece(_ piece: String) -> [String] {
      if estimatedBiLMTokens(for: piece) <= limit { return [piece] }
      let sub = splitByDelimiters(piece, delimiters: ["，", ",", "、"])
      if sub.count > 1 {
        return packUnits(sub, joiner: "")
      }
      let words = piece.split(whereSeparator: \.isWhitespace).map(String.init)
      if words.count > 1 {
        return packUnits(words, joiner: " ")
      }
      // Single unbroken CJK/character run: chunk greedily under limit.
      var chunks = [String]()
      var buf = ""
      for ch in piece {
        let candidate = buf + String(ch)
        if !buf.isEmpty && estimatedBiLMTokens(for: candidate) > limit {
          chunks.append(buf)
          buf = String(ch)
        } else {
          buf = candidate
        }
      }
      if !buf.isEmpty { chunks.append(buf) }
      return chunks
    }

    func packUnits(_ units: [String], joiner: String) -> [String] {
      var out = [String]()
      var current = ""
      for unit in units {
        if estimatedBiLMTokens(for: unit) > limit {
          if !current.isEmpty { out.append(current); current = "" }
          out.append(contentsOf: splitLongPiece(unit))
          continue
        }
        let candidate = current.isEmpty ? unit : current + joiner + unit
        if estimatedBiLMTokens(for: candidate) <= limit {
          current = candidate
        } else {
          if !current.isEmpty { out.append(current) }
          current = unit
        }
      }
      if !current.isEmpty { out.append(current) }
      return out
    }

    let majorClauses = splitByDelimiters(trimmed, delimiters: ["。", "！", "？", "!", "?", "；", ";", "\n"])
    return packUnits(majorClauses, joiner: " ")
  }

  /// Builds a co-articulated transition into `incoming`.
  /// - On natural completion (`naturalCompletion == true`): anchors from `current.frames.last`.
  /// - On intentional mid-clip replacement (`naturalCompletion == false`): samples
  ///   `CanonicalPoseMath.interpolatePose` at `progress * durationSeconds * 1000` so the avatar
  ///   glides smoothly from its visible pose without tail-teleporting.
  /// Always preserves `incoming.fps`, `incoming.leftPalmScale`, and `incoming.rightPalmScale`.
  public static func bridgeClip(
    from current: CanonicalClip?,
    atProgress progress: Double,
    naturalCompletion: Bool,
    to incoming: CanonicalClip,
    bridgeFrames: Int = 6
  ) -> CanonicalClip {
    guard let cur = current, !cur.frames.isEmpty else { return incoming }
    let anchor: PoseFrame
    if naturalCompletion {
      anchor = cur.frames.last!
    } else {
      let clamped = min(1, max(0, progress))
      let timeMs = clamped * cur.durationSeconds * 1000
      anchor = CanonicalPoseMath.interpolatePose(clip: cur, timeMs: timeMs) ?? cur.frames.last!
    }
    let lead = CanonicalClip(
      id: "bridge-lead-\(cur.id)",
      fps: incoming.fps,
      signLanguage: incoming.signLanguage,
      writtenScript: incoming.writtenScript,
      leftPalmScale: incoming.leftPalmScale,
      rightPalmScale: incoming.rightPalmScale,
      frames: [MotionRefiner.rebaseHands(anchor, from: cur, leftScale: incoming.leftPalmScale,
                                        rightScale: incoming.rightPalmScale)],
      source: incoming.source, origin: incoming.origin)
    return MotionRefiner.composeWithCoArticulation(
      [lead, incoming],
      bridgeFrames: bridgeFrames,
      id: incoming.id,
      signLanguage: incoming.signLanguage,
      writtenScript: incoming.writtenScript,
      source: incoming.source)
  }

  // MARK: - Planning & Typed Execution

  private func schedulePlan(immediate: Bool = false) {
    guard !isMotionV3Preview else { return }
    planTask?.cancel()
    clearActiveMotionV3()
    isGeneratingNeural = false
    let useUnrestricted = unrestrictedLiveMode && !strictGuardrailEnabled
    if useUnrestricted {
      let key = [
        inputText, editedCaption ?? "", signLanguage.rawValue, writtenScript.rawValue,
        spokenLanguage.rawValue, serverURL, "unrestricted",
      ].joined(separator: "\u{1f}")
      generation = generation.next(key: key)
      let ticket = generation
      let targetText = SafetyGuardrail.normalize(editedCaption ?? inputText)
      displayCaption = editedCaption ?? inputText
      safetyReason = ""
      nmmTags = []
      llmSuggestion = nil
      fingerspellingSpans = []
      isPlanPending = false
      if targetText.isEmpty {
        invalidateLiveSession(markCancelled: false)
        isGeneratingNeural = false
        activeClip = nil
        activeCivicReceipt = nil
        selectedTier = .neuralBiLM
        playbackProgress = 0
        isPlaying = false
        return
      }
      if let personal = (exactPhrase?.clips ?? []).last(where: {
        $0.source == "vision-camera" || $0.source == "personal"
      }) {
        isGeneratingNeural = false
        selectedTier = .personalClip
        if personal.id != activeClip?.id {
          activeClip = personal
          playbackProgress = 0
          isPlaying = true
        }
        return
      }
      render()
      planTask = Task { [weak self] in
        if !immediate {
          do { try await Task.sleep(for: .milliseconds(200)) } catch { return }
        }
        guard let self, self.generation == ticket else { return }
        await self.resolveUnrestricted(ticket, text: targetText)
      }
      return
    }

    let key = [
      inputText, editedCaption ?? "", signLanguage.rawValue, writtenScript.rawValue,
      spokenLanguage.rawValue, serverURL,
    ].joined(separator: "\u{1f}")
    generation = generation.next(key: key)
    let ticket = generation
    plan = nil
    settled = nil
    neural = nil
    nmmTags = []
    llmSuggestion = nil
    fingerspellingSpans = []
    displayCaption = editedCaption ?? inputText
    isGeneratingNeural = false
    if SafetyGuardrail.normalize(inputText).isEmpty {
      settled = .init(generation: ticket, offline: true)
      isPlanPending = false
      render()
      return
    }
    isPlanPending = true
    render()
    planTask = Task { [weak self] in
      do { try await Task.sleep(for: .milliseconds(280)) } catch { return }
      guard let self, self.generation == ticket else { return }
      await self.resolve(ticket)
    }
  }

  private func resolveUnrestricted(_ ticket: PlanGeneration, text: String) async {
    let clauses = Self.splitOversizedText(text)
    guard !clauses.isEmpty else { return }
    if offlineBundleManager.offlineModeEnabled {
      if clauses.count > 1 && offlineBundleManager.canSynthesizeOffline {
        invalidateLiveSession(markCancelled: false)
        let session = liveSessionID
        for clause in clauses {
          enqueueCommittedClause(clause, sessionID: session, replaceActiveOnFirst: true)
        }
        return
      }
      isGeneratingNeural = true
      defer { if generation == ticket && !Task.isCancelled { isGeneratingNeural = false } }
      let ok = await tryOfflineMotionV3Synthesis(
        clauses[0], signLanguage: signLanguage == .family ? .hksl : signLanguage
      )
      guard generation == ticket, !Task.isCancelled else { return }
      settled = .init(generation: ticket, offline: true)
      if !ok { render() }
      return
    }
    if clauses.count > 1 {
      // Multi-clause oversized typed input flows through the lossless FIFO queue (preserves final clause/negation!).
      invalidateLiveSession(markCancelled: false)
      let session = liveSessionID
      for clause in clauses {
        enqueueCommittedClause(clause, sessionID: session, replaceActiveOnFirst: true)
      }
      return
    }

    isGeneratingNeural = true
    defer { if generation == ticket && !Task.isCancelled { isGeneratingNeural = false } }
    do {
      if try await tryMotionV3Synthesis(
        clauses[0], signLanguage: signLanguage == .family ? .hksl : signLanguage)
      {
        settled = .init(generation: ticket, offline: false)
        return
      }
      if await tryOfflineMotionV3Synthesis(
        clauses[0], signLanguage: signLanguage == .family ? .hksl : signLanguage)
      {
        settled = .init(generation: ticket, offline: true)
        return
      }
      if activeClip == nil {
        statusBanner = "Spark offline — switch to On-Device 0.8B or check connection in the model menu."
      }
      settled = .init(generation: ticket, offline: false)
      render()
    } catch {
      guard generation == ticket, !Task.isCancelled else { return }
      if await tryOfflineMotionV3Synthesis(
        clauses[0], signLanguage: signLanguage == .family ? .hksl : signLanguage)
      {
        settled = .init(generation: ticket, offline: true)
        return
      }
      settled = .init(generation: ticket, offline: true)
      render()
    }
  }

  private func resolve(_ ticket: PlanGeneration) async {
    if offlineBundleManager.offlineModeEnabled {
      let offlinePlan = await activeOfflinePlanner.plan(
        text: displayCaption,
        signLanguage: signLanguage == .family ? .hksl : signLanguage,
        explicitNMMTags: []
      )
      guard generation == ticket, !Task.isCancelled else { return }
      lastOfflinePlan = offlinePlan
      settled = .init(generation: ticket, offline: true)
      nmmTags = SafetyGuardrail.offlineTags(inputText) + SafetyGuardrail.offlineTags(displayCaption)
      isPlanPending = false
      render()
      guard eligibility().eligible, selectedTier != .personalClip, offlineBundleManager.canSynthesizeOffline else {
        return
      }
      isGeneratingNeural = true
      defer { if generation == ticket && !Task.isCancelled { isGeneratingNeural = false } }
      _ = await tryOfflineMotionV3Synthesis(displayCaption, signLanguage: signLanguage, nmmTags: nmmTags)
      return
    }
    let req = SignPlanRequest(
      text: inputText, signLanguage: signLanguage, spokenLanguage: spokenLanguage,
      writtenScript: writtenScript, knownPhrases: phrases)
    do {
      let result = try await bridge.planSign(serverURL: serverURL, request: req)
      guard generation == ticket, !Task.isCancelled else { return }
      plan = result
      llmSuggestion = result.llmSuggestion
      nmmTags = result.nmmTags.map(SafetyGuardrail.normalizeTag)
      fingerspellingSpans = result.fingerspellingSpans
      // Keep the server's decision even when an editor supplied a different display caption.
      let raw = SafetyGuardrail.evaluateSourceAndCaptionEligibility(
        text: inputText, caption: result.caption,
        llmSuggestion: result.llmSuggestion, planIsHighStakes: result.isHighStakes,
        signLanguage: signLanguage, nmmTags: result.nmmTags)
      if raw.isHighStakes { blockedSources.insert(sourceKey) }
      displayCaption = editedCaption ?? result.caption
      settled = .init(generation: ticket, offline: false)
      isPlanPending = false
      render()
      guard eligibility().eligible, selectedTier != .personalClip else { return }
      isGeneratingNeural = true
      defer { if generation == ticket && !Task.isCancelled { isGeneratingNeural = false } }
      if try await tryMotionV3Synthesis(displayCaption, signLanguage: signLanguage, nmmTags: nmmTags) {
        return
      }
      if await tryOfflineMotionV3Synthesis(displayCaption, signLanguage: signLanguage, nmmTags: nmmTags) {
        return
      }
      render()
    } catch {
      guard generation == ticket, !Task.isCancelled else { return }
      if settled == nil {
        settled = .init(generation: ticket, offline: true)
        // Local polarity detection keeps offline matched phrases subject to the same negation gate.
        nmmTags =
          SafetyGuardrail.offlineTags(inputText) + SafetyGuardrail.offlineTags(displayCaption)
      }
      isPlanPending = false
      render()
      if eligibility().eligible, selectedTier != .personalClip, offlineBundleManager.canSynthesizeOffline {
        isGeneratingNeural = true
        defer { if generation == ticket && !Task.isCancelled { isGeneratingNeural = false } }
        _ = await tryOfflineMotionV3Synthesis(displayCaption, signLanguage: signLanguage, nmmTags: nmmTags)
      }
    }
  }

  public func setPreferV3MotionStream(_ value: Bool) {
    UserDefaults.standard.set(value, forKey: "OpenDeaf.preferV3MotionStream")
    guard preferV3MotionStream != value else { return }
    preferV3MotionStream = value
    guard !isMotionV3Preview, !isRecordingMic, liveWorkerTask == nil else { return }
    invalidateLiveSession(markCancelled: true)
    schedulePlan()
  }

  private func updateMotionV3Status(_ result: MotionV3StatusResponse?) -> Bool {
    let wasAvailable = canStreamV3
    motionV3Status = result
    preferV3MotionStream = true
    return !wasAvailable && canStreamV3 && !isRecordingMic && liveWorkerTask == nil
      && activeClauseSequence == nil && !isMotionV3Preview
  }

  public func refreshHealth() {
    healthTask?.cancel()
    if offlineBundleManager.offlineModeEnabled {
      health = BridgeHealthStatus(
        reachable: false,
        neuralAvailable: offlineBundleManager.canSynthesizeOffline,
        neuralBackend: offlineBundleManager.activeBundle?.isVerified == true
          ? "offline-bundle" : "airplane-mode",
        errorMessage: nil
      )
      return
    }
    let url = serverURL
    healthTask = Task {
      async let v3Status = try? bridge.fetchMotionV3Status(serverURL: url)
      let result = await bridge.fetchHealth(serverURL: url)
      guard !Task.isCancelled, serverURL == url else { return }
      if !result.reachable, url == BridgeClient.defaultServerURL {
        for candidate in BridgeClient.fallbackServerURLs {
          guard !Task.isCancelled, serverURL == url else { return }
          let probe = await bridge.fetchHealth(serverURL: candidate, timeout: 2.5)
          guard !Task.isCancelled, serverURL == url else { return }
          if probe.reachable {
            serverURL = candidate
            health = probe
            _ = updateMotionV3Status(nil)
            if neural == nil, unrestrictedLiveMode || eligibility().eligible,
              selectedTier != .personalClip
            {
              schedulePlan()
            } else {
              render()
            }
            let status = try? await bridge.fetchMotionV3Status(serverURL: candidate)
            guard !Task.isCancelled, serverURL == candidate else { return }
            if updateMotionV3Status(status) { schedulePlan() }
            return
          }
        }
      }
      let recovered = !health.neuralAvailable && result.neuralAvailable
      health = result
      if recovered, settled?.matches(generation) == true, !isGeneratingNeural,
        neural == nil, unrestrictedLiveMode || eligibility().eligible, selectedTier != .personalClip
      {
        schedulePlan()
      } else {
        render()
      }
      let status = await v3Status
      guard !Task.isCancelled, serverURL == url else { return }
      if updateMotionV3Status(status) { schedulePlan() }
    }
  }

  public func updateServerURL(_ value: String) {
    let url = value.trimmingCharacters(in: .whitespacesAndNewlines)
    guard let parsed = URL(string: url), ["http", "https"].contains(parsed.scheme?.lowercased()),
      parsed.host != nil
    else {
      statusBanner = "Enter an HTTP or HTTPS server address."
      return
    }
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    serverURL = url
    UserDefaults.standard.set(url, forKey: "OpenDeaf.bridge")
    health = .init()
    _ = updateMotionV3Status(nil)
    schedulePlan()
    refreshHealth()
  }

  // MARK: - Patch #12: Lossless Live ASR Streaming & Single FIFO Clause Consumer

  private var replaceActiveOnNextLiveClip = false

  private func invalidateLiveSession(markCancelled: Bool) {
    liveSessionID &+= 1
    nextClauseSequence = 0
    liveFlushTask?.cancel()
    liveFlushTask = nil
    liveWorkerTask?.cancel()
    liveWorkerTask = nil
    if let playbackGeneration {
      finishPlayback(generation: playbackGeneration, reason: .cancelled)
    }
    pendingClauses.removeAll()
    readyClips.removeAll()
    committedTranscript = ""
    revisableTranscript = ""
    flushedCurrentUtterance = false
    replaceActiveOnNextLiveClip = false
    activeClauseSequence = nil
    isGeneratingNeural = false
    liveQueueState = markCancelled ? .cancelled : .idle
  }

  public func toggleMic() {
    if isRecordingMic || micTask != nil {
      micTask?.cancel()
      micTask = nil
      speech.stopListening()
      if unrestrictedLiveMode && !strictGuardrailEnabled { flushRemainingLiveTailOnce() }
      return
    }
    clearMotionStage()
    planTask?.cancel()
    invalidateLiveSession(markCancelled: false)
    let session = liveSessionID
    micTask = Task { [weak self] in
      guard let self, !Task.isCancelled else { return }
      await self.speech.startListening(spoken: self.spokenLanguage) { [weak self] text, isFinal in
        guard let self, self.liveSessionID == session else { return }
        if self.unrestrictedLiveMode && !self.strictGuardrailEnabled {
          self.receiveLiveTranscript(text, isFinal: isFinal)
        } else {
          self.updateText(text, cancelLiveSession: false)
        }
      }
      // NOTE: `startListening` returns after audio engine startup — NOT utterance completion.
      // Never flush remaining transcript here; wait for `isFinal == true` or explicit stop.
      if !Task.isCancelled {
        self.micTask = nil
      }
    }
  }

  /// Processes a live ASR update with explicit finality, tracking committed vs revisable text
  /// separately so same-length partial revisions are never lost and finality flushes exactly once.
  public func receiveLiveTranscript(_ fullText: String, isFinal: Bool) {
    let trimmedFull = fullText.trimmingCharacters(in: .whitespacesAndNewlines)
    inputText = fullText
    editedCaption = nil
    displayCaption = fullText
    selectedTier = .neuralBiLM
    safetyReason = ""

    let uncommitted: String
    if committedTranscript.isEmpty {
      uncommitted = trimmedFull
    } else if trimmedFull.hasPrefix(committedTranscript) {
      uncommitted = String(trimmedFull.dropFirst(committedTranscript.count))
    } else {
      // Partial ASR revision changed earlier characters (possibly keeping the same string length).
      // Find longest common prefix and treat the revised suffix as fresh revisable text.
      let commonLen = zip(committedTranscript, trimmedFull).prefix(while: { $0 == $1 }).count
      let commonIdx = trimmedFull.index(trimmedFull.startIndex, offsetBy: commonLen)
      uncommitted = String(trimmedFull[commonIdx...])
      committedTranscript = String(trimmedFull[..<commonIdx])
    }
    revisableTranscript = uncommitted.trimmingCharacters(in: .whitespacesAndNewlines)

    // Commit complete punctuation-delimited clauses immediately.
    let clausePunctuation: Set<Character> = ["，", "。", "？", "！", "；", ",", ".", "?", "!", ";"]
    if let lastPunctIdx = revisableTranscript.lastIndex(where: { clausePunctuation.contains($0) }) {
      liveFlushTask?.cancel()
      let endCommit = revisableTranscript.index(after: lastPunctIdx)
      let readyText = String(revisableTranscript[..<endCommit]).trimmingCharacters(in: .whitespacesAndNewlines)
      let remainder = String(revisableTranscript[endCommit...]).trimmingCharacters(in: .whitespacesAndNewlines)
      if !readyText.isEmpty {
        commitTextToLiveQueue(readyText)
      }
      if let range = trimmedFull.range(of: readyText, options: .backwards) {
        committedTranscript = String(trimmedFull[..<range.upperBound])
      } else {
        committedTranscript += readyText
      }
      revisableTranscript = remainder
    }

    if isFinal {
      flushRemainingLiveTailOnce()
    } else if !revisableTranscript.isEmpty {
      let session = liveSessionID
      liveFlushTask?.cancel()
      liveFlushTask = Task { [weak self] in
        do { try await Task.sleep(for: .milliseconds(900)) } catch { return }
        guard let self, self.liveSessionID == session, !Task.isCancelled else { return }
        self.flushRevisablePauseSegment()
      }
    }
  }

  /// Flushes the final revisable tail once on recognition finality or explicit stop button tap.
  public func flushRemainingLiveTailOnce() {
    liveFlushTask?.cancel()
    guard !flushedCurrentUtterance else { return }
    flushedCurrentUtterance = true
    let tail = revisableTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
    revisableTranscript = ""
    guard !tail.isEmpty else { return }
    committedTranscript = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
    commitTextToLiveQueue(tail)
  }

  private func flushRevisablePauseSegment() {
    let tail = revisableTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !tail.isEmpty else { return }
    committedTranscript = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
    revisableTranscript = ""
    commitTextToLiveQueue(tail)
  }

  private func commitTextToLiveQueue(_ text: String) {
    let session = liveSessionID
    for piece in Self.splitOversizedText(text) {
      enqueueCommittedClause(piece, sessionID: session, replaceActiveOnFirst: false)
    }
  }

  /// Enqueues one committed clause into the single FIFO consumer with monotonic sequence numbering.
  public func enqueueCommittedClause(
    _ clauseText: String, sessionID: UInt64? = nil, replaceActiveOnFirst: Bool = false
  ) {
    let targetSession = sessionID ?? liveSessionID
    guard targetSession == liveSessionID else { return }
    let trimmed = clauseText.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return }
    if replaceActiveOnFirst && pendingClauses.isEmpty && readyClips.isEmpty {
      replaceActiveOnNextLiveClip = true
    }
    nextClauseSequence += 1
    pendingClauses.append(PendingClause(sessionID: targetSession, sequence: nextClauseSequence, text: trimmed))
    ensureLiveConsumerRunning()
  }

  private func ensureLiveConsumerRunning() {
    guard liveWorkerTask == nil, selectedTab == .signStage else { return }
    guard !pendingClauses.isEmpty else {
      if readyClips.isEmpty && !isGeneratingNeural {
        if case .failed = liveQueueState { return }
        if liveQueueState != .cancelled { liveQueueState = .idle }
      }
      return
    }
    if readyClips.count >= Self.maxReadyQueueCapacity {
      // Lossless backpressure: pause inference and retain pending text until playback frees a slot.
      liveQueueState = .pausedAtCapacity
      isGeneratingNeural = false
      return
    }

    let session = liveSessionID
    let lang = signLanguage
    liveQueueState = .running

    liveWorkerTask = Task { [weak self] in
      guard let self else { return }
      defer {
        if self.liveSessionID == session {
          self.isGeneratingNeural = false
          self.liveWorkerTask = nil
        }
      }
      while !Task.isCancelled && self.liveSessionID == session && self.selectedTab == .signStage {
        if self.readyClips.count >= Self.maxReadyQueueCapacity {
          self.liveQueueState = .pausedAtCapacity
          self.isGeneratingNeural = false
          return
        }
        guard !self.pendingClauses.isEmpty else {
          if case .failed = self.liveQueueState {} else { self.liveQueueState = .idle }
          return
        }
        let clause = self.pendingClauses[0]
        guard clause.sessionID == self.liveSessionID else {
          self.pendingClauses.removeFirst()
          continue
        }
        if !self.replaceActiveOnNextLiveClip,
          self.canStreamV3 || self.activeMotionV3 != nil || self.offlineBundleManager.canSynthesizeOffline
        {
          await self.waitForLivePlayback()
          guard !Task.isCancelled, self.liveSessionID == session, self.selectedTab == .signStage else { return }
        }
        self.isGeneratingNeural = true
        self.liveQueueState = .running
        do {
          let clauseLang: SignLanguage = lang == .family ? .hksl : lang
          let handled: Bool
          if self.offlineBundleManager.offlineModeEnabled {
            handled = await self.tryOfflineMotionV3Synthesis(clause.text, signLanguage: clauseLang) {
              self.removePendingClause(clause)
              self.replaceActiveOnNextLiveClip = false
              self.activeClauseSequence = clause.sequence
            }
          } else {
            let onlineHandled = try await self.tryMotionV3Synthesis(clause.text, signLanguage: clauseLang) {
              self.removePendingClause(clause)
              self.replaceActiveOnNextLiveClip = false
              self.activeClauseSequence = clause.sequence
            }
            if onlineHandled {
              handled = true
            } else if self.offlineBundleManager.canSynthesizeOffline {
              handled = await self.tryOfflineMotionV3Synthesis(clause.text, signLanguage: clauseLang) {
                self.removePendingClause(clause)
                self.replaceActiveOnNextLiveClip = false
                self.activeClauseSequence = clause.sequence
              }
            } else {
              handled = false
            }
          }
          if handled {
            self.removePendingClause(clause)
            self.isGeneratingNeural = false
            continue
          }
          self.removePendingClause(clause)
          self.isGeneratingNeural = false
          self.liveQueueState = .failed(sequence: clause.sequence, message: "OpenSign V3 unavailable")
          self.statusBanner = "OpenSign V3 unavailable on Spark."
        } catch is CancellationError {
          return
        } catch {
          guard !Task.isCancelled, clause.sessionID == self.liveSessionID else { return }
          if self.offlineBundleManager.canSynthesizeOffline, self.pendingClauses.first == clause {
            let clauseLang: SignLanguage = lang == .family ? .hksl : lang
            let offlineHandled = await self.tryOfflineMotionV3Synthesis(clause.text, signLanguage: clauseLang) {
              self.removePendingClause(clause)
              self.replaceActiveOnNextLiveClip = false
              self.activeClauseSequence = clause.sequence
            }
            if offlineHandled {
              self.removePendingClause(clause)
              self.isGeneratingNeural = false
              continue
            }
          }
          self.liveQueueState = .failed(sequence: clause.sequence, message: error.localizedDescription)
          self.statusBanner = self.friendlyErrorMessage(error)
          // A pre-acceptance failure parks the FIFO head. An accepted clause has already
          // been removed and may not be synthesized again under a new stream UUID.
          if self.pendingClauses.first == clause { return }
        }
      }
    }
  }

  /// Delivers a completed clause clip from a live/multi-clause worker without ever skipping the queue
  /// at 92–99% progress or dropping older clips.
  private func deliverReadyClauseClip(_ item: ReadyClauseClip) {
    guard item.sessionID == liveSessionID else { return }
    clearActiveMotionV3()
    selectedTier = .neuralBiLM

    if replaceActiveOnNextLiveClip {
      replaceActiveOnNextLiveClip = false
      activeClip = Self.bridgeClip(
        from: activeClip,
        atProgress: playbackProgress,
        naturalCompletion: false,
        to: item.clip)
      activeClauseSequence = item.sequence
      playbackProgress = 0
      isPlaying = true
      return
    }

    let isPlaceholderStarter = activeClip?.source == "illustrative-starter"
    let isIdleOrNaturallyFinished =
      activeClip == nil || isPlaceholderStarter || (!isPlaying && playbackProgress >= 0.999)
    if isIdleOrNaturallyFinished && readyClips.isEmpty {
      activeClip = Self.bridgeClip(
        from: activeClip,
        atProgress: playbackProgress,
        naturalCompletion: !isPlaceholderStarter,
        to: item.clip)
      activeClauseSequence = item.sequence
      playbackProgress = 0
      isPlaying = true
    } else {
      readyClips.append(item)
    }
  }

  /// Waits until the currently active FIFO worker task finishes or pauses at capacity (for deterministic tests).
  public func waitForLiveWorkerTurn() async {
    await liveWorkerTask?.value
  }

  private func removePendingClause(_ clause: PendingClause) {
    if pendingClauses.first == clause { pendingClauses.removeFirst() }
  }

  private func waitForLivePlayback() async {
    guard activeClauseSequence != nil, activeMotionV3 != nil || activeClip != nil,
      isPlaying || playbackProgress < 0.999
    else { return }
    let generation = activeMotionV3?.generation ?? beginPlayback()
    await waitForPlayback(generation: generation)
  }

  func waitForPlayback(generation: UUID) async {
    await withTaskCancellationHandler {
      await withCheckedContinuation { continuation in
        guard playbackGeneration == generation, playbackFinishReason == nil, !Task.isCancelled else {
          continuation.resume()
          return
        }
        precondition(livePlaybackWaiter == nil)
        livePlaybackWaiter = continuation
      }
    } onCancel: {
      Task { @MainActor in self.finishPlayback(generation: generation, reason: .cancelled) }
    }
  }

  private func advanceLiveQueueIfNeeded() {
    guard !readyClips.isEmpty else {
      ensureLiveConsumerRunning()
      return
    }
    let next = readyClips.removeFirst()
    guard next.sessionID == liveSessionID else {
      advanceLiveQueueIfNeeded()
      return
    }
    activeClip = Self.bridgeClip(
      from: activeClip,
      atProgress: 1.0,
      naturalCompletion: true,
      to: next.clip)
    activeClauseSequence = next.sequence
    playbackProgress = 0
    isPlaying = true
    if liveQueueState == .pausedAtCapacity && readyClips.count < Self.maxReadyQueueCapacity {
      ensureLiveConsumerRunning()
    }
  }

  // MARK: - Sign Capture & SLT Review

  public func startSignCapture() {
    dismissPendingSlt()
    recorder.startRecording()
  }
  public func stopSignCapture() {
    guard var clip = recorder.stopRecording() else {
      statusBanner = "No pose captured."
      return
    }
    clip.signLanguage = signLanguage.rawValue
    clip.writtenScript = writtenScript.rawValue
    stage(clip)
  }
  public func runDemoSignCapture() {
    if recorder.isRecording { _ = recorder.stopRecording() }
    stage(recorder.captureDemoClip(signLanguage: signLanguage, writtenScript: writtenScript))
  }
  private func stage(_ clip: CanonicalClip) {
    dismissPendingSlt()
    pendingSltReview = .init(
      text: "", confidence: 0, status: clip.source == "simulated-capture" ? "demo" : "captured",
      isHighStakes: false, capturedClip: clip)
  }
  public func requestRemoteSlt() {
    guard let review = pendingSltReview, !review.isConfirmed, !isRequestingSlt else { return }
    let clip = review.capturedClip
    guard clip.frames.count <= health.maxSltFrames else {
      statusBanner = "Capture exceeds the server frame limit."
      return
    }
    isRequestingSlt = true
    let version = reviewVersion
    sltTask = Task {
      defer { if reviewVersion == version { isRequestingSlt = false } }
      do {
        let r = try await bridge.translateNeuralSlt(
          serverURL: serverURL, features: clip.frames.map(\.features),
          signLanguage: SignLanguage(rawValue: clip.signLanguage) ?? signLanguage,
          writtenScript: WrittenScript(rawValue: clip.writtenScript) ?? writtenScript,
          hasArkitFace: clip.frames.allSatisfy(\.hasArkitFace))
        guard !Task.isCancelled, reviewVersion == version else { return }
        pendingSltReview = .init(
          text: r.text, confidence: r.confidence, status: r.status, isHighStakes: r.isHighStakes,
          capturedClip: clip)
        statusBanner = r.message
      } catch { if !Task.isCancelled { statusBanner = error.localizedDescription } }
    }
  }
  private func invalidateReview() {
    reviewVersion += 1
    sltTask?.cancel()
    chatTask?.cancel()
    confirmedForChat = nil
    isRequestingSlt = false
  }
  public func updatePendingSltText(_ text: String) {
    guard var r = pendingSltReview else { return }
    invalidateReview()
    r.text = text
    r.isConfirmed = false
    r.isHighStakes = r.isHighStakes || SafetyGuardrail.isHighStakes(text)
    pendingSltReview = r
  }
  public func confirmPendingSlt(speakAloud: Bool) {
    guard var r = pendingSltReview, !r.isConfirmed, !SafetyGuardrail.normalize(r.text).isEmpty
    else { return }
    invalidateReview()
    r.isConfirmed = true
    confirmedForChat = r
    pendingSltReview = r
    messages.append(
      .init(senderLabel: "Signer", isDad: true, text: r.text, isHighStakes: r.isHighStakes))
    if speakAloud { speech.speakConfirmed(text: r.text, spoken: spokenLanguage) }
  }
  public func askAIWithConfirmedSlt() {
    guard let r = confirmedForChat, r.isConfirmed else { return }
    let version = reviewVersion
    chatTask?.cancel()
    chatTask = Task {
      do {
        let reply = try await bridge.chat(
          serverURL: serverURL, text: r.text, confirmedBySigner: true, signLanguage: signLanguage,
          spokenLanguage: spokenLanguage, writtenScript: writtenScript)
        guard reviewVersion == version, !Task.isCancelled else { return }
        messages.append(
          .init(
            senderLabel: "AI assistant", isAI: true, text: reply.text,
            isHighStakes: r.isHighStakes || reply.suggestedPlan?.isHighStakes == true))
      } catch { if !Task.isCancelled { statusBanner = error.localizedDescription } }
    }
  }
  public func dismissPendingSlt() {
    invalidateReview()
    pendingSltReview = nil
  }
  public func enrollPersonalPhrase(
    meaningYue: String, meaningZh: String, meaningEn: String, glossHint: String,
    signLanguage: SignLanguage, clip: CanonicalClip
  ) {
    let labels = [meaningYue, meaningZh, meaningEn]
    guard labels.contains(where: { !SafetyGuardrail.normalize($0).isEmpty }), !clip.frames.isEmpty
    else { return }
    var row =
      phrases.first { p in
        p.signLanguage == signLanguage
          && labels.contains { PersonalPhraseStore.textMatches($0, phrase: p) }
      }
      ?? .init(
        signLanguage: signLanguage, meaningYue: meaningYue, meaningZh: meaningZh,
        meaningEn: meaningEn, glossHint: glossHint, clips: [])
    row.meaningYue = meaningYue
    row.meaningZh = meaningZh
    row.meaningEn = meaningEn
    row.glossHint = glossHint
    row.isHighStakes = row.isHighStakes || labels.contains(where: SafetyGuardrail.isHighStakes)
    row.clips.append(clip)
    store.upsert(row)
    reloadPhrases()
  }
  public func deletePhrase(_ phrase: PersonalPhrase) {
    store.delete(phrase)
    reloadPhrases()
  }
  public func deletePhrase(_ id: String) {
    if let p = phrases.first(where: { $0.id == id }) { deletePhrase(p) }
  }
  private func reloadPhrases() {
    phrases = store.phrases
    statusBanner = store.errorMessage
    schedulePlan()
  }
  public func previewPhrase(_ phrase: PersonalPhrase) {
    selectedTab = .signStage
    applyQuickPhrase(
      phrase.label(for: writtenScript), language: phrase.signLanguage, script: writtenScript)
  }

  private var customVrmDestination: URL {
    let base =
      FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
      ?? FileManager.default.temporaryDirectory
    return base.appendingPathComponent("OpenDeaf", isDirectory: true)
      .appendingPathComponent("custom-avatar.vrm")
  }

  private func loadSavedCustomVrm() {
    let url = customVrmDestination
    guard FileManager.default.fileExists(atPath: url.path) else { return }
    customVrmURL = url
    customVrmName = UserDefaults.standard.string(forKey: "OpenDeaf.customVrmName") ?? "Custom Avatar.vrm"
  }

  public func importCustomVrm(from url: URL) {
    let accessed = url.startAccessingSecurityScopedResource()
    defer { if accessed { url.stopAccessingSecurityScopedResource() } }
    do {
      let dst = customVrmDestination
      try FileManager.default.createDirectory(
        at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
      if FileManager.default.fileExists(atPath: dst.path) {
        try FileManager.default.removeItem(at: dst)
      }
      try FileManager.default.copyItem(at: url, to: dst)
      customVrmURL = dst
      customVrmName = url.lastPathComponent
      UserDefaults.standard.set(url.lastPathComponent, forKey: "OpenDeaf.customVrmName")
      avatarStyle = .realisticVRM
    } catch {
      statusBanner = "Could not import VRM file: \(error.localizedDescription)"
    }
  }

  public func resetDefaultVrm() {
    try? FileManager.default.removeItem(at: customVrmDestination)
    customVrmURL = nil
    customVrmName = nil
    UserDefaults.standard.removeObject(forKey: "OpenDeaf.customVrmName")
  }
}
