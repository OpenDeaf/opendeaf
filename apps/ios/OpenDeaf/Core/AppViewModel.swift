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

/// Only the waiting items are editable. Reserve the head synchronously on the main actor,
/// before a second send, a health callback or a new microphone partial can arrive.
struct SignQueue {
  struct Request {
    let item: SignQueueItem
    let script: WrittenScript
    let localOnly: Bool
    let originalSource: String?
  }
  private(set) var waiting = [Request]()
  private(set) var generating: Request?

  mutating func append(_ request: Request) { waiting.append(request) }
  mutating func reserve() -> Request? {
    guard generating == nil, !waiting.isEmpty else { return nil }
    generating = waiting.removeFirst()
    return generating
  }
  mutating func finish() { generating = nil }
  mutating func remove(_ id: UUID) { waiting.removeAll { $0.item.id == id } }
  mutating func clear() { waiting.removeAll() }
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

/// Frame and microphone updates invalidate only the small controls displaying them.
@MainActor final class StagePlaybackMonitor: ObservableObject {
  @Published var progress = 0.0
  @Published var audioLevel: CGFloat = 0
}

/// The camera views read this value through SwiftUI observation. Recording
/// frames should not publish changes to unrelated controls or sheets.
@MainActor @Observable private final class CameraOverlayMonitor {
  var overlay = LivePoseOverlay()
}

@MainActor public final class AppViewModel: ObservableObject {
  public static let maxBiLMTicks = 120

  @Published public private(set) var inputText = ""
  @Published public private(set) var editedCaption: String?
  @Published public var appLanguage: AppLanguage = .zhHant {
    didSet {
      appLanguage.save(to: defaults)
    }
  }
  @Published public var sessionMode: SigningSessionMode = .normal {
    didSet {
      guard sessionMode != oldValue else { return }
      defaults.set(sessionMode.rawValue, forKey: SigningSessionMode.defaultsKey)
      // Finish the captured phrase without touching the playing sign.
      if isRecordingMic || micTask != nil { stopMicListening(flushTail: true) }
    }
  }
  @Published public private(set) var signLanguage: SignLanguage = .hksl
  @Published public private(set) var spokenLanguage: SpokenLanguage = .yue {
    didSet {
      guard spokenLanguage != oldValue else { return }
      defaults.set(spokenLanguage.rawValue, forKey: SpokenLanguage.defaultsKey)
    }
  }
  @Published public private(set) var writtenScript: WrittenScript = .zhHantHK
  @Published public private(set) var selectedTier: PlaybackTier = .neuralBiLM
  @Published public private(set) var displayCaption = ""
  @Published public private(set) var nowSigningText = ""
  @Published public private(set) var liveTranscriptPreview = ""
  @Published private var signQueue = SignQueue()
  public var queuedItems: [SignQueueItem] { signQueue.waiting.map(\.item) }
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
  let stageOrbit = SignerOrbit()
  public var stageCameraYawDegrees: Float {
    get { stageOrbit.pose.x }
    set { stageOrbit.present(yaw: newValue) }
  }
  @Published public var isPlaying = false
  let playbackMonitor = StagePlaybackMonitor()
  public var playbackProgress: Double {
    get { playbackMonitor.progress }
    set { playbackMonitor.progress = min(1, max(0, newValue)) }
  }
  public var micAudioLevel: CGFloat { playbackMonitor.audioLevel }

  func recordProgress(_ progress: Double, generation: UUID) {
    guard playbackGeneration == generation, playbackFinishReason == nil, isPlaying else { return }
    playbackProgress = progress
  }

  @Published public var playbackSpeed: PlaybackSpeed = .normal {
    didSet {
      guard playbackSpeed != oldValue else { return }
      defaults.set(playbackSpeed.rawValue, forKey: PlaybackSpeed.defaultsKey)
    }
  }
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
  @Published public private(set) var isRecordingSign = false
  @Published public private(set) var isRequestingSlt = false
  private let cameraOverlay = CameraOverlayMonitor()
  public var liveOverlay: LivePoseOverlay { cameraOverlay.overlay }
  @Published public private(set) var liveQueueState: LiveQueueState = .idle
  @Published public private(set) var activeClauseSequence: Int?
  @Published private var notice: KeyPath<L10n, String>?
  public var statusBanner: String? { notice.map { l10n[keyPath: $0] } }
  func dismissNotice() { notice = nil }
  @Published public var highContrastLightMode = UserDefaults.standard.bool(forKey: "OpenDeaf.light")
  {
    didSet { UserDefaults.standard.set(highContrastLightMode, forKey: "OpenDeaf.light") }
  }
  private var isSyncingGuardrail = false
  @Published public var strictGuardrailEnabled: Bool = false
  {
    didSet {
      defaults.set(strictGuardrailEnabled, forKey: SafetyGuardrail.strictGuardrailDefaultsKey)
      guard !isSyncingGuardrail else { return }
      if !strictGuardrailEnabled { blockedSources.removeAll() }
      isSyncingGuardrail = true
      unrestrictedLiveMode = !strictGuardrailEnabled
      isSyncingGuardrail = false
      // The new policy is evaluated when each waiting request reaches the head.
    }
  }
  @Published public var unrestrictedLiveMode: Bool = true
  {
    didSet {
      defaults.set(unrestrictedLiveMode, forKey: "OpenDeaf.unrestrictedLive")
      guard !isSyncingGuardrail else { return }
      if unrestrictedLiveMode && strictGuardrailEnabled {
        isSyncingGuardrail = true
        strictGuardrailEnabled = false
        isSyncingGuardrail = false
        blockedSources.removeAll()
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

  public enum ActiveEngineMode: Hashable, Sendable {
    case onDevice
    case sparkPro
  }

  public var activeEngineMode: ActiveEngineMode {
    offlineBundleManager.offlineModeEnabled ? .onDevice : .sparkPro
  }

  public var l10n: L10n { L10n(appLanguage) }

  public var upNextText: String? {
    signQueue.waiting.first?.item.text
  }

  public var totalQueuedCount: Int {
    signQueue.waiting.count
  }

  public var activeCaptionText: String {
    if let fixture = activeDiagnosticFixture { return l10n.fixtureName(fixture) }
    if let activeBridgeSampleName { return activeBridgeSampleName }
    let primary = nowSigningText.trimmingCharacters(in: .whitespacesAndNewlines)
    if !primary.isEmpty { return primary }
    return (editedCaption ?? displayCaption).trimmingCharacters(in: .whitespacesAndNewlines)
  }

  /// True while a 3D sign is actively playing (or paused mid-clip / actively generating)
  /// so incoming inputs NEVER abruptly cut off or replace the active signer.
  public var isSignPlaybackProtected: Bool {
    guard !isMotionV3Preview else { return false }
    if isGeneratingNeural || isPlanPending || signQueue.generating != nil { return true }
    if activeMotionV3 != nil {
      if isPlaying { return true }
      if playbackFinishReason == nil { return true }
    }
    if activeClip != nil && (isPlaying || playbackProgress < 1) {
      return true
    }
    return false
  }

  /// True when the active phrase includes medical, dosage, financial, legal, or emergency details
  /// Keep the warning visible if the user turns on strict mode during protected playback.
  public var showsCriticalDetailsNotice: Bool {
    guard selectedTier != .blockedHighStakes, !activeCaptionText.isEmpty else { return false }
    return SafetyGuardrail.requiresVerificationFootnote(activeCaptionText)
      || activeCivicReceipt?.safetyBannerRequired == true
      || lastOfflinePlan?.isHighStakes == true
  }

  public var hasPlayableMotion: Bool {
    !isGeneratingNeural && !isPlanPending
      && ((activeMotionV3?.frameCount ?? 0) > 0 || activeClip?.frames.isEmpty == false)
      && !(strictGuardrailEnabled && selectedTier == .blockedHighStakes)
  }

  public func setAppLanguage(_ language: AppLanguage) {
    appLanguage = language
  }

  public func setSessionMode(_ mode: SigningSessionMode) {
    sessionMode = mode
  }

  public func setPlaybackSpeed(_ speed: PlaybackSpeed) {
    playbackSpeed = speed
  }

  public func selectOnDeviceEngine() {
    notice = nil
    offlineBundleManager.offlineModeEnabled = true
  }

  public func selectSparkProEngine() {
    notice = nil
    offlineBundleManager.offlineModeEnabled = false
    refreshHealth()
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
    planTask = nil
    stopMicListening(flushTail: false)
    clearMotionStage()
    invalidateLiveSession(markCancelled: false)
    inputText = ""
    editedCaption = nil
    displayCaption = ""
    nowSigningText = ""
    liveTranscriptPreview = ""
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

  public func skipToNextQueuedSign() {
    guard !signQueue.waiting.isEmpty else { return }
    planTask?.cancel()
    planTask = nil
    liveWorkerTask?.cancel()
    liveWorkerTask = nil
    signQueue.finish()
    isGeneratingNeural = false
    isPlanPending = false
    holdingCaption = false
    if let playbackGeneration { finishPlayback(generation: playbackGeneration, reason: .cleared) }
    motionConnection?.cancel()
    motionConnection = nil
    activeMotionV3 = nil
    activeClip = nil
    isPlaying = false
    playbackProgress = 1
    ensureLiveConsumerRunning()
  }

  public func clearSignQueue() {
    signQueue.clear()
  }

  public func removeQueuedItem(id: UUID) {
    signQueue.remove(id)
  }

  func submitScan(_ result: ScannedTextResult, allowSpark: Bool = false) {
    // A scan can contain patient details. Only send text after an explicit Spark choice.
    if !allowSpark || !health.reachable { selectOnDeviceEngine() }
    enqueueOrPlayPhrase(result.text, language: .hksl, script: .zhHantHK, source: .scan)
    if result.averageConfidence < 0.5 || result.text.count < 3 {
      notice = \.scanLowConfidenceBanner
    } else if activeEngineMode == .onDevice && !offlineBundleManager.isBusy && !offlineBundleManager.canSynthesizeOffline {
      notice = \.scanNeedOfflineBundleBanner
    }
  }

  public func submitPhrase(_ text: String, source: SignInputSource = .typed) {
    enqueueOrPlayPhrase(text, language: signLanguage, script: writtenScript, source: source)
  }

  private func enqueueOrPlayPhrase(
    _ text: String,
    language: SignLanguage,
    script: WrittenScript,
    source: SignInputSource,
    nmmTags explicitTags: [String] = []
  ) {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return }
    notice = nil

    if isMotionV3Preview { clearMotionStage() }
    if !isSignPlaybackProtected && totalQueuedCount == 0 {
      if source != .voice { holdingCaption = false }
      signLanguage = language
      writtenScript = script
    }
    let pieces = Self.splitOversizedText(trimmed)
    for piece in pieces {
      enqueueCommittedClause(piece, signLanguage: language, source: source, nmmTags: explicitTags, script: script)
    }
  }

  private func friendlyErrorMessage(_ error: Error) -> KeyPath<L10n, String> {
    if error is MotionV3StreamError { return \.errSparkCantSign }
    if let wireError = error as? MotionWireV3.WireError {
      switch wireError {
      case .invalidControlMessage, .invalidHeader, .invalidSize:
        return \.errStreamInterrupted
      default:
        return \.errStreamOutOfSync
      }
    }
    if let interrupted = error as? MotionPlaybackInterrupted {
      return friendlyErrorMessage(interrupted.underlying)
    }
    if let urlError = error as? URLError {
      switch urlError.code {
      case .notConnectedToInternet, .networkConnectionLost:
        return \.errConnectionLost
      case .timedOut:
        return \.errTimedOut
      case .cannotConnectToHost, .cannotFindHost, .dnsLookupFailed:
        return \.errCantReachSpark
      default:
        return \.errNetworkHiccup
      }
    }
    return \.errGenericSign
  }

  /// Observable queue diagnostics for unit testing and UI inspection.
  public var readyQueueCount: Int { signQueue.waiting.count }
  public var pendingClauseCount: Int { totalQueuedCount + (signQueue.generating == nil ? 0 : 1) }
  public var currentLiveSessionID: UInt64 { liveSessionID }
  public var committedLiveText: String { committedTranscript }
  public var revisableLiveText: String { revisableTranscript }

  private let bridge: BridgeClient
  private let defaults: UserDefaults
  private let recorder = VisionPoseRecorder()
  private let speech: SpeechListeningDriver
  private let store: PersonalPhraseStore
  private var subscriptions = Set<AnyCancellable>()
  private var planTask: Task<Void, Never>?, healthTask: Task<Void, Never>?,
    micTask: Task<Void, Never>?, sltTask: Task<Void, Never>?,
    liveFlushTask: Task<Void, Never>?, liveWorkerTask: Task<Void, Never>?
  private var captionAdvanceTask: Task<Void, Never>?
  private var holdingCaption = false {
    didSet {
      if !holdingCaption {
        captionAdvanceTask?.cancel()
        captionAdvanceTask = nil
      }
    }
  }
  private var captureMode: SigningSessionMode?
  private var livePlaybackWaiter: CheckedContinuation<Void, Never>?
  @Published private(set) var playbackGeneration: UUID?
  private(set) var playbackFinishReason: PlaybackFinishReason?
  private var motionConnection: MotionStream?
  private var rendererReadyGeneration: UUID?
  private var liveSessionID: UInt64 = 0
  private var micSessionGeneration: UInt64 = 0
  private var nextClauseSequence = 0
  private var activeUtteranceRawText = ""
  private var committedTranscript = ""
  private var revisableTranscript = ""
  private var flushedCurrentUtterance = false
  private var normalUtteranceDelivered = false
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
    docTranslateClient: DocTranslateClient = DocTranslateClient(),
    userDefaults: UserDefaults = .standard,
    speechDriver: SpeechListeningDriver? = nil
  ) {
    self.bridge = bridge
    self.defaults = userDefaults
    self.speech = speechDriver ?? SpeechEngine()
    self.offlineBundleManager = offlineBundleManager
      ?? OfflineBundleManager(userDefaults: userDefaults, autoScan: autoScheduleInitialPlan)
    self.customOfflinePlanner = offlinePlanner
    self.docTranslateClient = docTranslateClient
    self.appLanguage = AppLanguage.load(from: userDefaults)
    let strict = userDefaults.bool(forKey: SafetyGuardrail.strictGuardrailDefaultsKey)
    self.strictGuardrailEnabled = strict
    self.unrestrictedLiveMode = !strict
    if let rawMode = userDefaults.string(forKey: SigningSessionMode.defaultsKey),
      let mode = SigningSessionMode(rawValue: rawMode)
    {
      self.sessionMode = mode
    }
    if let rawSpoken = userDefaults.string(forKey: SpokenLanguage.defaultsKey),
      let spoken = SpokenLanguage(rawValue: rawSpoken)
    {
      self.spokenLanguage = spoken
    }
    let storedSpeed = userDefaults.double(forKey: PlaybackSpeed.defaultsKey)
    if let speed = PlaybackSpeed(rawValue: storedSpeed) {
      self.playbackSpeed = speed
    }
    store = PersonalPhraseStore()
    phrases = store.phrases
    serverURL =
      userDefaults.string(forKey: "OpenDeaf.bridge") ?? BridgeClient.defaultServerURL
    recorder.onLimitReached = { [weak self] in self?.stopSignCapture() }
    recorder.$isRecording.assign(to: &$isRecordingSign)
    recorder.$liveOverlay
      .sink { [weak cameraOverlay] frame in cameraOverlay?.overlay = frame }
      .store(in: &subscriptions)
    recorder.$captureSession.sink { [weak self] _ in self?.objectWillChange.send() }.store(
      in: &subscriptions)
    self.speech.isListeningPublisher.sink { [weak self] listening in
      guard let self else { return }
      let interrupted = self.isRecordingMic && !listening && self.captureMode != nil
      self.isRecordingMic = listening
      if interrupted {
        // The driver stopped unexpectedly. Reject late partials and pending pause commits.
        self.micSessionGeneration &+= 1
        self.liveFlushTask?.cancel()
        self.captureMode = nil
        self.liveTranscriptPreview = ""
        self.revisableTranscript = ""
        self.notice = \.errMicUnavailable
      }
    }.store(in: &subscriptions)
    self.speech.audioLevelPublisher
      .sink { [weak playbackMonitor] level in playbackMonitor?.audioLevel = level }
      .store(in: &subscriptions)
    self.offlineBundleManager.objectWillChange
      .sink { [weak self] _ in self?.objectWillChange.send() }
      .store(in: &subscriptions)
    self.offlineBundleManager.$verificationState.dropFirst()
      .sink { [weak self] _ in
        guard let self, self.offlineBundleManager.offlineModeEnabled else { return }
        self.refreshHealth()
      }.store(in: &subscriptions)
    self.offlineBundleManager.$offlineModeEnabled
      .dropFirst()
      .removeDuplicates()
      .sink { [weak self] enabled in
        guard let self else { return }
        if enabled {
          self.healthTask?.cancel()
          self.health = BridgeHealthStatus(
            reachable: false,
            neuralAvailable: self.offlineBundleManager.canSynthesizeOffline,
            neuralBackend: self.offlineBundleManager.activeBundle?.isVerified == true
              ? "offline-bundle" : "airplane-mode",
            errorMessage: nil
          )
        } else {
          self.refreshHealth()
        }
      }
      .store(in: &subscriptions)
    notice = store.errorMessage == nil ? nil : \.storageError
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
    activeClip = nil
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
      notice = \.errGenericSign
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
        self.notice = self.friendlyErrorMessage(error)
      }
    }
  }

  public func toggleStageCameraAngle() {
    stageOrbit.togglePreset()
  }

  private func clearMotionStage() {
    guard isMotionV3Preview || activeMotionV3 != nil || motionConnection != nil else { return }
    activeDiagnosticFixture = nil
    activeBridgeSampleName = nil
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
    return resetPlaybackSession()
  }

  /// Replay replaces the display session without cancelling a still-streaming ledger.
  private func resetPlaybackSession() -> UUID {
    livePlaybackWaiter?.resume()
    livePlaybackWaiter = nil
    let next = UUID()
    playbackProgress = 0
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
    guard rendererReadyGeneration == generation, isPlaying,
          activeMotionV3?.final != false else { return }
    finishPlayback(generation: generation, reason: .displayedEnd)
  }

  public func finishPlayback(generation: UUID, reason: PlaybackFinishReason) {
    guard playbackGeneration == generation, playbackFinishReason == nil else { return }
    playbackFinishReason = reason
    let waiter = livePlaybackWaiter
    livePlaybackWaiter = nil

    if reason == .displayedEnd {
      playbackProgress = 1
      isPlaying = false
    } else if reason == .vrmFailure || reason == .initialEntityUnavailable || activeMotionV3?.generation == generation {
      motionConnection?.cancel()
      motionConnection = nil
      playbackProgress = 0
      isPlaying = false
      activeMotionV3 = nil
      activeDiagnosticFixture = nil
      activeBridgeSampleName = nil
      if reason == .vrmFailure || reason == .initialEntityUnavailable || reason == .interrupted {
        activeClip = nil
        selectedTier = .captionOnly
        safetyReason = "3D motion could not be displayed."
        // Keep the caption readable when a local signer is missing, then resume the queue.
        if reason != .interrupted, let sequence = activeClauseSequence {
          waitForCaptionReading(sequence: sequence, text: activeCaptionText)
        }
      }
    }

    waiter?.resume()
    if reason == .displayedEnd { ensureLiveConsumerRunning() }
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

      var accepted: MotionStreamLedger?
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
            accepted = ledger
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
            guard let activeMotionV3, accepted === activeMotionV3.ledger else {
              throw MotionWireV3.WireError.invalidControlMessage
            }
            try activeMotionV3.ledger.register(message)
          case .provenance(let message):
            guard let activeMotionV3, accepted === activeMotionV3.ledger,
                  capabilities.contains("provenance_v1") else {
              throw MotionWireV3.WireError.invalidControlMessage
            }
            try activeMotionV3.ledger.register(message)
          case .civicReceipt(let receipt):
            activeCivicReceipt = receipt
          case .chunk(let chunk):
            guard let playback = activeMotionV3, accepted === playback.ledger else {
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
          guard let current = activeMotionV3, current.ledger === accepted else {
            try Task.checkCancellation()
            return
          }
          finishPlayback(generation: current.generation, reason: Task.isCancelled ? .cancelled : .interrupted)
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

    await offlineBundleManager.waitForScan()
    guard !Task.isCancelled else { return false }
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

      let ledger = try result.makeMotionLedger()
      motionConnection?.cancel()
      motionConnection = nil
      let playback = MotionPlayback(generation: beginPlayback(), ledger: ledger)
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
    } catch OfflineMotionSynthesizerError.noLexiconMatch {
      // Keep the caption or use an explicitly labelled illustration.
      return false
    } catch {
      if !Task.isCancelled {
        notice = \.errOfflineSign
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
      let url = serverURL
      let fetched = try? await bridge.fetchMotionV3Status(serverURL: url)
      try Task.checkCancellation()
      guard serverURL == url, !offlineBundleManager.offlineModeEnabled else { return false }
      motionV3Status = fetched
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
        notice = friendlyErrorMessage(error)
        throw error
      }
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      if !Task.isCancelled { notice = friendlyErrorMessage(error) }
      throw error
    }
  }

  // MARK: - Text & Language Controls

  public func updateText(_ text: String) {
    if isSignPlaybackProtected || totalQueuedCount > 0 {
      submitPhrase(text)
      return
    }
    guard text != inputText || isMotionV3Preview else { return }
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    inputText = text
    editedCaption = nil
    schedulePlan()
  }
  public func updateEditedCaption(_ text: String) {
    guard text != editedCaption || isMotionV3Preview else { return }
    // Keep the original source with each edit so strict review sees both texts.
    let source = inputText
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
    if isMotionV3Preview { clearMotionStage() }
    if !isSignPlaybackProtected && totalQueuedCount == 0 { holdingCaption = false }
    for piece in Self.splitOversizedText(text) {
      enqueueCommittedClause(piece, originalSource: source)
    }
  }
  public func applyLlmSuggestion() { if let s = llmSuggestion { updateEditedCaption(s) } }
  public func applyQuickPhrase(_ text: String, language: SignLanguage, script: WrittenScript) {
    enqueueOrPlayPhrase(text, language: language, script: script, source: .quickPhrase)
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

    let clauseText = clause.text.trimmingCharacters(in: .whitespacesAndNewlines)
    let tags = (clause.streamPayload?.nmmTags ?? []).map(SafetyGuardrail.normalizeTag)
    selectedTab = .signStage
    guard !clauseText.isEmpty else { return }

    guard clause.streamPayload != nil else { return }
    enqueueOrPlayPhrase(clauseText, language: targetLang, script: writtenScript, source: .document, nmmTags: tags)
  }

  public func selectSignLanguage(_ value: SignLanguage) {
    guard value != signLanguage else { return }
    if isSignPlaybackProtected || totalQueuedCount > 0 {
      signLanguage = value
      return
    }
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    signLanguage = value
  }
  public func selectSpokenLanguage(_ value: SpokenLanguage) {
    guard spokenLanguage != value else { return }
    spokenLanguage = value
    if isRecordingMic || micTask != nil {
      // Restart live mic seamlessly on the newly chosen speech recognition locale without cutting off 3D playback.
      stopMicListening(flushTail: true)
      startMicListening()
    }
  }
  public func selectWrittenScript(_ value: WrittenScript) {
    guard value != writtenScript else { return }
    if isSignPlaybackProtected || totalQueuedCount > 0 {
      writtenScript = value
      return
    }
    clearMotionStage()
    invalidateLiveSession(markCancelled: true)
    writtenScript = value
  }
  public func replayCurrentClip() {
    guard hasPlayableMotion else { return }
    let next = resetPlaybackSession()
    if let motion = activeMotionV3 {
      activeMotionV3 = MotionPlayback(generation: next, ledger: motion.ledger)
    }
    isPlaying = true
  }

  public func togglePlayback() {
    guard hasPlayableMotion else { return }
    if isPlaying {
      isPlaying = false
      return
    }
    let count = activeMotionV3?.frameCount ?? activeClip?.frames.count ?? 0
    let atLastFrame = count > 1 && playbackProgress * Double(count) >= Double(count - 1)
    let atEnd = activeMotionV3?.final != false && (playbackProgress >= 0.98 || atLastFrame)
    if playbackFinishReason == .displayedEnd || atEnd {
      replayCurrentClip()
    } else {
      isPlaying = true
    }
  }

  public func completeCurrentClipPlayback() {
    guard let playbackGeneration, activeMotionV3?.final != false, hasPlayableMotion else { return }
    finishPlayback(generation: playbackGeneration, reason: .displayedEnd)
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
          beginPlayback()
          activeClip = personal
          isPlaying = true
        }
        return
      }
      if let generated {
        selectedTier = .neuralBiLM
        if generated.id != activeClip?.id {
          beginPlayback()
          activeClip = generated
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
        beginPlayback()
        activeClip = starter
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
      if next != nil { beginPlayback() } else { playbackProgress = 0 }
      activeClip = next
      isPlaying = next != nil
    }
  }
  private func composedClipUnrestricted(for text: String? = nil, language: SignLanguage? = nil, script: WrittenScript? = nil) -> CanonicalClip? {
    let caption = SafetyGuardrail.normalize(text ?? displayCaption).lowercased()
    let concepts: [(String, CanonicalClip)] = [
      (#"你好|您好|多謝|謝謝|谢谢|唔該|唔该|\b(?:hi|hello|thanks?)\b"#, StarterClips.hello),
      (#"食飯|吃饭|吃飯|食咗飯|午飯|晚飯|早餐|\b(?:eat|eaten|dinner|lunch|meal)\b"#, StarterClips.eatDinner),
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
      id: "illustration-\(generation.gen)-\(nextClauseSequence)",
      signLanguage: (language ?? signLanguage).rawValue,
      writtenScript: (script ?? writtenScript).rawValue,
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

  private func schedulePlan() {
    guard !isMotionV3Preview, !isSignPlaybackProtected, totalQueuedCount == 0 else { return }
    let text = editedCaption ?? inputText
    guard !SafetyGuardrail.normalize(text).isEmpty else {
      nowSigningText = ""
      displayCaption = ""
      activeClip = nil
      selectedTier = .neuralBiLM
      return
    }
    enqueueOrPlayPhrase(text, language: signLanguage, script: writtenScript, source: .typed)
  }

  /// Apply the same eligibility gate to every strict-mode request, including queued speech,
  /// documents and offline photos. Never start a preview while the final motion is loading.
  private func resolve(_ ticket: PlanGeneration, localOnly: Bool) async {
    if !localOnly {
      let request = SignPlanRequest(text: inputText, signLanguage: signLanguage, spokenLanguage: spokenLanguage,
                                    writtenScript: writtenScript, knownPhrases: phrases)
      let result = try? await bridge.planSign(serverURL: serverURL, request: request)
      guard generation == ticket, !Task.isCancelled else { return }
      if let result {
        plan = result
        llmSuggestion = result.llmSuggestion
        nmmTags += result.nmmTags.map(SafetyGuardrail.normalizeTag)
        fingerspellingSpans = result.fingerspellingSpans
        let raw = SafetyGuardrail.evaluateSourceAndCaptionEligibility(
          text: inputText, caption: result.caption, llmSuggestion: result.llmSuggestion,
          planIsHighStakes: result.isHighStakes, signLanguage: signLanguage, nmmTags: nmmTags)
        if raw.isHighStakes { blockedSources.insert(sourceKey) }
        displayCaption = editedCaption ?? result.caption
      }
    }
    if plan == nil {
      await offlineBundleManager.waitForScan()
      guard generation == ticket, !Task.isCancelled else { return }
      nmmTags += SafetyGuardrail.offlineTags(inputText) + SafetyGuardrail.offlineTags(displayCaption)
      let offline = await activeOfflinePlanner.plan(text: displayCaption,
        signLanguage: signLanguage == .family ? .hksl : signLanguage, explicitNMMTags: nmmTags)
      guard generation == ticket, !Task.isCancelled else { return }
      lastOfflinePlan = offline
      if offline.isHighStakes { blockedSources.insert(sourceKey) }
    }
    settled = .init(generation: ticket, offline: plan == nil)
    isPlanPending = false
    let personal = exactPhrase?.clips.contains { $0.source == "vision-camera" || $0.source == "personal" } == true
    guard eligibility().eligible, !personal else { render(); return }
    if !localOnly, plan != nil {
      do {
        if try await tryMotionV3Synthesis(displayCaption, signLanguage: signLanguage, nmmTags: nmmTags) { return }
      } catch {
        guard generation == ticket, !Task.isCancelled else { return }
        notice = friendlyErrorMessage(error)
      }
    }
    await offlineBundleManager.waitForScan()
    guard generation == ticket, !Task.isCancelled else { return }
    if offlineBundleManager.canSynthesizeOffline,
       await tryOfflineMotionV3Synthesis(displayCaption, signLanguage: signLanguage, nmmTags: nmmTags) { return }
    guard generation == ticket, !Task.isCancelled else { return }
    render()
  }

  public func setPreferV3MotionStream(_ value: Bool) {
    defaults.set(value, forKey: "OpenDeaf.preferV3MotionStream")
    preferV3MotionStream = value
  }

  public func refreshHealth() {
    healthTask?.cancel()
    guard !offlineBundleManager.offlineModeEnabled else {
      health = BridgeHealthStatus(
        reachable: false, neuralAvailable: offlineBundleManager.canSynthesizeOffline,
        neuralBackend: offlineBundleManager.activeBundle?.isVerified == true ? "offline-bundle" : "airplane-mode",
        errorMessage: nil)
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
            motionV3Status = nil
            let status = try? await bridge.fetchMotionV3Status(serverURL: candidate)
            guard !Task.isCancelled, serverURL == candidate else { return }
            motionV3Status = status
            return
          }
        }
      }
      health = result
      let status = await v3Status
      guard !Task.isCancelled, serverURL == url else { return }
      motionV3Status = status
    }
  }

  public func updateServerURL(_ value: String) {
    let url = value.trimmingCharacters(in: .whitespacesAndNewlines)
    guard let parsed = URL(string: url), ["http", "https"].contains(parsed.scheme?.lowercased()),
      parsed.host != nil
    else {
      notice = \.errInvalidURL
      return
    }
    serverURL = url
    defaults.set(url, forKey: "OpenDeaf.bridge")
    health = .init()
    motionV3Status = nil
    refreshHealth()
  }

  // MARK: - Speech capture and playback lifetime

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
    signQueue = SignQueue()
    holdingCaption = false
    activeUtteranceRawText = ""
    committedTranscript = ""
    revisableTranscript = ""
    flushedCurrentUtterance = false
    normalUtteranceDelivered = false
    activeClauseSequence = nil
    isGeneratingNeural = false
    liveQueueState = markCancelled ? .cancelled : .idle
  }

  public func applicationDidEnterBackground() {
    if isRecordingMic || micTask != nil || captureMode != nil { stopMicListening(flushTail: false) }
  }

  public func toggleMic() {
    if isRecordingMic || micTask != nil {
      stopMicListening(flushTail: true)
      return
    }
    startMicListening()
  }

  /// Starts microphone listening according to the active `sessionMode` (`.normal` single-utterance
  /// vs `.continuous` live conversation), NEVER interrupting an actively playing 3D sign.
  public func startMicListening() {
    micTask?.cancel()
    micTask = nil
    liveFlushTask?.cancel()
    liveFlushTask = nil
    micSessionGeneration &+= 1
    let micGen = micSessionGeneration
    let mode = sessionMode
    captureMode = mode

    liveTranscriptPreview = ""
    activeUtteranceRawText = ""
    committedTranscript = ""
    revisableTranscript = ""
    flushedCurrentUtterance = false
    normalUtteranceDelivered = false

    micTask = Task { [weak self] in
      guard let self, !Task.isCancelled else { return }
      await self.speech.startListening(
        spoken: self.spokenLanguage,
        continuous: mode == .continuous
      ) { [weak self] text, isFinal in
        guard let self, self.micSessionGeneration == micGen else { return }
        if mode == .normal {
          self.receiveNormalVoiceTranscript(text, isFinal: isFinal)
        } else {
          self.receiveContinuousVoiceTranscript(text, isFinal: isFinal)
        }
      }
      if !Task.isCancelled && self.micSessionGeneration == micGen {
        self.micTask = nil
        if !self.speech.isListening {
          self.captureMode = nil
          self.notice = \.errMicUnavailable
        }
      }
    }
  }

  /// Cleanly stops live microphone capture without ever aborting or interrupting active 3D playback.
  public func stopMicListening(flushTail: Bool) {
    let wasContinuous = captureMode == .continuous
    captureMode = nil
    micSessionGeneration &+= 1
    micTask?.cancel()
    micTask = nil
    liveFlushTask?.cancel()
    liveFlushTask = nil
    speech.stopListening()

    if flushTail {
      if wasContinuous {
        flushRemainingLiveTailOnce()
      } else if !normalUtteranceDelivered {
        let tail = liveTranscriptPreview.trimmingCharacters(in: .whitespacesAndNewlines)
        normalUtteranceDelivered = true
        if !tail.isEmpty {
          submitPhrase(tail, source: .voice)
        }
      }
    }
    liveTranscriptPreview = ""
    revisableTranscript = ""
    activeUtteranceRawText = ""
    committedTranscript = ""
  }

  /// Handles single-utterance voice recognition in `.normal` mode:
  /// buffers interim words cleanly, never fires mid-sentence duplicates, stops after finality,
  /// and submits once through the protected FIFO queue.
  public func receiveNormalVoiceTranscript(_ fullText: String, isFinal: Bool) {
    let trimmed = fullText.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !normalUtteranceDelivered else { return }
    if trimmed.contains(where: { $0.isLetter || $0.isNumber }) {
      liveTranscriptPreview = trimmed
    }
    guard isFinal else { return }
    normalUtteranceDelivered = true
    let finalText = trimmed.isEmpty ? liveTranscriptPreview.trimmingCharacters(in: .whitespacesAndNewlines) : trimmed
    liveTranscriptPreview = ""
    if isRecordingMic || micTask != nil {
      captureMode = nil
      micSessionGeneration &+= 1
      micTask?.cancel()
      micTask = nil
      speech.stopListening()
    }
    guard finalText.contains(where: { $0.isLetter || $0.isNumber }) else { return }
    submitPhrase(finalText, source: .voice)
  }

  /// Handles ongoing multi-utterance voice recognition in `.continuous` mode:
  /// detects punctuation clause boundaries and ~0.95s natural pauses, chains every completed phrase
  /// into the FIFO queue without cutting off the currently playing 3D sign, and cleanly resets
  /// per-utterance diff tracking when `SFSpeechRecognizer` rolls over to a new utterance.
  public func receiveContinuousVoiceTranscript(_ fullText: String, isFinal: Bool) {
    receiveLiveTranscript(fullText, isFinal: isFinal)
    if isFinal {
      // Reset per-utterance prefix state so the next continuous rollover utterance starts cleanly.
      activeUtteranceRawText = ""
      committedTranscript = ""
      revisableTranscript = ""
      flushedCurrentUtterance = false
      liveTranscriptPreview = ""
    }
  }

  /// Processes a live ASR update with explicit finality, tracking committed vs revisable text
  /// separately so same-length partial revisions are never lost and finality flushes exactly once.
  public func receiveLiveTranscript(_ fullText: String, isFinal: Bool) {
    let trimmedFull = fullText.trimmingCharacters(in: .whitespacesAndNewlines)
    guard trimmedFull.contains(where: { $0.isLetter || $0.isNumber }) else {
      if isFinal { flushRemainingLiveTailOnce() }
      return
    }
    activeUtteranceRawText = trimmedFull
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
    liveTranscriptPreview = revisableTranscript

    // Keep decimals and thousands separators intact. Commit each boundary in order,
    // even if the recognizer returned several sentences in a single partial.
    let punctuation: Set<Character> = ["，", "。", "？", "！", "；", ",", ".", "?", "!", ";"]
    let suffix = uncommitted
    var start = suffix.startIndex
    for index in suffix.indices where punctuation.contains(suffix[index]) {
      let end = suffix.index(after: index)
      if (suffix[index] == "." || suffix[index] == ","), index > suffix.startIndex,
         suffix[suffix.index(before: index)].isNumber,
         (end == suffix.endIndex && !isFinal || end < suffix.endIndex && suffix[end].isNumber) { continue }
      commitTextToLiveQueue(String(suffix[start..<end]))
      start = end
    }
    if start != suffix.startIndex {
      liveFlushTask?.cancel()
      committedTranscript = String(trimmedFull.dropLast(suffix[start...].count))
      revisableTranscript = String(suffix[start...]).trimmingCharacters(in: .whitespacesAndNewlines)
      liveTranscriptPreview = revisableTranscript
    }

    if isFinal {
      flushRemainingLiveTailOnce()
    } else if !revisableTranscript.isEmpty {
      let session = liveSessionID
      liveFlushTask?.cancel()
      liveFlushTask = Task { [weak self] in
        do { try await Task.sleep(for: .milliseconds(950)) } catch { return }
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
    liveTranscriptPreview = ""
    guard !tail.isEmpty else { return }
    committedTranscript = activeUtteranceRawText.isEmpty
      ? inputText.trimmingCharacters(in: .whitespacesAndNewlines)
      : activeUtteranceRawText
    commitTextToLiveQueue(tail, source: .voice)
  }

  private func flushRevisablePauseSegment() {
    let tail = revisableTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !tail.isEmpty else { return }
    committedTranscript = activeUtteranceRawText.isEmpty
      ? inputText.trimmingCharacters(in: .whitespacesAndNewlines)
      : activeUtteranceRawText
    revisableTranscript = ""
    liveTranscriptPreview = ""
    commitTextToLiveQueue(tail, source: .voice)
  }

  private func commitTextToLiveQueue(_ text: String, source: SignInputSource = .voice) {
    guard text.contains(where: { $0.isLetter || $0.isNumber }) else { return }
    let session = liveSessionID
    for piece in Self.splitOversizedText(text) {
      enqueueCommittedClause(piece, sessionID: session, source: source)
    }
  }

  public func enqueueCommittedClause(
    _ clauseText: String,
    sessionID: UInt64? = nil,
    signLanguage clauseLanguage: SignLanguage? = nil,
    source: SignInputSource = .typed,
    nmmTags explicitTags: [String] = [],
    script: WrittenScript? = nil,
    originalSource: String? = nil
  ) {
    guard sessionID == nil || sessionID == liveSessionID else { return }
    let text = clauseText.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !text.isEmpty else { return }
    nextClauseSequence += 1
    let item = SignQueueItem(sessionID: liveSessionID, sequence: nextClauseSequence,
                             text: text, signLanguage: clauseLanguage ?? signLanguage,
                             source: source, nmmTags: explicitTags)
    // Scanned text stays local even if the user switches engines before this request plays.
    signQueue.append(.init(item: item, script: script ?? writtenScript,
                           localOnly: activeEngineMode == .onDevice, originalSource: originalSource))
    ensureLiveConsumerRunning()
  }

  private func ensureLiveConsumerRunning() {
    guard liveWorkerTask == nil, !holdingCaption, selectedTab == .signStage,
          !isSignPlaybackProtected, let request = signQueue.reserve() else { return }
    let clause = request.item
    let priorClip = activeClip
    liveQueueState = .running
    isGeneratingNeural = true
    activeClauseSequence = nil
    inputText = request.originalSource ?? clause.text
    editedCaption = request.originalSource == nil ? nil : clause.text
    displayCaption = clause.text
    nowSigningText = clause.text
    nmmTags = clause.nmmTags
    llmSuggestion = nil
    fingerspellingSpans = []
    lastOfflinePlan = nil
    activeCivicReceipt = nil
    safetyReason = ""
    selectedTier = .neuralBiLM
    plan = nil
    neural = nil
    settled = nil
    generation = generation.next(key: clause.id.uuidString)
    let ticket = generation

    liveWorkerTask = Task { [weak self] in
      guard let self, !Task.isCancelled else { return }
      defer {
        // An explicit Skip may already have started the next request.
        if self.signQueue.generating?.item.id == clause.id {
          self.signQueue.finish()
          self.liveWorkerTask = nil
          self.isGeneratingNeural = false
          self.isPlanPending = false
          if case .running = self.liveQueueState { self.liveQueueState = .idle }
          self.ensureLiveConsumerRunning()
        }
      }

      let language = clause.signLanguage == .family ? .hksl : clause.signLanguage
      let local = request.localOnly || self.activeEngineMode == .onDevice
      if self.strictGuardrailEnabled || !self.unrestrictedLiveMode {
        self.clearActiveMotionV3()
        self.activeClip = nil
        self.isPlaying = false
        self.isPlanPending = true
        self.signLanguage = clause.signLanguage
        self.writtenScript = request.script
        await self.resolve(ticket, localOnly: local)
        guard !Task.isCancelled, self.generation == ticket else { return }
        self.activeClauseSequence = clause.sequence
        if self.activeClip == nil && self.activeMotionV3 == nil {
          self.waitForCaptionReading(sequence: clause.sequence, text: clause.text)
        }
        return
      }

      let match = self.phrases.filter {
        $0.signLanguage == clause.signLanguage && PersonalPhraseStore.textMatches(clause.text, phrase: $0)
      }
      let personal = match.count == 1 ? match.first?.clips.last(where: {
        $0.source == "vision-camera" || $0.source == "personal"
      }) : nil
      if personal == nil {
        let accepted = { self.activeClauseSequence = clause.sequence }
        if !local {
          do {
            if try await self.tryMotionV3Synthesis(clause.text, signLanguage: language,
                                                   nmmTags: clause.nmmTags, onStart: accepted) { return }
          } catch {
            guard !Task.isCancelled else { return }
            self.notice = self.friendlyErrorMessage(error)
            // Never duplicate the beginning of an already accepted stream.
            if self.activeClauseSequence == clause.sequence {
              self.holdForReading(clause)
              return
            }
          }
        }
        guard !Task.isCancelled else { return }
        if await self.tryOfflineMotionV3Synthesis(clause.text, signLanguage: language,
                                                 nmmTags: clause.nmmTags, onStart: accepted) { return }
        guard !Task.isCancelled else { return }
      }

      guard let clip = personal ?? self.composedClipUnrestricted(for: clause.text, language: clause.signLanguage, script: request.script) else {
        self.holdForReading(clause)
        return
      }
      self.clearActiveMotionV3()
      self.activeClauseSequence = clause.sequence
      _ = self.beginPlayback()
      self.activeClip = Self.bridgeClip(from: priorClip, atProgress: 1, naturalCompletion: true, to: clip)
      self.selectedTier = personal == nil ? .composedPreview : .personalClip
      self.playbackProgress = 0
      self.isPlaying = true
    }
  }

  /// Give unsupported phrases a reading interval. Never auto-advance safety warnings.
  private func waitForCaptionReading(sequence: Int, text: String) {
    let sessionID = liveSessionID
    holdingCaption = true
    guard selectedTier != .blockedHighStakes, !showsCriticalDetailsNotice else { return }
    let seconds = min(12.0, max(2.5, Double(text.count) / 6.0))
    captionAdvanceTask = Task { [weak self] in
      do { try await Task.sleep(for: .seconds(seconds)) } catch { return }
      guard let self, !Task.isCancelled, self.liveSessionID == sessionID,
            self.activeClauseSequence == sequence else { return }
      self.holdingCaption = false
      self.ensureLiveConsumerRunning()
    }
  }

  private func holdForReading(_ item: SignQueueItem) {
    clearActiveMotionV3()
    activeClip = nil
    playbackProgress = 0
    isPlaying = false
    selectedTier = .captionOnly
    activeClauseSequence = item.sequence
    waitForCaptionReading(sequence: item.sequence, text: item.text)
    liveQueueState = .failed(sequence: item.sequence, message: l10n.errGenericSign)
  }

  public func waitForLiveWorkerTurn() async {
    await liveWorkerTask?.value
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

  // MARK: - Sign Capture & SLT Review

  public func startSignCapture() {
    dismissPendingSlt()
    recorder.startRecording()
  }
  public func stopSignCapture() {
    guard var clip = recorder.stopRecording() else {
      notice = \.noPose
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
      notice = \.longCapture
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
        notice = r.message?.isEmpty != false ? nil : \.reviewCapture
      } catch { if !Task.isCancelled { notice = friendlyErrorMessage(error) } }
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
      } catch { if !Task.isCancelled { notice = friendlyErrorMessage(error) } }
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
    notice = store.errorMessage == nil ? nil : \.storageError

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
      notice = \.importFailed
    }
  }

  public func resetDefaultVrm() {
    try? FileManager.default.removeItem(at: customVrmDestination)
    customVrmURL = nil
    customVrmName = nil
    UserDefaults.standard.removeObject(forKey: "OpenDeaf.customVrmName")
  }

  #if DEBUG && targetEnvironment(simulator)
  /// Deterministic simulator UI preview launcher (`-opendeaf_ui_preview normal|continuous|settings_zh|settings_en`).
  /// Only activates when explicitly passed in process launch arguments; zero impact on normal runs or tests.
  public var debugPreviewSheetRequested: String? {
    let args = ProcessInfo.processInfo.arguments
    guard let idx = args.firstIndex(of: "-opendeaf_ui_preview"), idx + 1 < args.count else { return nil }
    return args[idx + 1]
  }

  public func applyDebugPreviewSceneIfNeeded() {
    guard let scene = debugPreviewSheetRequested else { return }
    switch scene {
    case "normal", "signer_swap":
      appLanguage = .zhHant
      sessionMode = .normal
      playbackSpeed = .calm
      offlineBundleManager.offlineModeEnabled = true
      nowSigningText = "食咗飯未？"
      displayCaption = nowSigningText
      inputText = nowSigningText
      activeClip = StarterClips.eatDinner
      selectedTier = .composedPreview
      playbackProgress = 0.42
      isPlaying = true
      enqueueCommittedClause("我買咗熱湯返嚟")
      enqueueCommittedClause("飲啖水休息吓先", source: .voice)
      if scene == "signer_swap" {
        isPlaying = false
        stageOrbit.drag(yaw: 32, scale: 1.1)
        defaults.set(SignerAvatar.sam.rawValue, forKey: SignerAvatar.defaultsKey)
        Task { [weak self] in
          do { try await Task.sleep(for: .seconds(4)) } catch { return }
          self?.defaults.set(SignerAvatar.amy.rawValue, forKey: SignerAvatar.defaultsKey)
        }
      }
    case "continuous":
      appLanguage = .zhHant
      sessionMode = .continuous
      playbackSpeed = .normal
      offlineBundleManager.offlineModeEnabled = true
      nowSigningText = "你好，好耐冇見！"
      displayCaption = nowSigningText
      inputText = nowSigningText
      liveTranscriptPreview = "記得帶多件薄外套同水樽…"
      activeClip = StarterClips.hello
      selectedTier = .composedPreview
      playbackProgress = 0.56
      isPlaying = true
      isRecordingMic = true
      playbackMonitor.audioLevel = 0.68
      enqueueCommittedClause("一陣去公園散步", source: .voice)
    case "settings_zh", "settings_live":
      appLanguage = .zhHant
      sessionMode = .normal
      spokenLanguage = .yue
      playbackSpeed = .calm
    case "settings_en":
      appLanguage = .en
      sessionMode = .continuous
      spokenLanguage = .yue
      playbackSpeed = .calm
    default:
      break
    }
  }
  #endif
}
