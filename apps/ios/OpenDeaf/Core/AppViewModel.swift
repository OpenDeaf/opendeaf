import AVFoundation
import Combine
import SwiftUI

@MainActor public final class AppViewModel: ObservableObject {
  @Published public private(set) var inputText = "屋企食飯"
  @Published public private(set) var editedCaption: String?
  @Published public private(set) var signLanguage: SignLanguage = .hksl
  @Published public private(set) var spokenLanguage: SpokenLanguage = .yue
  @Published public private(set) var writtenScript: WrittenScript = .zhHantHK
  @Published public private(set) var selectedTier: PlaybackTier = .verifying
  @Published public private(set) var displayCaption = "屋企食飯"
  @Published public private(set) var llmSuggestion: String?
  @Published public private(set) var nmmTags = [String]()
  @Published public private(set) var fingerspellingSpans = [String]()
  @Published public private(set) var activeClip: CanonicalClip?
  @Published public var isPlaying = false {
    didSet {
      if oldValue && !isPlaying && playbackProgress >= 0.99 {
        advanceLiveQueueIfNeeded()
      }
    }
  }
  @Published public var playbackSpeed: PlaybackSpeed = .normal
  @Published public var playbackProgress = 0.0
  @Published public private(set) var isGeneratingNeural = false
  @Published public private(set) var isPlanPending = true
  @Published public private(set) var safetyReason = ""
  @Published public private(set) var serverURL: String
  @Published public private(set) var health = BridgeHealthStatus()
  @Published public private(set) var messages = [ChatMessage]()
  @Published public private(set) var pendingSltReview: PendingSltReview?
  @Published public private(set) var phrases: [PersonalPhrase]
  @Published public private(set) var isRecordingMic = false
  @Published public private(set) var micAudioLevel: CGFloat = 0
  @Published public private(set) var isRecordingSign = false
  @Published public private(set) var isRequestingSlt = false
  @Published public private(set) var liveOverlay = LivePoseOverlay()
  @Published public var statusBanner: String?
  @Published public var highContrastLightMode = UserDefaults.standard.bool(forKey: "OpenDeaf.light")
  {
    didSet { UserDefaults.standard.set(highContrastLightMode, forKey: "OpenDeaf.light") }
  }
  @Published public var unrestrictedLiveMode: Bool =
    UserDefaults.standard.object(forKey: "OpenDeaf.unrestrictedLive") as? Bool ?? true
  {
    didSet {
      UserDefaults.standard.set(unrestrictedLiveMode, forKey: "OpenDeaf.unrestrictedLive")
      liveFlushTask?.cancel()
      liveStreamTask?.cancel()
      queuedClips.removeAll()
      schedulePlan()
    }
  }
  @Published public var avatarStyle: AvatarRenderStyle =
    AvatarRenderStyle(rawValue: UserDefaults.standard.string(forKey: "OpenDeaf.avatarStyle") ?? "")
    ?? .realisticVRM
  {
    didSet { UserDefaults.standard.set(avatarStyle.rawValue, forKey: "OpenDeaf.avatarStyle") }
  }
  @Published public private(set) var customVrmURL: URL?
  @Published public private(set) var customVrmName: String?
  @Published public var selectedTab: AppTab = .signStage
  public var previewSession: AVCaptureSession? { recorder.captureSession }
  public static let quickFamilyPhrases:
    [(title: String, phrase: String, lang: SignLanguage, script: WrittenScript)] = [
      ("屋企食飯", "屋企食飯", .hksl, .zhHantHK), ("飲水", "飲水", .hksl, .zhHantHK),
      ("落樓接你", "落樓接你", .hksl, .zhHantHK),
      ("你食咗飯未", "你食咗飯未", .hksl, .zhHantHK), ("Dinner at home", "we eat dinner at home", .asl, .en),
    ]
  private let bridge = BridgeClient(), recorder = VisionPoseRecorder(), speech = SpeechEngine()
  private let store: PersonalPhraseStore
  private var subscriptions = Set<AnyCancellable>()
  private var planTask: Task<Void, Never>?, healthTask: Task<Void, Never>?,
    micTask: Task<Void, Never>?, sltTask: Task<Void, Never>?,
    liveFlushTask: Task<Void, Never>?, liveStreamTask: Task<Void, Never>?
  private var queuedClips = [CanonicalClip]()
  private var liveDispatchedPrefixCount = 0
  private var generation = PlanGeneration(key: "", gen: 0)
  private var settled: SettledPlanState?, neural: NeuralClipState?, plan: SignPlanResult?
  private var blockedSources = Set<String>()
  private var reviewVersion = 0
  private var confirmedForChat: PendingSltReview?
  private var chatTask: Task<Void, Never>?
  public init() {
    store = PersonalPhraseStore()
    phrases = store.phrases
    serverURL =
      UserDefaults.standard.string(forKey: "OpenDeaf.bridge") ?? BridgeClient.defaultServerURL
    recorder.$isRecording.assign(to: &$isRecordingSign)
    recorder.$liveOverlay.assign(to: &$liveOverlay)
    recorder.$captureSession.sink { [weak self] _ in self?.objectWillChange.send() }.store(
      in: &subscriptions)
    speech.$isListening.assign(to: &$isRecordingMic)
    speech.$audioLevel.assign(to: &$micAudioLevel)
    statusBanner = store.errorMessage
    loadSavedCustomVrm()
    schedulePlan()
    refreshHealth()
  }
  public func updateText(_ text: String) {
    guard text != inputText else { return }
    inputText = text
    editedCaption = nil
    schedulePlan()
  }
  public func updateEditedCaption(_ text: String) {
    guard text != editedCaption else { return }
    editedCaption = text
    schedulePlan()
  }
  public func applyLlmSuggestion() { if let s = llmSuggestion { updateEditedCaption(s) } }
  public func applyQuickPhrase(_ text: String, language: SignLanguage, script: WrittenScript) {
    signLanguage = language
    writtenScript = script
    inputText = text
    editedCaption = nil
    schedulePlan()
  }
  public func selectSignLanguage(_ value: SignLanguage) {
    signLanguage = value
    schedulePlan()
  }
  public func selectSpokenLanguage(_ value: SpokenLanguage) {
    spokenLanguage = value
    schedulePlan()
  }
  public func selectWrittenScript(_ value: WrittenScript) {
    writtenScript = value
    schedulePlan()
  }
  public func replayCurrentClip() {
    guard activeClip != nil else { return }
    playbackProgress = 0
    isPlaying = true
  }
  public func togglePlayback() {
    guard activeClip != nil else { return }
    if playbackProgress >= 1 { replayCurrentClip() } else { isPlaying.toggle() }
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
    if unrestrictedLiveMode {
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
      (#"你好|您好|\b(?:hi|hello)\b"#, StarterClips.hello),
      (#"食飯|吃饭|吃飯|食咗飯|\b(?:eat|dinner|meal)\b"#, StarterClips.eatDinner),
      (#"飲水|喝水|\b(?:drink|water)\b"#, StarterClips.drinkWater),
      (#"落樓|下楼|下樓|\bdownstairs\b"#, StarterClips.downstairs),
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

  private func adaptiveSignSteps(for text: String) -> Int {
    let nonSpaceCount = text.unicodeScalars.filter {
      !CharacterSet.whitespacesAndNewlines.contains($0)
    }.count
    if nonSpaceCount <= 5 { return 12 }
    if nonSpaceCount <= 12 { return 16 }
    if nonSpaceCount <= 24 { return 22 }
    return 28
  }

  private func schedulePlan() {
    planTask?.cancel()
    if unrestrictedLiveMode {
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
        liveFlushTask?.cancel()
        liveStreamTask?.cancel()
        queuedClips.removeAll()
        isGeneratingNeural = false
        activeClip = nil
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
        do { try await Task.sleep(for: .milliseconds(200)) } catch { return }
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
    isGeneratingNeural = true
    defer { if generation == ticket { isGeneratingNeural = false } }
    do {
      let steps = adaptiveSignSteps(for: text)
      let r = try await bridge.generateNeuralSlg(
        serverURL: serverURL, text: text, signLanguage: signLanguage,
        writtenScript: writtenScript, nmmTags: [], unrestricted: true, maxSignSteps: steps)
      guard generation == ticket, !Task.isCancelled else { return }
      if let clip = r.clip {
        let smoothed = MotionRefiner.smoothClip(clip)
        neural = .init(generation: ticket, clip: smoothed)
        settled = .init(generation: ticket, offline: false)
        selectedTier = .neuralBiLM
        activeClip = bridgedFromCurrentTail(smoothed)
        playbackProgress = 0
        isPlaying = true
      }
    } catch {
      guard generation == ticket, !Task.isCancelled else { return }
      settled = .init(generation: ticket, offline: true)
      render()
    }
  }
  private func resolve(_ ticket: PlanGeneration) async {
    let req = SignPlanRequest(
      text: inputText, signLanguage: signLanguage, spokenLanguage: spokenLanguage,
      writtenScript: writtenScript, knownPhrases: phrases)
    do {
      let result = try await bridge.planSign(serverURL: serverURL, request: req)
      guard generation == ticket, !Task.isCancelled else { return }
      plan = result
      llmSuggestion = result.llmSuggestion
      nmmTags = result.nmmTags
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
      guard eligibility().eligible, selectedTier != .personalClip,
        !health.reachable || health.neuralAvailable
      else { return }
      isGeneratingNeural = true
      defer { if generation == ticket { isGeneratingNeural = false } }
      let r = try await bridge.generateNeuralSlg(
        serverURL: serverURL, text: displayCaption, signLanguage: signLanguage,
        writtenScript: writtenScript, nmmTags: nmmTags)
      guard generation == ticket, !Task.isCancelled else { return }
      if r.isHighStakes || r.status == "blocked_high_stakes" { blockedSources.insert(sourceKey) }
      if let clip = r.clip { neural = .init(generation: ticket, clip: MotionRefiner.smoothClip(clip)) }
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
    }
  }
  public func refreshHealth() {
    healthTask?.cancel()
    let url = serverURL
    healthTask = Task {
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
            if neural == nil, unrestrictedLiveMode || eligibility().eligible,
              selectedTier != .personalClip
            {
              schedulePlan()
            } else {
              render()
            }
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
    serverURL = url
    UserDefaults.standard.set(url, forKey: "OpenDeaf.bridge")
    health = .init()
    schedulePlan()
    refreshHealth()
  }
  public func toggleMic() {
    if isRecordingMic || micTask != nil {
      micTask?.cancel()
      micTask = nil
      speech.stopListening()
      if unrestrictedLiveMode { flushRemainingLiveChunk() }
      return
    }
    liveFlushTask?.cancel()
    liveStreamTask?.cancel()
    liveDispatchedPrefixCount = 0
    queuedClips.removeAll()
    micTask = Task {
      guard !Task.isCancelled else { return }
      await speech.startListening(spoken: spokenLanguage) { [weak self] text in
        guard let self else { return }
        if self.unrestrictedLiveMode {
          self.handleLiveTranscript(text)
        } else {
          self.updateText(text)
        }
      }
      if !Task.isCancelled {
        micTask = nil
        if unrestrictedLiveMode { flushRemainingLiveChunk() }
      }
    }
  }

  private func handleLiveTranscript(_ fullText: String) {
    inputText = fullText
    editedCaption = nil
    displayCaption = fullText
    selectedTier = .neuralBiLM
    safetyReason = ""
    if fullText.count < liveDispatchedPrefixCount {
      liveDispatchedPrefixCount = 0
    }
    let startIdx = fullText.index(
      fullText.startIndex, offsetBy: min(liveDispatchedPrefixCount, fullText.count))
    let trimmed = String(fullText[startIdx...]).trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return }

    let punctuation: Set<Character> = ["，", "。", "？", "！", ",", ".", "?", "!"]
    let endsClause = trimmed.last.map { punctuation.contains($0) } == true
    if endsClause || (trimmed.count >= 4 && !isGeneratingNeural) {
      liveFlushTask?.cancel()
      liveDispatchedPrefixCount = fullText.count
      enqueueLiveChunk(trimmed)
    } else {
      liveFlushTask?.cancel()
      liveFlushTask = Task { [weak self] in
        do { try await Task.sleep(for: .milliseconds(350)) } catch { return }
        self?.flushRemainingLiveChunk()
      }
    }
  }

  private func flushRemainingLiveChunk() {
    let text = inputText
    if text.count < liveDispatchedPrefixCount {
      liveDispatchedPrefixCount = 0
    }
    let startIdx = text.index(text.startIndex, offsetBy: min(liveDispatchedPrefixCount, text.count))
    let tail = String(text[startIdx...]).trimmingCharacters(in: .whitespacesAndNewlines)
    guard !tail.isEmpty else { return }
    liveDispatchedPrefixCount = text.count
    enqueueLiveChunk(tail)
  }

  private func enqueueLiveChunk(_ chunk: String) {
    let previousTask = liveStreamTask
    let server = serverURL
    let lang = signLanguage
    let script = writtenScript
    let steps = adaptiveSignSteps(for: chunk)
    liveStreamTask = Task { [weak self] in
      _ = await previousTask?.value
      guard let self, !Task.isCancelled else { return }
      self.isGeneratingNeural = true
      defer { self.isGeneratingNeural = false }
      do {
        let r = try await self.bridge.generateNeuralSlg(
          serverURL: server, text: chunk, signLanguage: lang,
          writtenScript: script, nmmTags: [], unrestricted: true, maxSignSteps: steps)
        guard !Task.isCancelled, let rawClip = r.clip else { return }
        let smoothed = MotionRefiner.smoothClip(rawClip)
        self.selectedTier = .neuralBiLM
        if !self.isPlaying || self.activeClip == nil || self.playbackProgress >= 0.92 {
          self.activeClip = self.bridgedFromCurrentTail(smoothed)
          self.playbackProgress = 0
          self.isPlaying = true
        } else {
          if self.queuedClips.count >= 8 { self.queuedClips.removeFirst() }
          self.queuedClips.append(smoothed)
        }
      } catch {
        // Keep streaming subsequent live chunks gracefully even if one network chunk fails.
      }
    }
  }

  private func advanceLiveQueueIfNeeded() {
    guard !queuedClips.isEmpty else { return }
    let next = queuedClips.removeFirst()
    activeClip = bridgedFromCurrentTail(next)
    playbackProgress = 0
    isPlaying = true
  }

  private func bridgedFromCurrentTail(_ smoothed: CanonicalClip) -> CanonicalClip {
    guard let cur = activeClip, let tail = cur.frames.last else { return smoothed }
    let lead = CanonicalClip(
      id: "tail-\(cur.id)", fps: cur.fps, signLanguage: cur.signLanguage,
      writtenScript: cur.writtenScript, frames: [tail], source: cur.source)
    return MotionRefiner.composeWithCoArticulation(
      [lead, smoothed],
      bridgeFrames: 6,
      id: smoothed.id,
      signLanguage: smoothed.signLanguage,
      writtenScript: smoothed.writtenScript,
      source: smoothed.source) ?? smoothed
  }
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
