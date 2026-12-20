import Combine
import XCTest
@testable import OpenDeaf

@MainActor
private final class TestMicrophone: SpeechListeningDriver {
  @Published var isListening = false
  var isListeningPublisher: AnyPublisher<Bool, Never> { $isListening.eraseToAnyPublisher() }
  var audioLevelPublisher: AnyPublisher<CGFloat, Never> { Just(0).eraseToAnyPublisher() }
  private(set) var sessions = [SpokenLanguage]()
  private(set) var continuous = false
  private(set) var stopCount = 0
  private(set) var callback: (@MainActor (String, Bool) -> Void)?

  func startListening(spoken: SpokenLanguage, continuous: Bool,
                      onTranscript: @escaping @MainActor (String, Bool) -> Void) async {
    sessions.append(spoken)
    self.continuous = continuous
    isListening = true
    callback = onTranscript
  }

  func stopListening() {
    stopCount += 1
    isListening = false
    callback = nil
  }
  func speakConfirmed(text: String, spoken: SpokenLanguage) {}
}

final class MotionStatusFixture: URLProtocol {
  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func startLoading() {
    guard let url = request.url else { return }
    let status: [String: Any] = [
      "schema_id": MotionWireV3.schemaID, "rig_id": MotionWireV3.rigID, "rig_hash": MotionWireV3.rigHash,
      "fps": 30, "v3_model_ready": true, "can_synthesize": true,
      "available_samples": [], "capabilities": ["incremental_commits_v1"],
    ]
    let data = try! JSONSerialization.data(withJSONObject: status)
    let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
    client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    client?.urlProtocol(self, didLoad: data)
    client?.urlProtocolDidFinishLoading(self)
  }
  override func stopLoading() {}
}

actor MotionFrames {
  private var messages: [URLSessionWebSocketTask.Message]
  init(_ messages: [URLSessionWebSocketTask.Message]) { self.messages = messages }
  static func fixture() throws -> [URLSessionWebSocketTask.Message] {
    let id = UUID()
    let start = try MotionWireV3.encodeControlMessage(.start(.init(streamID: id, t0Us: 0)))
    let chunk = try MotionWireV3.encodeChunk(.init(streamID: id, firstFrameIndex: 0,
      metadataRevision: 0, final: true, frames: [.init(), .init()]))
    return [.string(String(decoding: start, as: UTF8.self)), .data(chunk)]
  }
  func receive() throws -> URLSessionWebSocketTask.Message {
    guard !messages.isEmpty else { throw URLError(.networkConnectionLost) }
    return messages.removeFirst()
  }
}

@MainActor
final class SessionModeAndQueueTests: XCTestCase {
  private func makeModel(mic: TestMicrophone? = nil, bridge: BridgeClient? = nil) throws -> AppViewModel {
    let suite = "OpenDeafQueue.\(UUID().uuidString)"
    let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
    addTeardownBlock { UserDefaults.standard.removePersistentDomain(forName: suite) }
    let manager = OfflineBundleManager(userDefaults: defaults, searchDirectories: [], autoScan: false)
    manager.offlineModeEnabled = bridge == nil
    return AppViewModel(bridge: bridge ?? BridgeClient(), autoScheduleInitialPlan: false,
                        offlineBundleManager: manager, userDefaults: defaults, speechDriver: mic)
  }

  private func start(_ vm: AppViewModel) async throws {
    vm.startMicListening()
    for _ in 0..<50 {
      if vm.isRecordingMic { return }
      await Task.yield()
    }
    throw URLError(.timedOut)
  }

  func testSameRunLoopSubmissionsProtectFirstGenerationAndOrder() async throws {
    let vm = try makeModel()
    XCTAssertEqual(vm.sessionMode, .normal)
    vm.submitPhrase("hello")
    vm.submitPhrase("hello")
    vm.submitPhrase("drink water")
    XCTAssertEqual(vm.activeCaptionText, "hello")
    XCTAssertTrue(vm.isSignPlaybackProtected)
    XCTAssertEqual(vm.queuedItems.map(\.text), ["hello", "drink water"])
    await vm.waitForLiveWorkerTurn()
    let first = try XCTUnwrap(vm.playbackGeneration)
    vm.playbackProgress = 0.9995
    vm.togglePlayback()
    vm.submitPhrase("eat dinner")
    XCTAssertFalse(vm.isPlaying)
    XCTAssertEqual(vm.playbackGeneration, first)
    XCTAssertEqual(vm.queuedItems.map(\.text), ["hello", "drink water", "eat dinner"])
    vm.togglePlayback()
    for phrase in ["hello", "drink water", "eat dinner"] {
      vm.completeCurrentClipPlayback()
      await vm.waitForLiveWorkerTurn()
      XCTAssertEqual(vm.activeCaptionText, phrase)
      XCTAssertTrue(vm.isPlaying)
      XCTAssertNotEqual(vm.playbackGeneration, first)
    }
    XCTAssertTrue(vm.queuedItems.isEmpty)
  }

  func testRendererAcknowledgementGatesSparkQueueEvenForPhotoAndModeChange() async throws {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [MotionStatusFixture.self]
    let session = URLSession(configuration: config)
    defer { session.invalidateAndCancel() }
    let messages = try MotionFrames.fixture()
    let bridge = BridgeClient(session: session) { _, command in
      let frames = MotionFrames(messages)
      return MotionStream(command: command, send: { _ in }, receive: { try await frames.receive() }, close: {})
    }
    let vm = try makeModel(bridge: bridge)
    vm.submitPhrase("hello")
    vm.submitPhrase("drink water")
    await vm.waitForLiveWorkerTurn()
    let first = try XCTUnwrap(vm.activeMotionV3)
    XCTAssertTrue(first.final)
    vm.playbackReady(generation: first.generation)
    vm.playbackProgress = 0.94
    vm.setSessionMode(.continuous)
    vm.submitScan(.init(text: "飲水", lineCount: 1, averageConfidence: 1, elapsedMs: 1))
    vm.setSessionMode(.normal)
    XCTAssertTrue(vm.isPlaying)
    XCTAssertEqual(vm.activeMotionV3?.generation, first.generation)
    XCTAssertEqual(vm.queuedItems.map(\.source), [.typed, .scan])
    vm.selectSparkProEngine()
    vm.playbackDisplayedEnd(generation: first.generation)
    await vm.waitForLiveWorkerTurn()
    let second = try XCTUnwrap(vm.activeMotionV3)
    XCTAssertNotEqual(second.generation, first.generation)
    vm.playbackDisplayedEnd(generation: first.generation)
    XCTAssertEqual(vm.activeCaptionText, "drink water")
    vm.playbackReady(generation: second.generation)
    vm.playbackDisplayedEnd(generation: second.generation)
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.lastOfflinePlan?.sourceText, "飲水")
    XCTAssertNil(vm.activeMotionV3)
    XCTAssertEqual(vm.activeCaptionText, "飲水")
    XCTAssertTrue(vm.queuedItems.isEmpty)
  }

  func testSingleUtteranceStopsAndLateFinalCannotDuplicate() async throws {
    let mic = TestMicrophone()
    let vm = try makeModel(mic: mic)
    try await start(vm)
    XCTAssertFalse(mic.continuous)
    let deliver = try XCTUnwrap(mic.callback)
    deliver("hello", false)
    XCTAssertEqual(vm.liveTranscriptPreview, "hello")
    XCTAssertTrue(vm.activeCaptionText.isEmpty)
    deliver("hello", true)
    deliver("hello again", true)
    XCTAssertFalse(vm.isRecordingMic)
    XCTAssertEqual(mic.stopCount, 1)
    XCTAssertEqual(vm.activeCaptionText, "hello")
    XCTAssertTrue(vm.queuedItems.isEmpty)
    XCTAssertTrue(vm.liveTranscriptPreview.isEmpty)
    await vm.waitForLiveWorkerTurn()
    XCTAssertTrue(vm.isPlaying)
  }

  func testContinuousVoiceAndTypedChunksStayInOrderAcrossFinality() async throws {
    let mic = TestMicrophone()
    let vm = try makeModel(mic: mic)
    vm.sessionMode = .continuous
    try await start(vm)
    let deliver = try XCTUnwrap(mic.callback)
    deliver("hello,drink water. eat", false)
    XCTAssertEqual(vm.liveTranscriptPreview, "eat")
    vm.submitPhrase("yes")
    deliver("hello,drink water. eat dinner", true)
    deliver("你好", true)
    XCTAssertTrue(mic.continuous)
    XCTAssertTrue(vm.isRecordingMic)
    XCTAssertEqual(vm.activeCaptionText, "hello,")
    XCTAssertEqual(vm.queuedItems.map(\.source), [.voice, .typed, .voice, .voice])
    await vm.waitForLiveWorkerTurn()
    for text in ["drink water.", "yes", "eat dinner", "你好"] {
      let prior = try XCTUnwrap(vm.activeClip)
      vm.completeCurrentClipPlayback()
      await vm.waitForLiveWorkerTurn()
      let next = try XCTUnwrap(vm.activeClip)
      XCTAssertEqual(vm.activeCaptionText, text)
      XCTAssertNotEqual(prior.id, next.id)
      XCTAssertFalse(next.frames.isEmpty)
      XCTAssertTrue(vm.isPlaying)
    }
    XCTAssertTrue(mic.isListening)
    vm.stopMicListening(flushTail: true)
    XCTAssertTrue(vm.queuedItems.isEmpty)
  }

  func testPauseCommitsOnceAndTrailingPunctuationIsSilent() async throws {
    let vm = try makeModel()
    vm.receiveContinuousVoiceTranscript("hello", isFinal: false)
    try await Task.sleep(for: .milliseconds(1100))
    XCTAssertEqual(vm.activeCaptionText, "hello")
    vm.receiveContinuousVoiceTranscript("hello.", isFinal: true)
    vm.receiveContinuousVoiceTranscript("... ，！？", isFinal: true)
    vm.receiveContinuousVoiceTranscript("  \n", isFinal: true)
    XCTAssertTrue(vm.queuedItems.isEmpty)
    XCTAssertTrue(vm.liveTranscriptPreview.isEmpty)
    vm.receiveContinuousVoiceTranscript("HK$1,250.50", isFinal: true)
    XCTAssertEqual(vm.queuedItems.map(\.text), ["HK$1,250.50"])
  }

  func testSwitchToNormalFlushesTailAndPreservesPlayingClip() async throws {
    let mic = TestMicrophone()
    let vm = try makeModel(mic: mic)
    vm.sessionMode = .continuous
    try await start(vm)
    vm.submitPhrase("hello")
    await vm.waitForLiveWorkerTurn()
    let clip = try XCTUnwrap(vm.activeClip)
    vm.playbackProgress = 0.43
    mic.callback?("drink water", false)
    vm.sessionMode = .normal
    XCTAssertEqual(mic.stopCount, 1)
    XCTAssertFalse(mic.isListening)
    XCTAssertEqual(vm.activeClip?.id, clip.id)
    XCTAssertTrue(vm.isPlaying)
    XCTAssertEqual(vm.playbackProgress, 0.43)
    XCTAssertEqual(vm.queuedItems.map(\.text), ["drink water"])
    XCTAssertTrue(vm.liveTranscriptPreview.isEmpty)
  }

  func testBackgroundStopsAndRejectsStaleRecognition() async throws {
    let mic = TestMicrophone()
    let vm = try makeModel(mic: mic)
    vm.sessionMode = .continuous
    try await start(vm)
    let deliver = try XCTUnwrap(mic.callback)
    deliver("private draft", false)
    vm.applicationDidEnterBackground()
    deliver("late", true)
    XCTAssertFalse(mic.isListening)
    XCTAssertTrue(vm.liveTranscriptPreview.isEmpty)
    XCTAssertTrue(vm.activeCaptionText.isEmpty)
    XCTAssertTrue(vm.queuedItems.isEmpty)
  }

  func testLanguageDefaultsCatalogAndLiveChanges() throws {
    let suite = "Language.\(UUID().uuidString)"
    let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
    defer { defaults.removePersistentDomain(forName: suite) }
    let vm = AppViewModel(autoScheduleInitialPlan: false, userDefaults: defaults)
    XCTAssertEqual(vm.appLanguage, .zhHant)
    for (language, title, scan, mic) in [(AppLanguage.zhHant, "設定", "掃描相片文字", "語音辨識語言"),
                                        (.zhHans, "设置", "扫描照片文字", "语音识别语言"),
                                        (.en, "Settings", "Scan Text", "Speech Input Language")] {
      vm.setAppLanguage(language)
      XCTAssertEqual(AppLanguage.load(from: defaults), language)
      XCTAssertEqual(defaults.string(forKey: AppLanguage.defaultsKey), language.rawValue)
      XCTAssertEqual(vm.l10n.settingsTitle, title)
      XCTAssertEqual(vm.l10n.scanTextTitle, scan)
      XCTAssertEqual(vm.l10n.speechInputLanguageLabel, mic)
      XCTAssertEqual(AppViewModel(autoScheduleInitialPlan: false, userDefaults: defaults).appLanguage, language)
    }
    defaults.set("unknown", forKey: AppLanguage.defaultsKey)
    XCTAssertEqual(AppLanguage.load(from: defaults), .zhHant)
  }

  func testVisibleBannerTracksLanguageAndKeepsCaption() async throws {
    let vm = try makeModel()
    vm.submitScan(.init(text: "飲水", lineCount: 1, averageConfidence: 0.2, elapsedMs: 1))
    await vm.waitForLiveWorkerTurn()
    for language in AppLanguage.allCases {
      vm.setAppLanguage(language)
      XCTAssertEqual(vm.statusBanner, L10n(language).scanLowConfidenceBanner)
      XCTAssertEqual(vm.activeCaptionText, "飲水")
    }
    vm.dismissNotice()
    XCTAssertNil(vm.statusBanner)
  }

  func testSwitchingSpeechLocaleRestartsOnlyCapture() async throws {
    let vmMic = TestMicrophone()
    let vm = try makeModel(mic: vmMic)
    XCTAssertEqual(SpokenLanguage.allCases.map(\.localeTag), ["yue-HK", "zh-CN", "en-US"])
    vm.sessionMode = .continuous
    try await start(vm)
    vm.submitPhrase("hello")
    await vm.waitForLiveWorkerTurn()
    let gen = vm.playbackGeneration
    vm.selectSpokenLanguage(.zh)
    for _ in 0..<50 where !vm.isRecordingMic { await Task.yield() }
    XCTAssertEqual(vmMic.sessions, [.yue, .zh])
    XCTAssertEqual(vm.playbackGeneration, gen)
    XCTAssertTrue(vm.isPlaying)
  }

  func testReplaySkipRemoveClearAndSpeedNeverClearActiveItem() async throws {
    let vm = try makeModel()
    vm.submitPhrase("hello")
    vm.submitPhrase("drink water")
    vm.submitPhrase("eat dinner")
    vm.submitPhrase("yes")
    await vm.waitForLiveWorkerTurn()
    let first = try XCTUnwrap(vm.activeClip)
    vm.playbackProgress = 0.63
    vm.replayCurrentClip()
    XCTAssertEqual(vm.activeClip?.id, first.id)
    XCTAssertEqual(vm.playbackProgress, 0)
    XCTAssertEqual(vm.totalQueuedCount, 3)
    for speed in [PlaybackSpeed.slow, .calm, .normal] {
      vm.cyclePlaybackSpeed()
      XCTAssertEqual(vm.playbackSpeed, speed)
    }
    XCTAssertEqual(PlaybackSpeed.allCases.map(\.label), ["0.7×", "0.85×", "1.0×"])
    vm.removeQueuedItem(id: vm.queuedItems[1].id)
    vm.skipToNextQueuedSign()
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.activeCaptionText, "drink water")
    XCTAssertEqual(vm.upNextText, "yes")
    let active = vm.playbackGeneration
    vm.clearSignQueue()
    XCTAssertEqual(vm.totalQueuedCount, 0)
    XCTAssertEqual(vm.playbackGeneration, active)
    XCTAssertTrue(vm.isPlaying)
  }

  func testSkipAndClearBeforeWorkerStarts() async throws {
    let vm = try makeModel()
    vm.submitPhrase("hello")
    vm.submitPhrase("drink water")
    vm.submitPhrase("yes")
    vm.skipToNextQueuedSign()
    vm.clearSignQueue()
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.activeCaptionText, "drink water")
    XCTAssertTrue(vm.isPlaying)
    XCTAssertEqual(vm.totalQueuedCount, 0)
    XCTAssertEqual(vm.lastOfflinePlan?.sourceText, "drink water")
  }

  func testContinuousUnsupportedCaptionAdvancesButBlockedCaptionStaysVisible() async throws {
    let vm = try makeModel()
    vm.sessionMode = .continuous
    vm.receiveContinuousVoiceTranscript("abcxyz", isFinal: true)
    vm.receiveContinuousVoiceTranscript("hello", isFinal: true)
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.selectedTier, .captionOnly)
    XCTAssertEqual(vm.activeCaptionText, "abcxyz")
    XCTAssertEqual(vm.upNextText, "hello")
    let guarded = try makeModel()
    guarded.strictGuardrailEnabled = true
    guarded.submitPhrase("500 mg")
    guarded.submitPhrase("drink water")
    await guarded.waitForLiveWorkerTurn()
    XCTAssertEqual(guarded.selectedTier, .blockedHighStakes)
    try await Task.sleep(for: .seconds(3))
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.activeCaptionText, "hello")
    XCTAssertTrue(vm.isPlaying)
    XCTAssertEqual(guarded.activeCaptionText, "500 mg")
    XCTAssertEqual(guarded.upNextText, "drink water")
  }

  func testInterruptedCaptureDiscardsPendingPauseAndLateFinal() async throws {
    let mic = TestMicrophone()
    let vm = try makeModel(mic: mic)
    vm.sessionMode = .continuous
    try await start(vm)
    let deliver = try XCTUnwrap(mic.callback)
    deliver("unconfirmed words", false)
    mic.stopListening()
    deliver("stale words", true)
    try await Task.sleep(for: .milliseconds(1050))
    XCTAssertFalse(vm.isRecordingMic)
    XCTAssertTrue(vm.liveTranscriptPreview.isEmpty)
    XCTAssertTrue(vm.activeCaptionText.isEmpty)
    XCTAssertEqual(vm.statusBanner, vm.l10n.errMicUnavailable)
  }

  func testSpeedModeAndSpeechPreferencesSurviveRelaunchWithoutStartingCapture() throws {
    let suite = "Preferences.\(UUID().uuidString)"
    let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
    defer { defaults.removePersistentDomain(forName: suite) }
    let vm = AppViewModel(autoScheduleInitialPlan: false, userDefaults: defaults)
    vm.setPlaybackSpeed(.calm)
    vm.selectSpokenLanguage(.en)
    vm.setSessionMode(.continuous)
    let restored = AppViewModel(autoScheduleInitialPlan: false, userDefaults: defaults)
    XCTAssertEqual(restored.playbackSpeed, .calm)
    XCTAssertEqual(restored.spokenLanguage, .en)
    XCTAssertEqual(restored.sessionMode, .continuous)
    XCTAssertFalse(restored.isRecordingMic)
  }

  func testPausedSignProtectsAgainstEditsAndOversizedSendPreservesCamera() async throws {
    let vm = try makeModel()
    vm.submitPhrase("hello")
    await vm.waitForLiveWorkerTurn()
    let first = try XCTUnwrap(vm.playbackGeneration)
    vm.stageOrbit.drag(yaw: 100, pitch: 5, scale: 1.2)
    vm.togglePlayback()
    vm.skipToNextQueuedSign()
    vm.updateText("")
    vm.updateEditedCaption("yes")
    let long = String(repeating: "飲水之後再去落樓。", count: 50)
    vm.submitPhrase(long)
    let pieces = AppViewModel.splitOversizedText(long)
    XCTAssertGreaterThan(pieces.count, 1)
    XCTAssertEqual(vm.queuedItems.map(\.text), ["yes"] + pieces)
    XCTAssertEqual(vm.playbackGeneration, first)
    XCTAssertFalse(vm.isPlaying)
    vm.completeCurrentClipPlayback()
    await vm.waitForLiveWorkerTurn()
    XCTAssertTrue(vm.isPlaying)
    XCTAssertEqual(vm.activeCaptionText, "yes")
    XCTAssertEqual(vm.queuedItems.map(\.text), pieces)
    XCTAssertEqual(vm.stageOrbit.pose, [85, 5, 1.2])
  }

  func testCaptionEditCannotBypassStrictSourceReview() async throws {
    let vm = try makeModel()
    vm.strictGuardrailEnabled = true
    vm.submitPhrase("Take 500 mg of medication")
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.selectedTier, .blockedHighStakes)
    vm.updateEditedCaption("hello")
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.editedCaption, "hello")
    XCTAssertEqual(vm.inputText, "Take 500 mg of medication")
    XCTAssertEqual(vm.selectedTier, .blockedHighStakes)
    XCTAssertFalse(vm.hasPlayableMotion)
  }

  func testStrictSafetyIsAppliedAgainAtQueueHead() async throws {
    let vm = try makeModel()
    vm.strictGuardrailEnabled = true
    vm.submitPhrase("hello")
    vm.submitPhrase("Take 500 mg of medication")
    vm.submitPhrase("drink water")
    await vm.waitForLiveWorkerTurn()
    XCTAssertTrue(vm.isPlaying)
    vm.completeCurrentClipPlayback()
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.selectedTier, .blockedHighStakes)
    XCTAssertFalse(vm.hasPlayableMotion)
    XCTAssertEqual(vm.upNextText, "drink water")
  }
}
