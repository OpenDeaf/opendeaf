@preconcurrency import AVFoundation
import Combine
@preconcurrency import Speech
import SwiftUI

/// Abstraction over live speech capture so `AppViewModel` can drive real on-device Apple Speech
/// in production and deterministic utterance / continuous-mode simulations in XCTest.
@MainActor
public protocol SpeechListeningDriver: AnyObject {
  var isListening: Bool { get }
  var isListeningPublisher: AnyPublisher<Bool, Never> { get }
  var audioLevelPublisher: AnyPublisher<CGFloat, Never> { get }
  func startListening(
    spoken: SpokenLanguage,
    continuous: Bool,
    onTranscript: @escaping @MainActor (String, Bool) -> Void
  ) async
  func stopListening()
  func speakConfirmed(text: String, spoken: SpokenLanguage)
}

/// Thread-safe holder for the active `SFSpeechAudioBufferRecognitionRequest` so Continuous mode
/// can seamlessly roll over to a new utterance task without stopping or glitching `AVAudioEngine`.
private final class ActiveRecognitionRequestBox: @unchecked Sendable {
  private let lock = NSLock()
  private var current: SFSpeechAudioBufferRecognitionRequest?

  func set(_ request: SFSpeechAudioBufferRecognitionRequest?) {
    lock.withLock { current = request }
  }

  func append(_ buffer: AVAudioPCMBuffer) {
    lock.withLock { current?.append(buffer) }
  }
}

@MainActor public final class SpeechEngine: NSObject, ObservableObject, SpeechListeningDriver {
  @Published public private(set) var isListening = false
  @Published public private(set) var audioLevel: CGFloat = 0
  @Published public private(set) var lastTranscript = ""
  @Published public private(set) var isLastTranscriptFinal = false
  @Published public private(set) var lastErrorMessage: String?

  public var isListeningPublisher: AnyPublisher<Bool, Never> {
    $isListening.eraseToAnyPublisher()
  }

  public var audioLevelPublisher: AnyPublisher<CGFloat, Never> {
    $audioLevel.eraseToAnyPublisher()
  }

  private let engine = AVAudioEngine()
  private let synthesizer = AVSpeechSynthesizer()
  private let requestBox = ActiveRecognitionRequestBox()

  private var request: SFSpeechAudioBufferRecognitionRequest?
  private var recognition: SFSpeechRecognitionTask?
  private var recognizer: SFSpeechRecognizer?
  private var transcriptCallback: (@MainActor (String, Bool) -> Void)?
  private var silenceCommitTask: Task<Void, Never>?
  private var rolloverTask: Task<Void, Never>?

  private var generation = 0
  private var utteranceToken = 0
  private var sessionActivated = false
  private var installedTap = false
  private var audioInterruption: AnyCancellable?
  private var deliveredFinalForUtterance = false
  private var continuousMode = false
  private var activeSpoken: SpokenLanguage = .yue
  private var consecutiveRolloverErrors = 0
  private var recognitionStartedAt = ContinuousClock.now

  /// Resolves the best available `SFSpeechRecognizer` for the chosen `SpokenLanguage`,
  /// preferring `yue-HK` -> `zh-HK` for Hong Kong Cantonese, `zh-CN` for Mandarin, and `en-US` for English.
  public static func resolveRecognizer(for spoken: SpokenLanguage) -> SFSpeechRecognizer? {
    for id in spoken.preferredSpeechLocaleIdentifiers {
      if let candidate = SFSpeechRecognizer(locale: Locale(identifier: id)), candidate.isAvailable, candidate.supportsOnDeviceRecognition {
        return candidate
      }
    }
    return nil
  }

  /// Starts live speech recognition. Returns once the audio engine has started (NOT when the utterance ends).
  /// - When `continuous == false` (Normal mode): captures a single utterance, auto-stops after finality or natural end pause, and emits `(text, true)` at most once.
  /// - When `continuous == true` (Continuous / Live mode): keeps `AVAudioEngine` running across utterances, cleanly rolling over recognition tasks after silence boundaries or Apple's recognition timeout so conversation never silently dies.
  public func startListening(
    spoken: SpokenLanguage,
    continuous: Bool,
    onTranscript: @escaping @MainActor (String, Bool) -> Void
  ) async {
    stopListening()
    transcriptCallback = onTranscript
    continuousMode = continuous
    activeSpoken = spoken
    consecutiveRolloverErrors = 0
    deliveredFinalForUtterance = false
    isLastTranscriptFinal = false
    lastErrorMessage = nil

    let gen = generation
    let auth = await withCheckedContinuation { continuation in
      SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
    }
    guard auth == .authorized, generation == gen else {
      lastErrorMessage = "speech_unauthorized"
      return
    }
    guard await AVAudioApplication.requestRecordPermission(), generation == gen else {
      lastErrorMessage = "mic_unauthorized"
      return
    }
    guard let recognizer = Self.resolveRecognizer(for: spoken), recognizer.isAvailable else {
      lastErrorMessage = "recognizer_unavailable"
      return
    }

    let session = AVAudioSession.sharedInstance()
    do {
      try session.setCategory(.record, mode: .measurement)
      try session.setActive(true)
      sessionActivated = true
      audioInterruption = NotificationCenter.default
        .publisher(for: AVAudioSession.interruptionNotification, object: session)
        .receive(on: DispatchQueue.main)
        .sink { [weak self] event in
          guard let raw = event.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                AVAudioSession.InterruptionType(rawValue: raw) == .began else { return }
          Task { @MainActor in
            guard let self, self.generation == gen else { return }
            self.stopListening()
          }
        }
      self.recognizer = recognizer

      let input = engine.inputNode
      let format = input.outputFormat(forBus: 0)
      guard format.sampleRate > 0, format.channelCount > 0 else {
        throw CocoaError(.featureUnsupported)
      }

      input.installTap(
        onBus: 0,
        bufferSize: 1024,
        format: format,
        block: Self.tap(requestBox) { [weak self] level in
          Task { @MainActor in
            if self?.generation == gen {
              self?.audioLevel = level
            }
          }
        }
      )
      installedTap = true

      startRecognitionTask(for: gen, recognizer: recognizer)

      engine.prepare()
      try engine.start()
      lastTranscript = ""
      isListening = true
    } catch {
      lastErrorMessage = error.localizedDescription
      stopListening()
    }
  }

  public func startListening(
    spoken: SpokenLanguage,
    onTranscript: @escaping @MainActor (String, Bool) -> Void
  ) async {
    await startListening(spoken: spoken, continuous: false, onTranscript: onTranscript)
  }

  public func startListening(
    spoken: SpokenLanguage,
    onTranscript: @escaping @MainActor (String) -> Void
  ) async {
    await startListening(spoken: spoken, continuous: false) { text, _ in onTranscript(text) }
  }

  private func startRecognitionTask(for gen: Int, recognizer: SFSpeechRecognizer) {
    guard generation == gen else { return }
    silenceCommitTask?.cancel()
    silenceCommitTask = nil
    utteranceToken &+= 1
    let token = utteranceToken
    deliveredFinalForUtterance = false
    isLastTranscriptFinal = false
    lastTranscript = ""

    let req = SFSpeechAudioBufferRecognitionRequest()
    req.shouldReportPartialResults = true
    req.addsPunctuation = true
    req.requiresOnDeviceRecognition = true
    // Publish the next destination before closing the old one under the same tap.
    requestBox.set(req)
    recognition?.cancel()
    request?.endAudio()
    request = req
    recognitionStartedAt = .now

    recognition = recognizer.recognitionTask(
      with: req,
      resultHandler: Self.handler { [weak self] text, isFinal, hasError in
        Task { @MainActor in
          self?.handleRecognitionEvent(
            gen: gen,
            token: token,
            text: text,
            isFinal: isFinal,
            hasError: hasError
          )
        }
      }
    )
  }

  private func handleRecognitionEvent(
    gen: Int,
    token: Int,
    text: String?,
    isFinal: Bool,
    hasError: Bool
  ) {
    guard generation == gen, utteranceToken == token, !deliveredFinalForUtterance else { return }
    let finished = isFinal || hasError
    let cleaned = text?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

    if cleaned.contains(where: { $0.isLetter || $0.isNumber }) {
      consecutiveRolloverErrors = 0
      lastTranscript = cleaned
      if finished {
        finalizeCurrentUtterance(gen: gen, token: token, text: cleaned)
      } else {
        isLastTranscriptFinal = false
        transcriptCallback?(cleaned, false)
        scheduleSilenceBoundaryIfNeeded(gen: gen, token: token)
      }
    } else if finished {
      let existing = lastTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
      if !existing.isEmpty {
        finalizeCurrentUtterance(gen: gen, token: token, text: existing)
      } else if continuousMode {
        // A normal no-speech timeout after a long pause is not a startup failure.
        let failedImmediately = hasError && recognitionStartedAt.duration(to: .now) < .seconds(2)
        consecutiveRolloverErrors = failedImmediately ? consecutiveRolloverErrors + 1 : 0
        if consecutiveRolloverErrors >= 8 {
          stopListening()
        } else {
          scheduleContinuousRollover(gen: gen, delayMs: failedImmediately ? 260 : 0)
        }
      } else {
        if !deliveredFinalForUtterance {
          deliveredFinalForUtterance = true
          isLastTranscriptFinal = true
          transcriptCallback?("", true)
        }
        stopListening()
      }
    }
  }

  /// In Normal mode, after the speaker finishes talking and pauses for ~1.25s, auto-finalize the
  /// single utterance cleanly so they never get stuck waiting for Apple's long silence timeout.
  /// In Continuous mode, `AppViewModel` handles ~0.95s phrase-boundary chunking while we keep listening.
  private func scheduleSilenceBoundaryIfNeeded(gen: Int, token: Int) {
    silenceCommitTask?.cancel()
    guard !continuousMode else { return }
    silenceCommitTask = Task { [weak self] in
      do { try await Task.sleep(for: .milliseconds(1250)) } catch { return }
      guard let self, self.generation == gen, self.utteranceToken == token, !Task.isCancelled else { return }
      let text = self.lastTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !text.isEmpty else { return }
      self.finalizeCurrentUtterance(gen: gen, token: token, text: text)
    }
  }

  private func finalizeCurrentUtterance(gen: Int, token: Int, text: String) {
    guard generation == gen, utteranceToken == token, !deliveredFinalForUtterance else { return }
    silenceCommitTask?.cancel()
    silenceCommitTask = nil
    deliveredFinalForUtterance = true
    isLastTranscriptFinal = true
    transcriptCallback?(text, true)
    guard generation == gen else { return }

    if continuousMode {
      scheduleContinuousRollover(gen: gen, delayMs: 0)
    } else {
      stopListening()
    }
  }

  private func scheduleContinuousRollover(gen: Int, delayMs: Int) {
    rolloverTask?.cancel()
    utteranceToken &+= 1
    if delayMs == 0, let recognizer, recognizer.isAvailable {
      startRecognitionTask(for: gen, recognizer: recognizer)
      return
    }
    requestBox.set(nil)
    request?.endAudio()
    request = nil
    recognition?.cancel()
    recognition = nil

    rolloverTask = Task { [weak self] in
      do { try await Task.sleep(for: .milliseconds(delayMs)) } catch { return }
      guard let self, self.generation == gen, self.continuousMode, self.isListening, !Task.isCancelled else {
        return
      }
      guard let activeRecognizer = self.recognizer ?? Self.resolveRecognizer(for: self.activeSpoken),
        activeRecognizer.isAvailable
      else {
        self.stopListening()
        return
      }
      self.recognizer = activeRecognizer
      self.startRecognitionTask(for: gen, recognizer: activeRecognizer)
    }
  }

  nonisolated private static func handler(
    _ receive: @escaping @Sendable (String?, Bool, Bool) -> Void
  ) -> @Sendable (SFSpeechRecognitionResult?, Error?) -> Void {
    { result, error in
      receive(
        result?.bestTranscription.formattedString,
        result?.isFinal == true,
        error != nil
      )
    }
  }

  nonisolated private static func tap(
    _ box: ActiveRecognitionRequestBox,
    _ level: @escaping @Sendable (CGFloat) -> Void
  ) -> AVAudioNodeTapBlock {
    { buffer, _ in
      box.append(buffer)
      guard let samples = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return }
      var power: Float = 0
      for i in 0..<Int(buffer.frameLength) { power += samples[i] * samples[i] }
      level(CGFloat(min(1, sqrt(power / Float(buffer.frameLength)) * 4)))
    }
  }

  public func stopListening() {
    generation &+= 1
    utteranceToken &+= 1
    continuousMode = false
    silenceCommitTask?.cancel()
    silenceCommitTask = nil
    rolloverTask?.cancel()
    rolloverTask = nil
    transcriptCallback = nil
    audioInterruption = nil
    requestBox.set(nil)
    engine.stop()
    if installedTap {
      engine.inputNode.removeTap(onBus: 0)
      installedTap = false
    }
    request?.endAudio()
    recognition?.cancel()
    if sessionActivated {
      sessionActivated = false
      try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
    request = nil
    recognition = nil
    recognizer = nil
    isListening = false
    audioLevel = 0
  }

  public func speakConfirmed(text: String, spoken: SpokenLanguage) {
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
    stopListening()
    let session = AVAudioSession.sharedInstance()
    do {
      try session.setCategory(.playback, mode: .spokenAudio)
      try session.setActive(true)
      let utterance = AVSpeechUtterance(string: text)
      utterance.voice = .init(language: spoken.localeIdentifier)
      synthesizer.speak(utterance)
    } catch { return }
  }
}
