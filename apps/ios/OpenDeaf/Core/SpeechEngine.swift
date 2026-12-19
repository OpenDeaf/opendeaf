@preconcurrency import AVFoundation
@preconcurrency import Speech
import SwiftUI

@MainActor public final class SpeechEngine: NSObject, ObservableObject {
  @Published public private(set) var isListening = false
  @Published public private(set) var audioLevel: CGFloat = 0
  @Published public private(set) var lastTranscript = ""
  @Published public private(set) var isLastTranscriptFinal = false
  private let engine = AVAudioEngine(), synthesizer = AVSpeechSynthesizer()
  private var request: SFSpeechAudioBufferRecognitionRequest?, recognition: SFSpeechRecognitionTask?
  private var recognizer: SFSpeechRecognizer?
  private var transcriptCallback: (@MainActor (String, Bool) -> Void)?
  private var generation = 0, installedTap = false
  private var deliveredFinalForGeneration = false

  /// Starts live speech recognition. Returns once the audio engine has started (NOT when the utterance ends);
  /// callers receive `(formattedText, isFinal)` callbacks and must wait for `isFinal == true` or explicit stop.
  public func startListening(
    spoken: SpokenLanguage, onTranscript: @escaping @MainActor (String, Bool) -> Void
  ) async {
    stopListening()
    transcriptCallback = onTranscript
    deliveredFinalForGeneration = false
    isLastTranscriptFinal = false
    let gen = generation
    let auth = await withCheckedContinuation { continuation in
      SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
    }
    guard auth == .authorized, generation == gen,
      await AVAudioApplication.requestRecordPermission(),
      generation == gen,
      let recognizer = SFSpeechRecognizer(locale: .init(identifier: spoken.localeIdentifier)),
      recognizer.isAvailable
    else { return }
    let session = AVAudioSession.sharedInstance()
    do {
      try session.setCategory(.record, mode: .measurement)
      try session.setActive(true)
      let req = SFSpeechAudioBufferRecognitionRequest()
      req.shouldReportPartialResults = true
      if recognizer.supportsOnDeviceRecognition {
        req.requiresOnDeviceRecognition = true
      }
      request = req
      self.recognizer = recognizer
      let input = engine.inputNode
      let format = input.outputFormat(forBus: 0)
      guard format.sampleRate > 0, format.channelCount > 0 else {
        throw CocoaError(.featureUnsupported)
      }
      input.installTap(
        onBus: 0, bufferSize: 1024, format: format,
        block: Self.tap(req) { [weak self] level in
          Task { @MainActor in if self?.generation == gen { self?.audioLevel = level } }
        })
      installedTap = true
      recognition = recognizer.recognitionTask(
        with: req,
        resultHandler: Self.handler { [weak self] text, isFinal, hasError in
          Task { @MainActor in
            guard let self, self.generation == gen else { return }
            let finished = isFinal || hasError
            if let text, !text.isEmpty {
              self.lastTranscript = text
              if finished {
                guard !self.deliveredFinalForGeneration else { return }
                self.deliveredFinalForGeneration = true
                self.isLastTranscriptFinal = true
                self.transcriptCallback?(text, true)
                self.stopListening()
              } else {
                self.isLastTranscriptFinal = false
                self.transcriptCallback?(text, false)
              }
            } else if finished {
              if !self.deliveredFinalForGeneration {
                self.deliveredFinalForGeneration = true
                self.isLastTranscriptFinal = true
                self.transcriptCallback?(self.lastTranscript, true)
              }
              self.stopListening()
            }
          }
        })
      engine.prepare()
      try engine.start()
      lastTranscript = ""
      isListening = true
    } catch { stopListening() }
  }

  public func startListening(
    spoken: SpokenLanguage, onTranscript: @escaping @MainActor (String) -> Void
  ) async {
    await startListening(spoken: spoken) { text, _ in onTranscript(text) }
  }

  nonisolated private static func handler(
    _ receive: @escaping @Sendable (String?, Bool, Bool) -> Void
  ) -> @Sendable (SFSpeechRecognitionResult?, Error?) -> Void {
    { result, error in
      receive(
        result?.bestTranscription.formattedString,
        result?.isFinal == true,
        error != nil)
    }
  }
  nonisolated private static func tap(
    _ req: SFSpeechAudioBufferRecognitionRequest, _ level: @escaping @Sendable (CGFloat) -> Void
  ) -> AVAudioNodeTapBlock {
    { buffer, _ in
      req.append(buffer)
      guard let samples = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return }
      var power: Float = 0
      for i in 0..<Int(buffer.frameLength) { power += samples[i] * samples[i] }
      level(CGFloat(min(1, sqrt(power / Float(buffer.frameLength)) * 4)))
    }
  }
  public func stopListening() {
    generation += 1
    transcriptCallback = nil
    engine.stop()
    if installedTap {
      engine.inputNode.removeTap(onBus: 0)
      installedTap = false
    }
    request?.endAudio()
    recognition?.cancel()
    if request != nil || isListening {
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
