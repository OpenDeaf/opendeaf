@preconcurrency import AVFoundation
@preconcurrency import Speech
import SwiftUI

@MainActor public final class SpeechEngine: NSObject, ObservableObject {
  @Published public private(set) var isListening = false
  @Published public private(set) var audioLevel: CGFloat = 0
  @Published public private(set) var lastTranscript = ""
  private let engine = AVAudioEngine(), synthesizer = AVSpeechSynthesizer()
  private var request: SFSpeechAudioBufferRecognitionRequest?, recognition: SFSpeechRecognitionTask?
  private var recognizer: SFSpeechRecognizer?
  private var transcriptCallback: (@MainActor (String) -> Void)?
  private var generation = 0, installedTap = false
  public func startListening(
    spoken: SpokenLanguage, onTranscript: @escaping @MainActor (String) -> Void
  ) async {
    stopListening()
    transcriptCallback = onTranscript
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
        resultHandler: Self.handler { [weak self] text, finished in
          Task { @MainActor in
            guard let self, self.generation == gen else { return }
            if let text, !text.isEmpty {
              self.lastTranscript = text
              self.transcriptCallback?(text)
            }
            if finished { self.stopListening() }
          }
        })
      engine.prepare()
      try engine.start()
      lastTranscript = ""
      isListening = true
    } catch { stopListening() }
  }
  nonisolated private static func handler(_ receive: @escaping @Sendable (String?, Bool) -> Void)
    -> @Sendable (SFSpeechRecognitionResult?, Error?) -> Void
  {
    { result, error in
      receive(result?.bestTranscription.formattedString, error != nil || result?.isFinal == true)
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
