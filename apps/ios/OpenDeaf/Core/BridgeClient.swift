import Foundation

public struct SignPlanRequest {
  public var text: String
  public var signLanguage: SignLanguage
  public var spokenLanguage: SpokenLanguage
  public var writtenScript: WrittenScript
  public var knownPhrases: [PersonalPhrase]
  public init(
    text: String, signLanguage: SignLanguage, spokenLanguage: SpokenLanguage,
    writtenScript: WrittenScript, knownPhrases: [PersonalPhrase] = []
  ) {
    self.text = text
    self.signLanguage = signLanguage
    self.spokenLanguage = spokenLanguage
    self.writtenScript = writtenScript
    self.knownPhrases = knownPhrases
  }
}

public struct MotionV3StatusResponse: Decodable, Sendable {
  public let schemaId, rigId, rigHash: String
  public let fps: Int
  public let v3ModelReady: Bool
  public let availableSamples: [String]
}

public struct MotionV3SamplesResponse: Decodable, Sendable {
  public struct Sample: Decodable, Identifiable, Sendable {
    public let name: String
    public let sizeBytes: Int
    public var id: String { name }
  }
  public let samples: [Sample]
}

public enum MotionV3StreamRequest: Sendable {
  case synthesize(
    text: String, signLanguage: SignLanguage, nmmTags: [String] = [], unrestricted: Bool = false)
  case sample(name: String)

  fileprivate var command: [String: Any] {
    switch self {
    case .synthesize(let text, let signLanguage, let tags, let unrestricted):
      return [
        "type": "synthesize", "text": text, "sign_language": signLanguage.rawValue,
        "nmm_tags": tags, "chunk_size": 6, "unrestricted": unrestricted,
      ]
    case .sample(let name):
      return ["type": "sample", "name": name, "chunk_size": 6]
    }
  }
}

public struct MotionV3StreamError: Decodable, LocalizedError, Sendable {
  public let type, code, message: String
  public var errorDescription: String? { message }
}

public struct BridgeClient: Sendable {
  #if targetEnvironment(simulator)
  public static let defaultServerURL = "http://127.0.0.1:8731"
  public static let fallbackServerURLs: [String] = []
  #else
  public static let defaultServerURL = "http://127.0.0.1:8731"
  public static let fallbackServerURLs = [
    "http://127.0.0.1:8731",
    "http://opendeaf-bridge.local:8731",
    "http://127.0.0.1:8731",
  ]
  #endif
  private let session: URLSession
  public init(session: URLSession = .shared) { self.session = session }

  private func request<T: Decodable>(
    _ base: String, _ path: String, body: [String: Any]? = nil,
    timeout: TimeInterval = 12
  ) async throws -> T {
    guard let url = URL(string: base), ["http", "https"].contains(url.scheme?.lowercased()),
      url.host != nil
    else { throw URLError(.badURL) }
    var req = URLRequest(
      url: url.appendingPathComponent("api").appendingPathComponent(path),
      cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
    if let body {
      req.httpMethod = "POST"
      req.setValue("application/json", forHTTPHeaderField: "Content-Type")
      req.httpBody = try JSONSerialization.data(withJSONObject: body)
    }
    let (data, response) = try await session.data(for: req)
    guard let http = response as? HTTPURLResponse, 200..<300 ~= http.statusCode else {
      throw URLError(.badServerResponse)
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    return try decoder.decode(T.self, from: data)
  }
  private struct Health: Decodable {
    let status, neuralBackend: String
    let neuralSupportedSignLanguages: [String]
    let neuralMaxTextTokens, neuralMaxSltFrames: Int
  }
  public func fetchHealth(serverURL: String, timeout: TimeInterval = 5) async -> BridgeHealthStatus {
    let start = ContinuousClock.now
    do {
      let h: Health = try await request(serverURL, "health", timeout: timeout)
      let elapsed = start.duration(to: .now).components
      return .init(
        reachable: h.status == "ok",
        neuralAvailable: h.status == "ok" && h.neuralBackend == "opendeaf-bilm",
        neuralBackend: h.neuralBackend, supportedSignLanguages: h.neuralSupportedSignLanguages,
        maxTextTokens: h.neuralMaxTextTokens, maxSltFrames: h.neuralMaxSltFrames,
        latencyMs: Int(elapsed.seconds) * 1000 + Int(elapsed.attoseconds / 1_000_000_000_000_000))
    } catch { return .init(errorMessage: error.localizedDescription) }
  }

  public func fetchMotionV3Status(serverURL: String) async throws -> MotionV3StatusResponse {
    let status: MotionV3StatusResponse = try await request(serverURL, "v3/status", timeout: 120)
    guard status.schemaId == MotionWireV3.schemaID, status.rigId == MotionWireV3.rigID,
      status.rigHash == MotionWireV3.rigHash, status.fps == MotionWireV3.fps
    else { throw MotionWireV3.WireError.invalidControlMessage }
    return status
  }

  public func fetchMotionV3Samples(serverURL: String) async throws -> MotionV3SamplesResponse {
    try await request(serverURL, "v3/samples", timeout: 8)
  }

  public func streamMotionV3(
    serverURL: String, request command: MotionV3StreamRequest
  ) -> AsyncThrowingStream<MotionWireV3.Chunk, Error> {
    AsyncThrowingStream { continuation in
      guard let base = URL(string: serverURL),
        var components = URLComponents(
          url: base.appendingPathComponent("api/v3/motion/stream"), resolvingAgainstBaseURL: false),
        components.host != nil, let scheme = components.scheme?.lowercased(),
        scheme == "http" || scheme == "https"
      else {
        continuation.finish(throwing: URLError(.badURL))
        return
      }
      components.scheme = scheme == "https" ? "wss" : "ws"
      components.fragment = nil
      guard let url = components.url else {
        continuation.finish(throwing: URLError(.badURL))
        return
      }

      let socket = session.webSocketTask(with: URLRequest(url: url, timeoutInterval: 120))
      let receiver = Task {
        defer { socket.cancel(with: .normalClosure, reason: nil) }
        do {
          let payload = try JSONSerialization.data(withJSONObject: command.command)
          socket.resume()
          try await socket.send(.string(String(decoding: payload, as: UTF8.self)))
          var start: MotionWireV3.StartMessage?
          var loci: MotionWireV3.LociMessage?
          var nextFrame: UInt64 = 0
          while true {
            try Task.checkCancellation()
            switch try await socket.receive() {
            case .string(let json):
              let data = Data(json.utf8)
              if let failure = try? JSONDecoder().decode(MotionV3StreamError.self, from: data),
                failure.type == "error"
              {
                throw failure
              }
              switch try MotionWireV3.decodeControlMessage(data) {
              case .start(let message):
                guard start == nil, message.rigID == MotionWireV3.rigID,
                  message.rigHash == MotionWireV3.rigHash
                else { throw MotionWireV3.WireError.invalidControlMessage }
                start = message
              case .loci(let message):
                guard let start, message.streamID == start.streamID,
                  message == loci || message.metadataRevision > (loci?.metadataRevision ?? start.metadataRevision)
                else { throw MotionWireV3.WireError.invalidControlMessage }
                loci = message
              }
            case .data(let data):
              let chunk = try MotionWireV3.decodeChunk(data)
              guard let start, chunk.streamID == start.streamID,
                chunk.metadataRevision == (loci?.metadataRevision ?? start.metadataRevision),
                UInt64(chunk.firstFrameIndex) == nextFrame
              else { throw MotionWireV3.WireError.invalidControlMessage }
              nextFrame += UInt64(chunk.frames.count)
              continuation.yield(chunk)
              if chunk.final {
                continuation.finish()
                return
              }
            @unknown default:
              throw MotionWireV3.WireError.invalidControlMessage
            }
          }
        } catch {
          continuation.finish(throwing: error)
        }
      }
      continuation.onTermination = { _ in
        receiver.cancel()
        socket.cancel(with: .normalClosure, reason: nil)
      }
    }
  }

  private struct Plan: Decodable {
    struct Span: Decodable { let text: String }
    let caption, signLanguage, writtenScript, backend: String
    let llmSuggestion: String?
    let glossSequence, nmmTags, matchedPhraseIds: [String]
    let fingerspellingSpans: [Span]
    let isHighStakes: Bool
    var value: SignPlanResult {
      .init(
        caption: caption, llmSuggestion: llmSuggestion, signLanguage: signLanguage,
        writtenScript: writtenScript,
        glossSequence: glossSequence, nmmTags: nmmTags, matchedPhraseIds: matchedPhraseIds,
        fingerspellingSpans: fingerspellingSpans.map(\.text), isHighStakes: isHighStakes,
        backend: backend)
    }
  }
  public func planSign(serverURL: String, request r: SignPlanRequest) async throws -> SignPlanResult
  {
    // FastAPI KnownPhrase uses camelCase nested inside the snake_case PlanRequest.
    let labels: [[String: Any]] = r.knownPhrases.prefix(500).map {
      [
        "id": $0.id, "signLanguage": $0.signLanguage.rawValue, "meaningYue": $0.meaningYue,
        "meaningZh": $0.meaningZh,
        "meaningEn": $0.meaningEn, "glossHint": $0.glossHint, "isHighStakes": $0.isHighStakes,
      ]
    }
    let plan: Plan = try await request(
      serverURL, "plan-sign",
      body: [
        "text": r.text, "sign_language": r.signLanguage.rawValue,
        "written_script": r.writtenScript.rawValue, "spoken_language": r.spokenLanguage.rawValue,
        "known_phrases": labels,
      ])
    guard plan.signLanguage == r.signLanguage.rawValue,
      plan.writtenScript == r.writtenScript.rawValue
    else { throw URLError(.cannotParseResponse) }
    return plan.value
  }
  private struct SLG: Decodable {
    let status, signLanguage, writtenScript: String
    let isHighStakes: Bool
    let fps: Double
    let generatedTicks: Int
    let frames: [[Float]]
    let hasArkitFace: Bool?
    let message: String?
  }
  public func generateNeuralSlg(
    serverURL: String, text: String, signLanguage: SignLanguage, writtenScript: WrittenScript,
    nmmTags: [String], unrestricted: Bool = false, maxSignSteps: Int = 36
  )
    async throws -> (status: String, isHighStakes: Bool, clip: CanonicalClip?, message: String?)
  {
    let effectiveLang: SignLanguage =
      (unrestricted && signLanguage == .family) ? .hksl : signLanguage
    let r: SLG = try await request(
      serverURL, "neural-slg",
      body: [
        "text": text, "sign_language": effectiveLang.rawValue,
        "written_script": writtenScript.rawValue, "nmm_tags": nmmTags,
        "unrestricted": unrestricted,
        "max_sign_steps": maxSignSteps,
        "min_sign_steps": min(4, maxSignSteps),
      ], timeout: 120)
    var clip: CanonicalClip?
    if r.status == "ok" && (unrestricted || !r.isHighStakes) {
      guard r.generatedTicks > 0, r.fps > 0, r.signLanguage == effectiveLang.rawValue,
        r.writtenScript == writtenScript.rawValue,
        !r.frames.isEmpty, r.frames.allSatisfy({ $0.count == 356 && $0.allSatisfy(\.isFinite) })
      else { throw URLError(.cannotParseResponse) }
      let hasArkitFace = r.hasArkitFace ?? false
      clip = .init(
        id: UUID().uuidString, fps: r.fps, signLanguage: r.signLanguage,
        writtenScript: r.writtenScript,
        frames: r.frames.map { PoseFrame(features: $0, hasArkitFace: hasArkitFace) })
    }
    return (r.status, unrestricted ? false : r.isHighStakes, clip, r.message)
  }
  private struct SLT: Decodable {
    let status, text: String
    let confidence: Double
    let isHighStakes, requiresSignerConfirmation: Bool
    let message: String?
  }
  public func translateNeuralSlt(
    serverURL: String, features: [[Float]], signLanguage: SignLanguage,
    writtenScript: WrittenScript, hasArkitFace: Bool
  )
    async throws -> (
      status: String, text: String, confidence: Double, isHighStakes: Bool, message: String?
    )
  {
    let r: SLT = try await request(
      serverURL, "neural-slt",
      body: [
        "features": features, "sign_language": signLanguage.rawValue,
        "written_script": writtenScript.rawValue, "has_arkit_face": hasArkitFace,
      ], timeout: 120)
    return (r.status, r.text, r.confidence, r.isHighStakes, r.message)
  }
  private struct Chat: Decodable {
    let text: String
    let suggestedSignPlan: Plan?
  }
  public func chat(
    serverURL: String, text: String, confirmedBySigner: Bool, signLanguage: SignLanguage,
    spokenLanguage: SpokenLanguage, writtenScript: WrittenScript
  )
    async throws -> (text: String, suggestedPlan: SignPlanResult?)
  {
    guard confirmedBySigner else { throw CocoaError(.userCancelled) }
    let r: Chat = try await request(
      serverURL, "chat",
      body: [
        "text": text, "confirmed_by_signer": true, "sign_language": signLanguage.rawValue,
        "spoken_language": spokenLanguage.rawValue, "written_script": writtenScript.rawValue,
      ])
    return (r.text, r.suggestedSignPlan?.value)
  }
}
