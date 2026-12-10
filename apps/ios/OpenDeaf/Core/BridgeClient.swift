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
  public let canSynthesize, configuredCold: Bool
  public let capabilities: [String]

  private enum CodingKeys: String, CodingKey {
    case schemaId, rigId, rigHash, fps, v3ModelReady, availableSamples
    case canSynthesize, configuredCold, modelState, status, capabilities
  }

  public init(from decoder: Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    schemaId = try c.decode(String.self, forKey: .schemaId)
    rigId = try c.decode(String.self, forKey: .rigId)
    rigHash = try c.decode(String.self, forKey: .rigHash)
    fps = try c.decode(Int.self, forKey: .fps)
    v3ModelReady = try c.decode(Bool.self, forKey: .v3ModelReady)
    availableSamples = try c.decode([String].self, forKey: .availableSamples)
    let status = try c.decodeIfPresent(String.self, forKey: .modelState)
      ?? c.decodeIfPresent(String.self, forKey: .status)
    configuredCold = try c.decodeIfPresent(Bool.self, forKey: .configuredCold) ?? (status == "configured_cold")
    canSynthesize = try c.decodeIfPresent(Bool.self, forKey: .canSynthesize) ?? (v3ModelReady || configuredCold)
    capabilities = try c.decodeIfPresent([String].self, forKey: .capabilities) ?? []
  }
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
    text: String, signLanguage: SignLanguage, nmmTags: [String] = [])
  case sample(name: String)

  fileprivate var command: [String: Any] {
    switch self {
    case .synthesize(let text, let signLanguage, let tags):
      return [
        "type": "synthesize", "text": text, "sign_language": signLanguage.rawValue,
        "nmm_tags": tags.map(SafetyGuardrail.normalizeTag), "chunk_size": 6,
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

public struct CivicReceiptClause: Decodable, Sendable, Equatable, Identifiable {
  public let clauseIndex: Int
  public let text: String
  public let polarity: String
  public let nmmCues: [String]
  public let glosses: [String]
  public var id: Int { clauseIndex }
}

public struct CivicSemanticMatch: Decodable, Sendable, Equatable, Identifiable {
  public let surface: String
  public let matchedKey: String
  public var id: String { "\(surface)->\(matchedKey)" }
}

public struct CivicReceiptMessage: Decodable, Sendable, Equatable {
  public let type: String
  public let schemaId: String
  public let streamId: String?
  public let manifestHash: String
  public let signLanguage: String
  public let clauseCount: Int
  public let clauses: [CivicReceiptClause]
  public let anchorCoverage: Double
  public let droppedTokenCount: Int
  public let oovSpans: [String]
  public let semanticMatches: [CivicSemanticMatch]
  public let verificationPassed: Bool
  public let violations: [String]
  public let isHighStakes: Bool
  public let safetyBannerRequired: Bool
  public let bendLawsVerified: Bool
}

public enum MotionStreamEvent: Sendable {
  case start(MotionWireV3.StartMessage)
  case loci(MotionWireV3.LociMessage)
  case provenance(MotionWireV3.ProvenanceMessage)
  case civicReceipt(CivicReceiptMessage)
  case chunk(MotionWireV3.RawChunk)
  case terminalError(MotionV3StreamError)

  static func decodeText(_ json: String) throws -> Self {
    let bytes = Data(json.utf8)
    if let error = try? JSONDecoder().decode(MotionV3StreamError.self, from: bytes), error.type == "error" {
      return .terminalError(error)
    }
    let snakeDecoder = JSONDecoder()
    snakeDecoder.keyDecodingStrategy = .convertFromSnakeCase
    if let receipt = try? snakeDecoder.decode(CivicReceiptMessage.self, from: bytes), receipt.type == "civic_receipt" {
      return .civicReceipt(receipt)
    }
    switch try MotionWireV3.decodeControlMessage(bytes) {
    case .start(let message): return .start(message)
    case .loci(let message): return .loci(message)
    case .provenance(let message): return .provenance(message)
    }
  }
}

/// A single-consumer socket. Each iterator pull receives at most one message.
public final class MotionStream: AsyncSequence, Sendable {
  public typealias Element = MotionStreamEvent

  public struct AsyncIterator: AsyncIteratorProtocol {
    fileprivate let stream: MotionStream
    private var sentCommand = false
    private var ended = false

    fileprivate init(stream: MotionStream) { self.stream = stream }

    public mutating func next() async throws -> MotionStreamEvent? {
      guard !ended else { return nil }
      let stream = self.stream
      let command = sentCommand ? nil : stream.command
      do {
        let event = try await withTaskCancellationHandler {
          try Task.checkCancellation()
          if let command {
            try await stream.send(command)
          }
          switch try await stream.receive() {
          case .string(let json): return try MotionStreamEvent.decodeText(json)
          case .data(let data): return try MotionStreamEvent.chunk(MotionWireV3.RawChunk(data))
          @unknown default: throw MotionWireV3.WireError.invalidControlMessage
          }
        } onCancel: {
          stream.cancel()
        }
        sentCommand = true
        if case .terminalError = event {
          ended = true
          stream.cancel()
        }
        return event
      } catch {
        ended = true
        stream.cancel()
        try Task.checkCancellation()
        throw error
      }
    }
  }

  private let send: @Sendable (String) async throws -> Void
  private let receive: @Sendable () async throws -> URLSessionWebSocketTask.Message
  private let close: @Sendable () -> Void
  fileprivate let command: String

  init(command: String, send: @escaping @Sendable (String) async throws -> Void,
       receive: @escaping @Sendable () async throws -> URLSessionWebSocketTask.Message,
       close: @escaping @Sendable () -> Void) {
    self.command = command
    self.send = send
    self.receive = receive
    self.close = close
  }

  fileprivate convenience init(socket: URLSessionWebSocketTask, command: String) {
    self.init(command: command, send: { command in
      socket.resume()
      try await socket.send(.string(command))
    }, receive: {
      try await socket.receive()
    }, close: {
      socket.cancel(with: .goingAway, reason: nil)
    })
  }

  deinit { cancel() }

  public func makeAsyncIterator() -> AsyncIterator { AsyncIterator(stream: self) }

  public func cancel() { close() }
}

public struct BridgeClient: Sendable {
  #if targetEnvironment(simulator)
  public static let defaultServerURL = "http://127.0.0.1:8731"
  public static let fallbackServerURLs: [String] = []
  #else
  public static let defaultServerURL = "http://127.0.0.1:8731"
  public static let fallbackServerURLs = [
    "http://127.0.0.1:8731",
    "http://127.0.0.1:8731",
    "http://opendeaf-bridge.local:8731",
  ]
  #endif
  private let session: URLSession
  private let openMotionSocket: @Sendable (URLRequest, String) -> MotionStream

  public init(session: URLSession = .shared) {
    self.init(session: session) { request, command in
      let socket = session.webSocketTask(with: request)
      socket.maximumMessageSize = MotionWireV3.headerSize + MotionStreamLedger.maxFrames * MotionWireV3.frameSize
      return MotionStream(socket: socket, command: command)
    }
  }

  init(session: URLSession, openMotionSocket: @escaping @Sendable (URLRequest, String) -> MotionStream) {
    self.session = session
    self.openMotionSocket = openMotionSocket
  }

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
        neuralAvailable: h.status == "ok" && (h.neuralBackend == "opensign-v3" || h.neuralBackend == "opendeaf-bilm"),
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
    serverURL: String, request command: MotionV3StreamRequest,
    capabilities: [String] = [], requestID: UUID? = nil
  ) throws -> MotionStream {
    guard let base = URL(string: serverURL),
      var components = URLComponents(
        url: base.appendingPathComponent("api/v3/motion/stream"), resolvingAgainstBaseURL: false),
      components.host != nil, let scheme = components.scheme?.lowercased(),
      scheme == "http" || scheme == "https"
    else { throw URLError(.badURL) }
    components.scheme = scheme == "https" ? "wss" : "ws"
    components.fragment = nil
    guard let url = components.url else { throw URLError(.badURL) }

    var body = command.command
    if !capabilities.isEmpty { body["capabilities"] = capabilities }
    if capabilities.contains("incremental_commits_v1"), let requestID {
      body["request_id"] = requestID.uuidString.lowercased()
    }
    let payload = try JSONSerialization.data(withJSONObject: body)
    return openMotionSocket(URLRequest(url: url, timeoutInterval: 120), String(decoding: payload, as: UTF8.self))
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
    nmmTags: [String], maxSignSteps: Int = 36
  )
    async throws -> (status: String, isHighStakes: Bool, clip: CanonicalClip?, message: String?)
  {
    let effectiveLang = signLanguage
    let r: SLG = try await request(
      serverURL, "neural-slg",
      body: [
        "text": text, "sign_language": effectiveLang.rawValue,
        "written_script": writtenScript.rawValue, "nmm_tags": nmmTags.map(SafetyGuardrail.normalizeTag),
        "max_sign_steps": maxSignSteps,
        "min_sign_steps": min(4, maxSignSteps),
      ], timeout: 120)
    var clip: CanonicalClip?
    if r.status == "ok" && !r.isHighStakes {
      guard r.generatedTicks > 0, r.fps > 0, r.signLanguage == effectiveLang.rawValue,
        r.writtenScript == writtenScript.rawValue,
        !r.frames.isEmpty, r.frames.allSatisfy({ $0.count == 356 && $0.allSatisfy(\.isFinite) })
      else { throw URLError(.cannotParseResponse) }
      let hasArkitFace = r.hasArkitFace ?? false
      clip = .init(
        id: UUID().uuidString, fps: r.fps, signLanguage: r.signLanguage,
        writtenScript: r.writtenScript,
        frames: r.frames.map { PoseFrame(features: $0, hasArkitFace: hasArkitFace) }, origin: .generated)
    }
    return (r.status, r.isHighStakes, clip, r.message)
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
