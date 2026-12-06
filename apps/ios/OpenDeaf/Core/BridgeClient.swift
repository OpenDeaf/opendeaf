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
