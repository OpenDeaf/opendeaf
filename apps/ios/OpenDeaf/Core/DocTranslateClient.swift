import Foundation

// MARK: - API Contract Models (`/api/v3/doc`)

/// Supported document domains accepted by `POST /api/v3/doc/translate` and `POST /api/v3/doc/upload`.
public enum DocDomain: String, CaseIterable, Codable, Identifiable, Sendable {
  case general
  case civic
  case medical
  case legal
  case news

  public var id: String { rawValue }

  public var displayTitle: String {
    switch self {
    case .general: return "一般"
    case .civic: return "政務"
    case .medical: return "醫療"
    case .legal: return "法律"
    case .news: return "新聞"
    }
  }

  public var subtitle: String {
    switch self {
    case .general: return "General"
    case .civic: return "Civic / Gov"
    case .medical: return "Medical"
    case .legal: return "Legal"
    case .news: return "News"
    }
  }

  public var isHighStakesDefault: Bool {
    switch self {
    case .civic, .medical, .legal: return true
    case .general, .news: return false
    }
  }
}

/// Supported inline text formats for `POST /api/v3/doc/translate`.
public enum DocTextFormat: String, CaseIterable, Codable, Sendable {
  case auto
  case txt
  case md
  case html

  public static func infer(fromFilename filename: String?) -> DocTextFormat {
    guard let filename else { return .auto }
    let ext = (filename as NSString).pathExtension.lowercased()
    switch ext {
    case "html", "htm": return .html
    case "md", "markdown": return .md
    case "txt": return .txt
    default: return .auto
    }
  }
}

/// Exact 6-way semantic status from `opendeaf.source_ledger.v2` / `ClausePlanV2`.
/// Accepts both canonical backend codes (`ASSERTED`, `UNSPECIFIED`) and UI aliases (`AFFIRMED`, `UNCERTAIN`).
public enum ClauseStatus6: String, CaseIterable, Codable, Equatable, Hashable, Sendable {
  case asserted = "ASSERTED"
  case negated = "NEGATED"
  case notYet = "NOT_YET"
  case prohibited = "PROHIBITED"
  case notRequired = "NOT_REQUIRED"
  case unspecified = "UNSPECIFIED"

  public init(from decoder: Decoder) throws {
    let container = try decoder.singleValueContainer()
    let raw = try container.decode(String.self).trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
    switch raw {
    case "ASSERTED", "AFFIRMED": self = .asserted
    case "NEGATED": self = .negated
    case "NOT_YET": self = .notYet
    case "PROHIBITED": self = .prohibited
    case "NOT_REQUIRED": self = .notRequired
    case "UNSPECIFIED", "UNCERTAIN": self = .unspecified
    default: self = .unspecified
    }
  }

  public func encode(to encoder: Encoder) throws {
    var container = encoder.singleValueContainer()
    try container.encode(rawValue)
  }

  public var displayCode: String {
    switch self {
    case .asserted: return "AFFIRMED"
    case .negated: return "NEGATED"
    case .notYet: return "NOT_YET"
    case .prohibited: return "PROHIBITED"
    case .notRequired: return "NOT_REQUIRED"
    case .unspecified: return "UNCERTAIN"
    }
  }

  public var cantoneseLabel: String {
    switch self {
    case .asserted: return "肯定"
    case .negated: return "否定"
    case .notYet: return "仲未"
    case .prohibited: return "禁止"
    case .notRequired: return "唔使"
    case .unspecified: return "未定／疑問"
    }
  }

  public var badgeText: String {
    "\(cantoneseLabel) · \(displayCode)"
  }

  public var systemImage: String {
    switch self {
    case .asserted: return "checkmark.circle.fill"
    case .negated: return "minus.circle.fill"
    case .notYet: return "clock.fill"
    case .prohibited: return "hand.raised.slash.fill"
    case .notRequired: return "checkmark.shield"
    case .unspecified: return "questionmark.circle.fill"
    }
  }
}

/// Response payload from `GET /api/v3/doc/health`.
public struct DocHealthResponse: Codable, Equatable, Sendable {
  public let status: String
  public let package: String
  public let supportedFormats: [String]
  public let licenseFirewall: String

  private enum CodingKeys: String, CodingKey {
    case status
    case package
    case supportedFormats = "supported_formats"
    case licenseFirewall = "license_firewall"
  }

  public var isHealthy: Bool {
    status == "ok"
  }
}

/// Request payload for `POST /api/v3/doc/translate`.
public struct DocTranslateRequest: Codable, Equatable, Sendable {
  public let text: String
  public let format: String
  public let signLanguage: String
  public let domain: String
  public let civicStrict: Bool
  public let tierHint: String?
  public let docId: String?
  public let language: String

  private enum CodingKeys: String, CodingKey {
    case text
    case format
    case signLanguage = "sign_language"
    case domain
    case civicStrict = "civic_strict"
    case tierHint = "tier_hint"
    case docId = "doc_id"
    case language
  }

  public init(
    text: String,
    format: DocTextFormat = .auto,
    signLanguage: String = "hksl",
    domain: DocDomain = .general,
    civicStrict: Bool = false,
    tierHint: String? = nil,
    docId: String? = nil,
    language: String = "yue-Hant-HK"
  ) {
    self.text = text
    self.format = format.rawValue
    self.signLanguage = signLanguage
    self.domain = domain.rawValue
    self.civicStrict = civicStrict
    self.tierHint = tierHint
    self.docId = docId
    self.language = language
  }
}

public struct DocCodePointSpan: Codable, Equatable, Hashable, Sendable {
  public let lo: Int
  public let hi: Int

  public init(lo: Int, hi: Int) {
    self.lo = lo
    self.hi = hi
  }
}

/// Authentic HKSL non-manual marker controls (`HKSLNMMControlsV2`).
/// Strictly preserves Sze (2022): HKSL negation uses backward head tilt + clause-final lexical negation, NOT headshake.
public struct HKSLNMMControlsV2: Codable, Equatable, Sendable {
  public let signLanguage: String
  public let useHeadshake: Bool
  public let negBackwardTilt: Bool
  public let polarBrowRaise: Bool
  public let whBrowRaiseGaze: Bool
  public let conditionalBrowForward: Bool
  public let topicBrowRaise: Bool
  public let roleShiftTarget: String?

  private enum CodingKeys: String, CodingKey {
    case signLanguage = "sign_language"
    case useHeadshake = "use_headshake"
    case negBackwardTilt = "neg_backward_tilt"
    case polarBrowRaise = "polar_brow_raise"
    case whBrowRaiseGaze = "wh_brow_raise_gaze"
    case conditionalBrowForward = "conditional_brow_forward"
    case topicBrowRaise = "topic_brow_raise"
    case roleShiftTarget = "role_shift_target"
  }

  public init(
    signLanguage: String = "hksl",
    useHeadshake: Bool = false,
    negBackwardTilt: Bool = false,
    polarBrowRaise: Bool = false,
    whBrowRaiseGaze: Bool = false,
    conditionalBrowForward: Bool = false,
    topicBrowRaise: Bool = false,
    roleShiftTarget: String? = nil
  ) {
    self.signLanguage = signLanguage
    self.useHeadshake = useHeadshake
    self.negBackwardTilt = negBackwardTilt
    self.polarBrowRaise = polarBrowRaise
    self.whBrowRaiseGaze = whBrowRaiseGaze
    self.conditionalBrowForward = conditionalBrowForward
    self.topicBrowRaise = topicBrowRaise
    self.roleShiftTarget = roleShiftTarget
  }

  /// Human-readable active NMM cue chips for display in the clause inspector.
  public var activeCues: [String] {
    var cues = [String]()
    if negBackwardTilt { cues.append("後仰否定") }
    if useHeadshake && signLanguage.lowercased() != "hksl" { cues.append("搖頭否定") }
    if polarBrowRaise { cues.append("是非問揚眉") }
    if whBrowRaiseGaze { cues.append("疑問揚眉注視") }
    if conditionalBrowForward { cues.append("條件前傾") }
    if topicBrowRaise { cues.append("話題揚眉") }
    if let target = roleShiftTarget, !target.isEmpty {
      cues.append("角色轉換 \(target)")
    }
    return cues
  }
}

/// Zero-float exact rational / literal quantity obligation (`QuantityObligationV2`).
public struct QuantityObligationV2: Codable, Equatable, Identifiable, Sendable {
  public let obligationId: String
  public let kind: String
  public let surface: String
  public let span: DocCodePointSpan
  public let valueNum: Int?
  public let valueDen: Int?
  public let rangeHiNum: Int?
  public let rangeHiDen: Int?
  public let literalId: String?
  public let unitCanonical: String?
  public let inequality: String
  public let glosses: [String]
  public let numeralGlosses: [String]
  public let rangeHiGlosses: [String]

  public var id: String { obligationId }

  private enum CodingKeys: String, CodingKey {
    case obligationId = "obligation_id"
    case kind
    case surface
    case span
    case valueNum = "value_num"
    case valueDen = "value_den"
    case rangeHiNum = "range_hi_num"
    case rangeHiDen = "range_hi_den"
    case literalId = "literal_id"
    case unitCanonical = "unit_canonical"
    case inequality
    case glosses
    case numeralGlosses = "numeral_glosses"
    case rangeHiGlosses = "range_hi_glosses"
  }

  public init(from decoder: Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    obligationId = try c.decode(String.self, forKey: .obligationId)
    kind = try c.decode(String.self, forKey: .kind)
    surface = try c.decode(String.self, forKey: .surface)
    span = try c.decode(DocCodePointSpan.self, forKey: .span)
    valueNum = try c.decodeIfPresent(Int.self, forKey: .valueNum)
    valueDen = try c.decodeIfPresent(Int.self, forKey: .valueDen)
    rangeHiNum = try c.decodeIfPresent(Int.self, forKey: .rangeHiNum)
    rangeHiDen = try c.decodeIfPresent(Int.self, forKey: .rangeHiDen)
    literalId = try c.decodeIfPresent(String.self, forKey: .literalId)
    unitCanonical = try c.decodeIfPresent(String.self, forKey: .unitCanonical)
    inequality = try c.decodeIfPresent(String.self, forKey: .inequality) ?? "eq"
    glosses = try c.decodeIfPresent([String].self, forKey: .glosses) ?? []
    numeralGlosses = try c.decodeIfPresent([String].self, forKey: .numeralGlosses) ?? []
    rangeHiGlosses = try c.decodeIfPresent([String].self, forKey: .rangeHiGlosses) ?? []
  }

  /// Formats an exact integer rational `(num, den)` cleanly without binary float drift.
  public static func formatRational(num: Int, den: Int) -> String {
    guard den > 0 else { return "\(num)" }
    if den == 1 {
      let formatter = NumberFormatter()
      formatter.numberStyle = .decimal
      formatter.usesGroupingSeparator = true
      formatter.groupingSeparator = ","
      formatter.locale = Locale(identifier: "en_US")
      return formatter.string(from: NSNumber(value: num)) ?? "\(num)"
    }
    // Check if denominator has only factors of 2 and 5 (exact terminating decimal).
    var rem = den
    var pow2 = 0
    var pow5 = 0
    while rem % 2 == 0 { rem /= 2; pow2 += 1 }
    while rem % 5 == 0 { rem /= 5; pow5 += 1 }
    if rem == 1 && max(pow2, pow5) <= 6 {
      let sign = num < 0 ? "-" : ""
      let absNum = abs(num)
      let whole = absNum / den
      var remainder = absNum % den
      var fracDigits = ""
      while remainder != 0 && fracDigits.count < 6 {
        remainder *= 10
        fracDigits.append(String(remainder / den))
        remainder %= den
      }
      return fracDigits.isEmpty ? "\(sign)\(whole)" : "\(sign)\(whole).\(fracDigits)"
    }
    return "\(num)/\(den)"
  }

  public var formattedExactSummary: String {
    let prefix: String
    switch inequality {
    case "le": prefix = "≤ "
    case "lt": prefix = "< "
    case "ge": prefix = "≥ "
    case "gt": prefix = "> "
    case "approx": prefix = "≈ "
    default: prefix = ""
    }

    let core: String
    if let n = valueNum, let d = valueDen {
      let lo = Self.formatRational(num: n, den: d)
      if let hn = rangeHiNum, let hd = rangeHiDen {
        let hi = Self.formatRational(num: hn, den: hd)
        core = "\(lo)–\(hi)"
      } else {
        core = lo
      }
    } else if let literalId, !literalId.isEmpty {
      core = literalId
    } else {
      core = surface
    }

    if let unit = unitCanonical, !unit.isEmpty {
      if unit == "percent" {
        return "\(prefix)\(core)%"
      }
      return "\(prefix)\(core) \(unit)"
    }
    return "\(prefix)\(core)"
  }

  public var kindLabel: String {
    switch kind {
    case "currency": return "金額"
    case "date": return "日期"
    case "time": return "時間"
    case "dosage": return "劑量"
    case "percentage": return "百分比"
    case "phone_hotline": return "熱線"
    case "statutory_ref": return "條例"
    case "range": return "範圍"
    case "inequality": return "上限/下限"
    case "fraction": return "分數"
    case "identifier": return "編號"
    default: return "數值"
    }
  }
}

public struct DocLocusAssignment: Codable, Equatable, Identifiable, Sendable {
  public let entityId: String?
  public let entity: String
  public let slot: String
  public let legacySlot: String
  public let coords3D: [Double]
  public let transitionKind: String?
  public let anchorGloss: String?
  public let role: String?

  public var id: String { "\(entity)@\(slot)" }

  private enum CodingKeys: String, CodingKey {
    case entityId = "entity_id"
    case entity
    case slot
    case legacySlot = "legacy_slot"
    case coords3D = "coords_3d"
    case transitionKind = "transition_kind"
    case anchorGloss = "anchor_gloss"
    case role
  }
}

public struct DocDirectionalArc: Codable, Equatable, Identifiable, Sendable {
  public let verbGloss: String
  public let actorSurface: String?
  public let recipientSurface: String?
  public let actorEntityId: String?
  public let recipientEntityId: String?
  public let actorLocus: String
  public let recipientLocus: String
  public let sourceSpan: DocCodePointSpan?

  public var id: String { "\(actorLocus)->\(verbGloss)->\(recipientLocus)" }

  private enum CodingKeys: String, CodingKey {
    case verbGloss = "verb_gloss"
    case actorSurface = "actor_surface"
    case recipientSurface = "recipient_surface"
    case actorEntityId = "actor_entity_id"
    case recipientEntityId = "recipient_entity_id"
    case actorLocus = "actor_locus"
    case recipientLocus = "recipient_locus"
    case sourceSpan = "source_span"
  }
}

public struct DocStreamPlanItem: Codable, Equatable, Sendable {
  public let text: String
  public let nmmTags: [String]
  public let charStart: Int
  public let charEnd: Int
  public let sourceSpanId: String
  public let isHighStakes: Bool

  private enum CodingKeys: String, CodingKey {
    case text
    case nmmTags = "nmm_tags"
    case charStart = "char_start"
    case charEnd = "char_end"
    case sourceSpanId = "source_span_id"
    case isHighStakes = "is_high_stakes"
  }
}

/// Strict `/api/v3/motion/stream` command payload emitted per verified clause.
public struct DocStreamPayload: Codable, Equatable, Sendable {
  public let type: String
  public let text: String
  public let signLanguage: String
  public let nmmTags: [String]
  public let capabilities: [String]
  public let isHighStakes: Bool
  public let plan: [DocStreamPlanItem]

  private enum CodingKeys: String, CodingKey {
    case type
    case text
    case signLanguage = "sign_language"
    case nmmTags = "nmm_tags"
    case capabilities
    case isHighStakes = "is_high_stakes"
    case plan
  }
}

/// Serialized `ClausePlanV2` clause node from `/api/v3/doc/translate` & `/api/v3/doc/upload`.
public struct DocClausePlanV2: Codable, Equatable, Identifiable, Sendable {
  public let clauseId: String
  public let blockId: String
  public let parentClauseId: String?
  public let nestingDepth: Int
  public let epochId: Int
  public let discontinuityBefore: Bool
  public let relation: String
  public let sourceSpan: DocCodePointSpan
  public let text: String
  public let status6: ClauseStatus6
  public let nmmControls: HKSLNMMControlsV2
  public let quantities: [QuantityObligationV2]
  public let lociAssignments: [DocLocusAssignment]
  public let directionalArcs: [DocDirectionalArc]
  public let glossTokens: [String]
  public let confidence: Double
  public let streamPayload: DocStreamPayload?

  public var id: String { clauseId }

  private enum CodingKeys: String, CodingKey {
    case clauseId = "clause_id"
    case blockId = "block_id"
    case parentClauseId = "parent_clause_id"
    case nestingDepth = "nesting_depth"
    case epochId = "epoch_id"
    case discontinuityBefore = "discontinuity_before"
    case relation
    case sourceSpan = "source_span"
    case text
    case status6
    case nmmControls = "nmm_controls"
    case quantities
    case lociAssignments = "loci_assignments"
    case directionalArcs = "directional_arcs"
    case glossTokens = "gloss_tokens"
    case confidence
    case streamPayload = "stream_payload"
  }
}

public struct DocRuleSummary: Codable, Equatable, Sendable {
  public let passed: Bool
  public let violationCount: Int

  private enum CodingKeys: String, CodingKey {
    case passed
    case violationCount = "violation_count"
  }
}

public struct DocVerificationViolation: Codable, Equatable, Identifiable, Sendable {
  public let rule: String
  public let code: String
  public let clauseId: String?
  public let message: String
  public let sourceSpan: DocCodePointSpan?

  public var id: String { "\(rule):\(code):\(clauseId ?? "doc")" }

  private enum CodingKeys: String, CodingKey {
    case rule
    case code
    case clauseId = "clause_id"
    case message
    case sourceSpan = "source_span"
  }
}

public struct DocVerificationReport: Codable, Equatable, Sendable {
  public let passed: Bool
  public let checkedRules: [String]
  public let rules: [String: DocRuleSummary]
  public let violations: [DocVerificationViolation]

  private enum CodingKeys: String, CodingKey {
    case passed
    case checkedRules = "checked_rules"
    case rules
    case violations
  }
}

public struct DocWireEvent: Codable, Equatable, Sendable {
  public let type: String?
  public let action: String?
  public let frames: Int?
  public let docId: String?
  public let sourceSha256: String?
  public let isHighStakes: Bool?
  public let plannerTier: String?
  public let clauses: Int?
  public let reasons: [String]?
  public let spans: [DocCodePointSpan]?
  public let redactedExcerpts: [String]?

  private enum CodingKeys: String, CodingKey {
    case type
    case action
    case frames
    case docId = "doc_id"
    case sourceSha256 = "source_sha256"
    case isHighStakes = "is_high_stakes"
    case plannerTier = "planner_tier"
    case clauses
    case reasons
    case spans
    case redactedExcerpts = "redacted_excerpts"
  }
}

/// Complete response from `POST /api/v3/doc/translate` and `POST /api/v3/doc/upload`.
public struct DocTranslateResponse: Codable, Equatable, Sendable {
  public let documentId: String
  public let sourceSha256: String
  public let sourceFormat: String
  public let ingestorBackend: String
  public let signLanguage: String
  public let domain: String
  public let blockCount: Int
  public let piiSpanCount: Int
  public let redactedExcerpt: String
  public let tierUsed: String
  public let initialTier: String
  public let escalatedFrom: String?
  public let escalationReason: String?
  public let latencyMs: Double
  public let clauses: [DocClausePlanV2]
  public let quantities: [QuantityObligationV2]
  public let verification: DocVerificationReport
  public let abstain: Bool
  public let abstainReason: String?
  public let abstainReasons: [String]
  public let isHighStakes: Bool
  public let framesEmittedAllowed: Bool
  public let gateAction: String
  public let wireEvent: DocWireEvent?

  private enum CodingKeys: String, CodingKey {
    case documentId = "document_id"
    case sourceSha256 = "source_sha256"
    case sourceFormat = "source_format"
    case ingestorBackend = "ingestor_backend"
    case signLanguage = "sign_language"
    case domain
    case blockCount = "block_count"
    case piiSpanCount = "pii_span_count"
    case redactedExcerpt = "redacted_excerpt"
    case tierUsed = "tier_used"
    case initialTier = "initial_tier"
    case escalatedFrom = "escalated_from"
    case escalationReason = "escalation_reason"
    case latencyMs = "latency_ms"
    case clauses
    case quantities
    case verification
    case abstain
    case abstainReason = "abstain_reason"
    case abstainReasons = "abstain_reasons"
    case isHighStakes = "is_high_stakes"
    case framesEmittedAllowed = "frames_emitted_allowed"
    case gateAction = "gate_action"
    case wireEvent = "wire_event"
  }
}

// MARK: - Client & Errors

public enum DocTranslateError: LocalizedError, Equatable, Sendable {
  case invalidServerURL(String)
  case emptyInput
  case unsupportedFileFormat(String)
  case fileTooLarge(bytes: Int, maxBytes: Int)
  case serverError(statusCode: Int, detail: String)

  public var errorDescription: String? {
    switch self {
    case .invalidServerURL(let url):
      return "無效伺服器網址：\(url)"
    case .emptyInput:
      return "請輸入文件內容或選擇檔案。"
    case .unsupportedFileFormat(let ext):
      return "不支援檔案格式 .\(ext)（支援 PDF、DOCX、TXT、MD、HTML）。"
    case .fileTooLarge(let bytes, let maxBytes):
      let mb = Double(bytes) / (1024 * 1024)
      let maxMb = maxBytes / (1024 * 1024)
      return String(format: "檔案大小 %.1f MB 超過上限 %d MB。", mb, maxMb)
    case .serverError(let code, let detail):
      return "文件翻譯服務錯誤 (HTTP \(code))：\(detail)"
    }
  }
}

/// Typed async HTTP client for OpenDeaf Pillar B Universal Document Translation (`/api/v3/doc`).
public struct DocTranslateClient: Sendable {
  public static let maxUploadBytes = 10 * 1024 * 1024
  public static let supportedExtensions: Set<String> = ["pdf", "docx", "txt", "md", "markdown", "html", "htm"]

  private let session: URLSession

  public init(session: URLSession = .shared) {
    self.session = session
  }

  /// `GET /api/v3/doc/health`
  public func docHealth(serverURL: String, timeout: TimeInterval = 8) async throws -> DocHealthResponse {
    let url = try buildEndpointURL(serverURL: serverURL, suffix: "api/v3/doc/health")
    var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
    req.httpMethod = "GET"
    let (data, response) = try await session.data(for: req)
    try validateHTTPResponse(response, data: data)
    return try JSONDecoder().decode(DocHealthResponse.self, from: data)
  }

  /// `POST /api/v3/doc/translate`
  public func translateDocument(
    serverURL: String,
    text: String,
    filename: String? = nil,
    format: DocTextFormat? = nil,
    signLanguage: SignLanguage = .hksl,
    domain: DocDomain = .general,
    civicStrict: Bool = false,
    tierHint: String? = nil,
    docId: String? = nil,
    language: String = "yue-Hant-HK",
    timeout: TimeInterval = 45
  ) async throws -> DocTranslateResponse {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { throw DocTranslateError.emptyInput }

    let resolvedFormat = format ?? DocTextFormat.infer(fromFilename: filename)
    let effectiveSignLang = signLanguage == .family ? "hksl" : signLanguage.rawValue
    let payload = DocTranslateRequest(
      text: text,
      format: resolvedFormat,
      signLanguage: effectiveSignLang,
      domain: domain,
      civicStrict: civicStrict,
      tierHint: tierHint,
      docId: docId,
      language: language
    )

    let url = try buildEndpointURL(serverURL: serverURL, suffix: "api/v3/doc/translate")
    var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
    req.httpMethod = "POST"
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    req.httpBody = try JSONEncoder().encode(payload)

    let (data, response) = try await session.data(for: req)
    try validateHTTPResponse(response, data: data)
    return try JSONDecoder().decode(DocTranslateResponse.self, from: data)
  }

  /// `POST /api/v3/doc/upload` (`multipart/form-data`) from a local file URL (e.g., `.fileImporter`).
  public func uploadDocument(
    serverURL: String,
    fileURL: URL,
    signLanguage: SignLanguage = .hksl,
    domain: DocDomain = .general,
    civicStrict: Bool = false,
    tierHint: String? = nil,
    pdfBackend: String = "auto",
    language: String = "yue-Hant-HK",
    timeout: TimeInterval = 60
  ) async throws -> DocTranslateResponse {
    let scoped = fileURL.startAccessingSecurityScopedResource()
    defer { if scoped { fileURL.stopAccessingSecurityScopedResource() } }

    let filename = fileURL.lastPathComponent
    let fileData = try Data(contentsOf: fileURL)
    return try await uploadDocument(
      serverURL: serverURL,
      fileData: fileData,
      filename: filename,
      signLanguage: signLanguage,
      domain: domain,
      civicStrict: civicStrict,
      tierHint: tierHint,
      pdfBackend: pdfBackend,
      language: language,
      timeout: timeout
    )
  }

  /// `POST /api/v3/doc/upload` (`multipart/form-data`) from raw bytes & filename.
  public func uploadDocument(
    serverURL: String,
    fileData: Data,
    filename: String,
    signLanguage: SignLanguage = .hksl,
    domain: DocDomain = .general,
    civicStrict: Bool = false,
    tierHint: String? = nil,
    pdfBackend: String = "auto",
    language: String = "yue-Hant-HK",
    timeout: TimeInterval = 60
  ) async throws -> DocTranslateResponse {
    guard !fileData.isEmpty else { throw DocTranslateError.emptyInput }
    guard fileData.count <= Self.maxUploadBytes else {
      throw DocTranslateError.fileTooLarge(bytes: fileData.count, maxBytes: Self.maxUploadBytes)
    }
    let ext = (filename as NSString).pathExtension.lowercased()
    if !ext.isEmpty && !Self.supportedExtensions.contains(ext) {
      throw DocTranslateError.unsupportedFileFormat(ext)
    }

    let url = try buildEndpointURL(serverURL: serverURL, suffix: "api/v3/doc/upload")
    let boundary = "OpenDeafDocBoundary-\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))"
    let effectiveSignLang = signLanguage == .family ? "hksl" : signLanguage.rawValue

    var fields: [(String, String)] = [
      ("sign_language", effectiveSignLang),
      ("domain", domain.rawValue),
      ("civic_strict", civicStrict ? "true" : "false"),
      ("pdf_backend", pdfBackend),
      ("language", language),
    ]
    if let tierHint, !tierHint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
      fields.append(("tier_hint", tierHint))
    }

    let body = Self.buildMultipartBody(
      boundary: boundary,
      fields: fields,
      fileFieldName: "file",
      filename: filename.isEmpty ? "document.txt" : filename,
      mimeType: Self.mimeType(forExtension: ext),
      fileData: fileData
    )

    var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
    req.httpMethod = "POST"
    req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
    req.setValue(String(body.count), forHTTPHeaderField: "Content-Length")
    req.httpBody = body

    let (data, response) = try await session.data(for: req)
    try validateHTTPResponse(response, data: data)
    return try JSONDecoder().decode(DocTranslateResponse.self, from: data)
  }

  // MARK: - Helpers

  private func buildEndpointURL(serverURL: String, suffix: String) throws -> URL {
    let trimmed = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
    guard let base = URL(string: trimmed),
          let scheme = base.scheme?.lowercased(),
          scheme == "http" || scheme == "https",
          base.host != nil
    else {
      throw DocTranslateError.invalidServerURL(serverURL)
    }
    return base.appendingPathComponent(suffix)
  }

  private func validateHTTPResponse(_ response: URLResponse, data: Data) throws {
    guard let http = response as? HTTPURLResponse else {
      throw URLError(.badServerResponse)
    }
    guard 200..<300 ~= http.statusCode else {
      let detail = Self.extractErrorDetail(from: data) ?? HTTPURLResponse.localizedString(forStatusCode: http.statusCode)
      throw DocTranslateError.serverError(statusCode: http.statusCode, detail: detail)
    }
  }

  static func extractErrorDetail(from data: Data) -> String? {
    struct FastAPIError: Decodable {
      let detail: String?
    }
    if let parsed = try? JSONDecoder().decode(FastAPIError.self, from: data), let detail = parsed.detail, !detail.isEmpty {
      return detail
    }
    if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
      if let detailStr = json["detail"] as? String, !detailStr.isEmpty {
        return detailStr
      }
      if let detailArr = json["detail"] as? [[String: Any]],
         let firstMsg = detailArr.first?["msg"] as? String {
        return firstMsg
      }
    }
    let text = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
    return (text?.isEmpty == false) ? text : nil
  }

  static func mimeType(forExtension ext: String) -> String {
    switch ext.lowercased() {
    case "pdf": return "application/pdf"
    case "docx": return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    case "md", "markdown": return "text/markdown"
    case "html", "htm": return "text/html"
    default: return "text/plain"
    }
  }

  static func buildMultipartBody(
    boundary: String,
    fields: [(String, String)],
    fileFieldName: String,
    filename: String,
    mimeType: String,
    fileData: Data
  ) -> Data {
    var body = Data()
    let crlf = "\r\n"

    for (name, value) in fields {
      body.append(Data("--\(boundary)\(crlf)".utf8))
      body.append(Data("Content-Disposition: form-data; name=\"\(name)\"\(crlf)\(crlf)".utf8))
      body.append(Data("\(value)\(crlf)".utf8))
    }

    let safeFilename = filename.replacingOccurrences(of: "\"", with: "_")
    body.append(Data("--\(boundary)\(crlf)".utf8))
    body.append(Data("Content-Disposition: form-data; name=\"\(fileFieldName)\"; filename=\"\(safeFilename)\"\(crlf)".utf8))
    body.append(Data("Content-Type: \(mimeType)\(crlf)\(crlf)".utf8))
    body.append(fileData)
    body.append(Data("\(crlf)--\(boundary)--\(crlf)".utf8))
    return body
  }
}

// MARK: - BridgeClient Convenience Extensions

extension BridgeClient {
  public func docHealth(serverURL: String, timeout: TimeInterval = 8) async throws -> DocHealthResponse {
    try await DocTranslateClient().docHealth(serverURL: serverURL, timeout: timeout)
  }

  public func translateDocument(
    serverURL: String,
    text: String,
    filename: String? = nil,
    format: DocTextFormat? = nil,
    signLanguage: SignLanguage = .hksl,
    domain: DocDomain = .general,
    civicStrict: Bool = false,
    tierHint: String? = nil,
    language: String = "yue-Hant-HK"
  ) async throws -> DocTranslateResponse {
    try await DocTranslateClient().translateDocument(
      serverURL: serverURL,
      text: text,
      filename: filename,
      format: format,
      signLanguage: signLanguage,
      domain: domain,
      civicStrict: civicStrict,
      tierHint: tierHint,
      language: language
    )
  }

  public func uploadDocument(
    serverURL: String,
    fileURL: URL,
    signLanguage: SignLanguage = .hksl,
    domain: DocDomain = .general,
    civicStrict: Bool = false,
    tierHint: String? = nil,
    pdfBackend: String = "auto",
    language: String = "yue-Hant-HK"
  ) async throws -> DocTranslateResponse {
    try await DocTranslateClient().uploadDocument(
      serverURL: serverURL,
      fileURL: fileURL,
      signLanguage: signLanguage,
      domain: domain,
      civicStrict: civicStrict,
      tierHint: tierHint,
      pdfBackend: pdfBackend,
      language: language
    )
  }
}
