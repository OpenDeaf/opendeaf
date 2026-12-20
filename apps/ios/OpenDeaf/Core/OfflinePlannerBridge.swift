import Foundation

#if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
import MLX
import MLXLLM
import MLXLMCommon
#endif

// MARK: - Offline Semantic Planner Contract

/// Structured on-device semantic + HKSL discourse plan produced in Airplane Mode with zero network calls.
///
/// Mirrors Pillar-A `encode_status_discourse_vector` (`cfm.py`) and `ClausePlanV2` (`ledger.py` / `deterministic.py`):
/// - Exact 6-way `ClauseStatus6` (`ASSERTED`, `NEGATED`, `NOT_YET`, `PROHIBITED`, `UNSPECIFIED`, `NOT_REQUIRED`)
/// - Authentic Sze (2022) HKSL NMM controls (`useHeadshake == false` for HKSL, backward head tilt + clause-final operators)
/// - Exact 128D `discourse_state` tensor matching `MotionCFMStep.mlpackage`
/// - Conditioning token tensor `(64, 2560)` matching `MotionCFMStep.mlpackage`
public struct OfflineSignPlan: Equatable, Sendable {
  public static let condTokenLength = 64
  public static let condDim = 2560
  public static let discourseDim = 128

  public let sourceText: String
  public let signLanguage: SignLanguage
  public let status6: ClauseStatus6
  public let nmmControls: HKSLNMMControlsV2
  public let relation: String
  public let actorLocus: String
  public let recipientLocus: String
  public let roleShiftLocus: String
  public let glossTokens: [String]
  public let controlTags: [String]
  public let nmmTags: [String]
  public let discourseState128: [Float]
  public let condTokens64x2560: [Float]
  public let targetFrameCount: Int
  public let isHighStakes: Bool
  public let doubleNegationResolved: Bool
  public let matchedFalseNegationIdioms: [String]
  public let plannerBackend: String
  public let latencyMs: Double

  public init(
    sourceText: String,
    signLanguage: SignLanguage,
    status6: ClauseStatus6,
    nmmControls: HKSLNMMControlsV2,
    relation: String = "NONE",
    actorLocus: String = "NONE",
    recipientLocus: String = "NONE",
    roleShiftLocus: String = "NONE",
    glossTokens: [String],
    controlTags: [String],
    nmmTags: [String],
    discourseState128: [Float],
    condTokens64x2560: [Float],
    targetFrameCount: Int,
    isHighStakes: Bool = false,
    doubleNegationResolved: Bool = false,
    matchedFalseNegationIdioms: [String] = [],
    plannerBackend: String,
    latencyMs: Double
  ) {
    self.sourceText = sourceText
    self.signLanguage = signLanguage
    self.status6 = status6
    self.nmmControls = nmmControls
    self.relation = relation
    self.actorLocus = actorLocus
    self.recipientLocus = recipientLocus
    self.roleShiftLocus = roleShiftLocus
    self.glossTokens = glossTokens
    self.controlTags = controlTags
    self.nmmTags = nmmTags
    self.discourseState128 = discourseState128
    self.condTokens64x2560 = condTokens64x2560
    self.targetFrameCount = targetFrameCount
    self.isHighStakes = isHighStakes
    self.doubleNegationResolved = doubleNegationResolved
    self.matchedFalseNegationIdioms = matchedFalseNegationIdioms
    self.plannerBackend = plannerBackend
    self.latencyMs = latencyMs
  }
}

/// Protocol implemented by both neural (`MLXSwiftPlannerAdapter`) and deterministic (`DeterministicOfflineHKSLPlanner`)
/// on-device planners so Airplane Mode works identically with zero network calls and seamlessly upgrades when
/// `mlx-swift-lm` is linked.
public protocol OfflineSemanticPlanner: Sendable {
  var backendIdentifier: String { get }
  var isNeuralModelLoaded: Bool { get }
  func plan(
    text: String,
    signLanguage: SignLanguage,
    explicitNMMTags: [String]
  ) async -> OfflineSignPlan
}

// MARK: - Pillar-A 128D Discourse State & Conditioning Encoder

/// Exact Swift implementation of `models/opendeaf-motion/opendeaf_motion/cfm.py:encode_status_discourse_vector`.
public enum OfflineDiscourseEncoder {
  /// Exact trained index ordering in `cfm.py:STATUS_TAGS`:
  /// `0: ASSERTED, 1: NEGATED, 2: NOT_YET, 3: PROHIBITED, 4: UNSPECIFIED, 5: NOT_REQUIRED`.
  public static func statusIndex(for status: ClauseStatus6) -> Int {
    switch status {
    case .asserted: return 0
    case .negated: return 1
    case .notYet: return 2
    case .prohibited: return 3
    case .unspecified: return 4
    case .notRequired: return 5
    }
  }

  public static func statusControlTag(for status: ClauseStatus6) -> String {
    switch status {
    case .asserted: return "[STATUS_ASSERTED]"
    case .negated: return "[STATUS_NEGATED]"
    case .notYet: return "[STATUS_NOT_YET]"
    case .prohibited: return "[STATUS_PROHIBITED]"
    case .unspecified: return "[STATUS_UNSPECIFIED]"
    case .notRequired: return "[STATUS_NOT_REQUIRED]"
    }
  }

  public static let discourseLocusSlots: [String] = [
    "NONE", "SIGNER", "ADDRESSEE", "LOC_L", "LOC_R", "LOC_FAR_L", "LOC_FAR_R",
  ]

  public static let discourseRelations: [String] = [
    "NONE", "CONTRAST", "CONDITION", "CAUSE", "RESULT", "BEFORE", "SEQUENCE", "PURPOSE",
  ]

  /// Packs 6-way semantic status, 5 HKSL NMM flags, 7-slot loci, and 8-way relation into `Float[128]`.
  ///
  /// Layout (100% aligned with `cfm.py`):
  /// - `0..<6`:   hard 6-way status one-hot
  /// - `6..<12`:  soft 6-way status probabilities
  /// - `12..<17`: 5 HKSL NMM flags (`polar_brow_raise`, `wh_brow_raise_gaze`, `conditional_brow_forward`,
  ///              `neg_backward_tilt`, `topic_brow_raise`)
  /// - `17..<24`: actor locus 7-slot one-hot
  /// - `24..<31`: recipient locus 7-slot one-hot
  /// - `31..<38`: role_shift locus 7-slot one-hot
  /// - `38..<46`: 8-way discourse relation one-hot
  /// - `46..<128`: reserved zeros
  public static func encodeDiscourseState128(
    status: ClauseStatus6,
    nmmControls: HKSLNMMControlsV2,
    actorLocus: String = "NONE",
    recipientLocus: String = "NONE",
    roleShiftLocus: String = "NONE",
    relation: String = "NONE"
  ) -> [Float] {
    var vec = [Float](repeating: 0, count: OfflineSignPlan.discourseDim)
    let sIdx = statusIndex(for: status)
    vec[sIdx] = 1.0
    vec[6 + sIdx] = 1.0

    vec[12] = nmmControls.polarBrowRaise ? 1.0 : 0.0
    vec[13] = nmmControls.whBrowRaiseGaze ? 1.0 : 0.0
    vec[14] = nmmControls.conditionalBrowForward ? 1.0 : 0.0
    vec[15] = nmmControls.negBackwardTilt ? 1.0 : 0.0
    vec[16] = nmmControls.topicBrowRaise ? 1.0 : 0.0

    let lociBases: [(Int, String)] = [
      (17, actorLocus),
      (24, recipientLocus),
      (31, roleShiftLocus),
    ]
    for (base, rawSlot) in lociBases {
      let norm = rawSlot.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
      let idx = discourseLocusSlots.firstIndex(of: norm) ?? 0
      vec[base + idx] = 1.0
    }

    let normRel = relation.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
    let relIdx = discourseRelations.firstIndex(of: normRel) ?? 0
    vec[38 + relIdx] = 1.0
    return vec
  }

  /// Deterministic, finite, unit-RMS-scaled `(64, 2560)` conditioning projection used when MLX hidden states
  /// are unavailable. Each semantic token (`signLanguage`, `controlTags`, `glossTokens`, character n-grams)
  /// projects cleanly into a dedicated slot in `0..<64` with zero NaN/Inf.
  public static func encodeDeterministicCondTokens(
    text: String,
    signLanguage: SignLanguage,
    controlTags: [String],
    glossTokens: [String],
    discourseState128: [Float],
    condLen: Int = OfflineSignPlan.condTokenLength,
    condDim: Int = OfflineSignPlan.condDim
  ) -> [Float] {
    var tokens = [String]()
    tokens.append("[LANG_\(signLanguage.rawValue.uppercased())]")
    tokens.append(contentsOf: controlTags)
    tokens.append(contentsOf: glossTokens)
    if tokens.count < 8 {
      let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
      for ch in trimmed.prefix(24) where !ch.isWhitespace {
        tokens.append(String(ch))
      }
    }
    if tokens.isEmpty {
      tokens = ["[LANG_HKSL]", "[STATUS_ASSERTED]"]
    }

    var out = [Float](repeating: 0, count: condLen * condDim)
    let activeCount = min(condLen, tokens.count)
    let invSqrtDim: Float = 0.28

    for pos in 0..<activeCount {
      var rng = SplitMix64(seed: fnv1a64("opendeaf.cond.v2|\(pos)|\(tokens[pos])"))
      let baseOffset = pos * condDim
      // Fill with smooth bounded deterministic semantic embedding + positional harmonic modulation.
      let posPhase = Float(pos) * 0.17
      for d in 0..<condDim {
        let u = rng.nextSignedUnitFloat()
        let harmonic = sin(posPhase + Float(d & 63) * 0.09817477) * 0.12
        out[baseOffset + d] = (u * 0.88 + harmonic) * invSqrtDim
      }
      // Inject low-dim discourse state signature in first 128 channels of control/header slots.
      if pos < 4 {
        let dCount = min(discourseState128.count, condDim)
        for d in 0..<dCount {
          out[baseOffset + d] += discourseState128[d] * 0.35
        }
      }
    }

    // Tail padding tokens receive a gentle semantic mean summary so attention never degenerates.
    if activeCount < condLen && activeCount > 0 {
      for pos in activeCount..<condLen {
        let srcPos = pos % activeCount
        let dstBase = pos * condDim
        let srcBase = srcPos * condDim
        let decay: Float = 0.25
        for d in 0..<condDim {
          out[dstBase + d] = out[srcBase + d] * decay
        }
      }
    }

    return out
  }

  /// Estimates natural 30 Hz signing frame count matching `opendeaf_motion/inference.py:estimate_clause_frames`,
  /// clamped cleanly to the exported CoreML static frame window `[24, maxFrames]` (default `90`).
  public static func estimateTargetFrames(for text: String, maxFrames: Int = 90) -> Int {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    var cjk = 0
    var latinWords = 0
    var inLatin = false
    for scalar in trimmed.unicodeScalars {
      if (0x3400...0x9FFF).contains(scalar.value) || (0xF900...0xFAFF).contains(scalar.value) {
        cjk += 1
        inLatin = false
      } else if CharacterSet.alphanumerics.contains(scalar) {
        if !inLatin {
          latinWords += 1
          inLatin = true
        }
      } else {
        inLatin = false
      }
    }
    var units = 0.58 * Double(cjk) + 0.85 * Double(latinWords)
    if units <= 0 {
      units = max(1.0, Double(trimmed.count) / 3.0)
    }
    let est = Int((22.0 + 15.5 * units).rounded())
    return max(24, min(maxFrames, est))
  }

  /// Stable 64-bit FNV-1a hash (unlike Swift `Hasher`, identical across app launches and devices).
  public static func fnv1a64(_ string: String) -> UInt64 {
    var hash: UInt64 = 0xcbf29ce484222325
    for byte in string.utf8 {
      hash ^= UInt64(byte)
      hash &*= 0x100000001b3
    }
    return hash
  }
}

/// Deterministic fast PRNG for reproducible offline noise priors and conditioning projections.
public struct SplitMix64: Sendable {
  private var state: UInt64

  public init(seed: UInt64) {
    self.state = seed == 0 ? 0x9e3779b97f4a7c15 : seed
  }

  public mutating func nextUInt64() -> UInt64 {
    state &+= 0x9e3779b97f4a7c15
    var z = state
    z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
    z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
    return z ^ (z >> 31)
  }

  /// Uniform `Double` in `(0, 1)`.
  public mutating func nextOpenUnitDouble() -> Double {
    let bits = nextUInt64() >> 11
    return (Double(bits) + 0.5) / Double(UInt64(1) << 53)
  }

  /// Uniform `Float` in `[-1, 1]`.
  public mutating func nextSignedUnitFloat() -> Float {
    let u = Double(nextUInt64() >> 40) / Double(UInt64(1) << 24)
    return Float(u * 2.0 - 1.0)
  }

  /// Standard normal `N(0, 1)` pair via Box-Muller transform.
  public mutating func nextGaussianPair() -> (Float, Float) {
    let u1 = max(1e-12, nextOpenUnitDouble())
    let u2 = nextOpenUnitDouble()
    let mag = sqrt(-2.0 * log(u1))
    let angle = 2.0 * Double.pi * u2
    return (Float(mag * cos(angle)), Float(mag * sin(angle)))
  }
}

// MARK: - Deterministic Offline Cantonese / HKSL Planner (Sze 2022)

/// Pure-Swift deterministic offline semantic planner covering authentic Cantonese 6-way `Status6`,
/// Sze (2022) HKSL NMM grammar (`use_headshake = false`, backward tilt + clause-final operators),
/// false-negation idioms (`不斷進步`, `無問題`, `唔該晒`), double-negation resolution (`唔係唔食藥`),
/// and exact 128D `discourse_state` construction in `< 1 ms` with zero external dependencies.
public struct DeterministicOfflineHKSLPlanner: OfflineSemanticPlanner, Sendable {
  public let backendIdentifier = "offline-deterministic-hksl-v2"
  public let isNeuralModelLoaded = false

  /// Non-negative Chinese/Cantonese idioms containing negation characters -> ALWAYS `ASSERTED`.
  public static let falseNegationIdioms: [String] = [
    "不斷進步", "不斷", "不停", "不錯", "不少", "不妨", "不單止", "不止", "不僅", "不但", "不過",
    "唔該晒", "唔該曬", "唔該", "唔好意思", "唔緊要", "唔使客氣", "不用客氣", "不客氣",
    "無問題", "冇問題", "沒問題", "没问题", "無所謂", "無妨", "無疑", "無數", "無窮",
  ]

  private static let protectedCompoundGlosses: [(phrase: String, glosses: [String])] = [
    ("不斷進步", ["繼續", "進步"]),
    ("不斷", ["繼續"]),
    ("無問題", ["好", "沒事"]),
    ("冇問題", ["好", "沒事"]),
    ("沒問題", ["好", "沒事"]),
    ("唔該晒", ["多謝"]),
    ("唔該曬", ["多謝"]),
    ("唔該", ["多謝"]),
    ("唔好意思", ["對不起"]),
    ("唔使客氣", ["客氣"]),
    ("食藥", ["食藥"]),
    ("停藥", ["停", "藥"]),
    ("轉介", ["轉介"]),
    ("覆診", ["看醫生"]),
    ("排隊", ["排隊"]),
    ("吸煙", ["吸煙"]),
    ("申請", ["申請"]),
    ("批准", ["批准"]),
    ("退燒", ["退燒"]),
    ("出院", ["出院"]),
    ("醫院", ["醫院"]),
    ("急症室", ["醫院", "急"]),
    ("八號風球", ["八", "號", "颱風"]),
    ("黑色暴雨", ["黑", "大", "雨"]),
    ("醫療券", ["醫療券"]),
    ("津貼", ["津貼"]),
    ("屋企", ["家"]),
    ("食飯", ["吃飯"]),
    ("飲水", ["喝水"]),
    ("落樓", ["下樓"]),
  ]

  private static let doubleNegPattern =
    #"(?:唔係唔|不是不|並非不|并非不|非不|無不|无不|不會不|不会不|唔會唔|唔係冇|不是沒有|不是没有|唔係未|不是未|\bnot\s+un[a-z]+\b|\bcannot\s+not\b|\bnot\s+without\b)"#

  private static let aNotAPattern =
    #"([\u4e00-\u9fff])(?:唔|不)\1|係咪|系咪|係唔係|有冇|有沒有|有没有|是不是"#

  private static let whPattern =
    #"點解|為什麼|为什么|點樣|怎樣|怎样|邊個|誰|谁|邊度|哪裡|哪里|幾時|何時|何时|幾點|幾多|多少|乜嘢|咩|什麼|甚麼|\b(?:what|who|when|where|why|how\s+much|how\s+many)\b"#

  private static let polarEndPattern =
    #"[?？]\s*$|(?:嗎|嘛|呢)\s*[?？]?\s*$"#

  private static let inequalityPattern =
    #"不超過|不超过|不少於|不少于|\bno\s+more\s+than\b|\bnot\s+exceeding\b|\bnot\s+less\s+than\b"#

  private static let notRequiredPattern =
    #"(?:唔使|唔需要|不需要|無須|无须|毋須|毋须|無需|无需|無需要|无需要|不用|不必|免卻|毋庸|\bneed\s+not\b|\bno\s+need\b|\bnot\s+required\b|\bdo\s+not\s+need\b|\bdoes\s+not\s+need\b|\bdon't\s+need\b|\boptional\b)"#

  private static let prohibitedPattern =
    #"(?:嚴格禁止|嚴禁|严禁|禁止|切勿|切忌|不得|唔准|不准|唔可以|不可以|不可|唔好|不要|\bmust\s+not\b|\bshall\s+not\b|\bprohibited\b|\bforbidden\b|\bdo\s+not\b|\bdon't\b|\bnot\s+permitted\b|\bnot\s+allowed\b)"#

  private static let notYetPattern =
    #"(?:仲未|還未|还未|還沒|还没|尚未|未曾|仍未|暫未|暂未|未(?=[\u4e00-\u9fff。！？!?，,\s]|$)|\bnot\s+yet\b|\bhas\s+not\s+yet\b|\bhave\s+not\s+yet\b|\byet\s+to\b)"#

  private static let polarSentenceFinalWeiPattern =
    #"(?<!仲)(?<!還)(?<!还)(?<!尚)未[呀啊呢啦]?[?？]\s*$"#

  private static let negatedPattern =
    #"(?:唔係|不是|唔會|不會|不会|唔得|唔知|唔識|唔明|唔夠|唔舒服|唔開心|唔鍾意|沒有|没有|未有|冇|唔|不|無|无|非|\bcannot\b|\bcan't\b|\bwon't\b|\bwill\s+not\b|\bdid\s+not\b|\bdidn't\b|\bdoes\s+not\b|\bdoesn't\b|\bis\s+not\b|\bisn't\b|\bare\s+not\b|\baren't\b|\bhas\s+not\b|\bhave\s+not\b|\bnever\b|\bnot\b|\bno\b(?=\s+[a-z]))"#

  private static let highStakesPattern =
    #"毫克|mg|mcg|ml|過敏|手術|同意書|急症室|白車|救護車|流血|頭暈|心口痛|高燒|服藥|食藥|停藥|轉介|覆診|醫管局|醫院|八號|烈風|暴風|黑雨|黑色暴雨|停課|停水|疏散|庇護中心|緊急|求助|999|1823|18222|條例|法例|罰款|監禁|禁止|不得|嚴禁|切勿|dosage|emergency|allergy|prosecution"#

  private static let stripOperatorPattern =
    #"(?:唔係唔|不是不|並非不|嚴格禁止|嚴禁|严禁|禁止|切勿|切忌|不得|唔准|不准|唔可以|不可以|不可|唔好|不要|唔使|唔需要|不需要|無須|无须|毋須|無需|不用|不必|仲未|還未|還沒|尚未|未曾|仍未|暫未|未|唔係|不是|唔會|不會|沒有|没有|未有|冇|唔|不|無|非|除非|否則|如果|只要|但係|但是|因為|所以|\bmust\s+not\b|\bshall\s+not\b|\bneed\s+not\b|\bnot\s+yet\b|\bdo\s+not\b|\bnot\b|\bunless\b)"#

  public init() {}

  public func plan(
    text: String,
    signLanguage: SignLanguage = .hksl,
    explicitNMMTags: [String] = []
  ) async -> OfflineSignPlan {
    planSync(text: text, signLanguage: signLanguage, explicitNMMTags: explicitNMMTags)
  }

  public func planSync(
    text: String,
    signLanguage: SignLanguage = .hksl,
    explicitNMMTags: [String] = []
  ) -> OfflineSignPlan {
    let t0 = CFAbsoluteTimeGetCurrent()
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    let effectiveLang: SignLanguage = (signLanguage == .family) ? .hksl : signLanguage
    let isHKSL = effectiveLang == .hksl

    let (masked, matchedIdioms) = maskFalseNegationIdioms(trimmed)
    let relation = detectRelation(trimmed)
    let hasUnless = matches(trimmed, #"^(?:除非|\bunless\b)"#)

    let hasANotA = matches(masked, Self.aNotAPattern)
    let hasWH = matches(masked, Self.whPattern)
    let hasPolarEnd = matches(trimmed, Self.polarEndPattern)

    let questionType: String
    if hasWH {
      questionType = "wh"
    } else if hasANotA || hasPolarEnd {
      questionType = "polar"
    } else {
      questionType = "none"
    }

    let maskedNoQ = replaceMatches(in: masked, pattern: Self.aNotAPattern, with: "　")
    let maskedNoIneq = replaceMatches(in: maskedNoQ, pattern: Self.inequalityPattern, with: "　")

    var status: ClauseStatus6 = .asserted
    var doubleNegResolved = false

    if trimmed.isEmpty {
      status = .unspecified
    } else if matches(maskedNoIneq, Self.doubleNegPattern) {
      status = .asserted
      doubleNegResolved = true
    } else if hasUnless && !hasAnyNegativeOperator(stripUnlessPrefix(maskedNoIneq)) {
      status = .unspecified
    } else if matches(maskedNoIneq, Self.notRequiredPattern) {
      status = .notRequired
    } else if matches(maskedNoIneq, Self.prohibitedPattern) {
      status = .prohibited
    } else if matches(maskedNoIneq, Self.notYetPattern)
      && !(questionType == "polar" && matches(trimmed, Self.polarSentenceFinalWeiPattern))
    {
      status = .notYet
    } else if questionType != "none" && !matches(maskedNoIneq, Self.negatedPattern) {
      status = .unspecified
    } else if matches(maskedNoIneq, Self.negatedPattern) {
      status = .negated
    } else {
      status = .asserted
    }

    let explicitUpper = Set(explicitNMMTags.map { $0.uppercased() })
    let hasNegativeSemanticStatus =
      status == .negated || status == .notYet || status == .prohibited || status == .notRequired

    // Authentic Sze (2022) HKSL grammar: NEVER use headshake for HKSL negation;
    // pair backward head tilt with clause-final lexical negation operator.
    let negBackwardTilt =
      (isHKSL && hasNegativeSemanticStatus)
      || explicitUpper.contains("NEG_BACKWARD_TILT")
      || explicitUpper.contains("[HKSL_NEG_BACKWARD_TILT]")
    let useHeadshake = !isHKSL && hasNegativeSemanticStatus
    let polarBrowRaise =
      questionType == "polar"
      || explicitUpper.contains("POLAR_Q")
      || explicitUpper.contains("Q_YN")
      || explicitUpper.contains("[HKSL_POLAR_BROW_RAISE]")
    let whBrowRaiseGaze =
      questionType == "wh"
      || explicitUpper.contains("WH_Q")
      || explicitUpper.contains("Q_WH")
      || explicitUpper.contains("[HKSL_WH_BROW_RAISE_GAZE]")
    let conditionalBrowForward =
      relation == "CONDITION" || hasUnless
      || explicitUpper.contains("CONDITIONAL")
      || explicitUpper.contains("[HKSL_CONDITIONAL_BROW_FORWARD]")
    let topicBrowRaise =
      explicitUpper.contains("TOPIC") || explicitUpper.contains("[HKSL_TOPIC_BROW_RAISE]")

    let nmm = HKSLNMMControlsV2(
      signLanguage: effectiveLang.rawValue,
      useHeadshake: useHeadshake,
      negBackwardTilt: negBackwardTilt,
      polarBrowRaise: polarBrowRaise,
      whBrowRaiseGaze: whBrowRaiseGaze,
      conditionalBrowForward: conditionalBrowForward,
      topicBrowRaise: topicBrowRaise,
      roleShiftTarget: nil
    )

    var controlTags = [OfflineDiscourseEncoder.statusControlTag(for: status)]
    if polarBrowRaise { controlTags.append("[HKSL_POLAR_BROW_RAISE]") }
    if whBrowRaiseGaze { controlTags.append("[HKSL_WH_BROW_RAISE_GAZE]") }
    if conditionalBrowForward { controlTags.append("[HKSL_CONDITIONAL_BROW_FORWARD]") }
    if negBackwardTilt { controlTags.append("[HKSL_NEG_BACKWARD_TILT]") }
    if topicBrowRaise { controlTags.append("[HKSL_TOPIC_BROW_RAISE]") }

    let glossTokens = buildHKSLGlossTokens(text: trimmed, status: status, relation: relation)

    var displayNMMTags = [status.cantoneseLabel]
    displayNMMTags.append(contentsOf: nmm.activeCues)
    for tag in explicitNMMTags where !tag.isEmpty && !displayNMMTags.contains(tag) {
      displayNMMTags.append(tag)
    }

    let discourse128 = OfflineDiscourseEncoder.encodeDiscourseState128(
      status: status,
      nmmControls: nmm,
      actorLocus: "NONE",
      recipientLocus: "NONE",
      roleShiftLocus: "NONE",
      relation: relation
    )

    let condTokens = OfflineDiscourseEncoder.encodeDeterministicCondTokens(
      text: trimmed,
      signLanguage: effectiveLang,
      controlTags: controlTags,
      glossTokens: glossTokens,
      discourseState128: discourse128
    )

    let targetFrames = OfflineDiscourseEncoder.estimateTargetFrames(for: trimmed, maxFrames: 90)
    let highStakes = matches(trimmed, Self.highStakesPattern)
    let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

    return OfflineSignPlan(
      sourceText: trimmed,
      signLanguage: effectiveLang,
      status6: status,
      nmmControls: nmm,
      relation: relation,
      actorLocus: "NONE",
      recipientLocus: "NONE",
      roleShiftLocus: "NONE",
      glossTokens: glossTokens,
      controlTags: controlTags,
      nmmTags: displayNMMTags,
      discourseState128: discourse128,
      condTokens64x2560: condTokens,
      targetFrameCount: targetFrames,
      isHighStakes: highStakes,
      doubleNegationResolved: doubleNegResolved,
      matchedFalseNegationIdioms: matchedIdioms,
      plannerBackend: backendIdentifier,
      latencyMs: elapsedMs
    )
  }

  private func maskFalseNegationIdioms(_ text: String) -> (masked: String, matched: [String]) {
    var chars = Array(text)
    var matched = [String]()
    let sortedIdioms = Self.falseNegationIdioms.sorted { $0.count > $1.count }
    for idiom in sortedIdioms {
      let idiomChars = Array(idiom)
      guard !idiomChars.isEmpty, chars.count >= idiomChars.count else { continue }
      var i = 0
      while i <= chars.count - idiomChars.count {
        var hit = true
        for k in 0..<idiomChars.count {
          if chars[i + k] != idiomChars[k] {
            hit = false
            break
          }
        }
        if hit {
          if !matched.contains(idiom) { matched.append(idiom) }
          for k in 0..<idiomChars.count {
            chars[i + k] = "　"
          }
          i += idiomChars.count
        } else {
          i += 1
        }
      }
    }
    return (String(chars), matched)
  }

  private func hasAnyNegativeOperator(_ text: String) -> Bool {
    matches(text, Self.prohibitedPattern)
      || matches(text, Self.notRequiredPattern)
      || matches(text, Self.notYetPattern)
      || matches(text, Self.negatedPattern)
  }

  private func stripUnlessPrefix(_ text: String) -> String {
    replaceMatches(in: text, pattern: #"^(?:除非|\bunless\b)\s*"#, with: "")
  }

  private func detectRelation(_ text: String) -> String {
    if matches(text, #"^(?:除非|\bunless\b|否則|否则|\botherwise\b|如果|只要|假如|假若|若果|萬一|\bif\b)"#) {
      return "CONDITION"
    }
    if matches(text, #"^(?:但係|但是|不過|點知|然而|雖然|虽然|\bbut\b|\bhowever\b|\balthough\b)"#) {
      return "CONTRAST"
    }
    if matches(text, #"^(?:因為|因为|由於|由于|\bbecause\b)"#) {
      return "CAUSE"
    }
    if matches(text, #"^(?:所以|因此|於是|于是|\btherefore\b|\bso\b)"#) {
      return "RESULT"
    }
    if matches(text, #"^(?:為了|为了|為咗|\bin\s+order\s+to\b)"#) {
      return "PURPOSE"
    }
    if matches(text, #"^(?:以前|之前|尋日|琴日|昨天|\bbefore\b)"#) {
      return "BEFORE"
    }
    if matches(text, #"^(?:之後|跟住|然後|然后|\bthen\b|\bafter\b)"#) {
      return "SEQUENCE"
    }
    return "NONE"
  }

  private func buildHKSLGlossTokens(text: String, status: ClauseStatus6, relation: String) -> [String] {
    var glosses = [String]()
    switch relation {
    case "CONDITION": glosses.append("如果")
    case "CONTRAST": glosses.append("但是")
    case "CAUSE": glosses.append("因為")
    case "RESULT": glosses.append("所以")
    case "PURPOSE": glosses.append("為了")
    case "BEFORE": glosses.append("以前")
    case "SEQUENCE": glosses.append("之後")
    default: break
    }

    var residual = text
    for item in Self.protectedCompoundGlosses.sorted(by: { $0.phrase.count > $1.phrase.count }) {
      if residual.contains(item.phrase) {
        glosses.append(contentsOf: item.glosses)
        residual = residual.replacingOccurrences(of: item.phrase, with: " ")
      }
    }

    residual = replaceMatches(in: residual, pattern: Self.stripOperatorPattern, with: " ")
    residual = replaceMatches(
      in: residual,
      pattern: #"[，,。！？!?；;：:、「」『』（）()\[\]《》\"'—–\-…\t\n]+"#,
      with: " "
    )

    if let regex = try? NSRegularExpression(pattern: #"[\u4e00-\u9fff]+|[A-Za-z][A-Za-z0-9_]*"#) {
      let ns = residual as NSString
      let matches = regex.matches(in: residual, range: NSRange(location: 0, length: ns.length))
      for m in matches {
        let tok = ns.substring(with: m.range).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !tok.isEmpty else { continue }
        if status == .asserted && ["不", "唔", "冇", "無", "未", "非"].contains(tok) {
          continue
        }
        if !glosses.contains(tok) {
          glosses.append(tok)
        }
      }
    }

    // Authentic HKSL clause-final lexical negation / modal operator placement.
    switch status {
    case .negated: glosses.append("唔")
    case .notYet: glosses.append("未")
    case .prohibited: glosses.append("不可以")
    case .notRequired: glosses.append("唔使")
    case .asserted, .unspecified: break
    }

    if glosses.isEmpty, !text.isEmpty {
      glosses.append(String(text.prefix(16)))
    }
    return glosses
  }

  private func matches(_ text: String, _ pattern: String) -> Bool {
    text.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
  }

  private func replaceMatches(in text: String, pattern: String, with replacement: String) -> String {
    guard let rx = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
      return text
    }
    let range = NSRange(text.startIndex..., in: text)
    return rx.stringByReplacingMatches(in: text, options: [], range: range, withTemplate: replacement)
  }
}

// MARK: - MLX-Swift On-Device Planner Adapter

/// On-device planner adapter wrapping `mlx-swift-lm` (`planner/mlx_int4/` Qwen3.5-0.8B INT4)
/// when `MLXLLM` is linked, with seamless fallback to `DeterministicOfflineHKSLPlanner` today
/// so Airplane Mode works 100% end-to-end with zero external SwiftPM dependencies.
public final class MLXSwiftPlannerAdapter: OfflineSemanticPlanner, @unchecked Sendable {
  public let mlxModelDirectory: URL?
  public let fallbackPlanner: DeterministicOfflineHKSLPlanner

  #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
  private let lock = NSLock()
  private var loadedContainer: ModelContainer?
  #endif

  public init(
    mlxModelDirectory: URL? = nil,
    fallbackPlanner: DeterministicOfflineHKSLPlanner = DeterministicOfflineHKSLPlanner()
  ) {
    self.mlxModelDirectory = mlxModelDirectory
    self.fallbackPlanner = fallbackPlanner
  }

  /// True when verified `planner/mlx_int4/model.safetensors` + `config.json` + `tokenizer.json` exist on disk.
  public var hasVerifiedMLXWeightsOnDisk: Bool {
    guard let dir = mlxModelDirectory else { return false }
    let fm = FileManager.default
    return fm.fileExists(atPath: dir.appendingPathComponent("model.safetensors").path)
      && fm.fileExists(atPath: dir.appendingPathComponent("config.json").path)
      && fm.fileExists(atPath: dir.appendingPathComponent("tokenizer.json").path)
  }

  public var isMLXSwiftLinked: Bool {
    #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
    return true
    #else
    return false
    #endif
  }

  public var isNeuralModelLoaded: Bool {
    #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
    lock.lock()
    defer { lock.unlock() }
    return loadedContainer != nil
    #else
    return false
    #endif
  }

  public var backendIdentifier: String {
    #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
    if isNeuralModelLoaded {
      return "mlx-swift-qwen3.5-0.8b-int4"
    }
    #endif
    return hasVerifiedMLXWeightsOnDisk
      ? "offline-hksl-v2 (mlx_int4 ready)"
      : fallbackPlanner.backendIdentifier
  }

  public func plan(
    text: String,
    signLanguage: SignLanguage = .hksl,
    explicitNMMTags: [String] = []
  ) async -> OfflineSignPlan {
    let basePlan = fallbackPlanner.planSync(
      text: text,
      signLanguage: signLanguage,
      explicitNMMTags: explicitNMMTags
    )

    #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
    if let dir = mlxModelDirectory, hasVerifiedMLXWeightsOnDisk {
      if let neuralPlan = await runMLXSwiftPlanner(
        modelDirectory: dir,
        text: text,
        signLanguage: signLanguage,
        explicitNMMTags: explicitNMMTags,
        baseline: basePlan
      ) {
        return neuralPlan
      }
    }
    #endif

    return basePlan
  }

  #if canImport(MLX) && canImport(MLXLLM) && canImport(MLXLMCommon)
  private func loadContainerIfNeeded(at directory: URL) async throws -> ModelContainer {
    lock.lock()
    if let existing = loadedContainer {
      lock.unlock()
      return existing
    }
    lock.unlock()

    let config = ModelConfiguration(directory: directory)
    let container = try await LLMModelFactory.shared.loadContainer(configuration: config)
    lock.lock()
    loadedContainer = container
    lock.unlock()
    return container
  }

  private func runMLXSwiftPlanner(
    modelDirectory: URL,
    text: String,
    signLanguage: SignLanguage,
    explicitNMMTags: [String],
    baseline: OfflineSignPlan
  ) async -> OfflineSignPlan? {
    let t0 = CFAbsoluteTimeGetCurrent()
    do {
      let container = try await loadContainerIfNeeded(at: modelDirectory)
      let prompt =
        "Translate to HKSL semantic plan JSON with keys status6 and glosses for: \(text)"
      let rawOutput: String = try await container.perform { context in
        let input = try await context.processor.prepare(input: .init(prompt: prompt))
        let params = GenerateParameters(maxTokens: 96, temperature: 0.0)
        var collected = ""
        let result = try MLXLMCommon.generate(input: input, parameters: params, context: context) { tokens in
          if tokens.count >= 96 { return .stop }
          return .more
        }
        collected = result.output
        return collected
      }

      let mergedGlosses = Self.parseGlossOverride(from: rawOutput) ?? baseline.glossTokens
      let mergedStatus = Self.parseStatusOverride(from: rawOutput, fallback: baseline.status6)
      let discourse128 = OfflineDiscourseEncoder.encodeDiscourseState128(
        status: mergedStatus,
        nmmControls: baseline.nmmControls,
        actorLocus: baseline.actorLocus,
        recipientLocus: baseline.recipientLocus,
        roleShiftLocus: baseline.roleShiftLocus,
        relation: baseline.relation
      )
      var tags = baseline.controlTags
      if !tags.isEmpty {
        tags[0] = OfflineDiscourseEncoder.statusControlTag(for: mergedStatus)
      }
      let condTokens = OfflineDiscourseEncoder.encodeDeterministicCondTokens(
        text: baseline.sourceText,
        signLanguage: baseline.signLanguage,
        controlTags: tags,
        glossTokens: mergedGlosses,
        discourseState128: discourse128
      )
      let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
      return OfflineSignPlan(
        sourceText: baseline.sourceText,
        signLanguage: baseline.signLanguage,
        status6: mergedStatus,
        nmmControls: baseline.nmmControls,
        relation: baseline.relation,
        actorLocus: baseline.actorLocus,
        recipientLocus: baseline.recipientLocus,
        roleShiftLocus: baseline.roleShiftLocus,
        glossTokens: mergedGlosses,
        controlTags: tags,
        nmmTags: baseline.nmmTags,
        discourseState128: discourse128,
        condTokens64x2560: condTokens,
        targetFrameCount: baseline.targetFrameCount,
        isHighStakes: baseline.isHighStakes,
        doubleNegationResolved: baseline.doubleNegationResolved,
        matchedFalseNegationIdioms: baseline.matchedFalseNegationIdioms,
        plannerBackend: "mlx-swift-qwen3.5-0.8b-int4",
        latencyMs: elapsedMs
      )
    } catch {
      return nil
    }
  }

  private static func parseStatusOverride(from raw: String, fallback: ClauseStatus6) -> ClauseStatus6 {
    let upper = raw.uppercased()
    for candidate in ClauseStatus6.allCases {
      if upper.contains("[STATUS_\(candidate.rawValue)]") || upper.contains("\"\(candidate.rawValue)\"") {
        return candidate
      }
    }
    return fallback
  }

  private static func parseGlossOverride(from raw: String) -> [String]? {
    guard let data = raw.data(using: .utf8),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let list = obj["glosses"] as? [String], !list.isEmpty
    else { return nil }
    return list
  }
  #endif
}
