import Foundation

public struct PlanGeneration: Equatable, Sendable {
  public let key: String
  public let gen: Int
  public func next(key: String) -> Self { .init(key: key, gen: gen + 1) }
  public init(key: String, gen: Int) {
    self.key = key
    self.gen = gen
  }
}
public struct SettledPlanState: Sendable {
  public let generation: PlanGeneration
  public func matches(_ current: PlanGeneration) -> Bool { generation == current }
  public let offline: Bool
  public init(generation: PlanGeneration, offline: Bool) {
    self.generation = generation
    self.offline = offline
  }
}
public struct NeuralClipState: Sendable {
  public let generation: PlanGeneration
  public func clip(for current: PlanGeneration) -> CanonicalClip? {
    generation == current ? clip : nil
  }
  public let clip: CanonicalClip
  public var gen: Int { generation.gen }
  public init(generation: PlanGeneration, clip: CanonicalClip) {
    self.generation = generation
    self.clip = clip
  }
}
private final class ResourceAnchor: NSObject {}

public enum SafetyGuardrail {
  private struct DangerLexicon: Decodable {
    let cjk_terms, emergency_numbers, english_patterns: [String]
  }
  private struct Vocabulary: Decodable {
    let en_function_words, en_family_words, cjk_safe_terms: [String]
  }
  private static func resource<T: Decodable>(_ name: String) -> T? {
    for bundle in [Bundle.main, Bundle(for: ResourceAnchor.self)] + Bundle.allBundles {
      for dir in [nil, "Resources"] as [String?] {
        if let url = bundle.url(forResource: name, withExtension: "json", subdirectory: dir),
          let data = try? Data(contentsOf: url),
          let value = try? JSONDecoder().decode(T.self, from: data)
        {
          return value
        }
      }
    }
    return nil
  }
  private static let danger: NSRegularExpression? = {
    guard let lex: DangerLexicon = resource("safety-lexicon"),
      !lex.cjk_terms.isEmpty, !lex.english_patterns.isEmpty, !lex.emergency_numbers.isEmpty
    else { return nil }
    let cjk = lex.cjk_terms.map(NSRegularExpression.escapedPattern).joined(separator: "|")
    let numbers = lex.emergency_numbers.map(NSRegularExpression.escapedPattern).joined(
      separator: "|")
    return try? NSRegularExpression(
      pattern:
        "(?:\(cjk))|(?<!\\d)(?:\(numbers))(?!\\d)|(?<![A-Za-z])(?:\(lex.english_patterns.joined(separator: "|")))(?![A-Za-z])",
      options: .caseInsensitive)
  }()
  private static let vocab: Vocabulary? = resource("everyday-safe-vocab")
  private static let family = Set(vocab?.en_family_words ?? [])
  private static let words = family.union(vocab?.en_function_words ?? [])
  private static let cjk = Set(vocab?.cjk_safe_terms ?? [])
  private static let longest = cjk.map(\.count).max() ?? 1
  static func normalize(_ text: String) -> String {
    text.precomposedStringWithCompatibilityMapping
      .replacingOccurrences(of: "[’‘ʼ]", with: "'", options: .regularExpression)
      .trimmingCharacters(in: .whitespacesAndNewlines)
  }
  private static let dosage =
    #"\b(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\s]+)?(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|dozen|half|quarter|double|triple|single|couple|few|several|extra|an?|\d+(?:[./]\d+)?)(?:\s+(?:of|an?))*\s+(?:milligrams?|micrograms?|grams?|millilit(?:er|re)s?|lit(?:er|re)s?|teaspoons?|tablespoons?|international\s+units?|mg|mcg|ug|\u00b5g|\u03bcg|ml|cc|iu|units?|pills?|tablets?|capsules?|drops?|puffs?|doses?|shots?|vials?|ampoules?|suppositor(?:y|ies)|patches?)\b|\b\d+(?:[./]\d+)?\s*(?:mg|mcg|ug|\u00b5g|\u03bcg|g|ml|cc|iu|u)\b|(?:\d+|[零〇一二兩两三四五六七八九十百千萬万半幾几]+)\s*[個个隻只支枝盒樽瓶包袋次份]?\s*(?:粒|片|丸|毫升|毫克|微克|公克|克|單位|单位|支針|支针|針|针|劑|剂|滴|匙|勺|膠囊|胶囊|藥水|药水)|(?:\$|HK\$|US\$|¥|€|£)\s*\d|\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:dollars?|hkd|usd|rmb|cny|eur|gbp)\b"#
  private static let prohibition =
    #"唔好|咪|不要|別|别|不可|禁止|切勿|唔准|不准|(?<![A-Za-z])(?:do\s+not|don't|does\s+not|doesn't|did\s+not|didn't|must\s+not|mustn't|never|cannot|can't|will\s+not|won't|refuse|stop|avoid|prohibit|forbid)(?![A-Za-z])"#
  private static let directive =
    #"必須|必须|一定要|危險|危险|小心|立即|馬上|马上|立刻|(?<![A-Za-z])(?:must|immediately|urgent|warning|caution|danger|right\s+now|asap)(?![A-Za-z])"#
  private static let question =
    #"係咪|系咪|有冇|有沒有|有没有|([\u3400-\u9fff]{1,2})(?:唔|不)\1|未[呀啊呢啦]?(?=$|[?？!！。，,、\s])|唔該|唔该|唔好意思"#
  private static func matches(_ text: String, _ pattern: String) -> Bool {
    text.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
  }
  private static func tokens(_ text: String, _ pattern: String) -> [String] {
    let rx = try! NSRegularExpression(pattern: pattern)
    return rx.matches(in: text, range: NSRange(text.startIndex..., in: text)).compactMap {
      Range($0.range, in: text).map { String(text[$0]) }
    }
  }
  public static func isHighStakes(_ text: String) -> Bool {
    let n = normalize(text)
    guard let danger else { return true }
    return danger.firstMatch(in: n, range: NSRange(n.startIndex..., in: n)) != nil
      || matches(n, dosage)
  }
  static func offlineTags(_ text: String) -> [String] {
    let n = normalize(text)
    let clean = n.replacingOccurrences(of: question, with: "", options: .regularExpression)
    return matches(clean, #"唔|冇|咪|不是|不|別|别|没|沒|無|无|未|\b(?:no|not|never|cannot|without)\b|n't\b"#)
      ? ["[HEADSHAKE_NEG]"] : []
  }
  private static func everyday(_ n: String) -> Bool {
    guard !matches(n, #"[^\sA-Za-z'\u3400-\u9fff,.!?;:\-()、。，！？；：（）]"#) else { return false }
    let latin = tokens(n.lowercased(), #"[a-z]+(?:'[a-z]+)?"#)
    guard latin.allSatisfy(words.contains) else { return false }
    var content = latin.contains(where: family.contains)
    for run in tokens(n, #"[\u3400-\u9fff]+"#) {
      var rest = run[...]
      while !rest.isEmpty {
        guard
          let size = stride(from: min(longest, rest.count), through: 1, by: -1)
            .first(where: { cjk.contains(String(rest.prefix($0))) })
        else { return false }
        rest = rest.dropFirst(size)
        content = true
      }
    }
    return content
  }
  public static func evaluateNeuralSlgEligibility(
    text: String, signLanguage: SignLanguage,
    nmmTags: [String] = [], supportedLanguages: [String] = ["hksl", "csl", "asl"],
    maxChars: Int = 240, maxTokens: Int = 47, forceHighStakes: Bool = false
  ) -> SafetyEligibility {
    let n = normalize(text)
    let clean = n.replacingOccurrences(of: question, with: "", options: .regularExpression)
    let blocked =
      forceHighStakes || isHighStakes(n) || nmmTags.contains(where: isHighStakes)
      || nmmTags.contains("[HEADSHAKE_NEG]") || matches(clean, prohibition) || matches(n, directive)
    if blocked {
      return .init(
        eligible: false, isEverydaySafe: false, isHighStakes: true, status: "blocked_high_stakes",
        reason: "Safety guardrail. Use the written caption.")
    }
    let safe = everyday(n)
    func result(_ status: String, _ reason: String) -> SafetyEligibility {
      .init(
        eligible: status == "ok", isEverydaySafe: safe, isHighStakes: false, status: status,
        reason: reason)
    }
    guard !n.isEmpty else { return result("caption_only", "Empty caption.") }
    guard signLanguage.supportsNeural,
      supportedLanguages.map({ normalize($0).lowercased() }).contains(signLanguage.rawValue)
    else {
      return result("unsupported_language", "Neural preview is unavailable for this sign language.")
    }
    let han = tokens(n, #"[\u3400-\u9fff]"#).count
    let latin = tokens(n, #"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?"#)
    let estimate =
      nmmTags.count * 5 + (3 * han + 1) / 2 + latin.reduce(0) { $0 + ($1.count + 5) / 6 }
    guard n.utf16.count <= maxChars, estimate <= maxTokens else {
      return result("input_too_long", "Caption exceeds the neural preview limit.")
    }
    return safe
      ? result("ok", "")
      : result("caption_only", "Preview requires verified everyday family vocabulary.")
  }
  public static func evaluateSourceAndCaptionEligibility(
    text: String, caption: String, llmSuggestion: String? = nil,
    planIsHighStakes: Bool = false, stickyBlocked: Bool = false, signLanguage: SignLanguage,
    nmmTags: [String] = [], supportedSignLanguages: [String] = ["hksl", "csl", "asl"],
    maxTextTokens: Int = 47
  ) -> SafetyEligibility {
    let blocked = planIsHighStakes || stickyBlocked || llmSuggestion.map(isHighStakes) == true
    func check(_ s: String) -> SafetyEligibility {
      evaluateNeuralSlgEligibility(
        text: s, signLanguage: signLanguage, nmmTags: nmmTags,
        supportedLanguages: supportedSignLanguages, maxTokens: maxTextTokens,
        forceHighStakes: blocked)
    }
    let a = check(text)
    let b = check(caption)
    var combined = b.isHighStakes || a.eligible ? b : a
    combined.isEverydaySafe = a.isEverydaySafe && b.isEverydaySafe
    return combined
  }
  public static func selectPlaybackTier(
    isHighStakes: Bool, planResolved: Bool, eligibility: SafetyEligibility,
    personalClip: CanonicalClip?, neuralClip: CanonicalClip?, composedPreview: CanonicalClip?
  ) -> PlaybackTier {
    if isHighStakes || eligibility.isHighStakes { return .blockedHighStakes }
    if !planResolved { return .verifying }
    if !eligibility.isEverydaySafe { return .captionOnly }
    if personalClip?.frames.isEmpty == false { return .personalClip }
    if eligibility.eligible && neuralClip?.frames.isEmpty == false { return .neuralBiLM }
    return composedPreview?.frames.isEmpty == false ? .composedPreview : .captionOnly
  }
}
