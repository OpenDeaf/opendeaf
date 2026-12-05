import Foundation

@MainActor public final class PersonalPhraseStore {
  public private(set) var phrases: [PersonalPhrase] = []
  public private(set) var errorMessage: String?
  private let url: URL
  private var writable = true

  public init(directory: URL? = nil) {
    let base =
      directory
      ?? URL.applicationSupportDirectory.appendingPathComponent("OpenDeaf", isDirectory: true)
    url = base.appendingPathComponent("phrases.json")
    do {
      try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
      if FileManager.default.fileExists(atPath: url.path) {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        phrases = try decoder.decode([PersonalPhrase].self, from: Data(contentsOf: url))
      } else {
        commit(Self.starters)
      }
    } catch {
      writable = false
      errorMessage = error.localizedDescription
    }
  }
  private static var starters: [PersonalPhrase] {
    let rows: [(String, String, String, String, CanonicalClip)] = [
      ("你好", "你好", "hello", "HELLO", StarterClips.hello),
      ("屋企食飯", "在家吃饭", "we eat dinner at home", "HOME EAT", StarterClips.eatDinner),
      ("飲水", "喝水", "drink water", "WATER DRINK", StarterClips.drinkWater),
      ("落樓接你", "下楼接你", "meet you downstairs", "DOWNSTAIRS MEET", StarterClips.downstairs),
      ("好", "好", "yes", "YES", StarterClips.yes),
    ]
    return rows.map {
      .init(
        id: $0.4.id, signLanguage: .hksl, meaningYue: $0.0, meaningZh: $0.1, meaningEn: $0.2,
        glossHint: $0.3, clips: [$0.4])
    }
  }
  static func key(_ s: String) -> String {
    SafetyGuardrail.normalize(s).lowercased().replacingOccurrences(
      of: #"[\s.!。！]+$"#, with: "", options: .regularExpression)
  }
  public static func textMatches(_ text: String, phrase: PersonalPhrase) -> Bool {
    let k = key(text)
    return !k.isEmpty
      && [phrase.meaningYue, phrase.meaningZh, phrase.meaningEn].contains { key($0) == k }
  }
  public func search(_ text: String, language: SignLanguage? = nil) -> [PersonalPhrase] {
    phrases.filter { p in
      (language == nil || language == p.signLanguage)
        && (text.isEmpty
          || [p.meaningYue, p.meaningZh, p.meaningEn, p.glossHint]
            .contains { $0.localizedCaseInsensitiveContains(text) })
    }
  }
  private func commit(_ rows: [PersonalPhrase]) {
    guard writable else { return }
    do {
      let encoder = JSONEncoder()
      encoder.keyEncodingStrategy = .convertToSnakeCase
      try encoder.encode(rows).write(to: url, options: [.atomic, .completeFileProtection])
      phrases = rows
      errorMessage = nil
    } catch { errorMessage = error.localizedDescription }
  }
  public func upsert(_ p: PersonalPhrase) {
    var rows = phrases
    if let i = rows.firstIndex(where: { $0.id == p.id }) { rows[i] = p } else { rows.append(p) }
    commit(rows)
  }
  public func append(_ clip: CanonicalClip, to phrase: PersonalPhrase) {
    guard var row = phrases.first(where: { $0.id == phrase.id }) else { return }
    row.clips.append(clip)
    upsert(row)
  }
  public func delete(_ phrase: PersonalPhrase) { commit(phrases.filter { $0.id != phrase.id }) }
}
