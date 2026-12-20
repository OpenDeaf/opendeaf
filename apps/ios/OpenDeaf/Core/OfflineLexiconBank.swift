import Foundation

// MARK: - Swift-Native Memory-Mapped 4,235-Sign HKSL Latent Lexicon Bank

/// Zero-dependency Swift reader for `lexicon/hksl_lexicon_v3.json` + `lexicon/hksl_lexicon_v3.bin`
/// (3,500 canonical HKSL keys -> 3,183 deduplicated real standardized 112D MotionVAE latent clips,
/// Float16 memory-mapped with ~0 MB heap overhead).
public final class OfflineLexiconBank: @unchecked Sendable {
  public struct ClipMeta: Decodable, Sendable {
    public let offsetFrames: Int
    public let numFrames: Int
    public let sourceDataset: String

    private enum CodingKeys: String, CodingKey {
      case offsetFrames = "offset_frames"
      case numFrames = "num_frames"
      case sourceDataset = "source_dataset"
    }
  }

  private struct IndexPayload: Decodable {
    let schema: String
    let latentDim: Int
    let dtype: String
    let totalFrames: Int
    let numClips: Int
    let numEntries: Int
    let binFile: String
    let binSha256: String
    let entries: [String: String]
    let clips: [String: ClipMeta]
    let aliases: [String: [String]]
    let multiExpansions: [String: [String]]
    let skipParticles: String
    let timeKeys: [String]
    let negationKeys: [String]
    let whKeys: [String]

    private enum CodingKeys: String, CodingKey {
      case schema
      case latentDim = "latent_dim"
      case dtype
      case totalFrames = "total_frames"
      case numClips = "num_clips"
      case numEntries = "num_entries"
      case binFile = "bin_file"
      case binSha256 = "bin_sha256"
      case entries
      case clips
      case aliases
      case multiExpansions = "multi_expansions"
      case skipParticles = "skip_particles"
      case timeKeys = "time_keys"
      case negationKeys = "negation_keys"
      case whKeys = "wh_keys"
    }
  }

  public struct MatchedSignUnit: Equatable, Sendable {
    public let surface: String
    public let matchedKey: String
    public let clipID: String
    public let sourceDataset: String
    public let clauseIndex: Int
  }

  public struct StitchedLatentPlan: Sendable {
    /// Flattened standardized latent sequence `[totalFrames * latentDim]` ready for CoreML `MotionVAEDecode`.
    public let latents: [Float]
    public let totalFrames: Int
    public let latentDim: Int
    public let matchedUnits: [MatchedSignUnit]
    public let unmatchedTokens: [String]
    public let clauseCount: Int

    public var coverageRatio: Double {
      let total = matchedUnits.count + unmatchedTokens.count
      guard total > 0 else { return 0 }
      return Double(matchedUnits.count) / Double(total)
    }
  }

  public let latentDim: Int
  public let entryCount: Int
  public let clipCount: Int

  private let entries: [String: String]
  private let clips: [String: ClipMeta]
  private let aliases: [String: [String]]
  private let multiExpansions: [String: [String]]
  private let skipParticles: Set<Character>
  private let timeKeys: Set<String>
  private let negationKeys: Set<String>
  private let whKeys: Set<String>
  private let maxKeyLength: Int
  private let binData: Data

  private static let falseNegationIdioms: [String] = [
    "不斷進步", "不斷", "無問題", "唔該晒", "不妨", "不知不覺", "無可厚非", "不約而同", "不計其數",
  ]

  public init(directoryURL: URL) throws {
    let jsonURL = directoryURL.appendingPathComponent("hksl_lexicon_v3.json")
    let rawJSON = try Data(contentsOf: jsonURL, options: .mappedIfSafe)
    let index = try JSONDecoder().decode(IndexPayload.self, from: rawJSON)

    let binURL = directoryURL.appendingPathComponent(index.binFile)
    let mapped = try Data(contentsOf: binURL, options: [.mappedIfSafe])
    let expectedBytes = index.totalFrames * index.latentDim * MemoryLayout<UInt16>.size
    guard mapped.count >= expectedBytes else {
      throw NSError(
        domain: "OpenDeaf.OfflineLexiconBank",
        code: 1,
        userInfo: [
          NSLocalizedDescriptionKey:
            "hksl_lexicon_v3.bin truncated (\(mapped.count) < \(expectedBytes) bytes)"
        ]
      )
    }

    self.latentDim = index.latentDim
    self.entryCount = index.numEntries
    self.clipCount = index.numClips
    self.entries = index.entries
    self.clips = index.clips
    self.aliases = index.aliases
    self.multiExpansions = index.multiExpansions
    self.skipParticles = Set(index.skipParticles)
    self.timeKeys = Set(index.timeKeys)
    self.negationKeys = Set(index.negationKeys)
    self.whKeys = Set(index.whKeys)
    self.binData = mapped

    var maxLen = 1
    for k in index.entries.keys where k.count <= 8 { maxLen = max(maxLen, k.count) }
    for k in index.aliases.keys where k.count <= 8 { maxLen = max(maxLen, k.count) }
    for k in index.multiExpansions.keys where k.count <= 8 { maxLen = max(maxLen, k.count) }
    self.maxKeyLength = min(8, maxLen)
  }

  /// Convenience loader scanning `<bundleURL>/lexicon/` for `hksl_lexicon_v3.json`.
  public static func loadIfPresent(fromBundleAt bundleURL: URL) -> OfflineLexiconBank? {
    try? openIfPresent(fromBundleAt: bundleURL)
  }

  /// An absent bank allows the CFM fallback. A malformed installed bank must surface an error.
  static func openIfPresent(fromBundleAt bundleURL: URL) throws -> OfflineLexiconBank? {
    let lexDir = bundleURL.appendingPathComponent("lexicon", isDirectory: true)
    let jsonURL = lexDir.appendingPathComponent("hksl_lexicon_v3.json")
    guard FileManager.default.fileExists(atPath: jsonURL.path) else { return nil }
    return try OfflineLexiconBank(directoryURL: lexDir)
  }

  /// Resolves a single surface token to one or more canonical `(matchedKey, clipID)` entries.
  private func resolveSurface(_ token: String) -> [(key: String, clipID: String)]? {
    if let cid = entries[token], clips[cid] != nil {
      return [(token, cid)]
    }
    if let lower = Optional(token.lowercased()), lower != token,
       let cid = entries[lower], clips[cid] != nil
    {
      return [(lower, cid)]
    }
    if let multi = multiExpansions[token] {
      var resolved: [(String, String)] = []
      for part in multi {
        if let cid = entries[part], clips[cid] != nil {
          resolved.append((part, cid))
        } else if let alts = aliases[part] {
          for alt in alts {
            if let cid = entries[alt], clips[cid] != nil {
              resolved.append((alt, cid))
              break
            }
          }
        }
      }
      if !resolved.isEmpty { return resolved }
    }
    if let alts = aliases[token] {
      for alt in alts {
        if let cid = entries[alt], clips[cid] != nil {
          return [(alt, cid)]
        }
      }
    }
    return nil
  }

  /// Splits text into clauses, segments Cantonese into real HKSL bank signs using longest-match,
  /// and applies authentic HKSL clause ordering (Time-First -> Content -> Clause-Final Negation -> WH).
  public func compileClauses(
    text: String,
    status6: ClauseStatus6
  ) -> (units: [MatchedSignUnit], unmatched: [String], clauseCount: Int) {
    let rawClauses = splitClauses(text)
    var allUnits: [MatchedSignUnit] = []
    var unmatched: [String] = []

    for (clauseIdx, clause) in rawClauses.enumerated() {
      let hasFalseNegIdiom = Self.falseNegationIdioms.contains { clause.contains($0) }
      let chars = Array(clause)
      var i = 0
      var clauseUnits: [MatchedSignUnit] = []

      while i < chars.count {
        let ch = chars[i]
        if ch.isWhitespace || ch.isPunctuation || ch.isSymbol {
          i += 1
          continue
        }

        // Latin / ASCII word or multi-digit token handling
        if ch.isASCII && ch.isLetter {
          var j = i
          while j < chars.count && chars[j].isASCII && (chars[j].isLetter || chars[j] == "'") {
            j += 1
          }
          let word = String(chars[i..<j])
          if let hits = resolveSurface(word) {
            for hit in hits {
              clauseUnits.append(
                MatchedSignUnit(
                  surface: word,
                  matchedKey: hit.key,
                  clipID: hit.clipID,
                  sourceDataset: clips[hit.clipID]?.sourceDataset ?? "",
                  clauseIndex: clauseIdx
                )
              )
            }
          } else {
            unmatched.append(word)
          }
          i = j
          continue
        }

        // Longest-match greedy CJK / Cantonese lookup (maxKeyLength down to 1)
        let upper = min(maxKeyLength, chars.count - i)
        var matched = false
        for len in stride(from: upper, through: 1, by: -1) {
          let sub = String(chars[i..<(i + len)])
          if let hits = resolveSurface(sub) {
            for hit in hits {
              clauseUnits.append(
                MatchedSignUnit(
                  surface: sub,
                  matchedKey: hit.key,
                  clipID: hit.clipID,
                  sourceDataset: clips[hit.clipID]?.sourceDataset ?? "",
                  clauseIndex: clauseIdx
                )
              )
            }
            i += len
            matched = true
            break
          }
        }
        if matched { continue }

        // Skip Cantonese non-manual particles cleanly when unmatched
        if skipParticles.contains(ch) {
          i += 1
          continue
        }

        unmatched.append(String(ch))
        i += 1
      }

      // Authentic HKSL clause ordering: Time -> Content -> Clause-Final Negation -> Clause-Final WH.
      // Guard false-negation idioms so `"不斷"` is never moved to clause-final negation.
      var timeBucket: [MatchedSignUnit] = []
      var contentBucket: [MatchedSignUnit] = []
      var negBucket: [MatchedSignUnit] = []
      var whBucket: [MatchedSignUnit] = []

      for unit in clauseUnits {
        if timeKeys.contains(unit.matchedKey) {
          timeBucket.append(unit)
        } else if whKeys.contains(unit.matchedKey) {
          whBucket.append(unit)
        } else if !hasFalseNegIdiom && negationKeys.contains(unit.matchedKey) {
          negBucket.append(unit)
        } else {
          contentBucket.append(unit)
        }
      }

      // If planner identified a clear negative/prohibited/not-yet/not-required clause (single-clause)
      // and no explicit negation sign was emitted yet, append the canonical clause-final HKSL operator.
      if rawClauses.count == 1 && negBucket.isEmpty && !hasFalseNegIdiom {
        let operatorKey: String?
        switch status6 {
        case .notYet: operatorKey = "尚未"
        case .negated: operatorKey = "沒有"
        case .prohibited: operatorKey = "不可以"
        case .notRequired: operatorKey = "不需要"
        case .asserted, .unspecified: operatorKey = nil
        }
        if let opKey = operatorKey, let hits = resolveSurface(opKey), let first = hits.first {
          negBucket.append(
            MatchedSignUnit(
              surface: opKey,
              matchedKey: first.key,
              clipID: first.clipID,
              sourceDataset: clips[first.clipID]?.sourceDataset ?? "",
              clauseIndex: clauseIdx
            )
          )
        }
      }

      allUnits.append(contentsOf: timeBucket)
      allUnits.append(contentsOf: contentBucket)
      allUnits.append(contentsOf: negBucket)
      allUnits.append(contentsOf: whBucket)
    }

    return (allUnits, unmatched, max(1, rawClauses.count))
  }

  /// Reads raw standardized `[numFrames, latentDim]` Float32 latents for one `clipID` from memory-mapped Float16 bin.
  public func loadClipLatents(clipID: String) -> (frames: Int, values: [Float])? {
    guard let meta = clips[clipID], meta.numFrames > 0 else { return nil }
    let count = meta.numFrames * latentDim
    let byteOffset = meta.offsetFrames * latentDim * MemoryLayout<UInt16>.size
    let byteCount = count * MemoryLayout<UInt16>.size
    guard byteOffset >= 0, byteOffset + byteCount <= binData.count else { return nil }

    var out = [Float](repeating: 0, count: count)
    binData.withUnsafeBytes { raw in
      for idx in 0..<count {
        let bits = UInt16(
          littleEndian: raw.loadUnaligned(fromByteOffset: byteOffset + idx * 2, as: UInt16.self)
        )
        let f = Float(Float16(bitPattern: bits))
        out[idx] = f.isFinite ? f : 0
      }
    }
    return (meta.numFrames, out)
  }

  /// Trims dead static rest lead-in and lap-drop tail-out while keeping calm, clear HKSL pacing
  /// (`minFrames = 40`, `maxFrames = 56`, i.e., `1.33s–1.87s` per sign on multi-word clauses).
  private func trimCalmCitationLatent(
    frames: Int,
    values: [Float],
    minFrames: Int,
    maxFrames: Int
  ) -> (frames: Int, values: [Float]) {
    guard frames > minFrames else { return (frames, values) }

    // Frame-to-frame L2 latent motion speed
    var speed = [Float](repeating: 0, count: frames)
    var maxSpeed: Float = 0
    for f in 1..<frames {
      let a = (f - 1) * latentDim
      let b = f * latentDim
      var sumSq: Float = 0
      for d in 0..<latentDim {
        let diff = values[b + d] - values[a + d]
        sumSq += diff * diff
      }
      let s = sqrt(sumSq)
      speed[f] = s
      if s > maxSpeed { maxSpeed = s }
    }

    var start = 0
    var end = frames
    if maxSpeed > 1e-4 {
      let thresh = maxSpeed * 0.14
      var firstActive = 0
      while firstActive < frames && speed[firstActive] < thresh { firstActive += 1 }
      var lastActive = frames - 1
      while lastActive > firstActive && speed[lastActive] < thresh { lastActive -= 1 }

      // Keep generous 4-frame preparation & 4-frame release margins so signs look natural, never chopped
      start = max(0, firstActive - 4)
      end = min(frames, lastActive + 5)
    }

    var len = end - start
    if len < minFrames {
      let pad = minFrames - len
      let padLeft = pad / 2
      start = max(0, start - padLeft)
      end = min(frames, start + minFrames)
      start = max(0, end - minFrames)
      len = end - start
    } else if len > maxFrames {
      // Center-crop around peak motion window (never speed-up or distort)
      let extra = len - maxFrames
      start += extra / 2
      end = start + maxFrames
      len = maxFrames
    }

    let slice = Array(values[(start * latentDim)..<(end * latentDim)])
    return (len, slice)
  }

  /// Compiles a Cantonese utterance into a calm, continuously stitched 112D standardized latent timeline
  /// ready for zero-truncation CoreML `MotionVAEDecode`.
  ///
  /// Pacing:
  /// - Single-word query: full citation clip (up to `72` frames = `2.4s`)
  /// - Multi-word sentence: calm `40–56` frames (`1.33s–1.87s`) per sign + `10`-frame (`0.33s`)
  ///   minimum-jerk transitions within a clause + `14`-frame (`0.47s`) breath pauses between clauses.
  public func stitchUtteranceLatents(
    text: String,
    status6: ClauseStatus6,
    maxTotalFrames: Int = 600
  ) -> StitchedLatentPlan? {
    let compiled = compileClauses(text: text, status6: status6)
    guard !compiled.units.isEmpty else { return nil }

    let isSingleWord = compiled.units.count == 1
    var segments: [(unit: MatchedSignUnit, frames: Int, values: [Float])] = []
    segments.reserveCapacity(compiled.units.count)

    for unit in compiled.units {
      guard let raw = loadClipLatents(clipID: unit.clipID) else { continue }
      let trimmed: (frames: Int, values: [Float])
      if isSingleWord {
        if raw.frames > 72 {
          trimmed = trimCalmCitationLatent(
            frames: raw.frames, values: raw.values, minFrames: 45, maxFrames: 72
          )
        } else {
          trimmed = raw
        }
      } else {
        trimmed = trimCalmCitationLatent(
          frames: raw.frames, values: raw.values, minFrames: 40, maxFrames: 56
        )
      }
      segments.append((unit, trimmed.frames, trimmed.values))
    }
    guard !segments.isEmpty else { return nil }

    var stitched: [Float] = []
    var totalFrames = 0
    var keptUnits: [MatchedSignUnit] = []

    // Gentle 4-frame opening settle hold so the first sign eases in calmly
    let leadHold = 4
    let firstFrame = Array(segments[0].values[0..<latentDim])
    for _ in 0..<leadHold {
      stitched.append(contentsOf: firstFrame)
    }
    totalFrames += leadHold

    for (idx, seg) in segments.enumerated() {
      let bridgeFrames: Int
      if idx == 0 {
        bridgeFrames = 0
      } else {
        let sameClause = seg.unit.clauseIndex == segments[idx - 1].unit.clauseIndex
        bridgeFrames = sameClause ? 10 : 14
      }

      if idx > 0 && totalFrames + bridgeFrames + seg.frames > maxTotalFrames {
        break
      }

      if bridgeFrames > 0 {
        let prevSeg = segments[idx - 1]
        let prevBase = (prevSeg.frames - 1) * latentDim
        for b in 1...bridgeFrames {
          let u = Float(b) / Float(bridgeFrames + 1)
          // Minimum-jerk quintic smoothstep: zero velocity & zero acceleration at both ends
          let s = u * u * u * (10 + u * (-15 + 6 * u))
          let oneMinus = 1 - s
          for d in 0..<latentDim {
            stitched.append(prevSeg.values[prevBase + d] * oneMinus + seg.values[d] * s)
          }
        }
        totalFrames += bridgeFrames
      }

      stitched.append(contentsOf: seg.values)
      totalFrames += seg.frames
      keptUnits.append(seg.unit)
    }

    // Gentle 5-frame ending hold so the final sign lands cleanly
    let tailHold = min(5, max(0, maxTotalFrames - totalFrames))
    if tailHold > 0 && totalFrames > 0 {
      let lastBase = (totalFrames - 1) * latentDim
      let lastFrame = Array(stitched[lastBase..<(lastBase + latentDim)])
      for _ in 0..<tailHold {
        stitched.append(contentsOf: lastFrame)
      }
      totalFrames += tailHold
    }

    return StitchedLatentPlan(
      latents: stitched,
      totalFrames: totalFrames,
      latentDim: latentDim,
      matchedUnits: keptUnits,
      unmatchedTokens: compiled.unmatched,
      clauseCount: compiled.clauseCount
    )
  }

  private func splitClauses(_ text: String) -> [String] {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return [] }
    let delimiters = CharacterSet(charactersIn: "。！？!?，,、；;\n")
    var out: [String] = []
    var current = ""
    for scalar in trimmed.unicodeScalars {
      if delimiters.contains(scalar) {
        let piece = current.trimmingCharacters(in: .whitespacesAndNewlines)
        if !piece.isEmpty { out.append(piece) }
        current = ""
      } else {
        current.unicodeScalars.append(scalar)
      }
    }
    let tail = current.trimmingCharacters(in: .whitespacesAndNewlines)
    if !tail.isEmpty { out.append(tail) }
    return out.isEmpty ? [trimmed] : out
  }
}
