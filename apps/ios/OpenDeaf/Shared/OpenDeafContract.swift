import CoreGraphics
import Foundation

public enum SignLanguage: String, CaseIterable, Codable, Identifiable, Sendable {
    case hksl
    case csl
    case asl
    case family

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .hksl: return "HKSL 香港手語"
        case .csl: return "CSL 中國手語"
        case .asl: return "ASL"
        case .family: return "Family Home Signs"
        }
    }

    public var nativeBadge: String {
        switch self {
        case .hksl: return "HKSL"
        case .csl: return "CSL"
        case .asl: return "ASL"
        case .family: return "Family"
        }
    }

    public var supportsNeural: Bool {
        self != .family
    }
}

public enum SpokenLanguage: String, CaseIterable, Codable, Identifiable, Sendable {
    case yue
    case zh
    case en

    public static let defaultsKey = "OpenDeaf.spokenLanguage"

    public var id: String { rawValue }

    /// Primary locale identifier used by `AVSpeechSynthesizer` and as speech recognition fallback.
    public var localeIdentifier: String {
        switch self {
        case .yue: return "zh-HK"
        case .zh: return "zh-CN"
        case .en: return "en-US"
        }
    }

    /// Preferred speech recognition locale identifiers in priority order (Apple `SFSpeechRecognizer`).
    public var preferredSpeechLocaleIdentifiers: [String] {
        switch self {
        case .yue: return ["yue-HK", "zh-HK"]
        case .zh: return ["zh-CN"]
        case .en: return ["en-US"]
        }
    }

    /// Short BCP-47 locale tag shown clearly in Settings.
    public var localeTag: String {
        switch self {
        case .yue: return "yue-HK"
        case .zh: return "zh-CN"
        case .en: return "en-US"
        }
    }

    public var displayName: String {
        switch self {
        case .yue: return "粵語 (香港) · yue-HK"
        case .zh: return "普通話 · zh-CN"
        case .en: return "English · en-US"
        }
    }
}

public enum SigningSessionMode: String, CaseIterable, Codable, Identifiable, Sendable {
    /// One-by-one protected playback: never interrupts active signing; queues incoming requests safely.
    case normal
    /// Seamless live conversation: continuous voice utterance chunking + rapid chained 3D signing queue.
    case continuous

    public static let defaultsKey = "OpenDeaf.sessionMode"

    public var id: String { rawValue }
}

public enum SignInputSource: String, Codable, Equatable, Sendable {
    case typed
    case voice
    case scan
    case quickPhrase
    case document
}

public struct SignQueueItem: Identifiable, Equatable, Sendable {
    public let id: UUID
    public let sessionID: UInt64
    public let sequence: Int
    public let text: String
    public let signLanguage: SignLanguage
    public let source: SignInputSource
    public let nmmTags: [String]

    public init(
        id: UUID = UUID(),
        sessionID: UInt64,
        sequence: Int,
        text: String,
        signLanguage: SignLanguage = .hksl,
        source: SignInputSource = .typed,
        nmmTags: [String] = []
    ) {
        self.id = id
        self.sessionID = sessionID
        self.sequence = sequence
        self.text = text
        self.signLanguage = signLanguage
        self.source = source
        self.nmmTags = nmmTags
    }
}

public enum WrittenScript: String, CaseIterable, Codable, Identifiable, Sendable {
    case zhHantHK = "zh-Hant-HK"
    case zhHans = "zh-Hans"
    case en = "en"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .zhHantHK: return "繁體粵文"
        case .zhHans: return "簡體中文"
        case .en: return "English"
        }
    }
}

public enum PlaybackTier: String, Equatable, Sendable {
    case personalClip
    case neuralBiLM
    case composedPreview
    case captionOnly
    case verifying
    case blockedHighStakes

    public var badgeTitle: String {
        switch self {
        case .personalClip: return "Personal recording"
        case .neuralBiLM: return "OpenDeaf Motion (3D)"
        case .composedPreview: return "Gloss preview (illustrative)"
        case .captionOnly: return "Caption only"
        case .verifying: return "Caption only · Verifying plan"
        case .blockedHighStakes: return "Caption only · Safety guardrail"
        }
    }

    public var isPlayable: Bool {
        switch self {
        case .personalClip, .neuralBiLM, .composedPreview:
            return true
        case .captionOnly, .verifying, .blockedHighStakes:
            return false
        }
    }
}

public enum PlaybackSpeed: Double, CaseIterable, Identifiable, Sendable {
    case slow = 0.7
    case calm = 0.85
    case normal = 1.0

    public static let defaultsKey = "OpenDeaf.playbackSpeed"

    public var id: Double { rawValue }

    public var label: String {
        switch self {
        case .slow: return "0.7×"
        case .calm: return "0.85×"
        case .normal: return "1.0×"
        }
    }
}

public enum AvatarRenderStyle: String, CaseIterable, Identifiable, Sendable {
    case realisticVRM
    case studio3D

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .realisticVRM: return "Human VRM"
        case .studio3D: return "Studio 3D"
        }
    }
}

public let arkitBlendshapeNames: [String] = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
]

public enum PoseOrigin: String, Codable, Sendable {
    case capture, generated, diagnostic, unknown
}

public enum MeasurementSupport: String, Codable, Sendable {
    case measured, derived, unknown

    var isSupported: Bool { self != .unknown }
}

/// Support describes the measurements at the named joints, independently of their numeric values.
public struct PoseMeasurementSupport: Codable, Equatable, Sendable {
    public var bodyJoints: [MeasurementSupport]
    public var leftHandJoints: [MeasurementSupport]
    public var rightHandJoints: [MeasurementSupport]
    public var head: MeasurementSupport
    public var arkitFace: [MeasurementSupport]
    public var geometricFace: [MeasurementSupport]
    public var depth: MeasurementSupport

    public init(
        bodyJoints: [MeasurementSupport] = [], leftHandJoints: [MeasurementSupport] = [],
        rightHandJoints: [MeasurementSupport] = [], head: MeasurementSupport = .unknown,
        arkitFace: [MeasurementSupport] = [], geometricFace: [MeasurementSupport] = [],
        depth: MeasurementSupport = .unknown
    ) {
        self.bodyJoints = bodyJoints
        self.leftHandJoints = leftHandJoints
        self.rightHandJoints = rightHandJoints
        self.head = head
        self.arkitFace = arkitFace
        self.geometricFace = geometricFace
        self.depth = depth
    }

    func derived() -> Self {
        func derived(_ channels: [MeasurementSupport]) -> [MeasurementSupport] {
            channels.map { $0.isSupported ? .derived : .unknown }
        }
        return .init(
            bodyJoints: derived(bodyJoints), leftHandJoints: derived(leftHandJoints),
            rightHandJoints: derived(rightHandJoints), head: head.isSupported ? .derived : .unknown,
            arkitFace: derived(arkitFace), geometricFace: derived(geometricFace),
            depth: depth.isSupported ? .derived : .unknown)
    }
}

public struct PoseFrame: Codable, Equatable, Sendable {
    public var features: [Float]
    public var hasLeftHand: Bool
    public var hasRightHand: Bool
    public var hasArkitFace: Bool
    public var measurementSupport: PoseMeasurementSupport?
    public var timestampSeconds: Double?

    private enum CodingKeys: String, CodingKey {
        case features, hasLeftHand, hasRightHand, hasArkitFace, measurementSupport, timestampSeconds
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        features = try c.decode([Float].self, forKey: .features)
        hasLeftHand = try c.decodeIfPresent(Bool.self, forKey: .hasLeftHand) ?? false
        hasRightHand = try c.decodeIfPresent(Bool.self, forKey: .hasRightHand) ?? false
        hasArkitFace = try c.decodeIfPresent(Bool.self, forKey: .hasArkitFace) ?? false
        measurementSupport = try c.decodeIfPresent(PoseMeasurementSupport.self, forKey: .measurementSupport)
        timestampSeconds = try c.decodeIfPresent(Double.self, forKey: .timestampSeconds)
    }

    public init(
        features: [Float],
        hasLeftHand: Bool = true,
        hasRightHand: Bool = true,
        hasArkitFace: Bool = false,
        measurementSupport: PoseMeasurementSupport? = nil,
        timestampSeconds: Double? = nil
    ) {
        self.features = features
        self.hasLeftHand = hasLeftHand
        self.hasRightHand = hasRightHand
        self.hasArkitFace = hasArkitFace
        self.measurementSupport = measurementSupport
        self.timestampSeconds = timestampSeconds
    }
}

public struct CanonicalClip: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var fps: Double
    public var signLanguage: String
    public var writtenScript: String
    public var leftPalmScale: Float
    public var rightPalmScale: Float
    public var frames: [PoseFrame]
    public var source: String
    public var durationSeconds: Double
    private var originMetadata: PoseOrigin?
    public var origin: PoseOrigin {
        get { originMetadata ?? .unknown }
        set { originMetadata = newValue }
    }

    private enum CodingKeys: String, CodingKey {
        case id, fps, signLanguage, writtenScript, leftPalmScale, rightPalmScale, frames, source, durationSeconds
        case originMetadata = "origin"
    }

    public init(
        id: String,
        fps: Double = 24.0,
        signLanguage: String,
        writtenScript: String,
        leftPalmScale: Float = 0.22,
        rightPalmScale: Float = 0.22,
        frames: [PoseFrame],
        source: String = "opendeaf-bilm",
        durationSeconds: Double? = nil,
        origin: PoseOrigin = .unknown
    ) {
        self.id = id
        self.fps = fps > 0 ? fps : 24.0
        self.signLanguage = signLanguage
        self.writtenScript = writtenScript
        self.leftPalmScale = leftPalmScale
        self.rightPalmScale = rightPalmScale
        self.frames = frames
        self.source = source
        self.durationSeconds = durationSeconds ?? (Double(frames.count) / max(1.0, self.fps))
        originMetadata = origin == .unknown ? nil : origin
    }
}

public struct PersonalPhrase: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var signLanguage: SignLanguage
    public var meaningYue: String
    public var meaningZh: String
    public var meaningEn: String
    public var glossHint: String
    public var isHighStakes: Bool
    public var clips: [CanonicalClip]
    public var createdAt: Date

    public init(
        id: String = UUID().uuidString,
        signLanguage: SignLanguage,
        meaningYue: String,
        meaningZh: String,
        meaningEn: String,
        glossHint: String,
        isHighStakes: Bool = false,
        clips: [CanonicalClip],
        createdAt: Date = Date()
    ) {
        self.id = id
        self.signLanguage = signLanguage
        self.meaningYue = meaningYue
        self.meaningZh = meaningZh
        self.meaningEn = meaningEn
        self.glossHint = glossHint
        self.isHighStakes = isHighStakes
        self.clips = clips
        self.createdAt = createdAt
    }

    public func label(for script: WrittenScript) -> String {
        switch script {
        case .zhHantHK:
            return meaningYue.isEmpty ? (meaningZh.isEmpty ? meaningEn : meaningZh) : meaningYue
        case .zhHans:
            return meaningZh.isEmpty ? (meaningYue.isEmpty ? meaningEn : meaningYue) : meaningZh
        case .en:
            return meaningEn.isEmpty ? (meaningYue.isEmpty ? meaningZh : meaningYue) : meaningEn
        }
    }
}

public struct SignPlanResult: Codable, Equatable, Sendable {
    public var caption: String
    public var llmSuggestion: String?
    public var signLanguage: String
    public var writtenScript: String
    public var glossSequence: [String]
    public var nmmTags: [String]
    public var matchedPhraseIds: [String]
    public var fingerspellingSpans: [String]
    public var isHighStakes: Bool
    public var backend: String

    public init(
        caption: String,
        llmSuggestion: String? = nil,
        signLanguage: String,
        writtenScript: String,
        glossSequence: [String] = [],
        nmmTags: [String] = [],
        matchedPhraseIds: [String] = [],
        fingerspellingSpans: [String] = [],
        isHighStakes: Bool = false,
        backend: String = "device"
    ) {
        self.caption = caption
        self.llmSuggestion = llmSuggestion
        self.signLanguage = signLanguage
        self.writtenScript = writtenScript
        self.glossSequence = glossSequence
        self.nmmTags = nmmTags
        self.matchedPhraseIds = matchedPhraseIds
        self.fingerspellingSpans = fingerspellingSpans
        self.isHighStakes = isHighStakes
        self.backend = backend
    }
}

public struct SafetyEligibility: Equatable, Sendable {
    public var eligible: Bool
    public var isEverydaySafe: Bool
    public var isHighStakes: Bool
    public var status: String
    public var reason: String

    public init(
        eligible: Bool,
        isEverydaySafe: Bool,
        isHighStakes: Bool,
        status: String,
        reason: String
    ) {
        self.eligible = eligible
        self.isEverydaySafe = isEverydaySafe
        self.isHighStakes = isHighStakes
        self.status = status
        self.reason = reason
    }
}

public struct BridgeHealthStatus: Equatable, Sendable {
    public var reachable: Bool
    public var neuralAvailable: Bool
    public var neuralBackend: String
    public var supportedSignLanguages: [String]
    public var maxTextTokens: Int
    public var maxSltFrames: Int
    public var latencyMs: Int?
    public var errorMessage: String?

    public init(
        reachable: Bool = false,
        neuralAvailable: Bool = false,
        neuralBackend: String = "unconfigured",
        supportedSignLanguages: [String] = ["hksl", "csl", "asl"],
        maxTextTokens: Int = 47,
        maxSltFrames: Int = 600,
        latencyMs: Int? = nil,
        errorMessage: String? = nil
    ) {
        self.reachable = reachable
        self.neuralAvailable = neuralAvailable
        self.neuralBackend = neuralBackend
        self.supportedSignLanguages = supportedSignLanguages
        self.maxTextTokens = maxTextTokens
        self.maxSltFrames = maxSltFrames
        self.latencyMs = latencyMs
        self.errorMessage = errorMessage
    }
}

public struct ChatMessage: Identifiable, Equatable, Sendable {
    public var id: UUID
    public var senderLabel: String
    public var isAI: Bool
    public var isDad: Bool
    public var text: String
    public var timestamp: Date
    public var isHighStakes: Bool

    public init(
        id: UUID = UUID(),
        senderLabel: String,
        isAI: Bool = false,
        isDad: Bool = false,
        text: String,
        timestamp: Date = Date(),
        isHighStakes: Bool = false
    ) {
        self.id = id
        self.senderLabel = senderLabel
        self.isAI = isAI
        self.isDad = isDad
        self.text = text
        self.timestamp = timestamp
        self.isHighStakes = isHighStakes
    }
}

public struct PendingSltReview: Equatable, Sendable {
    public var text: String
    public var confidence: Double
    public var status: String
    public var isHighStakes: Bool
    public var capturedClip: CanonicalClip
    public var isConfirmed: Bool

    public init(
        text: String,
        confidence: Double,
        status: String,
        isHighStakes: Bool,
        capturedClip: CanonicalClip,
        isConfirmed: Bool = false
    ) {
        self.text = text
        self.confidence = confidence
        self.status = status
        self.isHighStakes = isHighStakes
        self.capturedClip = capturedClip
        self.isConfirmed = isConfirmed
    }
}

public enum AppTab: String, CaseIterable, Identifiable, Sendable {
    case signStage
    case cameraSigner
    case studio
    case settings

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .signStage: return "Sign"
        case .cameraSigner: return "Camera"
        case .studio: return "Studio"
        case .settings: return "Connect"
        }
    }

    public var systemImage: String {
        switch self {
        case .signStage: return "hand.wave.fill"
        case .cameraSigner: return "video.fill"
        case .studio: return "square.grid.2x2.fill"
        case .settings: return "antenna.radiowaves.left.and.right"
        }
    }
}

public struct SkeletonOverlayPoint: Equatable, Sendable {
    public var x: CGFloat
    public var y: CGFloat
    public var confidence: Float

    public init(x: CGFloat, y: CGFloat, confidence: Float) {
        self.x = x
        self.y = y
        self.confidence = confidence
    }
}

public struct LivePoseOverlay: Equatable, Sendable {
    public var bodyPoints: [SkeletonOverlayPoint]
    public var leftHandPoints: [SkeletonOverlayPoint]
    public var rightHandPoints: [SkeletonOverlayPoint]
    public var frameCount: Int
    public var handConfidence: Float

    public init(
        bodyPoints: [SkeletonOverlayPoint] = [],
        leftHandPoints: [SkeletonOverlayPoint] = [],
        rightHandPoints: [SkeletonOverlayPoint] = [],
        frameCount: Int = 0,
        handConfidence: Float = 0
    ) {
        self.bodyPoints = bodyPoints
        self.leftHandPoints = leftHandPoints
        self.rightHandPoints = rightHandPoints
        self.frameCount = frameCount
        self.handConfidence = handConfidence
    }
}
