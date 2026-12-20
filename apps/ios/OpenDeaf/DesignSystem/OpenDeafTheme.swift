import SwiftUI
import UIKit

// MARK: - Hex Color

extension Color {
    /// Creates a color from a 24-bit RGB hex literal, e.g. `Color(hex: 0x64E3D0)`.
    public init(hex: UInt32, opacity: Double = 1) {
        self.init(
            .sRGB,
            red: Double((hex >> 16) & 0xFF) / 255,
            green: Double((hex >> 8) & 0xFF) / 255,
            blue: Double(hex & 0xFF) / 255,
            opacity: opacity
        )
    }
}

// MARK: - Theme Tokens

/// OpenDeaf visual language.
/// - **Obsidian Studio** (default): deep spatial dark canvas, glass cards, hairline strokes.
/// - **Daylight High-Contrast**: bright canvas, white cards, charcoal ink — for sunlit kitchens and low vision.
public struct OpenDeafTheme: Equatable, Sendable {
    public let isLight: Bool

    // Surfaces
    public let canvas: Color
    public let canvasDeep: Color
    public let card: Color
    public let cardRaised: Color
    public let stroke: Color
    public let strokeStrong: Color

    // Ink
    public let textPrimary: Color
    public let textSecondary: Color
    public let textTertiary: Color
    public let inverseText: Color

    // Semantic accents (fills, glows, dots)
    public let neural: Color
    public let personal: Color
    public let amber: Color
    public let crimson: Color
    public let slate: Color

    // Semantic ink (accessible text on cards)
    public let neuralInk: Color
    public let personalInk: Color
    public let amberInk: Color
    public let crimsonInk: Color

    public let shadow: Color

    public init(isLight: Bool) {
        self.isLight = isLight
        neural = Color(hex: 0x64E3D0)
        personal = Color(hex: 0x34D399)
        amber = Color(hex: 0xF59E0B)
        crimson = Color(hex: 0xF43F5E)
        if isLight {
            canvas = Color(hex: 0xF7F6F3)
            canvasDeep = Color(hex: 0xECEAE4)
            card = Color(hex: 0xFFFFFF)
            cardRaised = Color(hex: 0xF3F2EE)
            stroke = Color(hex: 0xE2E0D9)
            strokeStrong = Color(hex: 0xCBC8BF)
            textPrimary = Color(hex: 0x111318)
            textSecondary = Color(hex: 0x454C5C)
            textTertiary = Color(hex: 0x5C6574)
            inverseText = Color(hex: 0xFFFFFF)
            slate = Color(hex: 0x525B6E)
            neuralInk = Color(hex: 0x006E64)
            personalInk = Color(hex: 0x047653)
            amberInk = Color(hex: 0xB45309)
            crimsonInk = Color(hex: 0xBE123C)
            shadow = Color(hex: 0x111318, opacity: 0.06)
        } else {
            canvas = Color(hex: 0x0B1019)
            canvasDeep = Color(hex: 0x050609)
            card = Color(hex: 0x151E2B)
            cardRaised = Color(hex: 0x202C3C)
            stroke = Color(hex: 0x293649)
            strokeStrong = Color(hex: 0x31384B)
            textPrimary = Color(hex: 0xF5F7FB)
            textSecondary = Color(hex: 0xBBC5D4)
            textTertiary = Color(hex: 0x929DB2)
            inverseText = Color(hex: 0x0B1019)
            slate = Color(hex: 0x8B95A9)
            neuralInk = Color(hex: 0x5EEAD4)
            personalInk = Color(hex: 0x6EE7B7)
            amberInk = Color(hex: 0xFBBF24)
            crimsonInk = Color(hex: 0xFB7185)
            shadow = Color.black.opacity(0.42)
        }
    }

    public var actionFill: Color { isLight ? neuralInk : neural }
    public var stageGlow: Color { Color(hex: isLight ? 0xD4EBEE : 0x223951) }

    public static let obsidian = OpenDeafTheme(isLight: false)
    public static let daylight = OpenDeafTheme(isLight: true)

    /// Glow / fill accent for a playback tier.
    public func tierColor(_ tier: PlaybackTier) -> Color {
        switch tier {
        case .neuralBiLM: return neural
        case .personalClip: return personal
        case .composedPreview, .verifying: return amber
        case .captionOnly: return slate
        case .blockedHighStakes: return crimson
        }
    }

    /// Legible text color for a playback tier on top of cards.
    public func tierInk(_ tier: PlaybackTier) -> Color {
        switch tier {
        case .neuralBiLM: return neuralInk
        case .personalClip: return personalInk
        case .composedPreview, .verifying: return amberInk
        case .captionOnly: return textSecondary
        case .blockedHighStakes: return crimsonInk
        }
    }
}

// MARK: - Environment

private struct OpenDeafThemeKey: EnvironmentKey {
    static let defaultValue = OpenDeafTheme.obsidian
}

extension EnvironmentValues {
    public var odTheme: OpenDeafTheme {
        get { self[OpenDeafThemeKey.self] }
        set { self[OpenDeafThemeKey.self] = newValue }
    }
}

// MARK: - Layout & Type Tokens

public enum OpenDeafLayout {
    /// Bottom clearance for modal scroll views.
    public static let tabBarClearance: CGFloat = 32
    public static let contentMaxWidth: CGFloat = 760
    public static let cardRadius: CGFloat = 22
    public static let gutter: CGFloat = 14
}

public enum OpenDeafType {
    public static func display(_ size: CGFloat, weight: Font.Weight = .semibold) -> Font {
        .system(size: size, weight: weight, design: .default)
    }

    /// Teenage-Engineering-style instrument label: small, mono, tracked.
    public static let label = Font.system(size: 11, weight: .semibold, design: .monospaced)
    public static let mono = Font.system(size: 13, weight: .medium, design: .monospaced)
    public static let monoSmall = Font.system(size: 11, weight: .medium, design: .monospaced)
}

// MARK: - Tier Metadata

extension PlaybackTier {
    public var systemImage: String {
        switch self {
        case .neuralBiLM: return "sparkles"
        case .personalClip: return "person.crop.circle.badge.checkmark"
        case .composedPreview: return "square.stack.3d.up"
        case .captionOnly: return "captions.bubble"
        case .verifying: return "hourglass"
        case .blockedHighStakes: return "shield.lefthalf.filled"
        }
    }

    public var shortTitle: String {
        switch self {
        case .neuralBiLM: return "OpenDeaf Motion"
        case .personalClip: return "Dad's own sign"
        case .composedPreview: return "Gloss preview"
        case .captionOnly: return "Caption only"
        case .verifying: return "Verifying"
        case .blockedHighStakes: return "Safety guardrail"
        }
    }
}

// MARK: - Haptics

@MainActor
public enum OpenDeafHaptics {
    public static func impact(_ style: UIImpactFeedbackGenerator.FeedbackStyle = .light) {
        let generator = UIImpactFeedbackGenerator(style: style)
        generator.prepare()
        generator.impactOccurred()
    }

    public static func notification(_ type: UINotificationFeedbackGenerator.FeedbackType) {
        let generator = UINotificationFeedbackGenerator()
        generator.prepare()
        generator.notificationOccurred(type)
    }

    public static func selection() {
        let generator = UISelectionFeedbackGenerator()
        generator.prepare()
        generator.selectionChanged()
    }
}

private struct SettingsCard: ViewModifier {
    @Environment(\.odTheme) private var theme
    @Environment(\.displayScale) private var scale
    let cornerRadius: CGFloat
    let padding: CGFloat

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        content.padding(padding)
            .background(shape.fill(theme.card))
            .overlay(shape.strokeBorder(theme.stroke, lineWidth: 1 / scale))
    }
}

extension View {
    func settingsCard(cornerRadius: CGFloat = OpenDeafLayout.cardRadius, padding: CGFloat = 16) -> some View {
        modifier(SettingsCard(cornerRadius: cornerRadius, padding: padding))
    }
}

// MARK: - Glass Card

public struct GlassCardModifier: ViewModifier {
    @Environment(\.odTheme) private var theme
    var cornerRadius: CGFloat
    var padding: CGFloat
    var tint: Color?
    var raised: Bool

    public init(cornerRadius: CGFloat = OpenDeafLayout.cardRadius, padding: CGFloat = 16, tint: Color? = nil, raised: Bool = false) {
        self.cornerRadius = cornerRadius
        self.padding = padding
        self.tint = tint
        self.raised = raised
    }

    public func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        return content
            .padding(padding)
            .background {
                ZStack {
                    shape.fill(raised ? theme.cardRaised : theme.card)
                    if let tint {
                        shape.fill(tint.opacity(theme.isLight ? 0.06 : 0.08))
                    }
                    if !theme.isLight {
                        // Top specular sheen for a glass feel.
                        shape.fill(
                            LinearGradient(
                                colors: [Color.white.opacity(0.045), Color.clear],
                                startPoint: .top,
                                endPoint: .center
                            )
                        )
                    }
                }
            }
            .overlay {
                shape.strokeBorder(
                    tint.map { $0.opacity(theme.isLight ? 0.45 : 0.35) } ?? theme.stroke,
                    lineWidth: 1
                )
            }
            .shadow(color: theme.shadow, radius: theme.isLight ? 14 : 22, x: 0, y: theme.isLight ? 6 : 12)
    }
}

extension View {
    public func glassCard(cornerRadius: CGFloat = OpenDeafLayout.cardRadius, padding: CGFloat = 16, tint: Color? = nil, raised: Bool = false) -> some View {
        modifier(GlassCardModifier(cornerRadius: cornerRadius, padding: padding, tint: tint, raised: raised))
    }
}

// MARK: - Tactile Spring Button

public struct TactileSpringButtonStyle: ButtonStyle {
    var pressedScale: CGFloat
    var haptic: UIImpactFeedbackGenerator.FeedbackStyle?

    public init(pressedScale: CGFloat = 0.94, haptic: UIImpactFeedbackGenerator.FeedbackStyle? = .light) {
        self.pressedScale = pressedScale
        self.haptic = haptic
    }

    public func makeBody(configuration: Configuration) -> some View {
        TactileBody(configuration: configuration, pressedScale: pressedScale, haptic: haptic)
    }

    private struct TactileBody: View {
        let configuration: Configuration
        let pressedScale: CGFloat
        let haptic: UIImpactFeedbackGenerator.FeedbackStyle?
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            configuration.label
                .scaleEffect(configuration.isPressed ? pressedScale : 1)
                .brightness(configuration.isPressed ? -0.04 : 0)
                .opacity(isEnabled ? 1 : 0.42)
                .animation(.spring(response: 0.28, dampingFraction: 0.62), value: configuration.isPressed)
                .onChange(of: configuration.isPressed) { _, pressed in
                    if pressed, let haptic {
                        OpenDeafHaptics.impact(haptic)
                    }
                }
        }
    }
}

extension ButtonStyle where Self == TactileSpringButtonStyle {
    public static var tactile: TactileSpringButtonStyle { TactileSpringButtonStyle() }
}

// MARK: - Audio Waveform

/// Live microphone waveform. `.bars` renders a horizontal equalizer; `.ring` renders radial spokes
/// meant to sit around a circular mic button.
public struct AudioWaveformView: View {
    public enum Style: Sendable { case bars, ring }

    var level: CGFloat
    var active: Bool
    var tint: Color?
    var style: Style
    var barCount: Int

    @Environment(\.odTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(level: CGFloat, active: Bool, tint: Color? = nil, style: Style = .bars, barCount: Int = 28) {
        self.level = level
        self.active = active
        self.tint = tint
        self.style = style
        self.barCount = max(6, barCount)
    }

    public var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: !active || reduceMotion)) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            Canvas { context, size in
                switch style {
                case .bars: drawBars(in: &context, size: size, time: t)
                case .ring: drawRing(in: &context, size: size, time: t)
                }
            }
        }
        .accessibilityHidden(true)
    }

    private var clampedLevel: CGFloat { min(1, max(0, level)) }
    private var color: Color { tint ?? theme.neural }

    private func amplitude(index: Int, time: Double) -> CGFloat {
        guard active else { return 0.08 }
        let i = Double(index)
        let wave = sin(time * 7.2 + i * 0.55) * 0.5 + 0.5
        let shimmer = sin(time * 13.1 + i * 1.7) * 0.5 + 0.5
        let base = 0.12 + clampedLevel * 0.88
        return CGFloat(max(0.08, min(1, base * (0.35 + 0.45 * wave + 0.2 * shimmer))))
    }

    private func drawBars(in context: inout GraphicsContext, size: CGSize, time: Double) {
        let spacing: CGFloat = 3
        let barWidth = max(2, (size.width - spacing * CGFloat(barCount - 1)) / CGFloat(barCount))
        let mid = Double(barCount - 1) / 2
        for index in 0..<barCount {
            // Taper toward the edges for a refined silhouette.
            let taper = CGFloat(1 - pow(abs(Double(index) - mid) / max(1, mid), 2) * 0.55)
            let h = max(barWidth, size.height * amplitude(index: index, time: time) * taper)
            let x = CGFloat(index) * (barWidth + spacing)
            let rect = CGRect(x: x, y: (size.height - h) / 2, width: barWidth, height: h)
            let opacity = active ? 0.55 + 0.45 * Double(taper) : 0.3
            context.fill(Path(roundedRect: rect, cornerRadius: barWidth / 2), with: .color(color.opacity(opacity)))
        }
    }

    private func drawRing(in context: inout GraphicsContext, size: CGSize, time: Double) {
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        let radius = min(size.width, size.height) / 2
        let inner = radius * 0.72
        let maxLen = radius - inner
        for index in 0..<barCount {
            let angle = (Double(index) / Double(barCount)) * .pi * 2 - .pi / 2
            let len = max(1.5, maxLen * amplitude(index: index, time: time))
            let start = CGPoint(x: center.x + cos(angle) * inner, y: center.y + sin(angle) * inner)
            let end = CGPoint(x: center.x + cos(angle) * (inner + len), y: center.y + sin(angle) * (inner + len))
            var path = Path()
            path.move(to: start)
            path.addLine(to: end)
            context.stroke(
                path,
                with: .color(color.opacity(active ? 0.9 : 0.25)),
                style: StrokeStyle(lineWidth: 2.4, lineCap: .round)
            )
        }
    }
}

// MARK: - Pulse Status Dot

public struct PulseStatusDot: View {
    var color: Color
    var isActive: Bool
    var size: CGFloat

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(color: Color, isActive: Bool = true, size: CGFloat = 8) {
        self.color = color
        self.isActive = isActive
        self.size = size
    }

    public var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: !isActive || reduceMotion)) { timeline in
            let phase = timeline.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 1.6) / 1.6
            ZStack {
                if isActive && !reduceMotion {
                    Circle()
                        .fill(color.opacity(0.45 * (1 - phase)))
                        .frame(width: size, height: size)
                        .scaleEffect(1 + 1.6 * phase)
                }
                Circle()
                    .fill(color)
                    .frame(width: size, height: size)
                    .shadow(color: color.opacity(isActive ? 0.8 : 0), radius: 4)
            }
            .frame(width: size * 2.6, height: size * 2.6)
        }
        .accessibilityHidden(true)
    }
}

// MARK: - Tier Badge Pill

public struct TierBadgePill: View {
    var tier: PlaybackTier
    var compact: Bool
    @Environment(\.odTheme) private var theme

    public init(tier: PlaybackTier, compact: Bool = false) {
        self.tier = tier
        self.compact = compact
    }

    public var body: some View {
        let color = theme.tierColor(tier)
        HStack(spacing: 6) {
            Image(systemName: tier.systemImage)
                .font(.system(size: compact ? 10 : 11, weight: .bold))
            Text(compact ? tier.shortTitle : tier.badgeTitle)
                .font(.system(size: compact ? 11 : 12, weight: .semibold))
                .lineLimit(1)
        }
        .foregroundStyle(theme.tierInk(tier))
        .padding(.horizontal, compact ? 9 : 11)
        .padding(.vertical, compact ? 5 : 6)
        .background {
            Capsule().fill(.ultraThinMaterial)
            Capsule().fill(color.opacity(theme.isLight ? 0.12 : 0.16))
        }
        .overlay(Capsule().strokeBorder(color.opacity(0.45), lineWidth: 1))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(tier.badgeTitle)
    }
}

// MARK: - Emblem

/// Geometric OpenDeaf mark: an open ring (the unheard) cradling a signing dot (the hand).
public struct OpenDeafEmblem: View {
    var size: CGFloat
    @Environment(\.odTheme) private var theme

    public init(size: CGFloat = 28) {
        self.size = size
    }

    public var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.3, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: theme.isLight
                            ? [Color(hex: 0x0B1220), Color(hex: 0x1E293B)]
                            : [Color(hex: 0x172238), Color(hex: 0x0E1422)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
            RoundedRectangle(cornerRadius: size * 0.3, style: .continuous)
                .strokeBorder(theme.neural.opacity(0.35), lineWidth: 0.75)
            Circle()
                .trim(from: 0.08, to: 0.82)
                .stroke(
                    AngularGradient(colors: [theme.neural, theme.personal, theme.neural], center: .center),
                    style: StrokeStyle(lineWidth: size * 0.1, lineCap: .round)
                )
                .rotationEffect(.degrees(-30))
                .frame(width: size * 0.52, height: size * 0.52)
            Circle()
                .fill(theme.neural)
                .frame(width: size * 0.16, height: size * 0.16)
                .offset(x: size * 0.2, y: -size * 0.15)
                .shadow(color: theme.neural.opacity(0.8), radius: 3)
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}
