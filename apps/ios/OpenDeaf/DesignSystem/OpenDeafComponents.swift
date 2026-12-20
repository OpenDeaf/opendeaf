import SwiftUI

// MARK: - Section Label


public struct SectionLabel: View {
    var text: String
    var systemImage: String?
    var tint: Color?
    @Environment(\.odTheme) private var theme

    public init(_ text: String, systemImage: String? = nil, tint: Color? = nil) {
        self.text = text
        self.systemImage = systemImage
        self.tint = tint
    }

    public var body: some View {
        HStack(spacing: 5) {
            if let systemImage {
                Image(systemName: systemImage).font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(tint ?? theme.neuralInk)
            }
            Text(text)
                .font(.system(size: 15, weight: .semibold))
        }
        .foregroundStyle(tint ?? theme.textPrimary)
        .accessibilityAddTraits(.isHeader)
    }
}

// MARK: - Glass Icon Button

public struct GlassIconButton: View {
    var systemName: String
    var size: CGFloat
    var tint: Color?
    var filled: Bool
    var accessibilityText: String
    var action: () -> Void
    @Environment(\.odTheme) private var theme

    public init(
        systemName: String,
        size: CGFloat = 44,
        tint: Color? = nil,
        filled: Bool = false,
        accessibilityLabel: String,
        action: @escaping () -> Void
    ) {
        self.systemName = systemName
        self.size = size
        self.tint = tint
        self.filled = filled
        self.accessibilityText = accessibilityLabel
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: size * 0.38, weight: .semibold))
                .foregroundStyle(filled ? theme.inverseText : (tint ?? theme.textPrimary))
                .contentTransition(.symbolEffect(.replace))
                .frame(width: size, height: size)
                .background {
                    if filled {
                        Circle().fill(tint ?? theme.textPrimary)
                            .shadow(color: (tint ?? .clear).opacity(0.45), radius: 10)
                    } else {
                        Circle().fill(.ultraThinMaterial)
                        Circle().fill(theme.cardRaised.opacity(theme.isLight ? 0.8 : 0.62))
                    }
                }
                .overlay(Circle().strokeBorder(filled ? Color.clear : theme.strokeStrong.opacity(theme.isLight ? 0.55 : 0.65), lineWidth: 0.75))
                .contentShape(Circle())
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9))
        .accessibilityLabel(accessibilityText)
    }
}

// MARK: - Selectable Pill

/// Capsule chip with a shared sliding highlight (pass the same namespace + group id across siblings).
public struct SelectablePill: View {
    var title: String
    var subtitle: String?
    var isSelected: Bool
    var tint: Color?
    var namespace: Namespace.ID?
    var groupID: String
    var expands: Bool
    var action: () -> Void
    @Environment(\.odTheme) private var theme

    public init(
        title: String,
        subtitle: String? = nil,
        isSelected: Bool,
        tint: Color? = nil,
        namespace: Namespace.ID? = nil,
        groupID: String = "pill",
        expands: Bool = false,
        action: @escaping () -> Void
    ) {
        self.title = title
        self.subtitle = subtitle
        self.isSelected = isSelected
        self.tint = tint
        self.namespace = namespace
        self.groupID = groupID
        self.expands = expands
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            VStack(spacing: 1) {
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                    .lineLimit(1)
                    .minimumScaleFactor(0.72)
                if let subtitle {
                    Text(subtitle)
                        .font(OpenDeafType.monoSmall)
                        .lineLimit(1)
                        .opacity(0.75)
                }
            }
            .foregroundStyle(isSelected ? selectedInk : theme.textSecondary)
            .padding(.horizontal, expands ? 5 : 10)
            .padding(.vertical, subtitle == nil ? 7 : 6)
            .frame(maxWidth: expands ? .infinity : nil, minHeight: expands ? 40 : 32)
            .background { highlight }
            .contentShape(Capsule())
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: nil))
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private var accent: Color { tint ?? theme.neural }

    /// Dark mode: dark ink on luminous accent. Daylight: white ink on charcoal.
    private var selectedInk: Color { theme.inverseText }

    @ViewBuilder
    private var highlight: some View {
        if isSelected {
            if let namespace {
                Capsule()
                    .fill(theme.isLight ? theme.actionFill : accent)
                    .matchedGeometryEffect(id: groupID, in: namespace)
            } else {
                Capsule()
                    .fill(theme.isLight ? theme.actionFill : accent)
            }
        } else {
            Capsule().fill(Color.clear)
        }
    }
}

// MARK: - Segmented Pill Bar

/// Horizontal segmented control built from `SelectablePill`s inside a recessed track.
public struct PillSegmentedControl<Item: Hashable>: View {
    var items: [Item]
    var selection: Item
    var title: (Item) -> String
    var subtitle: ((Item) -> String)?
    var tint: Color?
    var onSelect: (Item) -> Void

    @Namespace private var namespace
    @Environment(\.odTheme) private var theme

    public init(
        items: [Item],
        selection: Item,
        tint: Color? = nil,
        title: @escaping (Item) -> String,
        subtitle: ((Item) -> String)? = nil,
        onSelect: @escaping (Item) -> Void
    ) {
        self.items = items
        self.selection = selection
        self.tint = tint
        self.title = title
        self.subtitle = subtitle
        self.onSelect = onSelect
    }

    public var body: some View {
        HStack(spacing: 2) {
            ForEach(items, id: \.self) { item in
                SelectablePill(
                    title: title(item),
                    subtitle: subtitle?(item),
                    isSelected: item == selection,
                    tint: tint,
                    namespace: namespace,
                    groupID: "segment",
                    expands: true
                ) {
                    guard item != selection else { return }
                    OpenDeafHaptics.selection()
                    withAnimation(.spring(response: 0.36, dampingFraction: 0.78)) {
                        onSelect(item)
                    }
                }
            }
        }
        .padding(3)
        .background(Capsule().fill(theme.isLight ? theme.canvasDeep : theme.canvasDeep.opacity(0.6)))
        .overlay(Capsule().strokeBorder(theme.stroke, lineWidth: 1))
    }
}

// MARK: - Tag Chip

public struct TagChip: View {
    var text: String
    var systemImage: String?
    var tint: Color
    @Environment(\.odTheme) private var theme

    public init(_ text: String, systemImage: String? = nil, tint: Color) {
        self.text = text
        self.systemImage = systemImage
        self.tint = tint
    }

    public var body: some View {
        HStack(spacing: 4) {
            if let systemImage {
                Image(systemName: systemImage).font(.system(size: 9, weight: .bold))
            }
            Text(text).font(OpenDeafType.monoSmall).lineLimit(1)
        }
        .foregroundStyle(tint)
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(Capsule().fill(tint.opacity(theme.isLight ? 0.1 : 0.12)))
        .overlay(Capsule().strokeBorder(tint.opacity(0.3), lineWidth: 0.75))
    }
}

// MARK: - Ambient Glow

public struct AmbientGlow: View {
    var color: Color
    var intensity: Double
    @Environment(\.odTheme) private var theme

    public init(color: Color, intensity: Double = 1) {
        self.color = color
        self.intensity = intensity
    }

    public var body: some View {
        GeometryReader { proxy in
            let radius = max(proxy.size.width, proxy.size.height) * 0.62
            ZStack {
                RadialGradient(
                    colors: [color.opacity((theme.isLight ? 0.16 : 0.34) * intensity), .clear],
                    center: UnitPoint(x: 0.5, y: 0.42),
                    startRadius: 0,
                    endRadius: radius
                )
                RadialGradient(
                    colors: [color.opacity((theme.isLight ? 0.06 : 0.12) * intensity), .clear],
                    center: UnitPoint(x: 0.5, y: 1.05),
                    startRadius: 0,
                    endRadius: radius * 0.7
                )
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

// MARK: - Confidence Ring

public struct ConfidenceRing: View {
    @Environment(\.odLang) private var language
    var value: Double
    var tint: Color
    var size: CGFloat
    @Environment(\.odTheme) private var theme

    public init(value: Double, tint: Color, size: CGFloat = 64) {
        self.value = value
        self.tint = tint
        self.size = size
    }

    public var body: some View {
        let clamped = min(1, max(0, value))
        ZStack {
            Circle().stroke(theme.stroke, lineWidth: size * 0.09)
            Circle()
                .trim(from: 0, to: clamped)
                .stroke(tint, style: StrokeStyle(lineWidth: size * 0.09, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .shadow(color: tint.opacity(0.5), radius: 4)
            VStack(spacing: 0) {
                Text("\(Int((clamped * 100).rounded()))")
                    .font(.system(size: size * 0.3, weight: .bold, design: .rounded))
                    .monospacedDigit()
                    .contentTransition(.numericText())
                Text("%").font(.system(size: size * 0.13, weight: .semibold)).opacity(0.6)
            }
            .foregroundStyle(theme.textPrimary)
        }
        .frame(width: size, height: size)
        .animation(.spring(response: 0.6, dampingFraction: 0.8), value: clamped)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(L10n(language).t("信心度", "置信度", "Confidence"))
        .accessibilityValue(Text(clamped, format: .percent.precision(.fractionLength(0))))
    }
}

// MARK: - Studio Grid Background

/// Animated dark studio floor grid used when no live camera session exists (e.g. Simulator).
public struct StudioGridBackground: View {
    var accent: Color
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(accent: Color = Color(hex: 0x2DD4BF)) {
        self.accent = accent
    }

    public var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: reduceMotion)) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            Canvas { context, size in
                context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Color(hex: 0x03050A)))

                let horizon = size.height * 0.36
                let center = size.width / 2
                let lineColor = accent.opacity(0.14)

                // Perspective verticals converging on the horizon.
                let verticals = 18
                for i in 0...verticals {
                    let fraction = CGFloat(i) / CGFloat(verticals) - 0.5
                    var path = Path()
                    path.move(to: CGPoint(x: center + fraction * size.width * 0.18, y: horizon))
                    path.addLine(to: CGPoint(x: center + fraction * size.width * 3.2, y: size.height))
                    context.stroke(path, with: .color(lineColor), lineWidth: 0.75)
                }

                // Receding horizontals scrolling toward the viewer.
                let rows = 14
                let scroll = reduceMotion ? 0 : (t * 0.18).truncatingRemainder(dividingBy: 1)
                for r in 0..<rows {
                    let p = (Double(r) + scroll) / Double(rows)
                    let y = horizon + (size.height - horizon) * CGFloat(p * p)
                    var path = Path()
                    path.move(to: CGPoint(x: 0, y: y))
                    path.addLine(to: CGPoint(x: size.width, y: y))
                    context.stroke(path, with: .color(accent.opacity(0.04 + 0.14 * p)), lineWidth: 0.75)
                }

                // Soft horizon bloom.
                let bloom = Path(ellipseIn: CGRect(x: center - size.width * 0.6, y: horizon - 80, width: size.width * 1.2, height: 160))
                context.fill(
                    bloom,
                    with: .radialGradient(
                        Gradient(colors: [accent.opacity(0.16), .clear]),
                        center: CGPoint(x: center, y: horizon),
                        startRadius: 0,
                        endRadius: size.width * 0.6
                    )
                )
            }
        }
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }
}

// MARK: - Status Toast

public struct StatusToast: View {
    var text: String
    @Environment(\.odTheme) private var theme

    public init(_ text: String) {
        self.text = text
    }

    public var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "info.circle.fill")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(theme.neuralInk)
            Text(text)
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(theme.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
                .multilineTextAlignment(.leading)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background {
            Capsule().fill(.ultraThinMaterial)
            Capsule().fill(theme.cardRaised.opacity(theme.isLight ? 0.85 : 0.75))
        }
        .overlay(Capsule().strokeBorder(theme.strokeStrong.opacity(0.7), lineWidth: 0.75))
        .shadow(color: theme.shadow, radius: 14, y: 6)
        .accessibilityElement(children: .combine)
    }
}

// MARK: - Live Pulsing Ring (Continuous Mode Mic Indicator)

/// Gentle animated concentric ring used around the microphone button in Continuous (`Live`) mode
/// so users can feel calm, confident awareness of live listening state without visual harshness.
public struct LivePulseRing: View {
    var color: Color
    var isRecording: Bool
    var size: CGFloat

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(color: Color, isRecording: Bool, size: CGFloat = 36) {
        self.color = color
        self.isRecording = isRecording
        self.size = size
    }

    public var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: reduceMotion)) { timeline in
            let period = isRecording ? 1.35 : 2.6
            let phase = timeline.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: period) / period
            ZStack {
                if !reduceMotion {
                    Circle()
                        .stroke(color.opacity((isRecording ? 0.55 : 0.32) * (1 - phase)), lineWidth: isRecording ? 2.2 : 1.5)
                        .frame(width: size + 2, height: size + 2)
                        .scaleEffect(1.0 + (isRecording ? 0.38 : 0.22) * phase)
                }
                Circle()
                    .stroke(color.opacity(isRecording ? 0.72 : 0.45), lineWidth: 1.4)
                    .frame(width: size + 4, height: size + 4)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

// MARK: - Health Helpers

extension BridgeHealthStatus {
    /// Accent role used by status pills.
    public enum Condition: Sendable { case online, degraded, offline }

    public var condition: Condition {
        if reachable && neuralAvailable { return .online }
        if reachable { return .degraded }
        return .offline
    }

    public var latencyText: String {
        if let latencyMs { return "\(latencyMs) ms" }
        return "— ms"
    }
}

extension OpenDeafTheme {
    public func color(for condition: BridgeHealthStatus.Condition) -> Color {
        switch condition {
        case .online: return personal
        case .degraded: return amber
        case .offline: return crimson
        }
    }
}

// MARK: - Sign language helpers

extension SignLanguage {
    public var systemImage: String {
        switch self {
        case .hksl: return "building.2"
        case .csl: return "globe.asia.australia"
        case .asl: return "globe.americas"
        case .family: return "house"
        }
    }
}
