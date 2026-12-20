import SwiftUI

// MARK: - Live Pose Overlay Canvas

/// 60 FPS neon skeleton renderer for `LivePoseOverlay`.
/// Supports the canonical 13-joint upper body (`opendeaf.pose.v1`), MediaPipe 33-joint pose,
/// and 21-joint MediaPipe-ordered hands. Unknown layouts render landmarks only.
struct LivePoseOverlayCanvas: View {
    var overlay: LivePoseOverlay
    var bodyColor: Color = Color(hex: 0xE2E8F0)
    var leftHandColor: Color = Color(hex: 0x2DD4BF)
    var rightHandColor: Color = Color(hex: 0x34D399)

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private static let minConfidence: Float = 0.15

    private static let canonicalBodyEdges: [(Int, Int)] = [
        (0, 1), (0, 2), (0, 3), (2, 4), (3, 5),
        (1, 6), (1, 7), (6, 8), (8, 10), (7, 9), (9, 11), (1, 12),
    ]

    private static let mediaPipeBodyEdges: [(Int, Int)] = [
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
        (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20),
    ]

    private static let handEdges: [(Int, Int)] = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
    ]

    private static let fingertips: Set<Int> = [4, 8, 12, 16, 20]

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: reduceMotion)) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            Canvas { context, size in
                let normalized = Self.isNormalized(overlay)
                let bodyEdges: [(Int, Int)]
                switch overlay.bodyPoints.count {
                case 13: bodyEdges = Self.canonicalBodyEdges
                case 33: bodyEdges = Self.mediaPipeBodyEdges
                default: bodyEdges = []
                }
                draw(points: overlay.bodyPoints, edges: bodyEdges, color: bodyColor, lineWidth: 2.5,
                     normalized: normalized, size: size, time: t, isHand: false, in: &context)
                let handEdges = overlay.leftHandPoints.count == 21 ? Self.handEdges : []
                draw(points: overlay.leftHandPoints, edges: handEdges, color: leftHandColor, lineWidth: 2,
                     normalized: normalized, size: size, time: t, isHand: true, in: &context)
                let rightEdges = overlay.rightHandPoints.count == 21 ? Self.handEdges : []
                draw(points: overlay.rightHandPoints, edges: rightEdges, color: rightHandColor, lineWidth: 2,
                     normalized: normalized, size: size, time: t, isHand: true, in: &context)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private static func isNormalized(_ overlay: LivePoseOverlay) -> Bool {
        let all = overlay.bodyPoints + overlay.leftHandPoints + overlay.rightHandPoints
        guard !all.isEmpty else { return true }
        return all.allSatisfy { $0.x >= -0.25 && $0.x <= 1.25 && $0.y >= -0.25 && $0.y <= 1.25 }
    }

    private func draw(
        points: [SkeletonOverlayPoint],
        edges: [(Int, Int)],
        color: Color,
        lineWidth: CGFloat,
        normalized: Bool,
        size: CGSize,
        time: Double,
        isHand: Bool,
        in context: inout GraphicsContext
    ) {
        guard !points.isEmpty else { return }
        let mapped: [CGPoint] = points.map { point in
            normalized ? CGPoint(x: point.x * size.width, y: point.y * size.height) : CGPoint(x: point.x, y: point.y)
        }
        let visible: [Bool] = points.map { $0.confidence >= Self.minConfidence }

        var bones = Path()
        for (a, b) in edges where a < mapped.count && b < mapped.count && visible[a] && visible[b] {
            bones.move(to: mapped[a])
            bones.addLine(to: mapped[b])
        }

        // Neon bloom pass.
        context.drawLayer { layer in
            layer.addFilter(.blur(radius: 6))
            layer.stroke(bones, with: .color(color.opacity(0.55)), style: StrokeStyle(lineWidth: lineWidth * 3, lineCap: .round, lineJoin: .round))
        }
        // Crisp core pass.
        context.stroke(bones, with: .color(color.opacity(0.95)), style: StrokeStyle(lineWidth: lineWidth, lineCap: .round, lineJoin: .round))

        let pulse = 0.5 + 0.5 * sin(time * 6)
        for (index, point) in mapped.enumerated() where visible[index] {
            let confidence = CGFloat(min(1, max(0, points[index].confidence)))
            let isTip = isHand && Self.fingertips.contains(index)
            let radius: CGFloat = (isTip ? 4.2 + 1.4 * CGFloat(pulse) : (isHand ? 2.6 : 3.6)) * (0.7 + 0.3 * confidence)
            let dot = CGRect(x: point.x - radius, y: point.y - radius, width: radius * 2, height: radius * 2)
            if isTip {
                let halo = dot.insetBy(dx: -radius * 1.4, dy: -radius * 1.4)
                context.fill(Path(ellipseIn: halo), with: .color(color.opacity(0.18 + 0.12 * pulse)))
            }
            context.fill(Path(ellipseIn: dot), with: .color(isTip ? Color.white : color))
        }
    }
}

// MARK: - Camera Signer

/// Dad → Family / AI: sign to the camera, review the recognized text, confirm before anything is spoken.
struct CameraSignerView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var appTheme

    var body: some View {
        CameraStage()
            .environment(\.odTheme, .obsidian)
            .sheet(isPresented: reviewPresented) {
                ConfirmBeforeSpeakSheet()
                    .presentationDetents([.large])
                    .presentationDragIndicator(.visible)
                    .presentationCornerRadius(32)
                    .odPresentationChrome(appTheme)
            }
    }

    private var reviewPresented: Binding<Bool> {
        Binding(
            get: { vm.pendingSltReview != nil },
            set: { isPresented in
                if !isPresented && vm.pendingSltReview != nil {
                    vm.dismissPendingSlt()
                }
            }
        )
    }
}

private struct CameraStage: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var showHistory = false

    var body: some View {
        let session = vm.previewSession
        ZStack {
            Group {
                if session != nil {
                    CameraPreviewView(session: session)
                } else {
                    StudioGridBackground(accent: theme.neural)
                }
            }
            .ignoresSafeArea()

            LivePoseOverlayCanvas(overlay: vm.liveOverlay)
                .ignoresSafeArea()

            // Legibility scrims for the HUD.
            VStack {
                LinearGradient(colors: [Color.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom)
                    .frame(height: 180)
                Spacer()
                LinearGradient(colors: [.clear, Color.black.opacity(0.65)], startPoint: .top, endPoint: .bottom)
                    .frame(height: 300)
            }
            .ignoresSafeArea()
            .allowsHitTesting(false)

            if session == nil && vm.liveOverlay.frameCount == 0 && !vm.isRecordingSign {
                SimulatorHint()
                    .transition(.opacity)
            }

            VStack(spacing: 0) {
                CameraTopHUD(hasCamera: session != nil, showHistory: $showHistory)
                Spacer()
                CameraBottomControls()
            }
            .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
            .padding(.horizontal, OpenDeafLayout.gutter)

            HistoryDrawer(isOpen: $showHistory)
        }
        .background(Color.black)
        .animation(.easeInOut(duration: 0.3), value: vm.isRecordingSign)
    }
}

private struct SimulatorHint: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: "figure.wave")
                .font(.system(size: 40, weight: .light))
                .foregroundStyle(theme.neural.opacity(0.8))
            Text(l.t("示範模式", "演示模式", "Studio mode"))
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(theme.textPrimary)
            Text(l.t("沒有可用的相機，請輕觸「示範手語」試用。", "没有可用的相机，请轻点“演示手语”试用。", "No camera here. Tap **Demo Sign** to run the full pipeline instantly."))
                .font(.system(size: 14))
                .foregroundStyle(theme.textSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 260)
        }
        .padding(.bottom, 80)
        .allowsHitTesting(false)
    }
}

// MARK: Top HUD

private struct CameraTopHUD: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    var hasCamera: Bool
    @Binding var showHistory: Bool

    var body: some View {
        HStack(spacing: 8) {
            HUDPill {
                PulseStatusDot(
                    color: vm.isRecordingSign ? theme.amber : (hasCamera ? theme.personal : theme.slate),
                    isActive: vm.isRecordingSign || hasCamera,
                    size: 7
                )
                .frame(width: 16, height: 16)
                Text(readinessText)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.textPrimary)
            }

            HUDPill {
                Text("F")
                    .font(OpenDeafType.label)
                    .foregroundStyle(theme.textTertiary)
                Text(String(format: "%04d", vm.liveOverlay.frameCount))
                    .font(OpenDeafType.mono)
                    .foregroundStyle(theme.textPrimary)
                    .monospacedDigit()
                    .contentTransition(.numericText())
                if vm.liveOverlay.handConfidence > 0 {
                    Rectangle().fill(theme.strokeStrong).frame(width: 1, height: 12)
                    Image(systemName: "hand.raised.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(theme.neural)
                    Text("\(Int((min(1, max(0, vm.liveOverlay.handConfidence)) * 100).rounded()))%")
                        .font(OpenDeafType.mono)
                        .foregroundStyle(theme.textPrimary)
                        .monospacedDigit()
                }
            }

            Spacer(minLength: 0)

            Button {
                OpenDeafHaptics.impact(.light)
                withAnimation(.spring(response: 0.45, dampingFraction: 0.86)) { showHistory.toggle() }
            } label: {
                ZStack(alignment: .topTrailing) {
                    Image(systemName: "bubble.left.and.text.bubble.right.fill")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                        .frame(width: 44, height: 44)
                        .background(Circle().fill(.ultraThinMaterial))
                        .overlay(Circle().strokeBorder(Color.white.opacity(0.12), lineWidth: 1))
                    if !vm.messages.isEmpty {
                        Text("\(min(vm.messages.count, 99))")
                            .font(.system(size: 10, weight: .bold, design: .rounded))
                            .foregroundStyle(theme.inverseText)
                            .padding(.horizontal, 5)
                            .frame(minWidth: 18, minHeight: 18)
                            .background(Capsule().fill(theme.neural))
                            .offset(x: 4, y: -2)
                    }
                }
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
            .accessibilityLabel(l.t("對話記錄", "对话记录", "History") + " · \(vm.messages.count)")
        }
        .padding(.top, 8)
    }

    private var readinessText: String {
        if vm.isRecordingSign { return l.t("錄製中", "录制中", "Recording") }
        return hasCamera ? l.t("相機已就緒", "相机已就绪", "Camera ready") : l.t("示範模式", "演示模式", "Studio mode")
    }
}

private struct HUDPill<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        HStack(spacing: 6) { content }
            .padding(.horizontal, 10)
            .frame(height: 32)
            .background(Capsule().fill(.ultraThinMaterial))
            .overlay(Capsule().strokeBorder(Color.white.opacity(0.12), lineWidth: 1))
            .environment(\.colorScheme, .dark)
    }
}

// MARK: Bottom Controls

private struct CameraBottomControls: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(spacing: 16) {
            Text(hintText)
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(theme.textSecondary)
                .contentTransition(.opacity)
                .animation(.easeInOut(duration: 0.2), value: hintText)

            HStack(alignment: .center, spacing: 12) {
                StudioActionPill(
                    title: l.t("示範手語", "演示手语", "Demo Sign"),
                    subtitle: l.t("立即試用", "立即试用", "Instant test"),
                    systemImage: "wand.and.stars",
                    tint: theme.personal,
                    isBusy: false
                ) {
                    OpenDeafHaptics.impact(.medium)
                    vm.runDemoSignCapture()
                }
                .disabled(vm.isRecordingSign || vm.isRequestingSlt)

                RecordRingButton(isRecording: vm.isRecordingSign) {
                    if vm.isRecordingSign {
                        OpenDeafHaptics.notification(.success)
                        vm.stopSignCapture()
                    } else {
                        OpenDeafHaptics.impact(.heavy)
                        vm.startSignCapture()
                    }
                }
                .disabled(vm.isRequestingSlt)

                StudioActionPill(
                    title: l.t("辨識手語", "识别手语", "Recognize"),
                    subtitle: "GB10 · OpenSign SLT",
                    systemImage: "text.viewfinder",
                    tint: theme.neural,
                    isBusy: vm.isRequestingSlt
                ) {
                    OpenDeafHaptics.impact(.medium)
                    vm.requestRemoteSlt()
                }
                .disabled(vm.isRecordingSign || vm.isRequestingSlt || vm.pendingSltReview == nil)
            }
        }
        .padding(.bottom, OpenDeafLayout.tabBarClearance - 8)
    }

    private var hintText: String {
        if vm.isRequestingSlt { return l.t("正在使用 Spark GB10 辨識手語…", "正在使用 Spark GB10 识别手语…", "Reading your signs on Spark GB10…") }
        if vm.isRecordingSign { return l.t("錄製中，完成後請輕觸停止。", "录制中，完成后请轻点停止。", "Signing… tap stop when you're done") }
        return l.t("按錄製開始打手語，或試用示範。", "轻点录制开始打手语，或试用演示。", "Tap record and sign, or try Demo Sign")
    }
}

private struct StudioActionPill: View {
    var title: String
    var subtitle: String
    var systemImage: String
    var tint: Color
    var isBusy: Bool
    var action: () -> Void
    @Environment(\.odTheme) private var theme

    var body: some View {
        Button(action: action) {
            VStack(spacing: 6) {
                ZStack {
                    if isBusy {
                        ProgressView().tint(tint)
                    } else {
                        Image(systemName: systemImage)
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundStyle(tint)
                    }
                }
                .frame(height: 22)
                VStack(spacing: 1) {
                    Text(title)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                    Text(subtitle)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(theme.textTertiary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 84)
            .background {
                RoundedRectangle(cornerRadius: 22, style: .continuous).fill(.ultraThinMaterial)
                RoundedRectangle(cornerRadius: 22, style: .continuous).fill(theme.card.opacity(0.4))
            }
            .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous).strokeBorder(tint.opacity(0.4), lineWidth: 1))
            .environment(\.colorScheme, .dark)
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
        .accessibilityLabel("\(title), \(subtitle)")
    }
}

/// Big tactile record control: white ring with a teal core that morphs into an amber stop square.
private struct RecordRingButton: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    var isRecording: Bool
    var action: () -> Void
    @Environment(\.odTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .strokeBorder(Color.white.opacity(0.92), lineWidth: 4)
                    .frame(width: 84, height: 84)
                if isRecording && !reduceMotion {
                    TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { timeline in
                        let phase = timeline.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 1.4) / 1.4
                        Circle()
                            .stroke(theme.amber.opacity(0.6 * (1 - phase)), lineWidth: 3)
                            .frame(width: 84, height: 84)
                            .scaleEffect(1 + 0.3 * phase)
                    }
                }
                RoundedRectangle(cornerRadius: isRecording ? 9 : 33, style: .continuous)
                    .fill(isRecording ? theme.amber : theme.neural)
                    .frame(width: isRecording ? 32 : 66, height: isRecording ? 32 : 66)
                    .shadow(color: (isRecording ? theme.amber : theme.neural).opacity(0.6), radius: 14)
            }
            .frame(width: 96, height: 96)
            .contentShape(Circle())
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
        .animation(.spring(response: 0.38, dampingFraction: 0.7), value: isRecording)
        .accessibilityLabel(isRecording ? l.t("停止錄製手語", "停止录制手语", "Stop sign capture") : l.t("開始錄製手語", "开始录制手语", "Start sign capture"))
    }
}

// MARK: History Drawer

private struct HistoryDrawer: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Binding var isOpen: Bool

    var body: some View {
        GeometryReader { proxy in
            let width = min(380, proxy.size.width * 0.88)
            ZStack(alignment: .trailing) {
                if isOpen {
                    Color.black.opacity(0.35)
                        .ignoresSafeArea()
                        .onTapGesture { close() }
                        .transition(.opacity)

                    VStack(alignment: .leading, spacing: 0) {
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                SectionLabel(l.t("對話", "对话", "Conversation"), systemImage: "bubble.left.and.bubble.right")
                                Text("\(vm.messages.count) " + l.t("則訊息", "条消息", "messages"))
                                    .font(.system(size: 20, weight: .bold))
                                    .foregroundStyle(theme.textPrimary)
                            }
                            Spacer()
                            GlassIconButton(systemName: "xmark", size: 36, accessibilityLabel: l.t("關閉對話", "关闭对话", "Close conversation")) {
                                close()
                            }
                        }
                        .padding(18)

                        Rectangle().fill(theme.stroke).frame(height: 1)

                        if vm.messages.isEmpty {
                            VStack(spacing: 10) {
                                Image(systemName: "bubble.left.and.text.bubble.right")
                                    .font(.system(size: 30, weight: .light))
                                    .foregroundStyle(theme.textTertiary)
                                Text(l.t("已確認的手語和 AI 回覆會在此顯示。", "已确认的手语和 AI 回复会在这里显示。", "Confirmed signs and AI replies appear here."))
                                    .font(.system(size: 14))
                                    .foregroundStyle(theme.textSecondary)
                                    .multilineTextAlignment(.center)
                            }
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .padding(24)
                        } else {
                            ScrollViewReader { reader in
                                ScrollView {
                                    LazyVStack(spacing: 10) {
                                        ForEach(vm.messages) { message in
                                            MessageBubble(message: message).id(message.id)
                                        }
                                    }
                                    .padding(16)
                                }
                                .onAppear {
                                    if let last = vm.messages.last { reader.scrollTo(last.id, anchor: .bottom) }
                                }
                                .onChange(of: vm.messages.count) { _, _ in
                                    if let last = vm.messages.last {
                                        withAnimation(.easeOut(duration: 0.25)) { reader.scrollTo(last.id, anchor: .bottom) }
                                    }
                                }
                            }
                        }
                    }
                    .frame(width: width)
                    .frame(maxHeight: .infinity)
                    .background {
                        UnevenRoundedRectangle(topLeadingRadius: 28, bottomLeadingRadius: 28, style: .continuous)
                            .fill(.regularMaterial)
                        UnevenRoundedRectangle(topLeadingRadius: 28, bottomLeadingRadius: 28, style: .continuous)
                            .fill(theme.card.opacity(0.75))
                    }
                    .overlay(alignment: .leading) {
                        Rectangle().fill(theme.stroke).frame(width: 1)
                    }
                    .environment(\.colorScheme, .dark)
                    .padding(.bottom, OpenDeafLayout.tabBarClearance - 16)
                    .transition(.move(edge: .trailing))
                    .gesture(
                        DragGesture(minimumDistance: 20).onEnded { value in
                            if value.translation.width > 60 { close() }
                        }
                    )
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .trailing)
        }
        .allowsHitTesting(isOpen)
    }

    private func close() {
        withAnimation(.spring(response: 0.45, dampingFraction: 0.86)) { isOpen = false }
    }
}

private struct MessageBubble: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    var message: ChatMessage
    @Environment(\.odTheme) private var theme

    var body: some View {
        let tint: Color = message.isHighStakes ? theme.crimson : (message.isAI ? theme.neural : (message.isDad ? theme.personal : theme.slate))
        HStack {
            if message.isDad { Spacer(minLength: 32) }
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 5) {
                    if message.isHighStakes {
                        Image(systemName: "shield.lefthalf.filled").font(.system(size: 10, weight: .bold))
                    } else if message.isAI {
                        Image(systemName: "sparkles").font(.system(size: 10, weight: .bold))
                    }
                    Text(message.isAI ? l.t("AI 助手", "AI 助手", "AI assistant") : l.t("手語者", "手语者", "Signer"))
                        .font(OpenDeafType.label)
                        .tracking(0.8)
                    Text(message.timestamp, style: .time)
                        .font(OpenDeafType.monoSmall)
                        .opacity(0.7)
                }
                .foregroundStyle(tint)
                Text(message.text)
                    .font(.system(size: 16, weight: .medium))
                    .foregroundStyle(theme.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            .padding(12)
            .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(tint.opacity(0.12)))
            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(tint.opacity(message.isHighStakes ? 0.7 : 0.25), lineWidth: 1))
            if !message.isDad { Spacer(minLength: 32) }
        }
        .accessibilityElement(children: .combine)
    }
}

// MARK: - Confirm Before Speak

/// Mandatory review step: nothing recognized from Dad's signing is spoken or sent to AI until he confirms it.
struct ConfirmBeforeSpeakSheet: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var acknowledgedHighStakes = false
    @State private var clipPlaying = true
    @State private var clipProgress: Double = 0
    @FocusState private var textFocused: Bool

    var body: some View {
        Group {
            if let review = vm.pendingSltReview {
                content(review)
            } else {
                Color.clear
            }
        }
    }

    private func content(_ review: PendingSltReview) -> some View {
        let confidenceTint = review.confidence >= 0.75 ? theme.personal : theme.amber
        let text = review.text.trimmingCharacters(in: .whitespacesAndNewlines)
        let canConfirm = !text.isEmpty && (!review.isHighStakes || acknowledgedHighStakes)
        // A fresh capture is staged with empty text; recognition (or manual typing) fills it in.
        let awaitingRecognition = !review.isConfirmed && text.isEmpty && review.confidence == 0

        return ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                HStack(alignment: .center, spacing: 16) {
                    VStack(alignment: .leading, spacing: 6) {
                        SectionLabel(review.isConfirmed ? l.t("已確認", "已确认", "Confirmed") : l.t("朗讀前請確認", "朗读前请确认", "Confirm before speaking"),
                                     systemImage: review.isConfirmed ? "checkmark.seal.fill" : "hand.raised.fill",
                                     tint: review.isConfirmed ? theme.personalInk : nil)
                        Text(headline(review, awaitingRecognition: awaitingRecognition))
                            .font(.system(size: 26, weight: .bold))
                            .foregroundStyle(theme.textPrimary)
                        HStack(spacing: 6) {
                            TagChip(awaitingRecognition ? l.t("已錄製", "已录制", "Captured") : review.isConfirmed ? l.t("已確認", "已确认", "Confirmed") : l.t("請核對", "请核对", "Review"), systemImage: "waveform.path.ecg",
                                    tint: awaitingRecognition ? theme.textSecondary : confidenceTint)
                            TagChip("\(review.capturedClip.frames.count) " + l.t("格", "帧", "frames"), systemImage: "film", tint: theme.textSecondary)
                        }
                    }
                    Spacer(minLength: 0)
                    if awaitingRecognition {
                        ZStack {
                            Circle().strokeBorder(theme.stroke, lineWidth: 6)
                            if vm.isRequestingSlt {
                                ProgressView().tint(theme.neural)
                            } else {
                                Image(systemName: "text.viewfinder")
                                    .font(.system(size: 24, weight: .semibold))
                                    .foregroundStyle(theme.neuralInk)
                            }
                        }
                        .frame(width: 72, height: 72)
                    } else {
                        ConfidenceRing(value: review.confidence, tint: confidenceTint, size: 72)
                    }
                }

                if review.isHighStakes {
                    HighStakesBanner(acknowledged: $acknowledgedHighStakes)
                } else if !awaitingRecognition && !review.isConfirmed && review.confidence < 0.5 {
                    Label(l.t("辨識結果未必準確，請逐字核對及修改。", "识别结果可能不准确，请逐字核对并修改。", "Low confidence — please read carefully and fix anything that's wrong."), systemImage: "exclamationmark.triangle.fill")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(theme.amberInk)
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.amber.opacity(0.12)))
                }

                VStack(alignment: .leading, spacing: 8) {
                    SectionLabel(l.t("已錄製的手語", "已录制的手语", "Your captured signing"), systemImage: "figure.wave")
                    VRMAvatarStageView(
                        clip: review.capturedClip,
                        isPlaying: $clipPlaying,
                        speed: .normal,
                        progress: $clipProgress,
                        isLightSurface: theme.isLight,
                        customVrmURL: vm.customVrmURL
                    )
                    .frame(height: 170)
                    .frame(maxWidth: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).strokeBorder(theme.stroke, lineWidth: 1))
                }

                VStack(alignment: .leading, spacing: 8) {
                    SectionLabel(awaitingRecognition ? l.t("或輸入你所表達的意思", "或输入你所表达的意思", "Or type what you signed") : l.t("辨識文字 · 輕觸修改", "识别文字 · 轻点修改", "Recognized text · tap to edit"), systemImage: "pencil")
                    TextField(l.t("你的手語是甚麼意思？", "你的手语是什么意思？", "What did you sign?"), text: textBinding, axis: .vertical)
                        .font(.system(size: 26, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                        .lineLimit(1...6)
                        .focused($textFocused)
                        .disabled(review.isConfirmed)
                        .glassCard(cornerRadius: 20, padding: 16, tint: textFocused ? theme.neural : nil, raised: true)
                        .accessibilityLabel(l.t("可修改的辨識文字", "可修改的识别文字", "Recognized text, editable"))
                }

                VStack(spacing: 10) {
                    if review.isConfirmed {
                        ReviewActionButton(title: l.t("向 AI 查詢", "向 AI 提问", "Ask AI about this"), systemImage: "sparkles", style: .secondary(theme.neural)) {
                            vm.askAIWithConfirmedSlt()
                        }
                        ReviewActionButton(title: l.done, systemImage: "checkmark", style: .primary(theme.personal)) {
                            vm.dismissPendingSlt()
                        }
                    } else {
                        if awaitingRecognition {
                            ReviewActionButton(
                                title: vm.isRequestingSlt ? l.t("正在使用 GB10 辨識…", "正在使用 GB10 识别…", "Recognizing on GB10…") : l.t("手語辨識 · GB10 SLT", "手语识别 · GB10 SLT", "Recognize Sign · GB10 SLT"),
                                systemImage: "text.viewfinder",
                                style: .primary(theme.neural)
                            ) {
                                textFocused = false
                                OpenDeafHaptics.impact(.medium)
                                vm.requestRemoteSlt()
                            }
                            .disabled(vm.isRequestingSlt)
                        }

                        ReviewActionButton(title: l.t("確認並朗讀", "确认并朗读", "Confirm & Speak Aloud"), systemImage: "speaker.wave.2.fill",
                                           style: awaitingRecognition ? .secondary(theme.personal) : .primary(theme.personal)) {
                            textFocused = false
                            OpenDeafHaptics.notification(.success)
                            vm.confirmPendingSlt(speakAloud: true)
                        }
                        .disabled(!canConfirm)

                        ReviewActionButton(title: l.t("確認並詢問 AI", "确认并询问 AI", "Confirm & Ask AI"), systemImage: "sparkles", style: .secondary(theme.neural)) {
                            textFocused = false
                            OpenDeafHaptics.notification(.success)
                            vm.confirmPendingSlt(speakAloud: false)
                            vm.askAIWithConfirmedSlt()
                        }
                        .disabled(!canConfirm)

                        ReviewActionButton(title: l.t("捨棄並重新錄製", "放弃并重新录制", "Discard · Re-sign"), systemImage: "arrow.uturn.backward", style: .tertiary) {
                            OpenDeafHaptics.impact(.light)
                            vm.dismissPendingSlt()
                        }
                    }
                }
                .padding(.top, 4)
            }
            .padding(.horizontal, 22)
            .padding(.top, 28)
            .padding(.bottom, 24)
            .frame(maxWidth: 640)
            .frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
        .background(theme.canvas.ignoresSafeArea())
        .onAppear { OpenDeafHaptics.notification(review.isHighStakes ? .warning : .success) }
    }

    private var textBinding: Binding<String> {
        Binding(
            get: { vm.pendingSltReview?.text ?? "" },
            set: { vm.updatePendingSltText($0) }
        )
    }

    private func headline(_ review: PendingSltReview, awaitingRecognition: Bool) -> String {
        if review.isConfirmed { return l.t("已確認文字", "已确认文字", "Text confirmed") }
        if awaitingRecognition { return vm.isRequestingSlt ? l.t("正在辨識手語…", "正在识别手语…", "Reading your signs…") : l.t("已錄製手語", "已录制手语", "Signing captured") }
        return l.t("這是你想表達的意思嗎？", "这是你想表达的意思吗？", "Is this what you signed?")
    }
}

private struct HighStakesBanner: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    @Binding var acknowledged: Bool
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "shield.lefthalf.filled")
                    .font(.system(size: 18, weight: .bold))
                    .foregroundStyle(Color.white)
                    .frame(width: 34, height: 34)
                    .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.crimson))
                VStack(alignment: .leading, spacing: 3) {
                    Text(l.t("重要內容", "重要内容", "High-stakes content"))
                        .font(.system(size: 16, weight: .heavy))
                        .foregroundStyle(theme.crimsonInk)
                    Text(l.t("用藥、劑量、金額或緊急資料需逐字核對，必要時請聯絡合資格手語傳譯員。", "用药、剂量、金额或紧急信息需逐字核对，必要时请联系合资格手语翻译员。", "Medication, dosage, money or emergency details. Double-check every word — use a human interpreter when it matters."))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Toggle(isOn: $acknowledged) {
                Text(l.t("我已仔細核對文字", "我已仔细核对文字", "I've checked this text carefully"))
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(theme.textPrimary)
            }
            .tint(theme.crimson)
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(theme.crimson.opacity(theme.isLight ? 0.08 : 0.12)))
        .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(theme.crimson.opacity(0.6), lineWidth: 1.5))
    }
}

struct ReviewActionButton: View {
    enum Style {
        case primary(Color)
        case secondary(Color)
        case tertiary
    }

    var title: String
    var systemImage: String
    var style: Style
    var action: () -> Void
    @Environment(\.odTheme) private var theme

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: systemImage).font(.system(size: 15, weight: .bold))
                Text(title).font(.system(size: 16, weight: .semibold))
            }
            .foregroundStyle(foreground)
            .frame(maxWidth: .infinity)
            .frame(height: 54)
            .background { background }
            .contentShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.97, haptic: nil))
    }

    private var foreground: Color {
        switch style {
        case .primary: return theme.inverseText
        case .secondary(let color): return theme.isLight ? theme.neuralInk : color
        case .tertiary: return theme.textSecondary
        }
    }

    @ViewBuilder
    private var background: some View {
        let shape = RoundedRectangle(cornerRadius: 18, style: .continuous)
        switch style {
        case .primary(let color):
            shape.fill(theme.isLight ? theme.textPrimary : color)
                .shadow(color: color.opacity(theme.isLight ? 0 : 0.35), radius: 12, y: 4)
        case .secondary(let color):
            shape.fill(color.opacity(0.1))
                .overlay(shape.strokeBorder(color.opacity(0.45), lineWidth: 1))
        case .tertiary:
            shape.fill(Color.clear)
                .overlay(shape.strokeBorder(theme.stroke, lineWidth: 1))
        }
    }
}
