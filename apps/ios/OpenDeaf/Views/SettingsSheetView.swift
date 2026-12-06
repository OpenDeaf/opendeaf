import SwiftUI
import UniformTypeIdentifiers

/// Connect & Preferences: live Spark GB10 diagnostics, server presets, language and display settings.
struct SettingsSheetView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 2) {
                    SectionLabel("Connect", systemImage: "antenna.radiowaves.left.and.right")
                    Text("Spark & Preferences")
                        .font(.system(size: 30, weight: .bold))
                        .foregroundStyle(theme.textPrimary)
                }

                DiagnosticsHeroCard()
                FingerLabSettingsCard()
                ServerCard()
                PreferencesCard()
                GuardrailsCard()

                Text(versionText)
                    .font(OpenDeafType.monoSmall)
                    .foregroundStyle(theme.textTertiary)
                    .frame(maxWidth: .infinity)
                    .padding(.top, 8)
            }
            .padding(.horizontal, OpenDeafLayout.gutter)
            .padding(.top, 12)
            .padding(.bottom, OpenDeafLayout.tabBarClearance)
            .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
            .frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
        .task { vm.refreshHealth() }
    }

    private var versionText: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "1.0"
        let build = info?["CFBundleVersion"] as? String ?? "1"
        return "OpenDeaf for iOS · v\(version) (\(build))"
    }
}

// MARK: - Diagnostics

private struct DiagnosticsHeroCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var refreshTick = 0

    var body: some View {
        let health = vm.health
        let condition = health.condition
        let color = theme.color(for: condition)

        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 14) {
                ZStack {
                    Circle().fill(color.opacity(0.14)).frame(width: 52, height: 52)
                    PulseStatusDot(color: color, isActive: condition == .online, size: 12)
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text("Spark GB10")
                        .font(.system(size: 22, weight: .bold))
                        .foregroundStyle(theme.textPrimary)
                    Text(statusText(health))
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                }
                Spacer(minLength: 0)
                Button {
                    OpenDeafHaptics.impact(.light)
                    refreshTick += 1
                    vm.refreshHealth()
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                        .symbolEffect(.rotate, value: refreshTick)
                        .frame(width: 44, height: 44)
                        .background(Circle().fill(theme.cardRaised))
                        .overlay(Circle().strokeBorder(theme.strokeStrong, lineWidth: 1))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
                .accessibilityLabel("Refresh health")
            }

            HStack(spacing: 8) {
                TagChip(health.neuralBackend, systemImage: "cpu", tint: health.neuralAvailable ? theme.neuralInk : theme.textTertiary)
                TagChip(health.reachable ? "/api/health · 200" : "/api/health · unreachable",
                        systemImage: health.reachable ? "checkmark" : "xmark",
                        tint: health.reachable ? theme.personalInk : theme.crimsonInk)
            }

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 140), spacing: 10)], spacing: 10) {
                MetricTile(title: "Latency", value: health.latencyMs.map { "\($0)" } ?? "—", unit: "ms", tint: latencyTint(health))
                MetricTile(title: "Neural", value: health.neuralAvailable ? "Ready" : "Off", unit: nil, tint: health.neuralAvailable ? theme.neuralInk : theme.textTertiary)
                MetricTile(title: "Text tokens", value: "\(health.maxTextTokens)", unit: "max", tint: theme.textPrimary)
                MetricTile(title: "SLT frames", value: "\(health.maxSltFrames)", unit: "max", tint: theme.textPrimary)
            }

            VStack(alignment: .leading, spacing: 8) {
                SectionLabel("Supported sign languages")
                HStack(spacing: 6) {
                    ForEach(health.supportedSignLanguages, id: \.self) { code in
                        TagChip(code.uppercased(), tint: theme.textSecondary)
                    }
                }
            }

            if let error = health.errorMessage, !error.isEmpty {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(theme.amberInk)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.amber.opacity(0.1)))
            }
        }
        .glassCard(cornerRadius: 26, padding: 18, tint: color)
        .animation(.spring(response: 0.45, dampingFraction: 0.85), value: health)
    }

    private func statusText(_ health: BridgeHealthStatus) -> String {
        switch health.condition {
        case .online: return "Online · neural ready"
        case .degraded: return "Reachable · neural offline"
        case .offline: return "Offline · captions & personal signs still work"
        }
    }

    private func latencyTint(_ health: BridgeHealthStatus) -> Color {
        guard let ms = health.latencyMs else { return theme.textTertiary }
        if ms < 400 { return theme.personalInk }
        if ms < 1500 { return theme.textPrimary }
        return theme.amberInk
    }
}

private struct MetricTile: View {
    var title: String
    var value: String
    var unit: String?
    var tint: Color
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title.uppercased())
                .font(OpenDeafType.label)
                .tracking(0.8)
                .foregroundStyle(theme.textTertiary)
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(value)
                    .font(.system(size: 24, weight: .bold, design: .monospaced))
                    .foregroundStyle(tint)
                    .monospacedDigit()
                    .contentTransition(.numericText())
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)
                if let unit {
                    Text(unit)
                        .font(OpenDeafType.monoSmall)
                        .foregroundStyle(theme.textTertiary)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(theme.isLight ? theme.canvas : theme.canvasDeep.opacity(0.7)))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(theme.stroke, lineWidth: 1))
        .accessibilityElement(children: .combine)
    }
}

// MARK: - 3D Finger Lab Card

private struct FingerLabSettingsCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                SectionLabel("3D Finger Lab · Motion v3", systemImage: "cube.transparent")
                Spacer()
                Text("55-Bone Direct")
                    .font(OpenDeafType.monoSmall)
                    .foregroundStyle(theme.neuralInk)
            }
            Text("Inspect the four bundled 30 Hz `.od3m` handshape & forearm-twist proofs directly on the VRM rig (front 0° and oblique 45°).")
                .font(.system(size: 13))
                .foregroundStyle(theme.textSecondary)

            Toggle(isOn: Binding(
                get: { vm.preferV3MotionStream },
                set: { vm.setPreferV3MotionStream($0) }
            )) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Prefer live 3D motion")
                    Text(vm.motionV3Status?.v3ModelReady == true
                         ? "Spark V3 model ready"
                         : "Spark V3 model unavailable · uses standard signing")
                        .font(OpenDeafType.monoSmall)
                        .foregroundStyle(theme.textSecondary)
                }
            }
            .tint(theme.neural)

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 145), spacing: 8)], spacing: 8) {
                ForEach(DiagnosticFixture3D.allCases) { fixture in
                    let isActive = vm.activeDiagnosticFixture == fixture
                    Button {
                        OpenDeafHaptics.impact(.light)
                        vm.selectDiagnosticFixture(fixture)
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: fixture.systemImage)
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(isActive ? theme.neuralInk : theme.textSecondary)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(fixture.shortTitle)
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(theme.textPrimary)
                                Text(fixture.subtitle)
                                    .font(OpenDeafType.monoSmall)
                                    .foregroundStyle(theme.textTertiary)
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.8)
                            }
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .background(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .fill(isActive ? theme.neural.opacity(0.14) : theme.cardRaised)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .strokeBorder(isActive ? theme.neural.opacity(0.65) : theme.stroke, lineWidth: isActive ? 1.5 : 1)
                        )
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: nil))
                }
            }
        }
        .glassCard(cornerRadius: 24, padding: 16)
    }
}

// MARK: - Server

private struct ServerPreset: Identifiable {
    var name: String
    var host: String
    var url: String
    var systemImage: String
    var id: String { url }

    init(name: String, host: String, url: String? = nil, systemImage: String) {
        self.name = name
        self.host = host
        self.url = url ?? "http://\(host)"
        self.systemImage = systemImage
    }
}

private struct ServerCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var draftURL = ""
    @FocusState private var urlFocused: Bool

    private let presets: [ServerPreset] = [
        ServerPreset(
            name: "Tailscale HTTPS",
            host: "opendeaf-bridge.example.invalid",
            url: "https://opendeaf-bridge.example.invalid",
            systemImage: "lock.shield"
        ),
        ServerPreset(
            name: "Tailscale Direct",
            host: "127.0.0.1:8731",
            systemImage: "point.3.connected.trianglepath.dotted"
        ),
        ServerPreset(name: "Mac Relay", host: "127.0.0.1:8731", systemImage: "desktopcomputer"),
        ServerPreset(name: "Home Wi-Fi", host: "127.0.0.1:8731", systemImage: "wifi"),
        ServerPreset(name: "Localhost", host: "127.0.0.1:8731", systemImage: "laptopcomputer"),
    ]

    private var trimmedDraft: String {
        draftURL.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            SectionLabel("Server", systemImage: "server.rack")

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 150), spacing: 8)], spacing: 8) {
                ForEach(presets) { preset in
                    presetButton(preset)
                }
            }

            HStack(spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "link")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.textTertiary)
                    TextField("http://host:8731", text: $draftURL)
                        .font(OpenDeafType.mono)
                        .foregroundStyle(theme.textPrimary)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .submitLabel(.go)
                        .focused($urlFocused)
                        .onSubmit(apply)
                }
                .padding(.horizontal, 12)
                .frame(height: 46)
                .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.isLight ? theme.canvas : theme.canvasDeep.opacity(0.8)))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(urlFocused ? theme.neural.opacity(0.6) : theme.stroke, lineWidth: 1)
                )

                Button(action: apply) {
                    Text("Apply")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(theme.inverseText)
                        .padding(.horizontal, 18)
                        .frame(height: 46)
                        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.isLight ? theme.textPrimary : theme.neural))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: .medium))
                .disabled(trimmedDraft.isEmpty || trimmedDraft == vm.serverURL)
            }
        }
        .glassCard(cornerRadius: 24, padding: 16)
        .onAppear { draftURL = vm.serverURL }
        .onChange(of: vm.serverURL) { _, newValue in
            if !urlFocused { draftURL = newValue }
        }
    }

    private func presetButton(_ preset: ServerPreset) -> some View {
        let normalizedServer = vm.serverURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let isActive = normalizedServer == preset.url || normalizedServer.contains(preset.host)
        return Button {
            OpenDeafHaptics.selection()
            draftURL = preset.url
            vm.updateServerURL(preset.url)
        } label: {
            HStack(spacing: 8) {
                Image(systemName: preset.systemImage)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(isActive ? theme.neuralInk : theme.textSecondary)
                VStack(alignment: .leading, spacing: 1) {
                    Text(preset.name)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                    Text(preset.host)
                        .font(OpenDeafType.monoSmall)
                        .foregroundStyle(theme.textTertiary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity)
            .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(isActive ? theme.neural.opacity(0.12) : theme.cardRaised))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(isActive ? theme.neural.opacity(0.6) : theme.stroke, lineWidth: isActive ? 1.5 : 1)
            )
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: nil))
        .accessibilityLabel("\(preset.name), \(preset.host)")
        .accessibilityAddTraits(isActive ? .isSelected : [])
    }

    private func apply() {
        urlFocused = false
        guard !trimmedDraft.isEmpty else { return }
        OpenDeafHaptics.notification(.success)
        // updateServerURL validates the address and refreshes health itself.
        vm.updateServerURL(trimmedDraft)
    }
}

// MARK: - Preferences

private struct PreferencesCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var showVrmImporter = false

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 10) {
                SectionLabel("Digital signer", systemImage: "figure.stand")
                PillSegmentedControl(
                    items: AvatarRenderStyle.allCases,
                    selection: vm.avatarStyle,
                    tint: theme.neural,
                    title: { $0.title },
                    onSelect: { vm.avatarStyle = $0 }
                )

                HStack(spacing: 8) {
                    Button {
                        OpenDeafHaptics.impact(.light)
                        showVrmImporter = true
                    } label: {
                        Label(vm.customVrmName ?? "Import Custom .vrm", systemImage: "square.and.arrow.down")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                            .lineLimit(1)
                            .padding(.horizontal, 12)
                            .frame(height: 36)
                            .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.cardRaised))
                            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.stroke, lineWidth: 1))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))

                    if vm.customVrmURL != nil {
                        Button {
                            OpenDeafHaptics.selection()
                            vm.resetDefaultVrm()
                        } label: {
                            Text("Reset")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(theme.amberInk)
                                .padding(.horizontal, 12)
                                .frame(height: 36)
                                .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.amber.opacity(0.12)))
                        }
                        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))
                    }
                    Spacer(minLength: 0)
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                SectionLabel("Spoken input", systemImage: "waveform")
                PillSegmentedControl(
                    items: SpokenLanguage.allCases,
                    selection: vm.spokenLanguage,
                    tint: theme.neural,
                    title: { Self.spokenTitle($0) },
                    onSelect: { vm.selectSpokenLanguage($0) }
                )
            }

            VStack(alignment: .leading, spacing: 10) {
                SectionLabel("Written script", systemImage: "character.book.closed")
                PillSegmentedControl(
                    items: WrittenScript.allCases,
                    selection: vm.writtenScript,
                    tint: theme.neural,
                    title: { $0.displayName },
                    onSelect: { vm.selectWrittenScript($0) }
                )
            }

            Rectangle().fill(theme.stroke).frame(height: 1)

            Toggle(isOn: unrestrictedBinding) {
                HStack(spacing: 12) {
                    Image(systemName: vm.unrestrictedLiveMode ? "bolt.fill" : "shield.lefthalf.filled")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(vm.unrestrictedLiveMode ? theme.neuralInk : theme.amberInk)
                        .frame(width: 34, height: 34)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
                        .contentTransition(.symbolEffect(.replace))
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Unrestricted live mode")
                            .font(.system(size: 16, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text("Generate real-time neural signs for any phrase without vocabulary or length limits")
                            .font(.system(size: 13))
                            .foregroundStyle(theme.textSecondary)
                    }
                }
            }
            .tint(theme.isLight ? theme.textPrimary : theme.neural)

            Rectangle().fill(theme.stroke).frame(height: 1)

            Toggle(isOn: daylightBinding) {
                HStack(spacing: 12) {
                    Image(systemName: vm.highContrastLightMode ? "sun.max.fill" : "moon.stars.fill")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(vm.highContrastLightMode ? theme.amberInk : theme.neuralInk)
                        .frame(width: 34, height: 34)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
                        .contentTransition(.symbolEffect(.replace))
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Daylight high contrast")
                            .font(.system(size: 16, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text("Bright canvas and charcoal ink for sunny rooms")
                            .font(.system(size: 13))
                            .foregroundStyle(theme.textSecondary)
                    }
                }
            }
            .tint(theme.isLight ? theme.textPrimary : theme.neural)
        }
        .glassCard(cornerRadius: 24, padding: 16)
        .fileImporter(
            isPresented: $showVrmImporter,
            allowedContentTypes: [UTType(filenameExtension: "vrm") ?? .data]
        ) { result in
            if case .success(let url) = result {
                vm.importCustomVrm(from: url)
            }
        }
    }

    private var unrestrictedBinding: Binding<Bool> {
        Binding(
            get: { vm.unrestrictedLiveMode },
            set: { newValue in
                OpenDeafHaptics.impact(.medium)
                vm.unrestrictedLiveMode = newValue
            }
        )
    }

    private var daylightBinding: Binding<Bool> {
        Binding(
            get: { vm.highContrastLightMode },
            set: { newValue in
                OpenDeafHaptics.impact(.medium)
                withAnimation(.easeInOut(duration: 0.35)) {
                    vm.highContrastLightMode = newValue
                }
            }
        )
    }

    private static func spokenTitle(_ language: SpokenLanguage) -> String {
        switch language {
        case .yue: return "廣東話"
        case .zh: return "普通話"
        case .en: return "English"
        }
    }
}

// MARK: - Guardrails

private struct GuardrailsCard: View {
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            SectionLabel("Guardrails & architecture", systemImage: "checkmark.shield")

            VStack(alignment: .leading, spacing: 8) {
                Text("Playback ladder")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(theme.textPrimary)
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(Array(ladder.enumerated()), id: \.offset) { index, tier in
                            TierBadgePill(tier: tier, compact: true)
                            if index < ladder.count - 1 {
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 9, weight: .bold))
                                    .foregroundStyle(theme.textTertiary)
                            }
                        }
                    }
                }
                .scrollClipDisabled()
                Text("Dad's own recordings always win. Generated signing only plays when the plan is verified.")
                    .font(.system(size: 13))
                    .foregroundStyle(theme.textSecondary)
            }

            GuardrailRow(
                systemImage: "shield.lefthalf.filled",
                tint: theme.crimsonInk,
                title: "Fail-closed safety wall",
                detail: "Medication, dosage, money, legal and emergency content is never signed — caption only, with a human-interpreter reminder."
            )
            GuardrailRow(
                systemImage: "hand.raised.fill",
                tint: theme.personalInk,
                title: "Confirm before speak",
                detail: "Every sentence recognized from Dad's signing is reviewed and editable before it's spoken aloud or sent to AI."
            )
            GuardrailRow(
                systemImage: "lock.iphone",
                tint: theme.neuralInk,
                title: "Private by default",
                detail: "Personal signs stay on this iPhone. Only text and pose features travel — to your own Spark, over your own network."
            )
            GuardrailRow(
                systemImage: "point.3.filled.connected.trianglepath.dotted",
                tint: theme.amberInk,
                title: "Architecture",
                detail: "iPhone (capture · safety lexicon · sign bank)  ⇄  Tailscale / Wi-Fi  ⇄  DGX Spark GB10 (OpenDeaf-BiLM SLG + SLT)."
            )
        }
        .glassCard(cornerRadius: 24, padding: 16)
    }

    private var ladder: [PlaybackTier] {
        [.personalClip, .neuralBiLM, .composedPreview, .captionOnly]
    }
}

private struct GuardrailRow: View {
    var systemImage: String
    var tint: Color
    var title: String
    var detail: String
    @Environment(\.odTheme) private var theme

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: systemImage)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(tint)
                .frame(width: 32, height: 32)
                .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(theme.textPrimary)
                Text(detail)
                    .font(.system(size: 13))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .combine)
    }
}
