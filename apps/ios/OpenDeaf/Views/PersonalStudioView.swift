import SwiftUI

/// Private on-device Family Sign Bank: Dad's own recorded signs always win over generated ones.
struct PersonalStudioView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    @State private var searchText = ""
    @State private var languageFilter: SignLanguage?
    @State private var previewing: PersonalPhrase?
    @State private var pendingDelete: PersonalPhrase?
    @State private var showEnrollment = false
    @Namespace private var filterNamespace

    private var filtered: [PersonalPhrase] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return vm.phrases
            .filter { languageFilter == nil || $0.signLanguage == languageFilter }
            .filter { phrase in
                guard !query.isEmpty else { return true }
                return [phrase.meaningYue, phrase.meaningZh, phrase.meaningEn, phrase.glossHint]
                    .contains { $0.lowercased().contains(query) }
            }
            .sorted { $0.createdAt > $1.createdAt }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                header
                searchBar
                filterBar
                if filtered.isEmpty {
                    emptyState
                } else {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 160, maximum: 280), spacing: 12)], spacing: 12) {
                        ForEach(filtered) { phrase in
                            Button {
                                previewing = phrase
                            } label: {
                                PhraseCard(phrase: phrase, script: vm.writtenScript)
                            }
                            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: .light))
                            .contextMenu {
                                Button {
                                    previewing = phrase
                                } label: {
                                    Label("Preview", systemImage: "play.circle")
                                }
                                Button(role: .destructive) {
                                    pendingDelete = phrase
                                } label: {
                                    Label("Delete", systemImage: "trash")
                                }
                            }
                            .transition(.scale(scale: 0.9).combined(with: .opacity))
                        }
                    }
                    .animation(.spring(response: 0.4, dampingFraction: 0.85), value: filtered.map(\.id))
                }
            }
            .padding(.horizontal, OpenDeafLayout.gutter)
            .padding(.top, 12)
            .padding(.bottom, OpenDeafLayout.tabBarClearance + 64)
            .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
            .frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
        .overlay(alignment: .bottomTrailing) {
            Button {
                OpenDeafHaptics.impact(.medium)
                showEnrollment = true
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "plus").font(.system(size: 16, weight: .bold))
                    Text("Record Personal Sign").font(.system(size: 15, weight: .semibold))
                }
                .foregroundStyle(theme.inverseText)
                .padding(.horizontal, 20)
                .frame(height: 52)
                .background(Capsule().fill(theme.isLight ? theme.personalInk : theme.personal))
                .shadow(color: theme.personal.opacity(theme.isLight ? 0.25 : 0.45), radius: 16, y: 6)
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
            .padding(.trailing, 20)
            .padding(.bottom, OpenDeafLayout.tabBarClearance - 16)
            .accessibilityHint("Opens personal sign enrollment")
        }
        .sheet(item: $previewing) { phrase in
            PhrasePreviewSheet(phrase: phrase)
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)
                .presentationCornerRadius(32)
                .odPresentationChrome(theme)
        }
        .sheet(isPresented: $showEnrollment) {
            EnrollmentSheet()
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
                .presentationCornerRadius(32)
                .odPresentationChrome(theme)
        }
        .confirmationDialog(
            "Delete this personal sign?",
            isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
            titleVisibility: .visible,
            presenting: pendingDelete
        ) { phrase in
            Button("Delete “\(phrase.label(for: vm.writtenScript))”", role: .destructive) {
                OpenDeafHaptics.notification(.warning)
                withAnimation(.spring(response: 0.4, dampingFraction: 0.85)) {
                    vm.deletePhrase(phrase)
                }
                pendingDelete = nil
            }
            Button("Cancel", role: .cancel) { pendingDelete = nil }
        } message: { _ in
            Text("The recording is removed from this iPhone. This can't be undone.")
        }
    }

    // MARK: Sections

    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .lastTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    SectionLabel("Studio", systemImage: "square.grid.2x2.fill")
                    Text("Family Sign Bank")
                        .font(.system(size: 30, weight: .bold))
                        .foregroundStyle(theme.textPrimary)
                }
                Spacer()
                Text("\(vm.phrases.count)")
                    .font(.system(size: 30, weight: .bold, design: .monospaced))
                    .foregroundStyle(theme.personalInk)
                    .contentTransition(.numericText())
                    .accessibilityLabel("\(vm.phrases.count) personal signs")
            }

            HStack(spacing: 8) {
                Image(systemName: "lock.shield.fill")
                    .font(.system(size: 12, weight: .bold))
                Text("100% Private · Stored locally on this iPhone")
                    .font(.system(size: 13, weight: .semibold))
            }
            .foregroundStyle(theme.personalInk)
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(Capsule().fill(theme.personal.opacity(theme.isLight ? 0.1 : 0.12)))
            .overlay(Capsule().strokeBorder(theme.personal.opacity(0.35), lineWidth: 1))
        }
    }

    private var searchBar: some View {
        HStack(spacing: 10) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(theme.textTertiary)
            TextField("Search 粵 · 普 · English · gloss", text: $searchText)
                .font(.system(size: 16))
                .foregroundStyle(theme.textPrimary)
                .autocorrectionDisabled()
                .submitLabel(.search)
            if !searchText.isEmpty {
                Button {
                    searchText = ""
                } label: {
                    Image(systemName: "xmark.circle.fill").foregroundStyle(theme.textTertiary)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Clear search")
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 46)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(theme.card))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(theme.stroke, lineWidth: 1))
    }

    private var filterBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                SelectablePill(title: "All", isSelected: languageFilter == nil, tint: theme.personal,
                               namespace: filterNamespace, groupID: "studioFilter") {
                    select(nil)
                }
                ForEach(SignLanguage.allCases) { language in
                    SelectablePill(title: language.nativeBadge, isSelected: languageFilter == language, tint: theme.personal,
                                   namespace: filterNamespace, groupID: "studioFilter") {
                        select(language)
                    }
                }
            }
            .padding(3)
            .background(Capsule().fill(theme.isLight ? theme.canvasDeep : theme.canvasDeep.opacity(0.8)))
            .overlay(Capsule().strokeBorder(theme.stroke, lineWidth: 1))
        }
        .scrollClipDisabled()
    }

    private func select(_ language: SignLanguage?) {
        guard languageFilter != language else { return }
        OpenDeafHaptics.selection()
        withAnimation(.spring(response: 0.36, dampingFraction: 0.78)) { languageFilter = language }
    }

    private var emptyState: some View {
        VStack(spacing: 14) {
            ZStack {
                Circle().fill(theme.personal.opacity(0.12)).frame(width: 84, height: 84)
                Image(systemName: vm.phrases.isEmpty ? "hand.raised.fingers.spread" : "magnifyingglass")
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(theme.personalInk)
            }
            Text(vm.phrases.isEmpty ? "Teach OpenDeaf Dad's signs" : "No matching signs")
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(theme.textPrimary)
            Text(vm.phrases.isEmpty
                 ? "Record the home signs your family already uses. They play first — before any generated signing — and never leave this phone."
                 : "Try another word or language filter.")
                .font(.system(size: 15))
                .foregroundStyle(theme.textSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 380)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 48)
    }
}

// MARK: - Phrase Card

private struct PhraseCard: View {
    var phrase: PersonalPhrase
    var script: WrittenScript
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                TagChip(phrase.signLanguage.nativeBadge, tint: theme.personalInk)
                Spacer(minLength: 0)
                if phrase.isHighStakes {
                    Image(systemName: "shield.lefthalf.filled")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundStyle(theme.crimsonInk)
                        .accessibilityLabel("High-stakes phrase")
                }
            }

            Text(phrase.label(for: script))
                .font(.system(size: 20, weight: .bold))
                .foregroundStyle(theme.textPrimary)
                .lineLimit(2)
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .leading, spacing: 3) {
                labelRow("粵", phrase.meaningYue)
                labelRow("普", phrase.meaningZh)
                labelRow("EN", phrase.meaningEn)
            }

            Spacer(minLength: 0)

            HStack(spacing: 6) {
                Image(systemName: "film.stack")
                    .font(.system(size: 10, weight: .semibold))
                Text(clipSummary)
                    .font(OpenDeafType.monoSmall)
                    .lineLimit(1)
                Spacer(minLength: 0)
                Image(systemName: "play.circle.fill")
                    .font(.system(size: 22))
                    .foregroundStyle(theme.personal)
            }
            .foregroundStyle(theme.textTertiary)
        }
        .frame(maxWidth: .infinity, minHeight: 176, alignment: .topLeading)
        .glassCard(cornerRadius: 22, padding: 14)
        .accessibilityElement(children: .combine)
        .accessibilityHint("Opens preview")
    }

    @ViewBuilder
    private func labelRow(_ prefix: String, _ value: String) -> some View {
        if !value.isEmpty {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(prefix)
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundStyle(theme.textTertiary)
                    .frame(width: 16, alignment: .leading)
                Text(value)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)
            }
        }
    }

    private var clipSummary: String {
        let count = phrase.clips.count
        let duration = phrase.clips.first?.durationSeconds ?? 0
        return count > 1 ? String(format: "%.1fs ×%d", duration, count) : String(format: "%.1fs", duration)
    }
}

// MARK: - Preview Sheet

private struct PhrasePreviewSheet: View {
    var phrase: PersonalPhrase
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.dismiss) private var dismiss
    @State private var isPlaying = true
    @State private var progress: Double = 0
    @State private var speed: PlaybackSpeed = .normal

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 4) {
                        TierBadgePill(tier: .personalClip, compact: true)
                        Text(phrase.label(for: vm.writtenScript))
                            .font(.system(size: 28, weight: .bold))
                            .foregroundStyle(theme.textPrimary)
                    }
                    Spacer()
                    GlassIconButton(systemName: "xmark", size: 38, accessibilityLabel: "Close") { dismiss() }
                }

                ZStack {
                    RoundedRectangle(cornerRadius: 26, style: .continuous).fill(theme.card)
                    AmbientGlow(color: theme.personal, intensity: 0.8)
                    VRMAvatarStageView(
                        clip: phrase.clips.first,
                        isPlaying: $isPlaying,
                        speed: speed,
                        progress: $progress,
                        isLightSurface: theme.isLight,
                        customVrmURL: vm.customVrmURL
                    )
                }
                .frame(height: 300)
                .clipShape(RoundedRectangle(cornerRadius: 26, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 26, style: .continuous).strokeBorder(theme.personal.opacity(0.3), lineWidth: 1))

                HStack(spacing: 10) {
                    GlassIconButton(
                        systemName: isPlaying ? "pause.fill" : "play.fill",
                        size: 46,
                        tint: theme.personal,
                        filled: true,
                        accessibilityLabel: isPlaying ? "Pause" : "Play"
                    ) {
                        isPlaying.toggle()
                    }
                    GlassIconButton(systemName: "gobackward", size: 40, accessibilityLabel: "Replay") {
                        progress = 0
                        isPlaying = true
                    }
                    TimelineScrubber(progress: $progress, tint: theme.personal)
                }

                PillSegmentedControl(
                    items: PlaybackSpeed.allCases,
                    selection: speed,
                    tint: theme.personal,
                    title: { $0.label },
                    onSelect: { speed = $0 }
                )

                VStack(alignment: .leading, spacing: 10) {
                    meaningRow("廣東話", phrase.meaningYue)
                    meaningRow("普通話", phrase.meaningZh)
                    meaningRow("English", phrase.meaningEn)
                    if !phrase.glossHint.isEmpty {
                        meaningRow("Gloss", phrase.glossHint, mono: true)
                    }
                }
                .glassCard(cornerRadius: 20, padding: 14)

                ReviewActionButton(title: "Play on Sign stage", systemImage: "hand.wave.fill", style: .primary(theme.personal)) {
                    OpenDeafHaptics.impact(.medium)
                    vm.previewPhrase(phrase)
                    dismiss()
                    withAnimation(.spring(response: 0.45, dampingFraction: 0.85)) {
                        vm.selectedTab = .signStage
                    }
                }
            }
            .padding(22)
            .frame(maxWidth: 640)
            .frame(maxWidth: .infinity)
        }
        .background(theme.canvas.ignoresSafeArea())
    }

    @ViewBuilder
    private func meaningRow(_ title: String, _ value: String, mono: Bool = false) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title.uppercased())
                .font(OpenDeafType.label)
                .foregroundStyle(theme.textTertiary)
                .frame(width: 78, alignment: .leading)
            Text(value.isEmpty ? "—" : value)
                .font(mono ? OpenDeafType.mono : .system(size: 16, weight: .medium))
                .foregroundStyle(value.isEmpty ? theme.textTertiary : theme.textPrimary)
            Spacer(minLength: 0)
        }
    }
}

// MARK: - Enrollment Sheet

/// Capture (live or demo) → label in 粵 / 普 / English → save on-device.
private struct EnrollmentSheet: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.dismiss) private var dismiss

    @State private var capturedClip: CanonicalClip?
    @State private var meaningYue = ""
    @State private var meaningZh = ""
    @State private var meaningEn = ""
    @State private var glossHint = ""
    @State private var language: SignLanguage = .family
    @State private var previewPlaying = true
    @State private var previewProgress: Double = 0
    @FocusState private var focusedField: Field?

    private enum Field: Hashable { case yue, zh, en, gloss }

    private var canSave: Bool {
        capturedClip != nil && !(meaningYue + meaningZh + meaningEn).trimmingCharacters(in: .whitespaces).isEmpty
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    stepHeader(number: 1, title: "Capture the sign", done: capturedClip != nil)
                    captureArea
                    captureControls

                    stepHeader(number: 2, title: "Label it", done: canSave)
                    labelsCard

                    stepHeader(number: 3, title: "Sign language", done: true)
                    PillSegmentedControl(
                        items: SignLanguage.allCases,
                        selection: language,
                        tint: theme.personal,
                        title: { $0.nativeBadge },
                        onSelect: { language = $0 }
                    )

                    HStack(spacing: 8) {
                        Image(systemName: "lock.fill").font(.system(size: 11, weight: .bold))
                        Text("Saved only on this iPhone. Never uploaded.")
                            .font(.system(size: 13, weight: .medium))
                    }
                    .foregroundStyle(theme.personalInk)
                    .padding(.top, 4)
                }
                .padding(.horizontal, 22)
                .padding(.top, 8)
                .padding(.bottom, 32)
                .frame(maxWidth: 640)
                .frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(theme.canvas.ignoresSafeArea())
            .navigationTitle("Record Personal Sign")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") {
                        if vm.isRecordingSign { vm.stopSignCapture() }
                        dismiss()
                    }
                    .foregroundStyle(theme.textSecondary)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") { save() }
                        .fontWeight(.semibold)
                        .foregroundStyle(canSave ? theme.personalInk : theme.textTertiary)
                        .disabled(!canSave)
                }
            }
        }
        .onAppear { language = vm.signLanguage }
        .onChange(of: vm.pendingSltReview) { _, review in
            guard let review else { return }
            adopt(review.capturedClip, suggestedText: review.text)
            vm.dismissPendingSlt()
        }
    }

    // MARK: Capture

    private var captureArea: some View {
        ZStack {
            if let clip = capturedClip {
                RoundedRectangle(cornerRadius: 24, style: .continuous).fill(theme.card)
                AmbientGlow(color: theme.personal, intensity: 0.7)
                VRMAvatarStageView(
                    clip: clip,
                    isPlaying: $previewPlaying,
                    speed: .normal,
                    progress: $previewProgress,
                    isLightSurface: theme.isLight,
                    customVrmURL: vm.customVrmURL
                )
                VStack {
                    HStack {
                        TagChip("Captured · \(clip.frames.count) frames", systemImage: "checkmark", tint: theme.personalInk)
                        Spacer()
                    }
                    Spacer()
                }
                .padding(12)
                .transition(.opacity)
            } else {
                let session = vm.previewSession
                if session != nil {
                    CameraPreviewView(session: session)
                } else {
                    StudioGridBackground(accent: theme.personal)
                }
                LivePoseOverlayCanvas(overlay: vm.liveOverlay)
                if vm.isRecordingSign {
                    VStack {
                        HStack {
                            HStack(spacing: 4) {
                                PulseStatusDot(color: theme.amber, size: 6).frame(width: 14, height: 14)
                                Text("REC · F\(vm.liveOverlay.frameCount)")
                                    .font(OpenDeafType.monoSmall)
                                    .foregroundStyle(Color.white)
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Capsule().fill(Color.black.opacity(0.5)))
                            Spacer()
                        }
                        Spacer()
                    }
                    .padding(12)
                }
            }
        }
        .frame(height: 260)
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .strokeBorder(capturedClip != nil ? theme.personal.opacity(0.5) : theme.stroke, lineWidth: 1)
        )
        .animation(.easeInOut(duration: 0.3), value: capturedClip?.id)
    }

    @ViewBuilder
    private var captureControls: some View {
        if capturedClip != nil {
            ReviewActionButton(title: "Re-capture", systemImage: "arrow.counterclockwise", style: .tertiary) {
                capturedClip = nil
            }
        } else {
            VStack(spacing: 10) {
                HStack(spacing: 10) {
                    ReviewActionButton(
                        title: vm.isRecordingSign ? "Stop" : "Record live",
                        systemImage: vm.isRecordingSign ? "stop.fill" : "record.circle",
                        style: .primary(vm.isRecordingSign ? theme.amber : theme.personal)
                    ) {
                        if vm.isRecordingSign {
                            OpenDeafHaptics.notification(.success)
                            vm.stopSignCapture()
                        } else {
                            OpenDeafHaptics.impact(.heavy)
                            vm.startSignCapture()
                        }
                    }
                    ReviewActionButton(title: "Demo clip", systemImage: "wand.and.stars", style: .secondary(theme.personal)) {
                        OpenDeafHaptics.impact(.medium)
                        vm.runDemoSignCapture()
                    }
                    .disabled(vm.isRecordingSign)
                }

                if let stageClip = vm.activeClip, !vm.isRecordingSign {
                    Button {
                        adopt(stageClip, suggestedText: nil)
                    } label: {
                        Label("Use the clip currently on the Sign stage", systemImage: "hand.wave")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.textSecondary)
                    }
                    .buttonStyle(.plain)
                    .padding(.top, 2)
                }
            }
            .animation(.spring(response: 0.35, dampingFraction: 0.85), value: vm.isRecordingSign)
        }
    }

    // MARK: Labels

    private var labelsCard: some View {
        VStack(spacing: 0) {
            labelField("廣東話", placeholder: "例如：屋企食飯", text: $meaningYue, field: .yue)
            divider
            labelField("普通话", placeholder: "例如：在家吃饭", text: $meaningZh, field: .zh)
            divider
            labelField("English", placeholder: "e.g. dinner at home", text: $meaningEn, field: .en)
            divider
            labelField("Gloss", placeholder: "optional · HOME EAT", text: $glossHint, field: .gloss, mono: true)
        }
        .glassCard(cornerRadius: 20, padding: 4)
    }

    private var divider: some View {
        Rectangle().fill(theme.stroke).frame(height: 1).padding(.leading, 96)
    }

    private func labelField(_ title: String, placeholder: String, text: Binding<String>, field: Field, mono: Bool = false) -> some View {
        HStack(spacing: 12) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(focusedField == field ? theme.personalInk : theme.textTertiary)
                .frame(width: 72, alignment: .leading)
            TextField(placeholder, text: text)
                .font(mono ? OpenDeafType.mono : .system(size: 17, weight: .medium))
                .foregroundStyle(theme.textPrimary)
                .focused($focusedField, equals: field)
                .submitLabel(field == .gloss ? .done : .next)
                .textInputAutocapitalization(mono ? .characters : .sentences)
                .onSubmit { advance(from: field) }
        }
        .padding(.horizontal, 12)
        .frame(height: 52)
    }

    private func advance(from field: Field) {
        switch field {
        case .yue: focusedField = .zh
        case .zh: focusedField = .en
        case .en: focusedField = .gloss
        case .gloss: focusedField = nil
        }
    }

    private func stepHeader(number: Int, title: String, done: Bool) -> some View {
        HStack(spacing: 10) {
            ZStack {
                Circle()
                    .fill(done ? theme.personal : theme.cardRaised)
                    .frame(width: 24, height: 24)
                if done {
                    Image(systemName: "checkmark")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(theme.inverseText)
                } else {
                    Text("\(number)")
                        .font(.system(size: 12, weight: .bold, design: .monospaced))
                        .foregroundStyle(theme.textSecondary)
                }
            }
            Text(title)
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(theme.textPrimary)
        }
        .animation(.spring(response: 0.35, dampingFraction: 0.75), value: done)
    }

    // MARK: Actions

    private func adopt(_ clip: CanonicalClip, suggestedText: String?) {
        OpenDeafHaptics.notification(.success)
        withAnimation(.spring(response: 0.4, dampingFraction: 0.85)) {
            capturedClip = clip
            previewProgress = 0
            previewPlaying = true
        }
        if let text = suggestedText?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty {
            switch vm.writtenScript {
            case .zhHantHK: if meaningYue.isEmpty { meaningYue = text }
            case .zhHans: if meaningZh.isEmpty { meaningZh = text }
            case .en: if meaningEn.isEmpty { meaningEn = text }
            }
        }
    }

    private func save() {
        guard let clip = capturedClip else { return }
        vm.enrollPersonalPhrase(
            meaningYue: meaningYue.trimmingCharacters(in: .whitespacesAndNewlines),
            meaningZh: meaningZh.trimmingCharacters(in: .whitespacesAndNewlines),
            meaningEn: meaningEn.trimmingCharacters(in: .whitespacesAndNewlines),
            glossHint: glossHint.trimmingCharacters(in: .whitespacesAndNewlines),
            signLanguage: language,
            clip: clip
        )
        OpenDeafHaptics.notification(.success)
        dismiss()
    }
}
