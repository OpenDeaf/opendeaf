import SwiftUI

/// Root container: themed canvas, the active tab, a floating frosted tab bar, and a status toast.
struct ContentView: View {
    @EnvironmentObject private var vm: AppViewModel
    @State private var dismissedBanner: String?

    var body: some View {
        let theme = OpenDeafTheme(isLight: vm.highContrastLightMode)

        ZStack {
            theme.canvas.ignoresSafeArea()

            Group {
                switch vm.selectedTab {
                case .signStage: SignStageView()
                case .cameraSigner: CameraSignerView()
                case .studio: PersonalStudioView()
                case .settings: SettingsSheetView()
                }
            }
            .id(vm.selectedTab)
            .transition(.opacity.combined(with: .scale(scale: 0.995)))
        }
        .overlay(alignment: .bottom) {
            FloatingTabBar(selection: tabBinding)
                .padding(.horizontal, 20)
                .padding(.bottom, 6)
                .ignoresSafeArea(.keyboard, edges: .bottom)
        }
        .overlay(alignment: .top) { bannerOverlay }
        .animation(.spring(response: 0.4, dampingFraction: 0.86), value: vm.selectedTab)
        .animation(.easeInOut(duration: 0.35), value: vm.highContrastLightMode)
        .environment(\.odTheme, theme)
        .preferredColorScheme(theme.isLight ? .light : .dark)
        .tint(theme.isLight ? theme.neuralInk : theme.neural)
        .onChange(of: vm.statusBanner) { _, newValue in
            if newValue == nil { dismissedBanner = nil }
        }
    }

    private var tabBinding: Binding<AppTab> {
        Binding(
            get: { vm.selectedTab },
            set: { vm.selectedTab = $0 }
        )
    }

    @ViewBuilder
    private var bannerOverlay: some View {
        if let banner = vm.statusBanner, banner != dismissedBanner {
            StatusToast(banner)
                .padding(.horizontal, 20)
                .padding(.top, 6)
                .frame(maxWidth: 560)
                .transition(.move(edge: .top).combined(with: .opacity))
                .onTapGesture { hide(banner) }
                .task(id: banner) {
                    try? await Task.sleep(for: .seconds(3.5))
                    hide(banner)
                }
                .accessibilityAddTraits(.updatesFrequently)
        }
    }

    private func hide(_ banner: String) {
        withAnimation(.spring(response: 0.4, dampingFraction: 0.85)) {
            dismissedBanner = banner
        }
    }
}

// MARK: - Floating Tab Bar

struct FloatingTabBar: View {
    @Binding var selection: AppTab
    @Environment(\.odTheme) private var theme
    @Namespace private var namespace

    var body: some View {
        HStack(spacing: 4) {
            ForEach(AppTab.allCases) { tab in
                tabButton(tab)
            }
        }
        .padding(5)
        .background {
            Capsule().fill(.ultraThinMaterial)
            Capsule().fill(theme.card.opacity(theme.isLight ? 0.75 : 0.7))
        }
        .overlay(Capsule().strokeBorder(theme.strokeStrong.opacity(theme.isLight ? 0.6 : 0.8), lineWidth: 1))
        .shadow(color: Color.black.opacity(theme.isLight ? 0.12 : 0.5), radius: 24, y: 10)
        .frame(maxWidth: 460)
    }

    private func tabButton(_ tab: AppTab) -> some View {
        let isSelected = selection == tab
        return Button {
            guard !isSelected else { return }
            OpenDeafHaptics.selection()
            withAnimation(.spring(response: 0.38, dampingFraction: 0.8)) {
                selection = tab
            }
        } label: {
            VStack(spacing: 3) {
                Image(systemName: tab.systemImage)
                    .font(.system(size: 17, weight: .semibold))
                    .symbolEffect(.bounce, value: isSelected)
                Text(tab.title)
                    .font(.system(size: 11, weight: .semibold))
                    .lineLimit(1)
            }
            .foregroundStyle(isSelected ? selectedInk : theme.textTertiary)
            .frame(maxWidth: .infinity)
            .frame(height: 52)
            .background {
                if isSelected {
                    Capsule()
                        .fill(theme.isLight ? theme.textPrimary : theme.neural.opacity(0.16))
                        .overlay(Capsule().strokeBorder(theme.isLight ? Color.clear : theme.neural.opacity(0.4), lineWidth: 1))
                        .matchedGeometryEffect(id: "tabSelection", in: namespace)
                }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.92, haptic: nil))
        .accessibilityLabel(tab.title)
        .accessibilityAddTraits(isSelected ? [.isSelected, .isButton] : .isButton)
    }

    private var selectedInk: Color {
        theme.isLight ? theme.inverseText : theme.neuralInk
    }
}
