import SwiftUI

/// Root container: full-bleed themed studio canvas hosting the single effortless `SignStageView`
/// plus an unobtrusive auto-dismissing top status toast. Secondary experiences (Document / PDF,
/// Camera Sign Capture, Saved Phrases Studio, Model Picker, Developer Lab, Settings) open cleanly
/// as native sheets or covers without a heavy bottom tab bar fighting the composer.
struct ContentView: View {
    @EnvironmentObject private var vm: AppViewModel
    @State private var dismissedBanner: String?

    var body: some View {
        let theme = OpenDeafTheme(isLight: vm.highContrastLightMode)

        ZStack {
            theme.canvas.ignoresSafeArea()

            SignStageView()
        }
        .overlay(alignment: .top) { bannerOverlay }
        .animation(.easeInOut(duration: 0.3), value: vm.highContrastLightMode)
        .environment(\.odTheme, theme)
        .preferredColorScheme(theme.isLight ? .light : .dark)
        .tint(theme.isLight ? theme.neuralInk : theme.neural)
        .onChange(of: vm.statusBanner) { _, newValue in
            if newValue == nil { dismissedBanner = nil }
        }
    }

    @ViewBuilder
    private var bannerOverlay: some View {
        if let banner = vm.statusBanner, !banner.isEmpty, banner != dismissedBanner {
            StatusToast(banner)
                .padding(.horizontal, 18)
                .padding(.top, 58)
                .frame(maxWidth: 520)
                .transition(.move(edge: .top).combined(with: .opacity))
                .onTapGesture { hide(banner) }
                .task(id: banner) {
                    try? await Task.sleep(for: .seconds(3.2))
                    hide(banner)
                }
                .accessibilityAddTraits(.updatesFrequently)
        }
    }

    private func hide(_ banner: String) {
        withAnimation(.spring(response: 0.36, dampingFraction: 0.86)) {
            dismissedBanner = banner
        }
    }
}
