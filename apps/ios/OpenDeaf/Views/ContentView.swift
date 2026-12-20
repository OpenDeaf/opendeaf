import SwiftUI

/// Root container: full-bleed themed studio canvas hosting the single effortless `SignStageView`
/// plus an unobtrusive auto-dismissing top status toast. Propagates both `odTheme` and live
/// `odLang` (`AppLanguage`) throughout the entire view hierarchy and modal presentations.
struct ContentView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        let theme = OpenDeafTheme(isLight: vm.highContrastLightMode)

        ZStack {
            theme.canvas.ignoresSafeArea()

            SignStageView()
        }
        .overlay(alignment: .top) { bannerOverlay }
        .animation(.easeInOut(duration: 0.3), value: vm.highContrastLightMode)
        .animation(.easeInOut(duration: 0.2), value: vm.appLanguage)
        .environment(\.odTheme, theme)
        .environment(\.odLang, vm.appLanguage)
        .environment(\.locale, Locale(identifier: vm.appLanguage.rawValue))
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { vm.applicationDidEnterBackground() }
        }
        .preferredColorScheme(theme.isLight ? .light : .dark)
        .tint(theme.isLight ? theme.neuralInk : theme.neural)
        #if DEBUG && targetEnvironment(simulator)
        .task {
            vm.applyDebugPreviewSceneIfNeeded()
        }
        #endif
    }

    @ViewBuilder
    private var bannerOverlay: some View {
        if let banner = vm.statusBanner, !banner.isEmpty {
            StatusToast(banner)
                .padding(.horizontal, 18)
                .padding(.top, 58)
                .frame(maxWidth: 520)
                .transition(.move(edge: .top).combined(with: .opacity))
                .onTapGesture { hide(banner) }
                .task(id: banner) {
                    do { try await Task.sleep(for: .seconds(4)) } catch { return }
                    hide(banner)
                }
                .accessibilityAddTraits(.updatesFrequently)
        }
    }

    private func hide(_ banner: String) {
        withAnimation(.spring(response: 0.36, dampingFraction: 0.86)) {
            if vm.statusBanner == banner { vm.dismissNotice() }
        }
    }
}
