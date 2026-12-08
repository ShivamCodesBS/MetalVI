import SwiftUI

struct ContentView: View {
    @EnvironmentObject var appState: AppState

    var body: some View {
        ZStack {
            VStack(spacing: 0) {
                HStack(spacing: 0) {
                    glassSidebar
                    Divider().overlay(Color.white.opacity(0.10))
                    mainCanvas
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                if let progress = appState.warmup {
                    Divider().overlay(Color.white.opacity(0.14))
                    WarmupBottomBar(progress: progress)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
            .animation(.easeOut(duration: 0.2), value: appState.warmup != nil)
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            // Floating Toast Banner
            if let banner = appState.statusBanner {
                VStack {
                    HStack(spacing: 10) {
                        Image(systemName: banner.isError ? "xmark.octagon.fill" : "checkmark.circle.fill")
                            .foregroundStyle(banner.isError ? VicePalette.crimson : VicePalette.emerald)
                            .font(.system(size: 16, weight: .bold))
                        VStack(alignment: .leading, spacing: 1) {
                            Text(banner.title)
                                .font(.system(size: 12.5, weight: .bold))
                                .foregroundStyle(.white)
                            Text(banner.detail)
                                .font(.system(size: 11.5))
                                .foregroundStyle(.white.opacity(0.75))
                                .lineLimit(2)
                        }
                        Spacer(minLength: 8)
                        Button {
                            appState.statusBanner = nil
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(.white.opacity(0.6))
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                    .frame(maxWidth: 460)
                    .glassCard(cornerRadius: 16, tintOpacity: 0.55)
                    .padding(.top, 16)
                    Spacer()
                }
                .transition(.move(edge: .top).combined(with: .opacity))
                .zIndex(3)
            }

            // The game starting, the shader warm-up, a data move
            ActivityOverlays()
                .zIndex(2)
        }
        .background(AmbientBackdropView(splashImage: appState.splashImage))
        .frame(minWidth: 1020, minHeight: 660)
        .sheet(isPresented: $appState.showOnboarding) {
            OnboardingView()
                .environmentObject(appState)
        }
        .alert("Game Session Ended", isPresented: $appState.showPostGameCollectPrompt) {
            Button("Collect Data Now") {
                appState.selectedTab = .collector
                appState.quickCollectLatest()
            }
            Button("Open Collector Tab") {
                appState.selectedTab = .collector
            }
            Button("Later", role: .cancel) {}
        } message: {
            Text("Would you like to package the logs, env vars, and screenshots from your session into a dated zip file to send to the developer?")
        }
    }

    private var capriBrandImage: NSImage? {
        if let url = Bundle.main.url(forResource: "CapriLogo", withExtension: "png") {
            return NSImage(contentsOf: url)
        }
        return nil
    }

    // MARK: - Glass Sidebar
    private var glassSidebar: some View {
        VStack(alignment: .leading, spacing: 14) {
            // App Brand Header (clears traffic lights cleanly)
            HStack(spacing: 10) {
                if let brandImg = capriBrandImage {
                    Image(nsImage: brandImg)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: 36, height: 36)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(Color.white.opacity(0.32), lineWidth: 0.9)
                        )
                        .shadow(color: VicePalette.magenta.opacity(0.30), radius: 8, y: 2)
                } else {
                    ZStack {
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(VicePalette.accentGradient)
                            .frame(width: 36, height: 36)
                        Text("C")
                            .font(.system(size: 16, weight: .black, design: .rounded))
                            .foregroundStyle(.white)
                    }
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text("MetalVI (Capri)")
                        .font(.system(size: 15, weight: .heavy, design: .rounded))
                        .foregroundStyle(.white)
                    Text("Metal Launcher")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.55))
                }
            }
            .padding(.top, 34)
            .padding(.horizontal, 12)

            Divider().overlay(Color.white.opacity(0.10))
                .padding(.horizontal, 12)

            // Navigation items
            VStack(spacing: 6) {
                ForEach(AppTab.allCases) { tab in
                    let isSelected = appState.selectedTab == tab
                    Button {
                        withAnimation(.easeInOut(duration: 0.16)) {
                            appState.selectedTab = tab
                        }
                    } label: {
                        HStack(spacing: 10) {
                            Image(systemName: tab.icon)
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(isSelected ? VicePalette.cyan : .white.opacity(0.68))
                                .frame(width: 20)
                            Text(tab.rawValue)
                                .font(.system(size: 13, weight: isSelected ? .bold : .medium, design: .rounded))
                                .foregroundStyle(isSelected ? .white : .white.opacity(0.75))
                            Spacer()
                            if tab == .settings && appState.modifiedEnvCount > 0 {
                                Text("\(appState.modifiedEnvCount)")
                                    .font(.system(size: 10, weight: .bold))
                                    .foregroundStyle(.white)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Capsule().fill(VicePalette.amber.opacity(0.75)))
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 9)
                        .background(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .fill(isSelected ? Color.white.opacity(0.14) : Color.clear)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                                        .strokeBorder(isSelected ? Color.white.opacity(0.24) : Color.clear, lineWidth: 1)
                                )
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 10)

            Spacer()

            // ROM Status Footer Card in Sidebar
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(appState.validationReport?.isPlayable == true ? VicePalette.emerald : VicePalette.crimson)
                        .frame(width: 8, height: 8)
                    Text(appState.validationReport?.isPlayable == true ? "ROM Ready" : "ROM Check Needed")
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundStyle(.white)
                }

                Text(appState.config.dumpFolderPath ?? "No dump folder")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.55))
                    .lineLimit(2)
                    .truncationMode(.middle)

                Button {
                    appState.showOnboarding = true
                } label: {
                    Text("Change / Verify ROM")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(VicePalette.cyan)
                }
                .buttonStyle(.plain)
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .glassCard(cornerRadius: 14, tintOpacity: 0.25)
            .padding(12)
        }
        .frame(width: 210)
        .background(Color.black.opacity(0.22))
    }

    // MARK: - Main Content Canvas
    @ViewBuilder
    private var mainCanvas: some View {
        Group {
            switch appState.selectedTab {
            case .play:
                PlayHubView()
            case .settings:
                SettingsView()
            case .collector:
                CollectorView()
            case .controls:
                ControlsView()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}
