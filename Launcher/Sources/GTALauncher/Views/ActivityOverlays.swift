import AppKit
import Combine
import SwiftUI

/// What covers the window while Capri is busy with something the user started: the game
/// starting, the shader warm-up, a move of the data folder, and the questions and results
/// that go with them.
struct ActivityOverlays: View {
    @EnvironmentObject var appState: AppState

    private var anythingShown: Bool {
        appState.launchStage != nil || appState.showWarmupPrompt
            || appState.warmupSummary != nil || appState.dataMoveText != nil
    }

    var body: some View {
        ZStack {
            if anythingShown {
                Color.black.opacity(0.58)
                    .ignoresSafeArea()
                    .transition(.opacity)
                    // (Clicks do not reach the window under it.)
                    .contentShape(Rectangle())
                    .onTapGesture {}

                Group {
                    if let stage = appState.launchStage {
                        LaunchCard(stage: stage)
                    } else if let text = appState.dataMoveText {
                        BusyCard(title: "Moving Capri's data", text: text)
                    } else if let summary = appState.warmupSummary {
                        WarmupSummaryCard(summary: summary)
                    } else if appState.showWarmupPrompt {
                        WarmupPromptCard()
                    }
                }
                .transition(.scale(scale: 0.96).combined(with: .opacity))
            }
        }
        .animation(.easeOut(duration: 0.22), value: anythingShown)
    }
}

// MARK: - The game starting

private struct LaunchCard: View {
    @EnvironmentObject var appState: AppState
    let stage: AppState.LaunchStage

    private let steps: [(AppState.LaunchStage, String, String)] = [
        (.preparing, "Getting things ready", "The save, the settings and the Metal compiler"),
        (.starting, "Starting the game", "The runtime loads the game's program"),
        (.opening, "Opening the game window", "It appears in a moment")
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 14) {
                PulsingPlayMark(done: stage == .shown)
                VStack(alignment: .leading, spacing: 3) {
                    Text(stage == .shown ? "The game is on screen" : "Starting \(appState.validationReport?.gameTitle ?? "the game")")
                        .font(.system(size: 19, weight: .heavy, design: .rounded))
                        .foregroundStyle(.white)
                    Text(stage == .shown ? "Have fun." : "This takes a few seconds.")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(.white.opacity(0.7))
                }
                Spacer()
            }

            VStack(alignment: .leading, spacing: 12) {
                ForEach(steps, id: \.0) { step in
                    HStack(spacing: 12) {
                        stepMark(for: step.0)
                            .frame(width: 20, height: 20)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(step.1)
                                .font(.system(size: 13.5, weight: .semibold))
                                .foregroundStyle(.white.opacity(step.0 <= stage ? 1 : 0.45))
                            Text(step.2)
                                .font(.system(size: 11.5))
                                .foregroundStyle(.white.opacity(step.0 <= stage ? 0.62 : 0.3))
                        }
                    }
                }
            }

            SweepBar(done: stage == .shown)
        }
        .padding(24)
        .frame(width: 430)
        .glassCard(cornerRadius: 22, tintOpacity: 0.6)
    }

    @ViewBuilder
    private func stepMark(for step: AppState.LaunchStage) -> some View {
        if step < stage {
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 17, weight: .bold))
                .foregroundStyle(VicePalette.emerald)
        } else if step == stage {
            ProgressView()
                .controlSize(.small)
        } else {
            Circle()
                .strokeBorder(Color.white.opacity(0.28), lineWidth: 1.5)
                .frame(width: 15, height: 15)
        }
    }
}

/// The play mark, breathing while the game starts.
private struct PulsingPlayMark: View {
    let done: Bool
    @ViewState private var pulse = false

    var body: some View {
        ZStack {
            Circle()
                .fill(VicePalette.playGradient)
                .frame(width: 52, height: 52)
                .scaleEffect(pulse && !done ? 1.12 : 1.0)
                .opacity(pulse && !done ? 0.75 : 1.0)
                .shadow(color: VicePalette.magenta.opacity(0.55), radius: pulse ? 18 : 8)
            Image(systemName: done ? "checkmark" : "play.fill")
                .font(.system(size: 20, weight: .black))
                .foregroundStyle(.white)
        }
        .onAppear {
            withAnimation(.easeInOut(duration: 0.85).repeatForever(autoreverses: true)) {
                pulse = true
            }
        }
    }
}

/// A bar with a light running along it: something is going on, with no known end.
private struct SweepBar: View {
    let done: Bool
    @ViewState private var phase: CGFloat = -0.35

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.white.opacity(0.10))
                if done {
                    Capsule().fill(VicePalette.emerald)
                } else {
                    Capsule()
                        .fill(VicePalette.playGradient)
                        .frame(width: geo.size.width * 0.35)
                        .offset(x: geo.size.width * phase)
                }
            }
            .clipShape(Capsule())
        }
        .frame(height: 6)
        .onAppear {
            withAnimation(.linear(duration: 1.15).repeatForever(autoreverses: false)) {
                phase = 1.0
            }
        }
    }
}

// MARK: - The shader warm-up (non-blocking bottom bar)

struct WarmupBottomBar: View {
    @EnvironmentObject var appState: AppState
    let progress: ShaderWarmupService.Progress

    @ViewState private var isLogExpanded = false
    @ViewState private var logLines: [String] = []
    @ViewState private var copiedFeedback = false

    private let refreshTimer = Timer.publish(every: 1.0, on: .main, in: .common).autoconnect()
    private static let maxTailLines = 80
    private static let maxTailBytes: UInt64 = 64 * 1024

    private var logURL: URL {
        CapriData.warmupURL.appendingPathComponent("warmup.log")
    }

    private var timeText: String {
        guard progress.cap > 0 else { return "" }
        let left = max(0, progress.cap - progress.elapsed)
        return left >= 60 ? "~\(Int((Double(left) / 60).rounded(.up))) min left" : "\(left)s left"
    }

    var body: some View {
        VStack(spacing: 0) {
            if isLogExpanded {
                logDrawer
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                Divider().overlay(Color.white.opacity(0.12))
            }

            HStack(spacing: 14) {
                HStack(spacing: 8) {
                    Image(systemName: "flame.fill")
                        .font(.system(size: 14, weight: .bold))
                        .foregroundStyle(VicePalette.amber)
                    Text(progress.pass > 1 ? "Preparing shaders (start \(progress.pass))" : "Preparing shaders")
                        .font(.system(size: 12.5, weight: .bold, design: .rounded))
                        .foregroundStyle(.white)
                }
                .fixedSize()

                VStack(alignment: .leading, spacing: 4) {
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.12))
                            Capsule()
                                .fill(VicePalette.playGradient)
                                .frame(width: max(8, geo.size.width * progress.fraction))
                                .animation(.linear(duration: 1.0), value: progress.fraction)
                        }
                    }
                    .frame(height: 6)

                    HStack(spacing: 8) {
                        Text(progress.detail)
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(.white.opacity(0.78))
                            .lineLimit(1)
                            .truncationMode(.tail)
                        if !progress.note.isEmpty {
                            Text("• \(progress.note)")
                                .font(.system(size: 11, weight: .medium))
                                .foregroundStyle(VicePalette.amber.opacity(0.95))
                                .lineLimit(1)
                                .truncationMode(.tail)
                        }
                        Spacer(minLength: 8)
                        if !timeText.isEmpty {
                            Text(timeText)
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(.white.opacity(0.6))
                        }
                    }
                }

                Toggle("Auto-launch", isOn: $appState.config.autoLaunchAfterWarmup)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.white.opacity(0.88))
                    .fixedSize()
                    .help("Launch the game automatically when shaders finish prewarming")

                Button {
                    withAnimation(.easeInOut(duration: 0.2)) {
                        isLogExpanded.toggle()
                    }
                    if isLogExpanded {
                        reloadLog()
                    }
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: isLogExpanded ? "chevron.down" : "chevron.up")
                            .font(.system(size: 10, weight: .bold))
                        Text(isLogExpanded ? "Hide Log" : "Show Log")
                            .font(.system(size: 11.5, weight: .semibold))
                    }
                }
                .buttonStyle(GlassActionButtonStyle())
                .help(isLogExpanded ? "Collapse live shader warm-up log" : "Expand live shader warm-up log")

                Button("Stop") { appState.stopWarmup() }
                    .buttonStyle(GlassActionButtonStyle(tint: VicePalette.crimson))
                    .help("Stop preparing shaders (progress compiled so far is kept)")
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 10)
            .background(Color.black.opacity(0.55))
        }
        .onReceive(refreshTimer) { _ in
            if isLogExpanded {
                reloadLog()
            }
        }
        .onChange(of: progress.elapsed) {
            if isLogExpanded {
                reloadLog()
            }
        }
    }

    private var logDrawer: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "terminal.fill")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(VicePalette.cyan)
                Text("warmup.log")
                    .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.88))
                Text("(\(logLines.count) lines)")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.48))
                Spacer()

                Button {
                    let content = logLines.joined(separator: "\n")
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(content, forType: .string)
                    copiedFeedback = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                        copiedFeedback = false
                    }
                } label: {
                    Label(copiedFeedback ? "Copied" : "Copy Log", systemImage: copiedFeedback ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 11, weight: .semibold))
                }
                .buttonStyle(GlassActionButtonStyle())
                .disabled(logLines.isEmpty)

                Button {
                    NSWorkspace.shared.open(logURL)
                } label: {
                    Label("Open Log", systemImage: "arrow.up.forward.square")
                        .font(.system(size: 11, weight: .semibold))
                }
                .buttonStyle(GlassActionButtonStyle())
                .help("Open \(logURL.path) in the default log viewer")
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 7)
            .background(Color.black.opacity(0.72))

            Divider().overlay(Color.white.opacity(0.08))

            ScrollViewReader { proxy in
                ScrollView(.vertical) {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        if logLines.isEmpty {
                            Text("Waiting for warm-up output…")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(.white.opacity(0.45))
                                .padding(.vertical, 4)
                        } else {
                            ForEach(Array(logLines.enumerated()), id: \.offset) { idx, line in
                                Text(line)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundStyle(.white.opacity(0.86))
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .textSelection(.enabled)
                                    .id(idx)
                            }
                        }
                        Color.clear
                            .frame(height: 1)
                            .id("warmup-log-bottom")
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                }
                .frame(height: 220)
                .background(Color.black.opacity(0.68))
                .onChange(of: logLines.count) {
                    proxy.scrollTo("warmup-log-bottom", anchor: .bottom)
                }
                .onChange(of: logLines.last) {
                    proxy.scrollTo("warmup-log-bottom", anchor: .bottom)
                }
                .onAppear {
                    proxy.scrollTo("warmup-log-bottom", anchor: .bottom)
                }
            }
        }
    }

    private func reloadLog() {
        let url = logURL
        guard let handle = try? FileHandle(forReadingFrom: url) else {
            logLines = []
            return
        }
        defer { try? handle.close() }
        let size = (try? handle.seekToEnd()) ?? 0
        let offset = size > Self.maxTailBytes ? size - Self.maxTailBytes : 0
        try? handle.seek(toOffset: offset)
        let data = (try? handle.readToEnd()) ?? Data()
        let raw = String(decoding: data, as: UTF8.self)
        let cleaned = raw.replacingOccurrences(
            of: "\u{1B}\\[[0-9;?]*[ -/]*[@-~]",
            with: "",
            options: .regularExpression
        )
        var lines = cleaned.components(separatedBy: .newlines)
        if offset > 0 && !lines.isEmpty {
            lines.removeFirst()
        }
        while lines.last?.isEmpty == true {
            lines.removeLast()
        }
        if lines.count > Self.maxTailLines {
            lines = Array(lines.suffix(Self.maxTailLines))
        }
        logLines = lines
    }
}

private struct WarmupPromptCard: View {
    @EnvironmentObject var appState: AppState

    var body: some View {
        let again = appState.shaderState == .otherRuntime
        let prepared = appState.shaderState.isPrepared
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "flame.fill")
                    .font(.system(size: 24, weight: .bold))
                    .foregroundStyle(VicePalette.amber)
                Text(prepared ? "Prepare shaders again?" : (again ? "Prepare shaders for this version?" : "Prepare shaders before the first play?"))
                    .font(.system(size: 18, weight: .heavy, design: .rounded))
                    .foregroundStyle(.white)
            }

            Text(again
                 ? "This version of Capri may make the game's shaders anew. Capri can run the opening of the game unseen for about \(ShaderWarmupService.defaultSeconds / 60) minutes so they are compiled before you play; without it the game compiles them while you play and stutters until it has."
                 : "The game's shaders have to be compiled for this Mac once. Capri can run the opening of the game unseen for about \(ShaderWarmupService.defaultSeconds / 60) minutes so that is done before you play; without it the game compiles them while you play and stutters until it has.")
                .font(.system(size: 12.5))
                .foregroundStyle(.white.opacity(0.78))
                .fixedSize(horizontal: false, vertical: true)

            Text("They are kept in \(CapriData.display(CapriData.shaderCacheURL)).")
                .font(.system(size: 11.5, design: .monospaced))
                .foregroundStyle(.white.opacity(0.5))
                .lineLimit(2)
                .truncationMode(.middle)

            Toggle("Auto-launch game when shaders are prewarmed", isOn: $appState.config.autoLaunchAfterWarmup)
                .toggleStyle(.checkbox)
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(.white.opacity(0.9))

            HStack(spacing: 10) {
                Button("Cancel") { appState.showWarmupPrompt = false }
                    .buttonStyle(GlassActionButtonStyle())
                Spacer()
                Button(prepared ? "Just Play" : "Play Without Preparing") { appState.declineWarmupAndPlay() }
                    .buttonStyle(GlassActionButtonStyle())
                Button {
                    appState.startWarmup()
                } label: {
                    Label("Prepare Now", systemImage: "flame.fill")
                        .font(.system(size: 13, weight: .bold))
                        .foregroundStyle(.white)
                }
                .buttonStyle(GlassActionButtonStyle(tint: VicePalette.amber))
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(24)
        .frame(width: 540)
        .glassCard(cornerRadius: 22, tintOpacity: 0.6)
    }
}

private struct WarmupSummaryCard: View {
    @EnvironmentObject var appState: AppState
    let summary: AppState.WarmupSummary

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: summary.isError ? "exclamationmark.triangle.fill" : "checkmark.seal.fill")
                    .font(.system(size: 24, weight: .bold))
                    .foregroundStyle(summary.isError ? VicePalette.crimson : VicePalette.emerald)
                Text(summary.title)
                    .font(.system(size: 18, weight: .heavy, design: .rounded))
                    .foregroundStyle(.white)
            }
            Text(summary.detail)
                .font(.system(size: 12.5))
                .foregroundStyle(.white.opacity(0.78))
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            HStack(spacing: 10) {
                Spacer()
                Button("Close") { appState.warmupSummary = nil }
                    .buttonStyle(GlassActionButtonStyle())
                if appState.validationReport?.isPlayable == true {
                    Button {
                        appState.warmupSummary = nil
                        appState.launchGame()
                    } label: {
                        Label("Play", systemImage: "play.fill")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundStyle(.white)
                    }
                    .buttonStyle(GlassActionButtonStyle(tint: VicePalette.magenta))
                    .keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(24)
        .frame(width: 500)
        .glassCard(cornerRadius: 22, tintOpacity: 0.6)
    }
}

private struct BusyCard: View {
    let title: String
    let text: String

    var body: some View {
        HStack(spacing: 14) {
            ProgressView()
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 15, weight: .bold, design: .rounded))
                    .foregroundStyle(.white)
                Text(text)
                    .font(.system(size: 12))
                    .foregroundStyle(.white.opacity(0.7))
            }
            Spacer()
        }
        .padding(22)
        .frame(width: 420)
        .glassCard(cornerRadius: 20, tintOpacity: 0.6)
    }
}
