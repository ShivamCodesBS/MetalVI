import SwiftUI
import AppKit

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)

        DispatchQueue.main.async {
            for window in NSApp.windows {
                window.titlebarAppearsTransparent = true
                window.titleVisibility = .hidden
                window.isOpaque = false
                window.backgroundColor = .clear
                window.isMovableByWindowBackground = true
                window.styleMask.insert(.fullSizeContentView)
                window.appearance = NSAppearance(named: .darkAqua)
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        // (A warm-up pass is Capri's own child: it does not outlive Capri.)
        ShaderWarmupService.endRunningPass()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct GTALauncherApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @StateObject private var appState = AppState()

    var body: some Scene {
        WindowGroup("MetalVI (Capri)") {
            ContentView()
                .environmentObject(appState)
                .preferredColorScheme(.dark)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1140, height: 740)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandMenu("Game") {
                Button("Play Game") {
                    appState.playTapped()
                }
                .keyboardShortcut("p", modifiers: [.command, .shift])

                Button("Collect Data (1-Click Zip)") {
                    appState.quickCollectLatest()
                }
                .keyboardShortcut("d", modifiers: [.command, .shift])

                Divider()

                Button("Verify / Change Dump ROM…") {
                    appState.showOnboarding = true
                }
                .keyboardShortcut("o", modifiers: [.command])

                Button("Reset All Settings to Recommended") {
                    appState.resetAllToRecommended()
                }
            }
        }
    }
}
