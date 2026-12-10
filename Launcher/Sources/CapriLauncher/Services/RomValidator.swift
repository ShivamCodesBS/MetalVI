import Foundation

enum CheckSeverity: String {
    case ok
    case warning
    case missing
}

struct RomCheckItem: Identifiable {
    let id: String
    let label: String
    let detail: String
    let required: Bool
    let severity: CheckSeverity
    let sizeBytes: Int64?
}

struct DetectedBinary: Identifiable, Hashable {
    let id: String
    let path: String
    let worktree: String
    let profile: String
    let modifiedAt: Date
    let isRecommended: Bool

    var displayName: String {
        "\(worktree) (\(profile))" + (isRecommended ? " ★" : "")
    }
}

struct RomValidationReport {
    let folderPath: String
    let executablePath: String?
    let gameTitle: String
    let gameVersion: String
    let items: [RomCheckItem]
    let totalVerifiedBytes: Int64
    let detectedBinaries: [DetectedBinary]
    let defaultBinaryPath: String?
    let splashImagePath: String?
    let logoImagePath: String?
    let saveStates: [String]
    let checkedAt: Date

    var isPlayable: Bool {
        !items.contains(where: { $0.required && $0.severity == .missing })
    }

    var missingRequiredCount: Int {
        items.filter { $0.required && $0.severity == .missing }.count
    }

    var warningCount: Int {
        items.filter { $0.severity == .warning }.count
    }

    var formattedTotalSize: String {
        ByteCountFormatter.string(fromByteCount: totalVerifiedBytes, countStyle: .file)
    }
}

enum RomValidator {
    /// Locate the main console game executable inside `folderPath`.
    /// Checks `MicrosoftGame.Config` (`<Executable Name="..."/>`) first, then falls back
    /// to the largest `.exe` file in the folder.
    static func findExecutable(in folderPath: String) -> URL? {
        let fm = FileManager.default
        let root = URL(fileURLWithPath: folderPath, isDirectory: true)
        let configURL = root.appendingPathComponent("MicrosoftGame.Config")
        if let xml = try? String(contentsOf: configURL, encoding: .utf8),
           let exeName = extractExecutableName(from: xml) {
            let candidate = root.appendingPathComponent(exeName)
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        guard let entries = try? fm.contentsOfDirectory(atPath: root.path) else { return nil }
        var bestURL: URL?
        var bestSize: Int64 = -1
        for entry in entries where entry.lowercased().hasSuffix(".exe") {
            let url = root.appendingPathComponent(entry)
            if let attrs = try? fm.attributesOfItem(atPath: url.path),
               let size = (attrs[.size] as? NSNumber)?.int64Value,
               size > bestSize {
                bestSize = size
                bestURL = url
            }
        }
        return bestURL
    }

    static func validate(folderPath: String, customBinaryPath: String? = nil) -> RomValidationReport {
        let fm = FileManager.default
        let root = URL(fileURLWithPath: folderPath, isDirectory: true)
        var items: [RomCheckItem] = []
        var totalBytes: Int64 = 0

        func fileSize(_ url: URL) -> Int64? {
            guard let attrs = try? fm.attributesOfItem(atPath: url.path),
                  let size = attrs[.size] as? NSNumber else { return nil }
            return size.int64Value
        }

        // 1. Main Game Executable (REQUIRED)
        let detectedExeURL = findExecutable(in: folderPath)
        if let exeURL = detectedExeURL, let sz = fileSize(exeURL), sz > 10_000_000 {
            totalBytes += sz
            items.append(RomCheckItem(
                id: "exe",
                label: exeURL.lastPathComponent,
                detail: "Game executable verified (\(ByteCountFormatter.string(fromByteCount: sz, countStyle: .file)))",
                required: true,
                severity: .ok,
                sizeBytes: sz
            ))
        } else if let exeURL = detectedExeURL {
            items.append(RomCheckItem(
                id: "exe",
                label: exeURL.lastPathComponent,
                detail: "Found executable, but size looks unexpectedly small or incomplete.",
                required: true,
                severity: .warning,
                sizeBytes: fileSize(exeURL)
            ))
        } else {
            items.append(RomCheckItem(
                id: "exe",
                label: "Game Executable (.exe)",
                detail: "Missing required game executable (.exe) in this folder.",
                required: true,
                severity: .missing,
                sizeBytes: nil
            ))
        }

        // 2. Core Data RPFs (REQUIRED)
        let requiredRPFs = ["common.rpf", "data.rpf", "shaders.rpf", "textures.rpf", "script.rpf"]
        let worldRPFs = ["levels.rpf", "audio.rpf", "anim.rpf", "packs.rpf"]

        var corePresent = 0
        var coreBytes: Int64 = 0
        var missingCore: [String] = []
        for rpf in requiredRPFs {
            let url = root.appendingPathComponent(rpf)
            if fm.fileExists(atPath: url.path), let sz = fileSize(url), sz > 0 {
                corePresent += 1
                coreBytes += sz
                totalBytes += sz
            } else {
                missingCore.append(rpf)
            }
        }
        items.append(RomCheckItem(
            id: "core_rpfs",
            label: "Core Data Archives (\(corePresent)/\(requiredRPFs.count))",
            detail: missingCore.isEmpty
                ? "common, data, shaders, textures & script RPFs verified (\(ByteCountFormatter.string(fromByteCount: coreBytes, countStyle: .file)))"
                : "Missing required archives: \(missingCore.joined(separator: ", "))",
            required: true,
            severity: missingCore.isEmpty ? .ok : .missing,
            sizeBytes: coreBytes
        ))

        var worldPresent = 0
        var worldBytes: Int64 = 0
        var missingWorld: [String] = []
        for rpf in worldRPFs {
            let url = root.appendingPathComponent(rpf)
            if fm.fileExists(atPath: url.path), let sz = fileSize(url), sz > 0 {
                worldPresent += 1
                worldBytes += sz
                totalBytes += sz
            } else {
                missingWorld.append(rpf)
            }
        }
        items.append(RomCheckItem(
            id: "world_rpfs",
            label: "World, Audio & Asset Packs (\(worldPresent)/\(worldRPFs.count))",
            detail: missingWorld.isEmpty
                ? "levels, audio, anim & packs RPFs verified (\(ByteCountFormatter.string(fromByteCount: worldBytes, countStyle: .file)))"
                : "Missing world archives: \(missingWorld.joined(separator: ", "))",
            required: true,
            severity: missingWorld.isEmpty ? .ok : .missing,
            sizeBytes: worldBytes
        ))

        // 3. data/ directory (REQUIRED)
        let dataDir = root.appendingPathComponent("data", isDirectory: true)
        var isDir: ObjCBool = false
        let hasDataDir = fm.fileExists(atPath: dataDir.path, isDirectory: &isDir) && isDir.boolValue
        let dataContents = (try? fm.contentsOfDirectory(atPath: dataDir.path))?.filter { !$0.hasPrefix(".") } ?? []
        items.append(RomCheckItem(
            id: "data_dir",
            label: "data/ Folder",
            detail: hasDataDir && !dataContents.isEmpty
                ? "Found data directory (\(dataContents.joined(separator: ", ")))"
                : "Missing data/ folder needed to boot the game.",
            required: true,
            severity: (hasDataDir && !dataContents.isEmpty) ? .ok : .missing,
            sizeBytes: nil
        ))

        // 4. Runtime DLLs & MicrosoftGame.Config
        let presentDlls = ((try? fm.contentsOfDirectory(atPath: root.path)) ?? [])
            .filter { $0.lowercased().hasSuffix(".dll") }
            .sorted()
        items.append(RomCheckItem(
            id: "dlls",
            label: "Runtime DLLs (\(presentDlls.count))",
            detail: presentDlls.isEmpty
                ? "No sidecar runtime DLLs found in folder."
                : "Found \(presentDlls.count) runtime DLL\(presentDlls.count == 1 ? "" : "s") ready",
            required: false,
            severity: presentDlls.isEmpty ? .warning : .ok,
            sizeBytes: nil
        ))

        // 5. Parse MicrosoftGame.Config
        var gameTitle = "Console Title"
        var gameVersion = "Apple Silicon Metal"
        let configURL = root.appendingPathComponent("MicrosoftGame.Config")
        if let xml = try? String(contentsOf: configURL, encoding: .utf8) {
            if let name = extractXMLAttribute("DefaultDisplayName", from: xml) {
                gameTitle = name
            }
            if let ver = extractXMLAttribute("Version", from: xml) {
                gameVersion = "v\(ver) • Apple Silicon Metal"
            }
            items.append(RomCheckItem(
                id: "msconfig",
                label: "MicrosoftGame.Config",
                detail: "\(gameTitle) (\(gameVersion))",
                required: false,
                severity: .ok,
                sizeBytes: fileSize(configURL)
            ))
        } else {
            items.append(RomCheckItem(
                id: "msconfig",
                label: "MicrosoftGame.Config",
                detail: "Optional title metadata file not found.",
                required: false,
                severity: .warning,
                sizeBytes: nil
            ))
        }

        // 6. Use the bundled native/metal build as the main xhost (plus live wt/native if present)
        let bundled = BundledRuntime.inspect()
        var detectedBinaries: [DetectedBinary] = []
        if let bundledBin = bundled.xhostPath {
            let mod = (try? fm.attributesOfItem(atPath: bundledBin)[.modificationDate] as? Date) ?? Date()
            let stampLabel = bundled.buildStamp ?? "native/metal"
            detectedBinaries.append(DetectedBinary(
                id: bundledBin,
                path: bundledBin,
                worktree: "Bundled",
                profile: stampLabel,
                modifiedAt: mod,
                isRecommended: true
            ))
        }
        let nativeLiveBin = root.appendingPathComponent("wt/native/host/target/aarch64-apple-darwin/fast/xhost").path
        if fm.isExecutableFile(atPath: nativeLiveBin) {
            let mod = (try? fm.attributesOfItem(atPath: nativeLiveBin)[.modificationDate] as? Date) ?? .distantPast
            detectedBinaries.append(DetectedBinary(
                id: nativeLiveBin,
                path: nativeLiveBin,
                worktree: "wt/native",
                profile: "fast",
                modifiedAt: mod,
                isRecommended: detectedBinaries.isEmpty
            ))
        }

        let defaultBin = detectedBinaries.first(where: { $0.isRecommended })?.path
            ?? detectedBinaries.first?.path
        let activeBin = (customBinaryPath?.isEmpty == false && fm.isExecutableFile(atPath: customBinaryPath!))
            ? customBinaryPath
            : defaultBin

        if let bin = activeBin, fm.isExecutableFile(atPath: bin) {
            let isBundledActive = (bin == bundled.xhostPath)
            let labelDetail: String
            if isBundledActive {
                let stamp = bundled.buildStamp.map { " (\($0))" } ?? ""
                labelDetail = "Using embedded standalone xhost inside app bundle\(stamp)"
            } else {
                let shortRel = bin.replacingOccurrences(of: root.path + "/", with: "")
                labelDetail = "Found executable at \(shortRel) (\(detectedBinaries.count) build\(detectedBinaries.count == 1 ? "" : "s") available)"
            }
            items.append(RomCheckItem(
                id: "xhost",
                label: "Native Metal Host (xhost)",
                detail: labelDetail,
                required: true,
                severity: .ok,
                sizeBytes: fileSize(URL(fileURLWithPath: bin))
            ))
        } else {
            items.append(RomCheckItem(
                id: "xhost",
                label: "Native Metal Host (xhost)",
                detail: "No xhost binary found (neither bundled nor under wt/). Pick one in Settings.",
                required: true,
                severity: .missing,
                sizeBytes: nil
            ))
        }

        // 7. Metal Shader Converter (libmetalirconverter.dylib)
        if let dylibPath = BundledRuntime.resolvedMetalConverterPath() {
            let isBundledDylib = (dylibPath == bundled.metalIRConverterPath)
            items.append(RomCheckItem(
                id: "metalirconverter",
                label: "Metal Shader Converter (libmetalirconverter)",
                detail: isBundledDylib
                    ? "Embedded inside app bundle — works with zero extra tools installed"
                    : "Found system library at \(dylibPath)",
                required: true,
                severity: .ok,
                sizeBytes: fileSize(URL(fileURLWithPath: dylibPath))
            ))
        } else {
            items.append(RomCheckItem(
                id: "metalirconverter",
                label: "Metal Shader Converter (libmetalirconverter)",
                detail: "Missing libmetalirconverter.dylib (rebuild launcher with build_app.sh to embed it).",
                required: true,
                severity: .missing,
                sizeBytes: nil
            ))
        }

        // 8. Shader Cache & Native Metallibs (Optional)
        let dumpMetallibDirect = root.appendingPathComponent("analysis/shaders/native-metallib-81-direct")
        let dumpMetallib81 = root.appendingPathComponent("analysis/shaders/native-metallib-81")
        let dumpMetallibPlay = root.appendingPathComponent("analysis/shaders/native-metallib-play")
        let dumpMetallibDir = fm.fileExists(atPath: dumpMetallibDirect.path)
            ? dumpMetallibDirect
            : (fm.fileExists(atPath: dumpMetallib81.path) ? dumpMetallib81 : dumpMetallibPlay)
        let hasWorkspaceMetallibs = fm.fileExists(atPath: dumpMetallibDir.path)
        let hasBundledMetallibs = (bundled.nativeMetallibDirectDir != nil || bundled.nativeMetallibMirrorDir != nil)
        let hasMetallibs = hasBundledMetallibs || hasWorkspaceMetallibs
        let metallibCount = hasBundledMetallibs
            ? bundled.nativeMetallibCount
            : BundledRuntime.countMetallibs(in: dumpMetallibDir.path)
        let metallibSource = hasBundledMetallibs ? "bundled direct + mirror ABI" : "workspace"
        let shaderCacheDir = root.appendingPathComponent("analysis/shaders/shader-metal-cache")
        let hasCache = fm.fileExists(atPath: shaderCacheDir.path)
        items.append(RomCheckItem(
            id: "shaders",
            label: "Metal Shader Cache & Native Kernels",
            detail: hasMetallibs && hasCache
                ? "AIR shader cache & \(metallibCount) hand-written Metal kernels ready (\(metallibSource))"
                : (hasMetallibs ? "\(metallibCount) hand-written Metal kernels ready (\(metallibSource)); shader cache builds on first play" : "Will generate shader cache on first run"),
            required: false,
            severity: hasMetallibs ? .ok : .warning,
            sizeBytes: nil
        ))

        // Artwork
        let splashPath = root.appendingPathComponent("xbs_splash.png").path
        let logoPath = root.appendingPathComponent("xbs_logo_480.png").path

        // Save States
        var states = ["user_state"]
        let backupRoot = root.appendingPathComponent("analysis/host/draw_run/state_backup")
        if let entries = try? fm.contentsOfDirectory(atPath: backupRoot.path) {
            for entry in entries.sorted() where !entry.hasPrefix(".") {
                var d: ObjCBool = false
                if fm.fileExists(atPath: backupRoot.appendingPathComponent(entry).path, isDirectory: &d), d.boolValue {
                    states.append("backup:\(entry)")
                }
            }
        }

        return RomValidationReport(
            folderPath: folderPath,
            executablePath: detectedExeURL?.path,
            gameTitle: gameTitle,
            gameVersion: gameVersion,
            items: items,
            totalVerifiedBytes: totalBytes,
            detectedBinaries: detectedBinaries,
            defaultBinaryPath: defaultBin,
            splashImagePath: fm.fileExists(atPath: splashPath) ? splashPath : nil,
            logoImagePath: fm.fileExists(atPath: logoPath) ? logoPath : nil,
            saveStates: states,
            checkedAt: Date()
        )
    }

    static func scanXhostBinaries(root: URL) -> [DetectedBinary] {
        let fm = FileManager.default
        let wtDir = root.appendingPathComponent("wt", isDirectory: true)
        guard let worktrees = try? fm.contentsOfDirectory(atPath: wtDir.path) else { return [] }

        var results: [DetectedBinary] = []
        let profiles = ["fast", "release", "debug"]

        for wt in worktrees where !wt.hasPrefix(".") {
            for prof in profiles {
                let candidate = wtDir
                    .appendingPathComponent(wt)
                    .appendingPathComponent("host/target/aarch64-apple-darwin")
                    .appendingPathComponent(prof)
                    .appendingPathComponent("xhost")
                if fm.isExecutableFile(atPath: candidate.path) {
                    let mod = (try? fm.attributesOfItem(atPath: candidate.path)[.modificationDate] as? Date) ?? .distantPast
                    let isRec = (wt == "native" && prof == "fast")
                    results.append(DetectedBinary(
                        id: candidate.path,
                        path: candidate.path,
                        worktree: wt,
                        profile: prof,
                        modifiedAt: mod,
                        isRecommended: isRec
                    ))
                }
            }
        }

        return results.sorted { lhs, rhs in
            if lhs.isRecommended != rhs.isRecommended { return lhs.isRecommended }
            if lhs.profile != rhs.profile {
                let rank: (String) -> Int = { $0 == "fast" ? 0 : ($0 == "release" ? 1 : 2) }
                if rank(lhs.profile) != rank(rhs.profile) { return rank(lhs.profile) < rank(rhs.profile) }
            }
            return lhs.modifiedAt > rhs.modifiedAt
        }
    }

    private static func extractExecutableName(from xml: String) -> String? {
        let pattern = "<Executable[^>]*\\bName=\"([^\"]+)\""
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]),
              let match = regex.firstMatch(in: xml, range: NSRange(xml.startIndex..., in: xml)),
              let range = Range(match.range(at: 1), in: xml) else {
            return nil
        }
        return String(xml[range])
    }

    private static func extractXMLAttribute(_ attr: String, from xml: String) -> String? {
        let pattern = "\\b\(attr)=\"([^\"]+)\""
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let match = regex.firstMatch(in: xml, range: NSRange(xml.startIndex..., in: xml)),
              let range = Range(match.range(at: 1), in: xml) else {
            return nil
        }
        return String(xml[range])
    }
}
