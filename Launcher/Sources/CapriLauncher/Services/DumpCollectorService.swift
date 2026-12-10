import Foundation
import AppKit

enum ScreenshotCollectionMode: String, CaseIterable, Identifiable {
    case aiOptimized = "Compact (Sampled JPG + Contact Sheet)"
    case rawAll = "Raw Originals (up to 12 files, 8 MiB each)"
    case none = "Skip Screenshots (Logs Only)"

    var id: String { rawValue }
}

struct DiscoveredRunSource: Identifiable, Hashable {
    let id: String
    let label: String
    let subtitle: String
    let modifiedAt: Date
    let logPath: String?
    let envPath: String?
    let screenshotDir: String?
    let sidecarPaths: [String]
}

struct CollectionOptions {
    var runName: String
    var source: DiscoveredRunSource?
    var includeLogs: Bool = true
    var includeEnvAndRepro: Bool = true
    var includeSystemInfo: Bool = true
    var includeAISummary: Bool = true
    var screenshotMode: ScreenshotCollectionMode = .aiOptimized
    var maxSampledScreenshots: Int = 12
    var includeTelemetryAndCrashes: Bool = true
    var notes: String = ""
}

enum CollectorError: LocalizedError {
    case invalidDumpFolder
    case zipFailed(String)
    case invalidSource

    var errorDescription: String? {
        switch self {
        case .invalidDumpFolder:
            return "Select a valid game dump folder before collecting data."
        case .zipFailed(let reason):
            return "Failed to create zip archive: \(reason)"
        case .invalidSource:
            return "Select a run log inside this dump folder before collecting data."
        }
    }
}

enum DumpCollectorService {
    private static let maxLogBytes = 40 * 1024 * 1024
    private static let maxTextBytes = 2 * 1024 * 1024
    private static let maxExcerptBytes = 512 * 1024
    private static let maxScreenshotBytes = 8 * 1024 * 1024
    private static let maxRawScreenshots = 12

    private static func isInside(_ path: String, directory: URL) -> Bool {
        let candidate = URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL.path
        let base = directory.resolvingSymlinksInPath().standardizedFileURL.path
        return candidate.hasPrefix(base + "/")
    }

    private static func belongsToRun(_ path: String, logPath: String) -> Bool {
        let logURL = URL(fileURLWithPath: logPath).resolvingSymlinksInPath().standardizedFileURL
        let candidate = URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL
        let dir = logURL.deletingLastPathComponent()
        guard candidate.deletingLastPathComponent() == dir else { return false }
        let stem = logURL.deletingPathExtension().lastPathComponent
        if dir.deletingLastPathComponent().lastPathComponent == "launcher_runs" {
            return true
        }
        return candidate.lastPathComponent.hasPrefix(stem + ".")
    }

    private static func boundedText(at path: String, maximum: Int) -> String? {
        let fm = FileManager.default
        guard let attrs = try? fm.attributesOfItem(atPath: path),
              let size = attrs[.size] as? NSNumber, size.int64Value <= maximum,
              let data = fm.contents(atPath: path), data.count <= maximum else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private static func scrubEnvironment(_ text: String) -> String {
        text.components(separatedBy: .newlines).compactMap { line -> String? in
            guard let equals = line.firstIndex(of: "=") else { return nil }
            let key = String(line[..<equals]).trimmingCharacters(in: .whitespaces)
            guard !key.isEmpty, key.unicodeScalars.allSatisfy({ CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_")).contains($0) }) else { return nil }
            return "\(key)=<redacted>"
        }.joined(separator: "\n") + "\n"
    }

    static func discoverSources(dumpFolderPath: String, lastRun: RunRecord?) -> [DiscoveredRunSource] {
        let fm = FileManager.default
        let root = URL(fileURLWithPath: dumpFolderPath, isDirectory: true)
        let hostDir = root.appendingPathComponent("analysis/host", isDirectory: true)
        var sources: [DiscoveredRunSource] = []

        let userLog = hostDir.appendingPathComponent("user_run.log")

        // 1. Latest Launcher Run (only if recorded to its own run directory, not duplicating user_run.log)
        if let last = lastRun, last.logPath != userLog.path, fm.fileExists(atPath: last.logPath) {
            let runDirURL = URL(fileURLWithPath: last.runDirectory, isDirectory: true)
            let envFile = runDirURL.appendingPathComponent("run.env").path
            sources.append(DiscoveredRunSource(
                id: "last_launcher:\(last.runName)",
                label: "Latest Capri Run (\(last.runName))",
                subtitle: "Recorded via Capri",
                modifiedAt: last.startedAt,
                logPath: last.logPath,
                envPath: fm.fileExists(atPath: envFile) ? envFile : nil,
                screenshotDir: last.screenshotDir,
                sidecarPaths: []
            ))
        }

        // 2. Default user_run.log (from play.sh or non-recording launch)
        if fm.fileExists(atPath: userLog.path) {
            let mod = (try? fm.attributesOfItem(atPath: userLog.path)[.modificationDate] as? Date) ?? .distantPast
            let sz = (try? fm.attributesOfItem(atPath: userLog.path)[.size] as? NSNumber)?.int64Value ?? 0
            let prevLog = hostDir.appendingPathComponent("user_run.prev.log").path
            let unimpl = hostDir.appendingPathComponent("unimplemented_all.txt").path
            var sidecars: [String] = []
            if fm.fileExists(atPath: unimpl) { sidecars.append(unimpl) }
            if fm.fileExists(atPath: prevLog) { sidecars.append(prevLog) }
            sources.append(DiscoveredRunSource(
                id: "user_run_log",
                label: "Current Session (user_run.log)",
                subtitle: "Standard play.sh / Launcher output • \(ByteCountFormatter.string(fromByteCount: sz, countStyle: .file))",
                modifiedAt: mod,
                logPath: userLog.path,
                envPath: nil,
                screenshotDir: nil,
                sidecarPaths: sidecars
            ))
        }

        // 3. Recorded launcher_runs folders
        let launcherRunsDir = hostDir.appendingPathComponent("launcher_runs", isDirectory: true)
        if let entries = try? fm.contentsOfDirectory(atPath: launcherRunsDir.path) {
            for name in entries where !name.hasPrefix(".") {
                if let last = lastRun, last.runName == name { continue }
                let dir = launcherRunsDir.appendingPathComponent(name, isDirectory: true)
                let log = dir.appendingPathComponent("run.log").path
                let env = dir.appendingPathComponent("run.env").path
                let shots = dir.appendingPathComponent("screenshots").path
                guard fm.fileExists(atPath: log) else { continue }
                let mod = (try? fm.attributesOfItem(atPath: log)[.modificationDate] as? Date) ?? .distantPast
                sources.append(DiscoveredRunSource(
                    id: "launcher_run:\(name)",
                    label: "Launcher Run: \(name)",
                    subtitle: "Saved in analysis/host/launcher_runs",
                    modifiedAt: mod,
                    logPath: log,
                    envPath: fm.fileExists(atPath: env) ? env : nil,
                    screenshotDir: fm.fileExists(atPath: shots) ? shots : nil,
                    sidecarPaths: []
                ))
            }
        }

        // 4. Recent draw_run test runs (top 12 by mtime)
        let drawRunDir = hostDir.appendingPathComponent("draw_run", isDirectory: true)
        if let entries = try? fm.contentsOfDirectory(atPath: drawRunDir.path) {
            let logFiles = entries.filter { $0.hasSuffix(".log") && !$0.hasPrefix(".") }
            var drawSources: [DiscoveredRunSource] = []
            for lf in logFiles {
                let base = String(lf.dropLast(4))
                let logURL = drawRunDir.appendingPathComponent(lf)
                let mod = (try? fm.attributesOfItem(atPath: logURL.path)[.modificationDate] as? Date) ?? .distantPast
                let envURL = drawRunDir.appendingPathComponent("\(base).env")
                let shotDirURL = drawRunDir.appendingPathComponent(base, isDirectory: true)
                var isDir: ObjCBool = false
                let hasShotDir = fm.fileExists(atPath: shotDirURL.path, isDirectory: &isDir) && isDir.boolValue

                var sidecars: [String] = []
                for ext in [".footprint.txt", ".wired.txt", ".others"] {
                    let p = drawRunDir.appendingPathComponent("\(base)\(ext)").path
                    if fm.fileExists(atPath: p) { sidecars.append(p) }
                }

                drawSources.append(DiscoveredRunSource(
                    id: "draw_run:\(base)",
                    label: "draw_run: \(base)",
                    subtitle: hasShotDir ? "Log + Env + Screenshot frames + Telemetry" : "Log + Telemetry",
                    modifiedAt: mod,
                    logPath: logURL.path,
                    envPath: fm.fileExists(atPath: envURL.path) ? envURL.path : nil,
                    screenshotDir: hasShotDir ? shotDirURL.path : nil,
                    sidecarPaths: sidecars
                ))
            }
            drawSources.sort { $0.modifiedAt > $1.modifiedAt }
            sources.append(contentsOf: drawSources.prefix(12))
        }

        return sources
    }

    /// Redacts personal/machine identifiers (home path, volume name, hostname, domain, OS user)
    /// from diagnostic logs, scripts, and crash reports before zipping.
    private static func redactIdentifiers(_ raw: String, rootPath: String) -> String {
        var text = raw
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if !home.isEmpty && home != "/" {
            text = text.replacingOccurrences(of: home, with: "/Users/user")
        }
        if rootPath.hasPrefix("/Volumes/") {
            let comps = rootPath.split(separator: "/", omittingEmptySubsequences: true)
            if comps.count >= 2 {
                let volPrefix = "/Volumes/\(comps[1])"
                text = text.replacingOccurrences(of: volPrefix, with: "/Volumes/GameDrive")
            }
        }
        var hostTokens: Set<String> = []
        let fullHost = ProcessInfo.processInfo.hostName
        if !fullHost.isEmpty {
            hostTokens.insert(fullHost)
            let parts = fullHost.split(separator: ".").map(String.init)
            if let first = parts.first, first.count >= 4 {
                hostTokens.insert(first)
            }
            if parts.count >= 2 {
                let domain = parts.dropFirst().joined(separator: ".")
                if domain.count >= 4 && domain.lowercased() != "local" {
                    hostTokens.insert(domain)
                }
                for p in parts.dropFirst() where p.count >= 4 && p.lowercased() != "local" {
                    hostTokens.insert(p)
                }
            }
        }
        for tok in hostTokens.sorted(by: { $0.count > $1.count }) {
            text = text.replacingOccurrences(of: tok, with: "mac-host", options: .caseInsensitive)
        }
        let user = NSUserName()
        if user.count >= 3 {
            text = text.replacingOccurrences(of: "\(user)@", with: "user@", options: .caseInsensitive)
        }
        // Redact any GitHub owner handle configured in local git remotes
        let gitCfgPath = URL(fileURLWithPath: rootPath).appendingPathComponent("xenora/.git/config").path
        if let gitCfg = try? String(contentsOfFile: gitCfgPath, encoding: .utf8),
           let rx = try? NSRegularExpression(pattern: "github\\.com[:/]([A-Za-z0-9_.-]+)", options: [.caseInsensitive]) {
            let ns = gitCfg as NSString
            for m in rx.matches(in: gitCfg, range: NSRange(location: 0, length: ns.length)) where m.numberOfRanges > 1 {
                let owner = ns.substring(with: m.range(at: 1))
                if owner.count >= 4 {
                    text = text.replacingOccurrences(of: owner, with: "github-user", options: .caseInsensitive)
                }
            }
        }
        return text
    }

    static func collectAndZip(
        config: LauncherConfig,
        report: RomValidationReport?,
        options: CollectionOptions,
        progress: @escaping @Sendable (String) -> Void
    ) throws -> CollectedZipRecord {
        guard let rootPath = config.dumpFolderPath, !rootPath.isEmpty else {
            throw CollectorError.invalidDumpFolder
        }
        let fm = FileManager.default
        let rootURL = URL(fileURLWithPath: rootPath, isDirectory: true)
        let hostURL = rootURL.appendingPathComponent("analysis/host", isDirectory: true)
        guard let source = options.source, let log = source.logPath,
              isInside(log, directory: hostURL), fm.fileExists(atPath: log) else {
            throw CollectorError.invalidSource
        }
        let outputDir = rootURL.appendingPathComponent("collected_runs", isDirectory: true)
        try fm.createDirectory(at: outputDir, withIntermediateDirectories: true)

        let suggestedName = sanitizeFileName(options.runName.isEmpty ? GameLauncherService.generateRunName(config: config) : options.runName)
        let cleanName = String(suggestedName.prefix(100))
        guard !cleanName.isEmpty else { throw CollectorError.invalidSource }
        let stagingBase = fm.temporaryDirectory.appendingPathComponent("capri-collector-\(UUID().uuidString)", isDirectory: true)
        let bundleDir = stagingBase.appendingPathComponent(cleanName, isDirectory: true)
        try fm.createDirectory(at: bundleDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        defer { try? fm.removeItem(at: stagingBase) }

        var includedFiles: [String] = []
        var logDigest = LogDigest()

        // 1. Environment & Repro script
        if options.includeEnvAndRepro {
            progress("Saving environment & reproduction script...")
            if let srcEnv = options.source?.envPath, isInside(srcEnv, directory: hostURL),
               (belongsToRun(srcEnv, logPath: log) || srcEnv == URL(fileURLWithPath: log).deletingPathExtension().appendingPathExtension("env").path),
               let srcText = boundedText(at: srcEnv, maximum: maxTextBytes) {
                let dst = bundleDir.appendingPathComponent("source_run.env")
                try scrubEnvironment(srcText).write(to: dst, atomically: true, encoding: .utf8)
                includedFiles.append("source_run.env (values redacted)")
            }
            if let plan = try? GameLauncherService.buildPlan(config: config, report: report, runNameOverride: cleanName) {
                let envText = plan.environment.keys.sorted().map { "\($0)=<redacted>" }.joined(separator: "\n") + "\n"
                try envText.write(to: bundleDir.appendingPathComponent("launcher_config.env"), atomically: true, encoding: .utf8)
                includedFiles.append("launcher_config.env (values redacted)")
            }
        }

        // 2. Bounded log and run-specific diagnostics
        if options.includeLogs, let logPath = options.source?.logPath {
            progress("Analyzing & packaging run logs...")
            let attrs = try? fm.attributesOfItem(atPath: logPath)
            let logBytes = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
            let handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: logPath))
            defer { try? handle.close() }
            let limit = logBytes <= maxLogBytes ? maxLogBytes : maxExcerptBytes
            let data = try handle.read(upToCount: limit + 1) ?? Data()
            let text = redactIdentifiers(String(decoding: data.prefix(limit), as: UTF8.self), rootPath: rootPath)
            if logBytes <= maxLogBytes {
                try text.write(to: bundleDir.appendingPathComponent("run.log"), atomically: true, encoding: .utf8)
                includedFiles.append("run.log (\(ByteCountFormatter.string(fromByteCount: logBytes, countStyle: .file)))")
            } else {
                try (text + "\n[Log exceeded 40 MiB; only its first 512 KiB were analyzed.]\n")
                    .write(to: bundleDir.appendingPathComponent("run_excerpt.log"), atomically: true, encoding: .utf8)
                includedFiles.append("run_excerpt.log (partial)")
            }
            logDigest = analyzeLog(text)
            logDigest.truncated = logBytes > maxLogBytes
            let lines = text.components(separatedBy: .newlines)
            let tailLines = String(lines.suffix(500).joined(separator: "\n").suffix(maxExcerptBytes))
            try tailLines.write(to: bundleDir.appendingPathComponent("log_tail_500.txt"), atomically: true, encoding: .utf8)
            includedFiles.append("log_tail_500.txt")
            let details = logDigest.interestingLines.joined(separator: "\n")
            try details.write(to: bundleDir.appendingPathComponent("log_highlights.txt"), atomically: true, encoding: .utf8)
            includedFiles.append("log_highlights.txt")
            try logDigest.report.write(to: bundleDir.appendingPathComponent("run_diagnostics.txt"), atomically: true, encoding: .utf8)
            includedFiles.append("run_diagnostics.txt")
        }

        // 3. System, Metal & Git info
        let sysInfo = options.includeSystemInfo
            ? redactIdentifiers(collectSystemInfo(rootURL: rootURL, binaryPath: config.xhostBinaryPath ?? report?.defaultBinaryPath), rootPath: rootPath)
            : "Not collected"
        if options.includeSystemInfo {
            progress("Capturing macOS, Apple Silicon & git info...")
            try? sysInfo.write(to: bundleDir.appendingPathComponent("system_info.txt"), atomically: true, encoding: .utf8)
            includedFiles.append("system_info.txt")
        }

        // 4. Screenshots (AI-Optimized Sampled JPG + Contact Sheet OR Raw)
        if options.screenshotMode != .none, let shotDir = options.source?.screenshotDir,
           isInside(shotDir, directory: hostURL), fm.fileExists(atPath: shotDir) {
            let shotURL = URL(fileURLWithPath: shotDir, isDirectory: true)
            let allImages = (try? fm.contentsOfDirectory(at: shotURL, includingPropertiesForKeys: nil))?
                .filter { ["bmp", "png", "jpg", "jpeg"].contains($0.pathExtension.lowercased()) &&
                    isInside($0.path, directory: shotURL) &&
                    ((try? fm.attributesOfItem(atPath: $0.path)[.size] as? NSNumber)?.intValue ?? Int.max) <= maxScreenshotBytes }
                .sorted { $0.lastPathComponent < $1.lastPathComponent } ?? []

            if !allImages.isEmpty {
                let dstShots = bundleDir.appendingPathComponent("screenshots", isDirectory: true)
                try? fm.createDirectory(at: dstShots, withIntermediateDirectories: true)

                switch options.screenshotMode {
                case .aiOptimized:
                    progress("Compressing sampled screenshots & building contact sheet...")
                    let sampled = sampleEvenly(allImages, maxCount: max(2, options.maxSampledScreenshots))
                    var loadedForSheet: [(String, NSImage)] = []
                    for imgURL in sampled {
                        if let img = NSImage(contentsOf: imgURL),
                           let jpegData = encodeJPEG(image: img, maxWidth: 1280, quality: 0.80) {
                            let baseName = imgURL.deletingPathExtension().lastPathComponent + ".jpg"
                            let outURL = dstShots.appendingPathComponent(baseName)
                            try? jpegData.write(to: outURL)
                            includedFiles.append("screenshots/\(baseName)")
                            loadedForSheet.append((imgURL.deletingPathExtension().lastPathComponent, img))
                        }
                    }
                    if let sheetData = buildContactSheet(frames: loadedForSheet) {
                        let sheetURL = bundleDir.appendingPathComponent("contact_sheet.jpg")
                        try? sheetData.write(to: sheetURL)
                        includedFiles.append("contact_sheet.jpg (\(loadedForSheet.count) frames)")
                    }
                case .rawAll:
                    progress("Copying \(allImages.count) raw screenshot files...")
                    for imgURL in allImages.prefix(maxRawScreenshots) {
                        let outURL = dstShots.appendingPathComponent(imgURL.lastPathComponent)
                        try fm.copyItem(at: imgURL, to: outURL)
                        includedFiles.append("screenshots/\(outURL.lastPathComponent)")
                    }
                case .none:
                    break
                }
            }
        }

        // 5. Telemetry sidecars & recent xhost crash reports
        if options.includeTelemetryAndCrashes {
            progress("Gathering telemetry & crash diagnostics...")
            let diagDir = bundleDir.appendingPathComponent("telemetry", isDirectory: true)
            var diagAdded = false

            for p in (options.source?.sidecarPaths ?? []).prefix(8)
                where isInside(p, directory: hostURL) && belongsToRun(p, logPath: log) {
                guard let content = boundedText(at: p, maximum: maxTextBytes) else { continue }
                if !diagAdded {
                    try fm.createDirectory(at: diagDir, withIntermediateDirectories: true)
                    diagAdded = true
                }
                let name = URL(fileURLWithPath: p).lastPathComponent
                let dst = diagDir.appendingPathComponent(name)
                try redactIdentifiers(content, rootPath: rootPath).write(to: dst, atomically: true, encoding: .utf8)
                includedFiles.append("telemetry/\(name)")
            }
            // A recent machine-wide xhost crash report cannot be attributed to this run.
            // Its fault context must instead come from the selected run's own log.
        }

        // 6. RUN_SUMMARY.md
        if options.includeAISummary {
            progress("Generating RUN_SUMMARY.md...")
            let summary = redactIdentifiers(
                buildAISummaryMarkdown(
                    runName: cleanName,
                    config: config,
                    report: report,
                    options: options,
                    sysInfo: sysInfo,
                    logDigest: logDigest,
                    includedFiles: includedFiles
                ),
                rootPath: rootPath
            )
            try? summary.write(to: bundleDir.appendingPathComponent("RUN_SUMMARY.md"), atomically: true, encoding: .utf8)
            includedFiles.insert("RUN_SUMMARY.md", at: 0)
        }

        // 7. Create zip with ditto
        progress("Creating zip archive...")
        var archiveName = cleanName
        var zipURL = outputDir.appendingPathComponent("\(archiveName).zip")
        var suffix = 2
        while fm.fileExists(atPath: zipURL.path) {
            archiveName = "\(cleanName)-\(suffix)"
            zipURL = outputDir.appendingPathComponent("\(archiveName).zip")
            suffix += 1
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        proc.arguments = ["-c", "-k", "--sequesterRsrc", "--keepParent", bundleDir.path, zipURL.path]
        let errPipe = Pipe()
        proc.standardError = errPipe
        try proc.run()
        proc.waitUntilExit()

        guard proc.terminationStatus == 0 else {
            let errText = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? "Unknown ditto error"
            throw CollectorError.zipFailed(errText)
        }

        let zipSize = (try? fm.attributesOfItem(atPath: zipURL.path)[.size] as? NSNumber)?.int64Value ?? 0
        progress("Done! Created \(archiveName).zip")

        return CollectedZipRecord(
            runName: cleanName,
            zipPath: zipURL.path,
            createdAt: Date(),
            sizeBytes: zipSize,
            includedFilesCount: includedFiles.count
        )
    }

    struct LogDigest {
        var totalLines: Int = 0
        var warningCount: Int = 0
        var errorCount: Int = 0
        var statsLines: [String] = []
        var gpuTimeLines: [String] = []
        var interestingLines: [String] = []
        var shaderLines: [String] = []
        var performanceLines: [String] = []
        var crashLines: [String] = []
        var truncated: Bool = false

        var report: String {
            let state = totalLines == 0 ? "missing" : truncated ? "partial (log too large)" : "present"
            func section(_ name: String, _ lines: [String]) -> String {
                "\(name): \(totalLines == 0 ? "not observed (no log)" : "\(lines.count) sampled; 0 means none in analyzed text")\n" + lines.joined(separator: "\n")
            }
            return "Log telemetry: \(state)\nAnalyzed lines: \(totalLines)\nSamples are limited; counts here are sampled, not total events.\nNative FPS is distinct from shown/interpolated FPS.\n\n" +
                section("Shader / pipeline failures", shaderLines) + "\n\n" +
                section("Frame-time / FPS windows", performanceLines) + "\n\n" +
                section("Run-end / crash context", crashLines) + "\n"
        }
    }

    static func analyzeLog(_ text: String) -> LogDigest {
        var digest = LogDigest()
        let lines = text.components(separatedBy: .newlines)
        digest.totalLines = text.isEmpty ? 0 : lines.count

        for line in lines {
            let lower = line.lowercased()
            let sample = String(line.prefix(2048))
            if lower.contains("stats at") { digest.statsLines = Array((digest.statsLines + [sample]).suffix(10)) }
            if lower.contains("gpu time by pass") || lower.contains("pass_times") {
                digest.gpuTimeLines = Array((digest.gpuTimeLines + [sample]).suffix(6))
            }
            let shader = lower.contains("shader not translated") || lower.contains("pipeline state: draws") ||
                lower.contains("pipeline creation") || lower.contains("unsupportedwavesize") ||
                lower.contains("recorded but not run")
            let performance = lower.contains("metal frame times") || lower.contains("metal frames (since") ||
                lower.contains("stats at") || lower.contains("gpu time by pass") ||
                lower.contains("memory pressure")
            let crash = lower.contains("sigsegv") || lower.contains("fatal") || lower.contains("panic") ||
                lower.contains("fault_addr") || lower.contains("thread dump")
            if shader && digest.shaderLines.count < 100 { digest.shaderLines.append(sample) }
            if performance { digest.performanceLines = Array((digest.performanceLines + [sample]).suffix(30)) }
            if crash { digest.crashLines = Array((digest.crashLines + [sample]).suffix(30)) }
            if lower.contains("error") || lower.contains("fault") || lower.contains("panic") || lower.contains("assert") {
                digest.errorCount += 1
                if digest.interestingLines.count < 200 { digest.interestingLines.append(sample) }
            } else if lower.contains("warn") {
                digest.warningCount += 1
                if digest.interestingLines.count < 200 { digest.interestingLines.append(sample) }
            }
        }
        return digest
    }

    private static func collectSystemInfo(rootURL: URL, binaryPath: String?) -> String {
        func runTool(_ path: String, _ args: [String], cwd: URL? = nil) -> String {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: path)
            p.arguments = args
            if let cwd { p.currentDirectoryURL = cwd }
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = Pipe()
            do {
                try p.run()
                p.waitUntilExit()
                return String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            } catch {
                return ""
            }
        }

        let macOSVer = runTool("/usr/bin/sw_vers", [])
        let cpuBrand = runTool("/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string"])
        let hwModel = runTool("/usr/sbin/sysctl", ["-n", "hw.model"])
        let memBytes = Int64(runTool("/usr/sbin/sysctl", ["-n", "hw.memsize"])) ?? 0
        let memFormatted = ByteCountFormatter.string(fromByteCount: memBytes, countStyle: .memory)

        let nativeWT = rootURL.appendingPathComponent("wt/native")
        let gitBranch = runTool("/usr/bin/git", ["rev-parse", "--abbrev-ref", "HEAD"], cwd: nativeWT)
        let gitCommit = runTool("/usr/bin/git", ["log", "-1", "--oneline"], cwd: nativeWT)

        var binInfo = "Not set"
        if let bp = binaryPath, let attrs = try? FileManager.default.attributesOfItem(atPath: bp) {
            let mod = (attrs[.modificationDate] as? Date)?.formatted(date: .abbreviated, time: .standard) ?? "?"
            let sz = (attrs[.size] as? NSNumber)?.int64Value ?? 0
            binInfo = "\(bp)\n  Size: \(ByteCountFormatter.string(fromByteCount: sz, countStyle: .file)) | Modified: \(mod)"
        }

        return """
        === System & Build Snapshot ===
        Date: \(ISO8601DateFormatter().string(from: Date()))
        Model: \(hwModel)
        CPU/SoC: \(cpuBrand)
        Memory: \(memFormatted)

        --- macOS ---
        \(macOSVer)

        --- Native Worktree Git ---
        Branch: \(gitBranch.isEmpty ? "n/a" : gitBranch)
        HEAD: \(gitCommit.isEmpty ? "n/a" : gitCommit)

        --- Active xhost Binary ---
        \(binInfo)
        """
    }

    private static func buildAISummaryMarkdown(
        runName: String,
        config: LauncherConfig,
        report: RomValidationReport?,
        options: CollectionOptions,
        sysInfo: String,
        logDigest: LogDigest,
        includedFiles: [String]
    ) -> String {
        let modifiedVars = EnvCatalog.all.compactMap { def -> String? in
            let current = config.envValues[def.key] ?? def.recommendedValue
            guard current != def.recommendedValue else { return nil }
            return "- `\(def.key)` differs from the recommended setting (value omitted for privacy)."
        }

        let notesSection = options.notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "_None provided._"
            : String(options.notes.prefix(2_000))

        let statsSample = logDigest.statsLines.suffix(10).joined(separator: "\n")
        let gpuSample = logDigest.gpuTimeLines.suffix(6).joined(separator: "\n")

        return """
        # Run Dump Bundle: `\(runName)`

        - **Collected:** \(ISO8601DateFormatter().string(from: Date()))
        - **Title:** \(report?.gameTitle ?? "Console Title") (\(report?.gameVersion ?? "Apple Silicon Metal"))
        - **Source:** Selected run log (see run_diagnostics.txt)
        - **Render Mode:** `\(config.renderMode.rawValue)`
        - **Screen Resolution:** `\((config.envValues["XH_TITLE_OUTPUT"] ?? "").isEmpty ? "1920x1080" : config.envValues["XH_TITLE_OUTPUT"]!)` | **Window Mode:** `\(config.envValues["XH_WINDOW_MODE"] ?? "window")`
        - **Texture Max:** `\(config.envValues["XH_GPU_TEXTURE_MAX"] ?? "256")` | **Metal RT:** `\(config.envValues["XH_GPU_RT"] ?? "metal")` | **Upscaler:** `\(config.envValues["XH_GPU_UPSCALER"] ?? "metalfx")` | **Frame Gen:** `\(config.envValues["XH_GPU_FRAMEGEN"] ?? "off")`

        ## User Notes
        \(notesSection)

        ## Settings Diff vs Recommended (`play.sh`)
        \(modifiedVars.isEmpty ? "_All catalog variables match recommended defaults._" : modifiedVars.joined(separator: "\n"))

        ## Shader Warm-up
        \(ShaderStore.summaryLines(binaryPath: config.dumpFolderPath.map { GameLauncherService.runtimePath(config: config, report: report, rootURL: URL(fileURLWithPath: $0, isDirectory: true)) }).joined(separator: "\n"))

        ## Log Overview
        - Total lines: **\(logDigest.totalLines)**
        - Error / fault / panic mentions: **\(logDigest.errorCount)**
        - Warning mentions: **\(logDigest.warningCount)**

        \(statsSample.isEmpty ? "" : "### Latest Stats Lines\n```text\n\(statsSample)\n```\n")
        \(gpuSample.isEmpty ? "" : "### GPU Pass Times\n```text\n\(gpuSample)\n```\n")

        ## Run-Specific Diagnostics
        See `run_diagnostics.txt` for bounded shader/pipeline, frame-time and crash samples. Missing log telemetry is not a zero-failure result.

        ## System & Build
        ```text
        \(sysInfo)
        ```

        ## Files Included in This Zip
        \(includedFiles.map { "- `\($0)`" }.joined(separator: "\n"))
        """
    }

    private static func sampleEvenly<T>(_ items: [T], maxCount: Int) -> [T] {
        guard items.count > maxCount, maxCount >= 2 else { return items }
        var result: [T] = []
        let lastIdx = items.count - 1
        for i in 0..<maxCount {
            let idx = Int(round(Double(i) * Double(lastIdx) / Double(maxCount - 1)))
            result.append(items[idx])
        }
        return result
    }

    private static func encodeJPEG(image: NSImage, maxWidth: CGFloat, quality: CGFloat) -> Data? {
        guard let cgImg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
        let origW = CGFloat(cgImg.width)
        let origH = CGFloat(cgImg.height)
        let scale = origW > maxWidth ? (maxWidth / origW) : 1.0
        let targetW = max(1, Int(origW * scale))
        let targetH = max(1, Int(origH * scale))

        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: targetW,
            pixelsHigh: targetH,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ) else { return nil }

        NSGraphicsContext.saveGraphicsState()
        if let ctx = NSGraphicsContext(bitmapImageRep: rep) {
            NSGraphicsContext.current = ctx
            ctx.imageInterpolation = .high
            NSImage(cgImage: cgImg, size: NSSize(width: targetW, height: targetH))
                .draw(in: NSRect(x: 0, y: 0, width: targetW, height: targetH))
        }
        NSGraphicsContext.restoreGraphicsState()

        return rep.representation(using: .jpeg, properties: [.compressionFactor: quality])
    }

    private static func buildContactSheet(frames: [(String, NSImage)]) -> Data? {
        guard !frames.isEmpty else { return nil }
        let cols = min(3, frames.count)
        let rows = Int(ceil(Double(frames.count) / Double(cols)))
        let tileW: CGFloat = 480
        let tileH: CGFloat = 270
        let pad: CGFloat = 12
        let labelH: CGFloat = 24

        let totalW = Int(CGFloat(cols) * tileW + CGFloat(cols + 1) * pad)
        let totalH = Int(CGFloat(rows) * (tileH + labelH) + CGFloat(rows + 1) * pad)

        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: totalW,
            pixelsHigh: totalH,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ) else { return nil }

        NSGraphicsContext.saveGraphicsState()
        if let ctx = NSGraphicsContext(bitmapImageRep: rep) {
            NSGraphicsContext.current = ctx
            NSColor(calibratedRed: 0.06, green: 0.07, blue: 0.11, alpha: 1.0).setFill()
            NSRect(x: 0, y: 0, width: totalW, height: totalH).fill()

            let textAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedSystemFont(ofSize: 13, weight: .semibold),
                .foregroundColor: NSColor.white.withAlphaComponent(0.92)
            ]

            for (idx, item) in frames.enumerated() {
                let col = idx % cols
                let row = idx / cols
                let x = pad + CGFloat(col) * (tileW + pad)
                // CoreGraphics origin is bottom-left
                let yTop = CGFloat(totalH) - pad - CGFloat(row) * (tileH + labelH + pad)
                let imgRect = NSRect(x: x, y: yTop - tileH, width: tileW, height: tileH)
                item.1.draw(in: imgRect, from: .zero, operation: .copy, fraction: 1.0)

                let labelRect = NSRect(x: x + 4, y: yTop - tileH - labelH + 4, width: tileW - 8, height: labelH - 4)
                (item.0 as NSString).draw(in: labelRect, withAttributes: textAttrs)
            }
        }
        NSGraphicsContext.restoreGraphicsState()

        return rep.representation(using: .jpeg, properties: [.compressionFactor: 0.82])
    }

    private static func sanitizeFileName(_ raw: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_."))
        let cleaned = raw.unicodeScalars.map { allowed.contains($0) ? Character($0) : "_" }
        return String(cleaned).trimmingCharacters(in: CharacterSet(charactersIn: "._"))
    }
}
