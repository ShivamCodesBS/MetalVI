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
    private static let maxTextBytes = 2 * 1024 * 1024
    private static let maxExcerptBytes = 512 * 1024
    private static let maxScreenshotBytes = 8 * 1024 * 1024
    private static let maxRawScreenshots = 12

    private static func diagnosticLine(_ line: String) -> String {
        let lower = line.lowercased()
        let category: String
        if lower.contains("shader") || lower.contains("pipeline") || lower.contains("unsupportedwavesize") {
            category = "shader/pipeline"
        } else if lower.contains("fatal") || lower.contains("sigsegv") || lower.contains("fault_addr") {
            category = "fault"
        } else {
            category = "performance"
        }
        let pattern = "(?i)\\b(?:hash|slot|fps|shown_fps|frame_times_ms|fault_addr|pc|skipped|interpolated|frames|world|front_end|swap_used_mb|metal_allocated_mb)=(world\\[[A-Za-z0-9_.= ]{1,120}\\]|[A-Za-z0-9_.+:-]{1,80}|\\[[A-Za-z0-9_.= ]{1,120}\\])"
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return "diagnostic parser unavailable" }
        let ns = line as NSString
        let fields = regex.matches(in: line, range: NSRange(location: 0, length: ns.length))
            .prefix(24).map { ns.substring(with: $0.range) }
        let timestamp = line.range(of: "\\b[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.+-]+Z?\\b", options: .regularExpression)
            .map { String(line[$0]) } ?? "timestamp unavailable"
        let markers = ["UnsupportedWaveSize", "SIGSEGV", "Metal frame times", "Metal frames (since the last line)", "shader not translated", "pipeline creation"]
            .filter { lower.contains($0.lowercased()) }.joined(separator: ", ")
        return "\(timestamp) \(category) \(markers) \(fields.joined(separator: " "))"
    }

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
            return ["run.env", "run.metrics.txt", "run.footprint.txt", "run.wired.txt"].contains(candidate.lastPathComponent)
        }
        return candidate.lastPathComponent.hasPrefix(stem + ".") &&
            candidate.lastPathComponent != "user_run.prev.log"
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
            let sidecars: [String] = []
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
        let canonicalLog = URL(fileURLWithPath: log).resolvingSymlinksInPath().standardizedFileURL
        let logDirectory = canonicalLog.deletingLastPathComponent()
        let recorded = logDirectory.deletingLastPathComponent().lastPathComponent == "launcher_runs" && canonicalLog.lastPathComponent == "run.log"
        let drawRun = logDirectory.lastPathComponent == "draw_run" && canonicalLog.pathExtension == "log"
        let shared = canonicalLog == hostURL.resolvingSymlinksInPath().standardizedFileURL.appendingPathComponent("user_run.log")
        guard recorded || drawRun || shared else { throw CollectorError.invalidSource }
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

        // 2. Bounded, redacted diagnostics from this run's log only.
        if options.includeLogs {
            progress("Analyzing & packaging run logs...")
            let handle = try FileHandle(forReadingFrom: canonicalLog)
            defer { try? handle.close() }
            let size = (try? fm.attributesOfItem(atPath: canonicalLog.path)[.size] as? NSNumber)?.int64Value ?? 0
            let first = try handle.read(upToCount: maxExcerptBytes) ?? Data()
            var excerpts = [String(decoding: first, as: UTF8.self)]
            if size > maxExcerptBytes {
                try handle.seek(toOffset: UInt64(max(0, size - Int64(maxExcerptBytes))))
                let last = try handle.read(upToCount: maxExcerptBytes) ?? Data()
                excerpts.append(String(decoding: last, as: UTF8.self))
            }
            let text = excerpts.joined(separator: "\n[Middle of log omitted.]\n")
            logDigest = analyzeLog(text)
            logDigest.truncated = size > maxExcerptBytes
            let diagnostics = logDigest.report
            try diagnostics.write(to: bundleDir.appendingPathComponent("run_diagnostics.txt"), atomically: true, encoding: .utf8)
            includedFiles.append("run_diagnostics.txt (redacted first/last 512 KiB samples)")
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
        let expectedShots = recorded ? logDirectory.appendingPathComponent("screenshots").path
            : drawRun ? logDirectory.appendingPathComponent(canonicalLog.deletingPathExtension().lastPathComponent).path : ""
        if options.screenshotMode != .none, let shotDir = options.source?.screenshotDir,
           !expectedShots.isEmpty,
           URL(fileURLWithPath: shotDir).resolvingSymlinksInPath().standardizedFileURL.path == expectedShots,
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
                    let sampled = sampleEvenly(allImages, maxCount: min(12, max(2, options.maxSampledScreenshots)))
                    var loadedForSheet: [(String, NSImage)] = []
                    for (index, imgURL) in sampled.enumerated() {
                        if let img = NSImage(contentsOf: imgURL),
                           let jpegData = encodeJPEG(image: img, maxWidth: 1280, quality: 0.80),
                           jpegData.count <= maxScreenshotBytes {
                            let baseName = "frame-\(index + 1).jpg"
                            let outURL = dstShots.appendingPathComponent(baseName)
                            try jpegData.write(to: outURL)
                            includedFiles.append("screenshots/\(baseName)")
                            loadedForSheet.append(("Frame \(index + 1)", img))
                        }
                    }
                    if let sheetData = buildContactSheet(frames: loadedForSheet), sheetData.count <= maxScreenshotBytes {
                        let sheetURL = bundleDir.appendingPathComponent("contact_sheet.jpg")
                        try sheetData.write(to: sheetURL)
                        includedFiles.append("contact_sheet.jpg (\(loadedForSheet.count) frames)")
                    }
                case .rawAll:
                    progress("Copying up to \(maxRawScreenshots) raw screenshot files...")
                    for (index, imgURL) in allImages.prefix(maxRawScreenshots).enumerated() {
                        let outURL = dstShots.appendingPathComponent("frame-\(index + 1).\(imgURL.pathExtension.lowercased())")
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
                let sample = analyzeLog(content).report
                if !diagAdded {
                    try fm.createDirectory(at: diagDir, withIntermediateDirectories: true)
                    diagAdded = true
                }
                let name = sanitizeFileName(URL(fileURLWithPath: p).lastPathComponent)
                let dst = diagDir.appendingPathComponent(name + ".summary.txt")
                try sample.write(to: dst, atomically: true, encoding: .utf8)
                includedFiles.append("telemetry/\(dst.lastPathComponent)")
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
        var shaderLines: [String] = []
        var performanceLines: [String] = []
        var crashLines: [String] = []
        var truncated: Bool = false

        var report: String {
            let state = totalLines == 0 ? "empty log" : truncated ? "partial (first/last 512 KiB)" : "complete excerpt"
            func section(_ name: String, _ lines: [String]) -> String {
                "\(name): \(lines.isEmpty ? "not observed in sampled text" : "\(lines.count) selected samples")\n" + lines.joined(separator: "\n")
            }
            return "Log telemetry: \(state)\nAnalyzed lines: \(totalLines)\nThese are bounded samples, not counts for the entire run. Native FPS is distinct from shown/interpolated FPS.\n\n" +
                section("Shader / pipeline failures", shaderLines) + "\n\n" +
                section("Frame-time / FPS windows", performanceLines) + "\n\n" +
                section("Run-end / crash context", crashLines) + "\n"
        }
    }

    static func analyzeLog(_ text: String) -> LogDigest {
        var digest = LogDigest()
        guard !text.isEmpty else { return digest }
        let lines = text.components(separatedBy: .newlines)
        digest.totalLines = lines.count

        for line in lines {
            let lower = line.lowercased()
            let sample = diagnosticLine(line)
            let shader = lower.contains("shader not translated") || lower.contains("pipeline state: draws") ||
                lower.contains("pipeline creation") || lower.contains("unsupportedwavesize") ||
                lower.contains("recorded but not run") || lower.contains("shader skipped")
            let performance = lower.contains("metal frame times") || lower.contains("metal frames (since") ||
                lower.contains("stats at") || lower.contains("gpu time by pass") ||
                lower.contains("memory pressure")
            let crash = lower.contains("sigsegv") || lower.contains("fatal") || lower.contains("panic") ||
                lower.contains("fault_addr") || lower.contains("thread dump")
            if shader { digest.shaderLines = Array((digest.shaderLines + [sample]).suffix(100)) }
            if performance { digest.performanceLines = Array((digest.performanceLines + [sample]).suffix(30)) }
            if crash { digest.crashLines = Array((digest.crashLines + [sample]).suffix(30)) }
            if lower.contains("error") || lower.contains("fault") || lower.contains("panic") || lower.contains("assert") {
                digest.errorCount += 1
            } else if lower.contains("warn") {
                digest.warningCount += 1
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
        options: CollectionOptions,
        sysInfo: String,
        logDigest: LogDigest,
        includedFiles: [String]
    ) -> String {
        let notesSection = options.notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "_None provided._"
            : "Notes omitted from shared diagnostics; review them locally before sharing."

        return """
        # Run Dump Bundle: `\(runName)`

        - **Collected:** \(ISO8601DateFormatter().string(from: Date()))
        - **Source:** Selected run log (see run_diagnostics.txt)
        - **Run settings:** Values omitted; the current launcher settings may differ from this recorded run.

        ## User Notes
        \(notesSection)

        ## Settings
        The run's environment keys, when available, are listed in `source_run.env` with values redacted. No current-session shader warm-up state is attributed to this run.

        ## Log Overview
        - Analyzed excerpt lines: **\(logDigest.totalLines)**
        - Error / fault / panic mentions in sampled text: **\(logDigest.errorCount)**
        - Warning mentions in sampled text: **\(logDigest.warningCount)**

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
