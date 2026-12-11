import Foundation
import XCTest
@testable import CapriLauncher

final class DumpCollectorServiceTests: XCTestCase {
    func testParserKeepsCodesAndBoundsWindows() {
        let lines = [
            "2026-12-09T12:00:00Z WARN hash=deadbeef shader not translated: UnsupportedWaveSize",
            "2026-12-09T12:00:01Z WARN pipeline creation slot=0x218 unavailable",
            "2026-12-09T12:00:02Z INFO fps=8.0 shown_fps=32.0 Metal frames (since the last line)",
            "2026-12-09T12:00:03Z INFO frame_times_ms=world[p99=120.0] Metal frame times",
            "2026-12-09T12:00:04Z ERROR SIGSEGV fault_addr=0x10"
        ]
        let digest = DumpCollectorService.analyzeLog(lines.joined(separator: "\n"))
        XCTAssertEqual(digest.shaderLines.count, 2)
        XCTAssertTrue(digest.report.contains("deadbeef"))
        XCTAssertTrue(digest.report.contains("0x218"))
        XCTAssertTrue(digest.report.contains("fps=8.0 shown_fps=32.0"))
        XCTAssertTrue(digest.report.contains("fault_addr=0x10"))
        XCTAssertEqual(DumpCollectorService.analyzeLog("").totalLines, 0)
        XCTAssertTrue(DumpCollectorService.analyzeLog("").report.contains("not observed in sampled text"))
        let leaked = DumpCollectorService.analyzeLog("2026-12-09T12:00:00Z WARN hash=abc123 shader not translated CUSTOM_TOKEN=secretvalue email=person@example.com https://example.com/private")
        XCTAssertTrue(leaked.report.contains("hash=abc123"))
        XCTAssertFalse(leaked.report.contains("secretvalue"))
        XCTAssertFalse(leaked.report.contains("person@example.com"))
        XCTAssertFalse(leaked.report.contains("https://"))

        let many = (0..<200).map { "\($0) Metal frame times frame_times_ms=world[p99=120.0]" }.joined(separator: "\n")
        XCTAssertEqual(DumpCollectorService.analyzeLog(many).performanceLines.count, 30)
    }

    func testCollectedArchiveIsBoundedAndAttributedToSelectedRun() throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("collector-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let host = scratch.appendingPathComponent("analysis/host/launcher_runs/run-a")
        try FileManager.default.createDirectory(at: host, withIntermediateDirectories: true)
        let log = host.appendingPathComponent("run.log")
        try "2026-12-09T12:00:00Z WARN hash=deadbeef shader not translated: UnsupportedWaveSize\n2026-12-09T12:00:01Z INFO Metal frame times frame_times_ms=world[p99=120.0]\n".write(to: log, atomically: true, encoding: .utf8)
        let sidecar = host.appendingPathComponent("run.metrics.txt")
        try "2026-12-09T12:00:02Z WARN slot=0x218 pipeline creation secret=do-not-export".write(to: sidecar, atomically: true, encoding: .utf8)
        let other = scratch.appendingPathComponent("other-run.txt")
        try "unrelated-private-data".write(to: other, atomically: true, encoding: .utf8)
        let source = DiscoveredRunSource(id: "run-a", label: "run-a", subtitle: "", modifiedAt: Date(), logPath: log.path, envPath: nil, screenshotDir: nil, sidecarPaths: [sidecar.path, other.path])
        var config = LauncherConfig()
        config.dumpFolderPath = scratch.path
        let options = CollectionOptions(runName: "synthetic", source: source, includeLogs: true, includeEnvAndRepro: false, includeSystemInfo: false, includeAISummary: false, screenshotMode: .none, includeTelemetryAndCrashes: true)
        let record = try DumpCollectorService.collectAndZip(config: config, report: nil, options: options, progress: { _ in })
        XCTAssertGreaterThan(record.sizeBytes, 0)
        let unpacked = scratch.appendingPathComponent("unpacked")
        try FileManager.default.createDirectory(at: unpacked, withIntermediateDirectories: true)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        proc.arguments = ["-x", "-k", record.zipPath, unpacked.path]
        try proc.run()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0)
        let bundle = unpacked.appendingPathComponent("synthetic")
        let diagnostics = try String(contentsOf: bundle.appendingPathComponent("run_diagnostics.txt"), encoding: .utf8)
        XCTAssertTrue(diagnostics.contains("UnsupportedWaveSize"))
        XCTAssertTrue(diagnostics.contains("world[p99=120.0]"))
        let telemetry = try String(contentsOf: bundle.appendingPathComponent("telemetry/run.metrics.txt.summary.txt"), encoding: .utf8)
        XCTAssertTrue(telemetry.contains("slot=0x218"))
        XCTAssertFalse(telemetry.contains("do-not-export"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: bundle.appendingPathComponent("telemetry/other-run.txt").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: bundle.appendingPathComponent("reproduce.sh").path))
        let second = try DumpCollectorService.collectAndZip(config: config, report: nil, options: options, progress: { _ in })
        XCTAssertNotEqual(second.zipPath, record.zipPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: record.zipPath))
    }

    func testEnvironmentValuesAndExternalCrashReportsAreNotPackaged() throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("collector-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let host = scratch.appendingPathComponent("analysis/host/launcher_runs/run-a")
        try FileManager.default.createDirectory(at: host, withIntermediateDirectories: true)
        let log = host.appendingPathComponent("run.log")
        try "2026-12-09T12:00:00Z INFO stats at 10 ms\n".write(to: log, atomically: true, encoding: .utf8)
        let env = host.appendingPathComponent("run.env")
        try "CUSTOM_TOKEN=private-token-value\n".write(to: env, atomically: true, encoding: .utf8)
        let sidecar = host.appendingPathComponent("binary.txt")
        try Data([0xff, 0xfe, 0x00]).write(to: sidecar)
        let source = DiscoveredRunSource(id: "run-a", label: "run-a", subtitle: "", modifiedAt: Date(), logPath: log.path, envPath: env.path, screenshotDir: nil, sidecarPaths: [sidecar.path])
        var config = LauncherConfig()
        config.dumpFolderPath = scratch.path
        let options = CollectionOptions(runName: "private", source: source, includeLogs: true, includeEnvAndRepro: true, includeSystemInfo: false, includeAISummary: true, screenshotMode: .none, includeTelemetryAndCrashes: true)
        let record = try DumpCollectorService.collectAndZip(config: config, report: nil, options: options, progress: { _ in })
        let unpacked = scratch.appendingPathComponent("unpacked")
        try FileManager.default.createDirectory(at: unpacked, withIntermediateDirectories: true)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        proc.arguments = ["-x", "-k", record.zipPath, unpacked.path]
        try proc.run()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0)
        let bundle = unpacked.appendingPathComponent("private")
        let envText = try String(contentsOf: bundle.appendingPathComponent("source_run.env"), encoding: .utf8)
        XCTAssertEqual(envText, "CUSTOM_TOKEN=<redacted>\n")
        XCTAssertFalse(FileManager.default.fileExists(atPath: bundle.appendingPathComponent("telemetry/binary.txt").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: bundle.appendingPathComponent("reproduce.sh").path))
        let summary = try String(contentsOf: bundle.appendingPathComponent("RUN_SUMMARY.md"), encoding: .utf8)
        XCTAssertFalse(summary.contains("private-token-value"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: bundle.appendingPathComponent("run.log").path))
    }

    func testOversizedLogKeepsFinalFaultWithoutExportingRawText() throws {
        let fm = FileManager.default
        let scratch = fm.temporaryDirectory.appendingPathComponent("collector-test-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: scratch) }
        let dir = scratch.appendingPathComponent("analysis/host/launcher_runs/big")
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let log = dir.appendingPathComponent("run.log")
        let handle = try FileHandle(forWritingTo: { () -> URL in
            fm.createFile(atPath: log.path, contents: nil)
            return log
        }())
        defer { try? handle.close() }
        try handle.write(contentsOf: Data(repeating: 0x58, count: 1_200_000))
        try handle.write(contentsOf: Data("\n2026-12-09T12:00:04Z FATAL SIGSEGV fault_addr=0x10 secret=private-value\n".utf8))
        let source = DiscoveredRunSource(id: "big", label: "big", subtitle: "", modifiedAt: Date(), logPath: log.path, envPath: nil, screenshotDir: nil, sidecarPaths: [])
        var config = LauncherConfig()
        config.dumpFolderPath = scratch.path
        let options = CollectionOptions(runName: "big", source: source, includeLogs: true, includeEnvAndRepro: false, includeSystemInfo: false, includeAISummary: false, screenshotMode: .none, includeTelemetryAndCrashes: false)
        let result = try DumpCollectorService.collectAndZip(config: config, report: nil, options: options, progress: { _ in })
        let unpacked = scratch.appendingPathComponent("unpacked")
        try fm.createDirectory(at: unpacked, withIntermediateDirectories: true)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        proc.arguments = ["-x", "-k", result.zipPath, unpacked.path]
        try proc.run()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0)
        let bundle = unpacked.appendingPathComponent("big")
        let text = try String(contentsOf: bundle.appendingPathComponent("run_diagnostics.txt"), encoding: .utf8)
        XCTAssertTrue(text.contains("fault_addr=0x10"))
        XCTAssertFalse(text.contains("private-value"))
        XCTAssertFalse(fm.fileExists(atPath: bundle.appendingPathComponent("run.log").path))
    }

    func testCollectorRejectsLogOutsideSelectedDump() throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("collector-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        var config = LauncherConfig()
        config.dumpFolderPath = scratch.path
        let source = DiscoveredRunSource(id: "other", label: "other", subtitle: "", modifiedAt: Date(), logPath: "/etc/hosts", envPath: nil, screenshotDir: nil, sidecarPaths: [])
        XCTAssertThrowsError(try DumpCollectorService.collectAndZip(config: config, report: nil, options: CollectionOptions(runName: "outside", source: source), progress: { _ in })) { error in
            guard case CollectorError.invalidSource = error else { return XCTFail("Unexpected error: \(error)") }
        }
    }
}
