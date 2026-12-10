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
        XCTAssertTrue(DumpCollectorService.analyzeLog("").report.contains("not observed (no log)"))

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
        try "path=\(FileManager.default.homeDirectoryForCurrentUser.path)/secret".write(to: sidecar, atomically: true, encoding: .utf8)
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
        let telemetry = try String(contentsOf: bundle.appendingPathComponent("telemetry/run.metrics.txt"), encoding: .utf8)
        XCTAssertFalse(telemetry.contains(FileManager.default.homeDirectoryForCurrentUser.path))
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
