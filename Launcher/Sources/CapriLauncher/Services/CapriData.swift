import Foundation

/// Where Capri keeps what it writes: its settings (`config.json`), the saves it runs the
/// game with (`Saves`), the game's prepared shaders (`ShaderCache`) and the warm-up pass's
/// own scratch files (`Warmup`).
///
/// The folder is `~/Library/Application Support/Capri` unless the user chose another one
/// in Settings. The choice is one line of text in `data_location.txt` in that default
/// folder, read when Capri starts; nothing of it is in the app bundle.
enum CapriData {
    private static let lock = NSLock()
    private static var chosen: URL?
    private static var resolved = false

    /// `~/Library/Application Support/Capri`: the default data folder, and always the
    /// place of the one-line pointer to a chosen one.
    static var homeURL: URL {
        let fm = FileManager.default
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSupport.appendingPathComponent("Capri", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static var pointerURL: URL { homeURL.appendingPathComponent("data_location.txt") }

    /// The folder the user chose, as written down (nil: the default), whether or not it
    /// can be reached right now.
    static var chosenURL: URL? {
        lock.lock(); defer { lock.unlock() }
        if !resolved {
            resolved = true
            if let text = try? String(contentsOf: pointerURL, encoding: .utf8) {
                let path = text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !path.isEmpty { chosen = URL(fileURLWithPath: path, isDirectory: true) }
            }
        }
        return chosen
    }

    /// Whether a chosen folder is written down but cannot be used now (its disk is not
    /// connected, or the folder was removed). Capri then works from the default folder
    /// and leaves the choice as it is.
    static var chosenIsMissing: Bool {
        guard let url = chosenURL else { return false }
        return !usable(url)
    }

    static var isDefault: Bool { chosenURL == nil }

    /// The data folder in use.
    static var rootURL: URL {
        if let url = chosenURL, usable(url) { return url }
        return homeURL
    }

    static var configURL: URL { rootURL.appendingPathComponent("config.json") }

    static var savesURL: URL { made(rootURL.appendingPathComponent("Saves", isDirectory: true)) }

    /// The game's prepared shaders, a folder of their own in the data folder
    /// (`XH_SHADER_METAL_CACHE`).
    static var shaderCacheURL: URL { made(rootURL.appendingPathComponent("ShaderCache", isDirectory: true)) }

    /// The warm-up pass's throwaway save and its log.
    static var warmupURL: URL { made(rootURL.appendingPathComponent("Warmup", isDirectory: true)) }

    private static func made(_ url: URL) -> URL {
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private static func usable(_ url: URL) -> Bool {
        var isDir: ObjCBool = false
        let fm = FileManager.default
        return fm.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue && fm.isWritableFile(atPath: url.path)
    }

    /// The folder Capri would use for a folder picked in the panel: the folder itself when
    /// it is named Capri or already holds Capri's data, else a `Capri` folder inside it, so
    /// that a pick like "Games" does not get loose files.
    static func folder(forPicked picked: URL) -> URL {
        let fm = FileManager.default
        let holdsData = fm.fileExists(atPath: picked.appendingPathComponent("config.json").path)
            || fm.fileExists(atPath: picked.appendingPathComponent("Saves").path)
        if picked.lastPathComponent.lowercased() == "capri" || holdsData { return picked }
        return picked.appendingPathComponent("Capri", isDirectory: true)
    }

    enum MoveError: LocalizedError {
        case notWritable(String)
        case sameFolder
        case inside(String)

        var errorDescription: String? {
            switch self {
            case .notWritable(let path): return "Capri cannot write to \(path)."
            case .sameFolder: return "That is the folder already in use."
            case .inside(let what): return "The data folder cannot be inside \(what)."
            }
        }
    }

    struct MoveResult {
        var adoptedExisting = false
        var copiedSaves = false
        var movedShaders = false
        var notes: [String] = []
    }

    /// Makes `target` (nil: the default folder) the data folder.
    ///
    /// Settings and saves are copied, never moved: the old folder keeps its copy. Prepared
    /// shaders are moved (they are large and can be made again). Where the new folder
    /// already holds Capri data (a folder used before, or by another Mac's Capri), that
    /// data is used as it is and nothing is written over.
    /// Call it off the main thread: shaders moved to another disk are copied file by file.
    static func move(to target: URL?, status: (String) -> Void) throws -> MoveResult {
        let fm = FileManager.default
        let from = rootURL
        // (The default folder picked by hand is the default.)
        let target = target?.standardizedFileURL.path == homeURL.standardizedFileURL.path ? nil : target
        let to = target ?? homeURL
        if to.standardizedFileURL.path == from.standardizedFileURL.path {
            // (Back to a chosen folder that is in use, or to the default while on it.)
            if (target == nil) == isDefault { throw MoveError.sameFolder }
        }
        if to.standardizedFileURL.path.hasPrefix(Bundle.main.bundleURL.standardizedFileURL.path + "/") {
            throw MoveError.inside("the app itself")
        }
        do {
            try fm.createDirectory(at: to, withIntermediateDirectories: true)
        } catch {
            throw MoveError.notWritable(to.path)
        }
        guard fm.isWritableFile(atPath: to.path) else { throw MoveError.notWritable(to.path) }

        var result = MoveResult()
        let same = to.standardizedFileURL.path == from.standardizedFileURL.path
        if !same {
            // Settings
            let toConfig = to.appendingPathComponent("config.json")
            let fromConfig = from.appendingPathComponent("config.json")
            if fm.fileExists(atPath: toConfig.path) {
                result.adoptedExisting = true
            } else if fm.fileExists(atPath: fromConfig.path) {
                status("Copying settings…")
                try? fm.copyItem(at: fromConfig, to: toConfig)
            }
            // Saves
            let toSaves = to.appendingPathComponent("Saves", isDirectory: true)
            let fromSaves = from.appendingPathComponent("Saves", isDirectory: true)
            if fm.fileExists(atPath: toSaves.path) {
                result.adoptedExisting = true
            } else if fm.fileExists(atPath: fromSaves.path) {
                status("Copying saves…")
                do {
                    try fm.copyItem(at: fromSaves, to: toSaves)
                    result.copiedSaves = true
                } catch {
                    // (Half a copy of the saves is worse than none: the game would start from it.)
                    try? fm.removeItem(at: toSaves)
                    throw error
                }
            }
            // Prepared shaders
            let toShaders = to.appendingPathComponent("ShaderCache", isDirectory: true)
            let fromShaders = from.appendingPathComponent("ShaderCache", isDirectory: true)
            if fm.fileExists(atPath: fromShaders.path), !holdsFiles(toShaders) {
                status("Moving prepared shaders…")
                try? fm.removeItem(at: toShaders)
                do {
                    try fm.moveItem(at: fromShaders, to: toShaders)
                    result.movedShaders = true
                } catch {
                    result.notes.append("The prepared shaders could not be moved (\(error.localizedDescription)); they will be prepared again in the new folder.")
                }
            }
        }

        // The choice itself, last: until here a failure leaves Capri where it was.
        lock.lock()
        if target == nil {
            try? fm.removeItem(at: pointerURL)
            chosen = nil
        } else {
            try? (to.path + "\n").write(to: pointerURL, atomically: true, encoding: .utf8)
            chosen = to
        }
        resolved = true
        lock.unlock()
        return result
    }

    /// Whether `url` is a folder with at least one entry.
    static func holdsFiles(_ url: URL) -> Bool {
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: url.path) else { return false }
        return entries.contains { !$0.hasPrefix(".") }
    }

    /// The path as shown to the user: the home folder as `~`.
    static func display(_ url: URL) -> String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let path = url.path
        return path.hasPrefix(home) ? "~" + path.dropFirst(home.count) : path
    }
}
