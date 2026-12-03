import CryptoKit
import Foundation

public struct SkillManifest: Codable, Sendable, Equatable {
    public let skillName: String
    public let appVersion: String
    public let contentSHA256: String
    public let files: [String: String]

    enum CodingKeys: String, CodingKey {
        case skillName = "skill_name"
        case appVersion = "app_version"
        case contentSHA256 = "content_sha256"
        case files
    }

    public init(
        skillName: String,
        appVersion: String,
        contentSHA256: String,
        files: [String: String]
    ) {
        self.skillName = skillName
        self.appVersion = appVersion
        self.contentSHA256 = contentSHA256
        self.files = files
    }
}

public enum SkillTargetKind: String, CaseIterable, Identifiable, Sendable {
    case antigravity
    case agents
    case claude
    case codex

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .antigravity: return "Antigravity (Gemini)"
        case .agents: return "通用 Agent (~/.agents)"
        case .claude: return "Claude Code"
        case .codex: return "Codex"
        }
    }

    public var agentRootRelativePath: String {
        switch self {
        case .antigravity: return ".gemini"
        case .agents: return ".agents"
        case .claude: return ".claude"
        case .codex: return ".codex"
        }
    }

    public var skillRelativePath: String {
        switch self {
        case .antigravity: return ".gemini/config/skills/acpm-audio"
        case .agents: return ".agents/skills/acpm-audio"
        case .claude: return ".claude/skills/acpm-audio"
        case .codex: return ".codex/skills/acpm-audio"
        }
    }

    public func agentRootURL(homeDirectory: URL) -> URL {
        homeDirectory.appendingPathComponent(agentRootRelativePath, isDirectory: true)
    }

    public func targetURL(homeDirectory: URL) -> URL {
        homeDirectory.appendingPathComponent(skillRelativePath, isDirectory: true)
    }
}

public enum SkillInstallMode: Sendable, Equatable {
    case none
    case managedSymlink
    case externalSymlink(destination: String)
    case directory

    public var label: String {
        switch self {
        case .none: return "未部署"
        case .managedSymlink: return "托管软链"
        case .externalSymlink: return "外部软链"
        case .directory: return "独立副本"
        }
    }
}

public enum SkillSyncStatus: Sendable, Equatable {
    case synced
    case outdated(installedVersion: String?)
    case locallyModified(baseVersion: String)
    case brokenSymlink
    case notInstalled

    public var canAutoSync: Bool {
        switch self {
        case .outdated, .brokenSymlink:
            return true
        case .synced, .locallyModified, .notInstalled:
            return false
        }
    }
}

public struct SkillTargetState: Identifiable, Sendable, Equatable {
    public var id: SkillTargetKind { kind }
    public let kind: SkillTargetKind
    public let targetURL: URL
    public let agentRootExists: Bool
    public let installMode: SkillInstallMode
    public let status: SkillSyncStatus
    public let installedVersion: String?
    public let installedSHA256: String?

    public init(
        kind: SkillTargetKind,
        targetURL: URL,
        agentRootExists: Bool,
        installMode: SkillInstallMode,
        status: SkillSyncStatus,
        installedVersion: String?,
        installedSHA256: String?
    ) {
        self.kind = kind
        self.targetURL = targetURL
        self.agentRootExists = agentRootExists
        self.installMode = installMode
        self.status = status
        self.installedVersion = installedVersion
        self.installedSHA256 = installedSHA256
    }
}

public enum SkillSyncError: LocalizedError, Sendable {
    case bundledSkillMissing
    case locallyModifiedRequiresForce(String)
    case syncFailed(String)

    public var errorDescription: String? {
        switch self {
        case .bundledSkillMissing:
            return "应用包内未找到内置 acpm-audio Skill。"
        case .locallyModifiedRequiresForce(let name):
            return "\(name) 下的 acpm-audio Skill 存在本地修改，请手动点击「覆盖同步」。"
        case .syncFailed(let detail):
            return "同步 Skill 失败：\(detail)"
        }
    }
}

@Observable
@MainActor
public final class SkillSyncManager {
    public nonisolated static let skillName = "acpm-audio"
    public nonisolated static let manifestFileName = ".acpm-skill-manifest.json"
    private static let autoSyncDefaultsKey = "acpm.autoSyncSkills"

    public var autoSyncSkills: Bool {
        didSet {
            userDefaults.set(autoSyncSkills, forKey: Self.autoSyncDefaultsKey)
        }
    }

    public private(set) var bundledVersion: String
    public private(set) var bundledSHA256: String?
    public private(set) var bundledSkillURL: URL?
    public private(set) var managedSkillURL: URL
    public private(set) var targets: [SkillTargetState] = []
    public private(set) var lastSyncedAt: Date?
    public private(set) var lastError: String?

    private let bundle: Bundle
    private let userDefaults: UserDefaults
    private let homeDirectory: URL
    private let overrideBundledSkillURL: URL?

    public init(
        bundle: Bundle = .main,
        userDefaults: UserDefaults = .standard,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
        applicationSupportDirectory: URL? = nil,
        bundledSkillDirectory: URL? = nil,
        appVersion: String? = nil
    ) {
        self.bundle = bundle
        self.userDefaults = userDefaults
        self.homeDirectory = homeDirectory
        self.overrideBundledSkillURL = bundledSkillDirectory

        let fallbackVersion = (bundle.infoDictionary?["CFBundleShortVersionString"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "0.2.3"
        self.bundledVersion = appVersion?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false
            ? appVersion!.trimmingCharacters(in: .whitespacesAndNewlines)
            : fallbackVersion

        let appSupportRoot = applicationSupportDirectory
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? homeDirectory.appendingPathComponent("Library/Application Support", isDirectory: true)
        self.managedSkillURL = appSupportRoot
            .appendingPathComponent("acpm-desktop/skills/\(Self.skillName)", isDirectory: true)

        if userDefaults.object(forKey: Self.autoSyncDefaultsKey) == nil {
            userDefaults.set(true, forKey: Self.autoSyncDefaultsKey)
        }
        self.autoSyncSkills = userDefaults.bool(forKey: Self.autoSyncDefaultsKey)

        refresh()
    }

    public var hasBundledSkill: Bool {
        bundledSkillURL != nil && bundledSHA256 != nil
    }

    public var outdatedCount: Int {
        targets.filter { $0.status.canAutoSync }.count
    }

    public var hasOutdatedTargets: Bool {
        outdatedCount > 0
    }

    public var syncedCount: Int {
        targets.filter { $0.status == .synced }.count
    }

    public var visibleTargets: [SkillTargetState] {
        let filtered = targets.filter { $0.agentRootExists || $0.status != .notInstalled }
        return filtered.isEmpty ? targets : filtered
    }

    public func refresh() {
        let fm = FileManager.default
        let resolvedBundled = overrideBundledSkillURL
            ?? Self.resolveBundledSkillURL(bundle: bundle, fileManager: fm)
        bundledSkillURL = resolvedBundled

        if let resolvedBundled {
            if let manifest = Self.readManifest(in: resolvedBundled, fileManager: fm) {
                if overrideBundledSkillURL == nil {
                    bundledVersion = manifest.appVersion
                }
            }
            if let digest = try? Self.computeDirectoryDigest(at: resolvedBundled, fileManager: fm) {
                bundledSHA256 = digest.contentSHA256
            } else {
                bundledSHA256 = nil
            }
        } else {
            bundledSHA256 = nil
        }

        targets = SkillTargetKind.allCases.map { kind in
            inspectTarget(kind, fileManager: fm)
        }
    }

    @discardableResult
    public func ensureManagedCopyUpdated() throws -> Bool {
        let fm = FileManager.default
        guard let sourceURL = bundledSkillURL
                ?? overrideBundledSkillURL
                ?? Self.resolveBundledSkillURL(bundle: bundle, fileManager: fm)
        else {
            throw SkillSyncError.bundledSkillMissing
        }

        let digest = try Self.computeDirectoryDigest(at: sourceURL, fileManager: fm)
        bundledSkillURL = sourceURL
        bundledSHA256 = digest.contentSHA256

        if let existingManifest = Self.readManifest(in: managedSkillURL, fileManager: fm),
           existingManifest.contentSHA256 == digest.contentSHA256,
           existingManifest.appVersion == bundledVersion,
           let existingDigest = try? Self.computeDirectoryDigest(at: managedSkillURL, fileManager: fm),
           existingDigest.contentSHA256 == digest.contentSHA256
        {
            return false
        }

        let parentURL = managedSkillURL.deletingLastPathComponent()
        try fm.createDirectory(at: parentURL, withIntermediateDirectories: true)

        let stageURL = parentURL.appendingPathComponent(".acpm-skill-stage-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: stageURL, withIntermediateDirectories: true)
        var cleanupStage = true
        defer {
            if cleanupStage {
                try? fm.removeItem(at: stageURL)
            }
        }

        try Self.copyCleanSkillTree(from: sourceURL, to: stageURL, fileManager: fm)
        let scriptURL = stageURL.appendingPathComponent("scripts/acpm_audio.py")
        if fm.fileExists(atPath: scriptURL.path) {
            try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: scriptURL.path)
        }

        let manifest = SkillManifest(
            skillName: Self.skillName,
            appVersion: bundledVersion,
            contentSHA256: digest.contentSHA256,
            files: digest.files
        )
        try Self.writeManifest(manifest, to: stageURL)

        if fm.fileExists(atPath: managedSkillURL.path) {
            _ = try fm.replaceItemAt(managedSkillURL, withItemAt: stageURL)
            cleanupStage = false
        } else {
            try fm.moveItem(at: stageURL, to: managedSkillURL)
            cleanupStage = false
        }
        return true
    }

    public func syncTarget(_ kind: SkillTargetKind, forceOverwriteModified: Bool = false) throws {
        let fm = FileManager.default
        do {
            _ = try ensureManagedCopyUpdated()
        } catch {
            lastError = error.localizedDescription
            throw error
        }

        let current = inspectTarget(kind, fileManager: fm)
        if case .locallyModified = current.status, !forceOverwriteModified {
            let err = SkillSyncError.locallyModifiedRequiresForce(kind.displayName)
            lastError = err.localizedDescription
            throw err
        }

        let targetURL = current.targetURL
        let parentURL = targetURL.deletingLastPathComponent()
        do {
            try fm.createDirectory(at: parentURL, withIntermediateDirectories: true)

            if current.installMode == .managedSymlink, current.status == .synced {
                lastError = nil
                lastSyncedAt = Date()
                refresh()
                return
            }

            var backupURL: URL?
            if (try? fm.attributesOfItem(atPath: targetURL.path)) != nil {
                let tmpBackup = parentURL.appendingPathComponent(".\(Self.skillName)-backup-\(UUID().uuidString)")
                try fm.moveItem(at: targetURL, to: tmpBackup)
                backupURL = tmpBackup
            }

            do {
                try fm.createSymbolicLink(at: targetURL, withDestinationURL: managedSkillURL)
                if let backupURL {
                    try? fm.removeItem(at: backupURL)
                }
            } catch {
                if let backupURL {
                    try? fm.moveItem(at: backupURL, to: targetURL)
                }
                throw error
            }

            lastError = nil
            lastSyncedAt = Date()
            refresh()
        } catch let syncErr as SkillSyncError {
            lastError = syncErr.localizedDescription
            throw syncErr
        } catch {
            let wrapped = SkillSyncError.syncFailed(error.localizedDescription)
            lastError = wrapped.localizedDescription
            throw wrapped
        }
    }

    @discardableResult
    public func syncAllOutdated(includeModified: Bool = false) throws -> Int {
        _ = try ensureManagedCopyUpdated()
        refresh()

        var synced = 0
        for state in targets {
            let shouldSync: Bool
            switch state.status {
            case .outdated, .brokenSymlink:
                shouldSync = true
            case .locallyModified:
                shouldSync = includeModified
            case .synced, .notInstalled:
                shouldSync = false
            }
            if shouldSync {
                try syncTarget(state.kind, forceOverwriteModified: includeModified)
                synced += 1
            }
        }
        refresh()
        return synced
    }

    @discardableResult
    public func performStartupCheckAndAutoSync() -> Int {
        refresh()
        guard hasBundledSkill else { return 0 }

        var managedUpdated = false
        do {
            managedUpdated = try ensureManagedCopyUpdated()
        } catch {
            lastError = error.localizedDescription
            return 0
        }

        refresh()
        let managedSymlinkCount = targets.filter {
            $0.installMode == .managedSymlink && $0.status == .synced
        }.count

        var syncedCount = 0
        if autoSyncSkills {
            for state in targets where state.status.canAutoSync {
                do {
                    try syncTarget(state.kind, forceOverwriteModified: false)
                    syncedCount += 1
                } catch {
                    lastError = error.localizedDescription
                }
            }
            refresh()
        }

        if managedUpdated && managedSymlinkCount > 0 {
            lastSyncedAt = Date()
            return syncedCount + managedSymlinkCount
        }
        return syncedCount
    }

    // MARK: - Inspection & Pure Helpers

    private func inspectTarget(_ kind: SkillTargetKind, fileManager: FileManager) -> SkillTargetState {
        let agentRootURL = kind.agentRootURL(homeDirectory: homeDirectory)
        var rootIsDir: ObjCBool = false
        let agentRootExists = fileManager.fileExists(atPath: agentRootURL.path, isDirectory: &rootIsDir) && rootIsDir.boolValue
        let targetURL = kind.targetURL(homeDirectory: homeDirectory)

        guard let attrs = try? fileManager.attributesOfItem(atPath: targetURL.path) else {
            return SkillTargetState(
                kind: kind,
                targetURL: targetURL,
                agentRootExists: agentRootExists,
                installMode: .none,
                status: .notInstalled,
                installedVersion: nil,
                installedSHA256: nil
            )
        }

        let fileType = attrs[.type] as? FileAttributeType
        let installMode: SkillInstallMode
        if fileType == .typeSymbolicLink {
            let rawDest = (try? fileManager.destinationOfSymbolicLink(atPath: targetURL.path)) ?? ""
            let resolvedDest = URL(
                fileURLWithPath: rawDest,
                relativeTo: targetURL.deletingLastPathComponent()
            ).standardizedFileURL
            let resolvedManaged = managedSkillURL.standardizedFileURL
            let isManaged = resolvedDest.path == resolvedManaged.path
                || resolvedDest.resolvingSymlinksInPath().path == resolvedManaged.resolvingSymlinksInPath().path
            installMode = isManaged ? .managedSymlink : .externalSymlink(destination: rawDest)

            var destIsDir: ObjCBool = false
            if !fileManager.fileExists(atPath: targetURL.path, isDirectory: &destIsDir) || !destIsDir.boolValue {
                return SkillTargetState(
                    kind: kind,
                    targetURL: targetURL,
                    agentRootExists: agentRootExists,
                    installMode: installMode,
                    status: .brokenSymlink,
                    installedVersion: nil,
                    installedSHA256: nil
                )
            }
        } else {
            installMode = .directory
            var isDir: ObjCBool = false
            if !fileManager.fileExists(atPath: targetURL.path, isDirectory: &isDir) || !isDir.boolValue {
                return SkillTargetState(
                    kind: kind,
                    targetURL: targetURL,
                    agentRootExists: agentRootExists,
                    installMode: installMode,
                    status: .outdated(installedVersion: nil),
                    installedVersion: nil,
                    installedSHA256: nil
                )
            }
        }

        let manifest = Self.readManifest(in: targetURL, fileManager: fileManager)
        let digest = try? Self.computeDirectoryDigest(at: targetURL, fileManager: fileManager)
        let actualSHA = digest?.contentSHA256

        let status: SkillSyncStatus
        if let expectedSHA = bundledSHA256, let actualSHA, actualSHA == expectedSHA {
            status = .synced
        } else if let manifest, let actualSHA, actualSHA != manifest.contentSHA256 {
            status = .locallyModified(baseVersion: manifest.appVersion)
        } else {
            status = .outdated(installedVersion: manifest?.appVersion)
        }

        return SkillTargetState(
            kind: kind,
            targetURL: targetURL,
            agentRootExists: agentRootExists,
            installMode: installMode,
            status: status,
            installedVersion: manifest?.appVersion,
            installedSHA256: actualSHA
        )
    }

    public nonisolated static func resolveBundledSkillURL(
        bundle: Bundle = .main,
        fileManager: FileManager = .default
    ) -> URL? {
        if let resourceURL = bundle.resourceURL {
            let bundled = resourceURL.appendingPathComponent("skills/\(skillName)", isDirectory: true)
            if fileManager.isReadableFile(atPath: bundled.appendingPathComponent("SKILL.md").path) {
                return bundled
            }
        }
        var cursor = bundle.bundleURL.deletingLastPathComponent()
        for _ in 0..<8 {
            let candidate = cursor.appendingPathComponent("skills/\(skillName)", isDirectory: true)
            if fileManager.isReadableFile(atPath: candidate.appendingPathComponent("SKILL.md").path) {
                return candidate
            }
            cursor.deleteLastPathComponent()
        }
        return nil
    }

    public nonisolated static func readManifest(
        in directoryURL: URL,
        fileManager: FileManager = .default
    ) -> SkillManifest? {
        let resolved = directoryURL.resolvingSymlinksInPath()
        let manifestURL = resolved.appendingPathComponent(manifestFileName)
        guard fileManager.isReadableFile(atPath: manifestURL.path),
              let data = try? Data(contentsOf: manifestURL)
        else {
            return nil
        }
        return try? JSONDecoder().decode(SkillManifest.self, from: data)
    }

    public nonisolated static func writeManifest(
        _ manifest: SkillManifest,
        to directoryURL: URL
    ) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var data = try encoder.encode(manifest)
        data.append(0x0A)
        let manifestURL = directoryURL.appendingPathComponent(manifestFileName)
        try data.write(to: manifestURL, options: .atomic)
    }

    public nonisolated static func computeDirectoryDigest(
        at rootURL: URL,
        fileManager: FileManager = .default
    ) throws -> (contentSHA256: String, files: [String: String]) {
        let resolvedRoot = rootURL.resolvingSymlinksInPath()
        var files: [String: String] = [:]

        func walk(currentDir: URL, relativePrefix: String) throws {
            let entries = try fileManager.contentsOfDirectory(
                at: currentDir,
                includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
                options: []
            ).sorted { $0.lastPathComponent < $1.lastPathComponent }

            for entry in entries {
                let name = entry.lastPathComponent
                if name == manifestFileName
                    || name == ".DS_Store"
                    || name == "__pycache__"
                    || name.hasPrefix(".")
                    || name.hasSuffix(".pyc")
                {
                    continue
                }
                let relPath = relativePrefix.isEmpty ? name : "\(relativePrefix)/\(name)"
                let resolvedEntry = entry.resolvingSymlinksInPath()
                let values = try resolvedEntry.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey])
                if values.isDirectory == true {
                    try walk(currentDir: resolvedEntry, relativePrefix: relPath)
                } else if values.isRegularFile == true {
                    files[relPath] = try sha256Hex(of: resolvedEntry)
                }
            }
        }

        try walk(currentDir: resolvedRoot, relativePrefix: "")
        let sortedPairs = files.sorted { $0.key < $1.key }
        var payload = ""
        for (relPath, hex) in sortedPairs {
            payload += "\(relPath)\n\(hex)\n"
        }
        let digest = SHA256.hash(data: Data(payload.utf8))
        let contentHex = digest.map { String(format: "%02x", $0) }.joined()
        return (contentHex, files)
    }

    private nonisolated static func copyCleanSkillTree(
        from sourceRoot: URL,
        to destinationRoot: URL,
        fileManager: FileManager
    ) throws {
        let resolvedSource = sourceRoot.resolvingSymlinksInPath()

        func copyDir(_ src: URL, to dst: URL) throws {
            let entries = try fileManager.contentsOfDirectory(
                at: src,
                includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
                options: []
            )
            for entry in entries {
                let name = entry.lastPathComponent
                if name == manifestFileName
                    || name == ".DS_Store"
                    || name == "__pycache__"
                    || name.hasPrefix(".")
                    || name.hasSuffix(".pyc")
                {
                    continue
                }
                let resolvedEntry = entry.resolvingSymlinksInPath()
                let values = try resolvedEntry.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey])
                let destItem = dst.appendingPathComponent(name)
                if values.isDirectory == true {
                    try fileManager.createDirectory(at: destItem, withIntermediateDirectories: true)
                    try copyDir(resolvedEntry, to: destItem)
                } else if values.isRegularFile == true {
                    try fileManager.copyItem(at: resolvedEntry, to: destItem)
                }
            }
        }

        try copyDir(resolvedSource, to: destinationRoot)
    }

    private nonisolated static func sha256Hex(of fileURL: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 1_048_576) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
