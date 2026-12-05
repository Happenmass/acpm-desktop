import CFNetwork
import CryptoKit
import Foundation

public struct AvailableAppUpdate: Sendable, Equatable {
    public let version: String
    public let tagName: String
    public let title: String
    public let releaseNotes: String
    public let releasePageURL: URL
    public let dmgURL: URL
    public let dmgSize: Int64?
    public let sha256URL: URL?
    public let expectedSHA256: String?

    public init(
        version: String,
        tagName: String,
        title: String,
        releaseNotes: String,
        releasePageURL: URL,
        dmgURL: URL,
        dmgSize: Int64? = nil,
        sha256URL: URL? = nil,
        expectedSHA256: String? = nil
    ) {
        self.version = version
        self.tagName = tagName
        self.title = title
        self.releaseNotes = releaseNotes
        self.releasePageURL = releasePageURL
        self.dmgURL = dmgURL
        self.dmgSize = dmgSize
        self.sha256URL = sha256URL
        self.expectedSHA256 = expectedSHA256
    }
}

public struct UpdateProxyConfig: Sendable, Equatable {
    public let scheme: String
    public let host: String
    public let port: Int

    public init(scheme: String, host: String, port: Int) {
        self.scheme = scheme
        self.host = host
        self.port = port
    }

    public var isSocks: Bool {
        scheme == "socks" || scheme == "socks5" || scheme == "socks5h"
    }

    public var connectionProxyDictionary: [AnyHashable: Any] {
        if isSocks {
            return [
                kCFNetworkProxiesSOCKSEnable as String: 1,
                kCFNetworkProxiesSOCKSProxy as String: host,
                kCFNetworkProxiesSOCKSPort as String: port,
            ]
        }
        return [
            kCFNetworkProxiesHTTPEnable as String: 1,
            kCFNetworkProxiesHTTPProxy as String: host,
            kCFNetworkProxiesHTTPPort as String: port,
            kCFNetworkProxiesHTTPSEnable as String: 1,
            kCFNetworkProxiesHTTPSProxy as String: host,
            kCFNetworkProxiesHTTPSPort as String: port,
        ]
    }
}

public enum AppUpdateState: Sendable, Equatable {
    case idle
    case checking
    case upToDate(checkedAt: Date)
    case available(AvailableAppUpdate)
    case downloading(
        update: AvailableAppUpdate,
        progress: Double,
        downloadedBytes: Int64,
        totalBytes: Int64,
        bytesPerSecond: Int64
    )
    case verifying(update: AvailableAppUpdate)
    case installing(update: AvailableAppUpdate)
    case failed(message: String, releaseURL: URL?)

    public var isBusy: Bool {
        switch self {
        case .checking, .downloading, .verifying, .installing:
            return true
        case .idle, .upToDate, .available, .failed:
            return false
        }
    }
}

public enum UpdateInstallTarget: Sendable, Equatable {
    case writableApp(URL)
    case readOnlyOrNonApp(reason: String)

    public var isWritableApp: Bool {
        if case .writableApp = self { return true }
        return false
    }
}

public struct StagedAppUpdate: Sendable, Equatable {
    public let installedAppURL: URL
    public let stagedAppURL: URL
    public let stagingDirURL: URL
    public let helperScriptURL: URL

    public init(
        installedAppURL: URL,
        stagedAppURL: URL,
        stagingDirURL: URL,
        helperScriptURL: URL
    ) {
        self.installedAppURL = installedAppURL
        self.stagedAppURL = stagedAppURL
        self.stagingDirURL = stagingDirURL
        self.helperScriptURL = helperScriptURL
    }
}

public enum AppUpdaterError: LocalizedError, Sendable {
    case invalidInstallTarget(String)
    case missingExpectedChecksum
    case checksumMismatch(expected: String, actual: String)
    case networkFailure(String)
    case invalidReleasePayload(String)
    case mountFailed(String)
    case missingAppInDMG
    case signatureVerificationFailed(String)
    case missingHelperScript

    public var errorDescription: String? {
        switch self {
        case .invalidInstallTarget(let reason):
            return reason
        case .missingExpectedChecksum:
            return "未找到发布包的 SHA-256 校验摘要，已取消安装。"
        case .checksumMismatch(let expected, let actual):
            return "安装包 SHA-256 校验失败（预期 \(expected.prefix(12))…，实际 \(actual.prefix(12))…）。"
        case .networkFailure(let detail):
            return detail
        case .invalidReleasePayload(let detail):
            return detail
        case .mountFailed(let detail):
            return "挂载 DMG 失败：\(detail)"
        case .missingAppInDMG:
            return "下载的 DMG 中未找到 AcpmRuntime.app。"
        case .signatureVerificationFailed(let detail):
            return "安装包签名验证未通过：\(detail)"
        case .missingHelperScript:
            return "应用包内缺少 install-mac-update.sh 更新安装脚本。"
        }
    }
}

@Observable
@MainActor
public final class AppUpdater {
    public nonisolated static let repositorySlug = "Happenmass/acpm-desktop"
    public nonisolated static let expectedBundleIdentifier = "com.acpm.desktop.runtime"
    public nonisolated static let dmgAssetName = "AcpmRuntime-macos-arm64.dmg"
    public nonisolated static let sha256AssetName = "AcpmRuntime-macos-arm64.dmg.sha256"
    public static let latestReleaseAPIURL = URL(string: "https://api.github.com/repos/\(repositorySlug)/releases/latest")!
    public static let releasesPageURL = URL(string: "https://github.com/\(repositorySlug)/releases")!

    private nonisolated static let allowedDownloadHosts: Set<String> = [
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    ]

    private static let autoCheckDefaultsKey = "acpm.autoCheckUpdates"
    private static let lastCheckAtDefaultsKey = "acpm.lastUpdateCheckAt"
    public nonisolated static let proxyURLDefaultsKey = "acpm.updateProxyURL"
    private static let periodicCheckInterval: TimeInterval = 6 * 60 * 60

    public var state: AppUpdateState = .idle
    public var autoCheckUpdates: Bool {
        didSet {
            userDefaults.set(autoCheckUpdates, forKey: Self.autoCheckDefaultsKey)
            if autoCheckUpdates {
                startPeriodicChecks()
            } else {
                stopPeriodicChecks()
            }
        }
    }
    public var proxyURLString: String {
        didSet {
            let trimmed = proxyURLString.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed != proxyURLString {
                proxyURLString = trimmed
                return
            }
            if trimmed.isEmpty {
                userDefaults.removeObject(forKey: Self.proxyURLDefaultsKey)
            } else {
                userDefaults.set(trimmed, forKey: Self.proxyURLDefaultsKey)
            }
        }
    }
    public private(set) var lastCheckedAt: Date?

    public let currentVersion: String
    private let userDefaults: UserDefaults
    private let bundle: Bundle
    private var periodicTask: Task<Void, Never>?
    private var downloadTask: Task<StagedAppUpdate, Error>?

    public init(
        bundle: Bundle = .main,
        userDefaults: UserDefaults = .standard
    ) {
        self.bundle = bundle
        self.userDefaults = userDefaults
        self.currentVersion = (bundle.infoDictionary?["CFBundleShortVersionString"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "0.2.6"

        if userDefaults.object(forKey: Self.autoCheckDefaultsKey) == nil {
            userDefaults.set(true, forKey: Self.autoCheckDefaultsKey)
        }
        self.autoCheckUpdates = userDefaults.bool(forKey: Self.autoCheckDefaultsKey)
        self.proxyURLString = (userDefaults.string(forKey: Self.proxyURLDefaultsKey) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let ts = userDefaults.double(forKey: Self.lastCheckAtDefaultsKey)
        self.lastCheckedAt = ts > 0 ? Date(timeIntervalSince1970: ts) : nil
    }

    public var installTarget: UpdateInstallTarget {
        Self.resolveInstallTarget(bundleURL: bundle.bundleURL)
    }

    // MARK: - Periodic & Manual Check

    public func startPeriodicChecks() {
        guard autoCheckUpdates, periodicTask == nil else { return }
        periodicTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(15))
            while !Task.isCancelled {
                guard let self else { break }
                if self.autoCheckUpdates && !self.state.isBusy {
                    let due: Bool
                    if let last = self.lastCheckedAt {
                        due = Date().timeIntervalSince(last) >= Self.periodicCheckInterval
                    } else {
                        due = true
                    }
                    if due {
                        await self.checkForUpdates(userInitiated: false)
                    }
                }
                try? await Task.sleep(for: .seconds(Self.periodicCheckInterval))
            }
        }
    }

    public func stopPeriodicChecks() {
        periodicTask?.cancel()
        periodicTask = nil
    }

    public func checkForUpdates(userInitiated: Bool) async {
        guard !state.isBusy else { return }
        if userInitiated {
            state = .checking
        }

        do {
            let config = try Self.makeSessionConfiguration(
                proxyURLString: proxyURLString,
                requestTimeout: 20,
                resourceTimeout: 30
            )
            let session = URLSession(configuration: config)
            defer { session.finishTasksAndInvalidate() }

            var request = URLRequest(url: Self.latestReleaseAPIURL)
            request.timeoutInterval = 20
            request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
            request.setValue("AcpmRuntime/\(currentVersion)", forHTTPHeaderField: "User-Agent")

            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw AppUpdaterError.networkFailure("检查更新失败：无效的 HTTP 响应。")
            }
            guard (200...299).contains(http.statusCode) else {
                throw AppUpdaterError.networkFailure("检查更新失败（GitHub API HTTP \(http.statusCode)）。")
            }

            let now = Date()
            lastCheckedAt = now
            userDefaults.set(now.timeIntervalSince1970, forKey: Self.lastCheckAtDefaultsKey)

            if let update = try Self.parseLatestRelease(data, currentVersion: currentVersion) {
                state = .available(update)
            } else if userInitiated {
                state = .upToDate(checkedAt: now)
            } else if case .available = state {
                state = .upToDate(checkedAt: now)
            }
        } catch {
            if userInitiated {
                state = .failed(message: error.localizedDescription, releaseURL: Self.releasesPageURL)
            }
        }
    }

    public func cancelDownload() {
        guard let task = downloadTask else { return }
        task.cancel()
        downloadTask = nil
        if case .downloading(let update, _, _, _, _) = state {
            state = .available(update)
        } else if case .verifying(let update) = state {
            state = .available(update)
        } else {
            state = .idle
        }
    }

    // MARK: - Download, Verify & Stage

    public func downloadAndStageUpdate(_ update: AvailableAppUpdate) async throws -> StagedAppUpdate {
        switch installTarget {
        case .writableApp(let installedURL):
            let currentBundle = self.bundle
            let currentVer = self.currentVersion
            let proxyURL = self.proxyURLString
            let task = Task<StagedAppUpdate, Error> {
                try await performDownloadAndStage(
                    update: update,
                    installedURL: installedURL,
                    currentBundle: currentBundle,
                    currentVersion: currentVer,
                    proxyURLString: proxyURL
                )
            }
            self.downloadTask = task
            defer { self.downloadTask = nil }
            return try await task.value
        case .readOnlyOrNonApp(let reason):
            let err = AppUpdaterError.invalidInstallTarget(reason)
            state = .failed(message: err.localizedDescription, releaseURL: update.releasePageURL)
            throw err
        }
    }

    private func performDownloadAndStage(
        update: AvailableAppUpdate,
        installedURL: URL,
        currentBundle: Bundle,
        currentVersion: String,
        proxyURLString: String
    ) async throws -> StagedAppUpdate {
        let fm = FileManager.default
        let cachesRoot = fm.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? fm.temporaryDirectory
        let stagingDir = cachesRoot
            .appendingPathComponent(Self.expectedBundleIdentifier, isDirectory: true)
            .appendingPathComponent("updates", isDirectory: true)
            .appendingPathComponent("\(update.version)-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)

        var cleanupOnFailure = true
        defer {
            if cleanupOnFailure {
                try? fm.removeItem(at: stagingDir)
            }
        }

        do {
            let metadataConfig = try Self.makeSessionConfiguration(
                proxyURLString: proxyURLString,
                requestTimeout: 20,
                resourceTimeout: 30
            )
            let downloadConfig = try Self.makeSessionConfiguration(
                proxyURLString: proxyURLString,
                requestTimeout: 60,
                resourceTimeout: 1800
            )

            state = .downloading(
                update: update,
                progress: 0,
                downloadedBytes: 0,
                totalBytes: update.dmgSize ?? 0,
                bytesPerSecond: 0
            )

            let expectedSHA256: String
            if let shaURL = update.sha256URL {
                let shaSession = URLSession(configuration: metadataConfig)
                defer { shaSession.finishTasksAndInvalidate() }
                var shaReq = URLRequest(url: shaURL)
                shaReq.timeoutInterval = 20
                shaReq.setValue("AcpmRuntime/\(currentVersion)", forHTTPHeaderField: "User-Agent")
                let (shaData, shaResp) = try await shaSession.data(for: shaReq)
                guard let http = shaResp as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
                    throw AppUpdaterError.networkFailure("下载 SHA-256 校验文件失败。")
                }
                let text = String(decoding: shaData, as: UTF8.self)
                guard let parsed = Self.parseSHA256Text(text) else {
                    throw AppUpdaterError.missingExpectedChecksum
                }
                expectedSHA256 = parsed
            } else if let fallback = update.expectedSHA256,
                      let parsed = Self.parseSHA256Text(fallback)
            {
                expectedSHA256 = parsed
            } else {
                throw AppUpdaterError.missingExpectedChecksum
            }

            let dmgPath = stagingDir.appendingPathComponent(Self.dmgAssetName)
            var dmgReq = URLRequest(url: update.dmgURL)
            dmgReq.timeoutInterval = 60
            dmgReq.setValue("AcpmRuntime/\(currentVersion)", forHTTPHeaderField: "User-Agent")

            let fallbackTotal = update.dmgSize ?? 0
            try await Self.downloadFile(
                request: dmgReq,
                to: dmgPath,
                fallbackTotalBytes: fallbackTotal,
                configuration: downloadConfig
            ) { [weak self] downloadedBytes, totalBytes, bytesPerSecond in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    guard case .downloading = self.state else { return }
                    let resolvedTotal = totalBytes > 0 ? totalBytes : fallbackTotal
                    let fraction = resolvedTotal > 0
                        ? min(1.0, Double(downloadedBytes) / Double(resolvedTotal))
                        : 0.0
                    self.state = .downloading(
                        update: update,
                        progress: fraction,
                        downloadedBytes: downloadedBytes,
                        totalBytes: resolvedTotal,
                        bytesPerSecond: bytesPerSecond
                    )
                }
            }

            state = .verifying(update: update)
            let actualSHA256 = try await Task.detached(priority: .userInitiated) {
                try Self.sha256Hex(of: dmgPath)
            }.value
            guard actualSHA256 == expectedSHA256 else {
                throw AppUpdaterError.checksumMismatch(expected: expectedSHA256, actual: actualSHA256)
            }

            let sourceHelperURL = Self.resolveHelperScriptURL(bundle: currentBundle, fileManager: fm)
            guard let sourceHelperURL else {
                throw AppUpdaterError.missingHelperScript
            }

            let stagedAppURL = stagingDir.appendingPathComponent("AcpmRuntime.app", isDirectory: true)
            let helperURL = stagingDir.appendingPathComponent("install-mac-update.sh")
            if fm.fileExists(atPath: helperURL.path) {
                try fm.removeItem(at: helperURL)
            }
            try fm.copyItem(at: sourceHelperURL, to: helperURL)
            try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: helperURL.path)

            try await Task.detached(priority: .userInitiated) {
                try Self.extractAndVerifyApp(
                    dmgPath: dmgPath,
                    stagedAppURL: stagedAppURL,
                    installedURL: installedURL
                )
            }.value

            state = .installing(update: update)
            cleanupOnFailure = false
            return StagedAppUpdate(
                installedAppURL: installedURL,
                stagedAppURL: stagedAppURL,
                stagingDirURL: stagingDir,
                helperScriptURL: helperURL
            )
        } catch is CancellationError {
            state = .available(update)
            throw CancellationError()
        } catch {
            state = .failed(message: error.localizedDescription, releaseURL: update.releasePageURL)
            throw error
        }
    }

    public func launchStagedInstaller(_ staged: StagedAppUpdate) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/nohup")
        process.arguments = [
            "/bin/bash",
            staged.helperScriptURL.path,
            String(ProcessInfo.processInfo.processIdentifier),
            staged.installedAppURL.path,
            staged.stagedAppURL.path,
            staged.stagingDirURL.path,
        ]
        process.currentDirectoryURL = staged.stagingDirURL
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
    }

    // MARK: - Proxy & Background Download Engine

    public nonisolated static func parseProxyURL(_ raw: String) throws -> UpdateProxyConfig? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return nil
        }

        let normalized = trimmed.contains("://") ? trimmed : "http://\(trimmed)"
        guard let components = URLComponents(string: normalized),
              let scheme = components.scheme?.lowercased(),
              let host = components.host?.trimmingCharacters(in: .whitespacesAndNewlines),
              !host.isEmpty,
              let port = components.port,
              (1...65535).contains(port),
              components.path.isEmpty || components.path == "/"
        else {
            throw AppUpdaterError.networkFailure("代理地址格式无效，请使用如 http://127.0.0.1:7890 或 socks5://127.0.0.1:7891")
        }

        switch scheme {
        case "http", "https", "socks", "socks5", "socks5h":
            return UpdateProxyConfig(scheme: scheme, host: host, port: port)
        default:
            throw AppUpdaterError.networkFailure("不支持的代理协议（\(scheme)），仅支持 http / https / socks5。")
        }
    }

    public nonisolated static func makeSessionConfiguration(
        proxyURLString: String,
        requestTimeout: TimeInterval,
        resourceTimeout: TimeInterval
    ) throws -> URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.timeoutIntervalForRequest = requestTimeout
        config.timeoutIntervalForResource = resourceTimeout
        if let proxy = try parseProxyURL(proxyURLString) {
            config.connectionProxyDictionary = proxy.connectionProxyDictionary
        }
        return config
    }

    public nonisolated static func downloadFile(
        request: URLRequest,
        to destinationURL: URL,
        fallbackTotalBytes: Int64 = 0,
        configuration: URLSessionConfiguration,
        onProgress: @escaping @Sendable (_ downloadedBytes: Int64, _ totalBytes: Int64, _ bytesPerSecond: Int64) -> Void
    ) async throws {
        let queue = OperationQueue()
        queue.name = "com.acpm.desktop.updater.download"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInitiated

        let delegate = FileDownloadDelegate(
            destinationURL: destinationURL,
            fallbackTotalBytes: fallbackTotalBytes,
            onProgress: onProgress
        )
        let session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: queue)
        let task = session.downloadTask(with: request)
        defer {
            session.finishTasksAndInvalidate()
        }

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    task.cancel()
                    session.invalidateAndCancel()
                    return
                }
                delegate.attachContinuation(continuation)
                task.resume()
            }
        } onCancel: {
            task.cancel()
            session.invalidateAndCancel()
        }
    }

    private final class FileDownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
        private let destinationURL: URL
        private let fallbackTotalBytes: Int64
        private let onProgress: @Sendable (Int64, Int64, Int64) -> Void

        private let lock = NSLock()
        private var continuation: CheckedContinuation<Void, Error>?
        private var pendingResult: Result<Void, Error>?
        private var finished = false
        private var lastProgressTime: CFAbsoluteTime
        private var lastSampleTime: CFAbsoluteTime
        private var lastSampleBytes: Int64 = 0
        private var smoothedBytesPerSec: Double = 0

        init(
            destinationURL: URL,
            fallbackTotalBytes: Int64,
            onProgress: @escaping @Sendable (Int64, Int64, Int64) -> Void
        ) {
            self.destinationURL = destinationURL
            self.fallbackTotalBytes = fallbackTotalBytes
            self.onProgress = onProgress
            let now = CFAbsoluteTimeGetCurrent()
            self.lastProgressTime = now
            self.lastSampleTime = now
        }

        func attachContinuation(_ continuation: CheckedContinuation<Void, Error>) {
            lock.lock()
            if let pending = pendingResult {
                pendingResult = nil
                finished = true
                lock.unlock()
                continuation.resume(with: pending)
                return
            }
            self.continuation = continuation
            lock.unlock()
        }

        private func finish(_ result: Result<Void, Error>) {
            lock.lock()
            if finished {
                lock.unlock()
                return
            }
            finished = true
            if let cont = continuation {
                continuation = nil
                lock.unlock()
                cont.resume(with: result)
            } else {
                pendingResult = result
                lock.unlock()
            }
        }

        func urlSession(
            _ session: URLSession,
            downloadTask: URLSessionDownloadTask,
            didWriteData bytesWritten: Int64,
            totalBytesWritten: Int64,
            totalBytesExpectedToWrite: Int64
        ) {
            let now = CFAbsoluteTimeGetCurrent()
            let total = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : fallbackTotalBytes

            var emitPayload: (Int64, Int64, Int64)?
            lock.lock()
            let dtSample = now - lastSampleTime
            if dtSample >= 0.1 {
                let deltaBytes = max(0, totalBytesWritten - lastSampleBytes)
                let instantSpeed = Double(deltaBytes) / dtSample
                if smoothedBytesPerSec <= 0 {
                    smoothedBytesPerSec = instantSpeed
                } else {
                    smoothedBytesPerSec = smoothedBytesPerSec * 0.65 + instantSpeed * 0.35
                }
                lastSampleTime = now
                lastSampleBytes = totalBytesWritten
            }
            let isComplete = total > 0 && totalBytesWritten >= total
            if (now - lastProgressTime) >= 0.2 || isComplete {
                lastProgressTime = now
                emitPayload = (
                    totalBytesWritten,
                    total,
                    Int64(max(0, smoothedBytesPerSec.rounded()))
                )
            }
            lock.unlock()

            if let payload = emitPayload {
                onProgress(payload.0, payload.1, payload.2)
            }
        }

        func urlSession(
            _ session: URLSession,
            downloadTask: URLSessionDownloadTask,
            didFinishDownloadingTo location: URL
        ) {
            if let http = downloadTask.response as? HTTPURLResponse,
               !(200...299).contains(http.statusCode)
            {
                finish(.failure(AppUpdaterError.networkFailure("下载更新镜像失败（HTTP \(http.statusCode)）。")))
                return
            }

            do {
                let fm = FileManager.default
                if fm.fileExists(atPath: destinationURL.path) {
                    try fm.removeItem(at: destinationURL)
                }
                try fm.moveItem(at: location, to: destinationURL)
                finish(.success(()))
            } catch {
                finish(.failure(AppUpdaterError.networkFailure("保存下载安装包失败：\(error.localizedDescription)")))
            }
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            didCompleteWithError error: Error?
        ) {
            if let error {
                let nsErr = error as NSError
                if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
                    finish(.failure(CancellationError()))
                } else {
                    finish(.failure(AppUpdaterError.networkFailure("下载更新镜像失败：\(error.localizedDescription)")))
                }
            } else {
                finish(.failure(AppUpdaterError.networkFailure("下载完成但未接收到安装文件。")))
            }
        }
    }

    // MARK: - Pure Parsing, Hashing & Verification Helpers

    public nonisolated static func isNewerVersion(_ candidate: String, than current: String) -> Bool {
        guard let lhs = parseSemVer(candidate), let rhs = parseSemVer(current) else {
            return false
        }
        if lhs.major != rhs.major { return lhs.major > rhs.major }
        if lhs.minor != rhs.minor { return lhs.minor > rhs.minor }
        if lhs.patch != rhs.patch { return lhs.patch > rhs.patch }
        if lhs.prerelease == nil && rhs.prerelease != nil { return true }
        if lhs.prerelease != nil && rhs.prerelease == nil { return false }
        if let lp = lhs.prerelease, let rp = rhs.prerelease {
            return lp.compare(rp, options: .numeric) == .orderedDescending
        }
        return false
    }

    private struct SemVer {
        let major: Int
        let minor: Int
        let patch: Int
        let prerelease: String?
    }

    private nonisolated static func parseSemVer(_ raw: String) -> SemVer? {
        var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("v") || trimmed.hasPrefix("V") {
            trimmed.removeFirst()
        }
        if let plusIdx = trimmed.firstIndex(of: "+") {
            trimmed = String(trimmed[..<plusIdx])
        }
        guard !trimmed.isEmpty else { return nil }

        let corePart: String
        let prereleasePart: String?
        if let dashIdx = trimmed.firstIndex(of: "-") {
            corePart = String(trimmed[..<dashIdx])
            let pre = String(trimmed[trimmed.index(after: dashIdx)...])
            prereleasePart = pre.isEmpty ? nil : pre
        } else {
            corePart = trimmed
            prereleasePart = nil
        }

        let segments = corePart.split(separator: ".", omittingEmptySubsequences: false)
        guard (1...3).contains(segments.count) else { return nil }
        var nums: [Int] = []
        for seg in segments {
            guard let value = Int(seg), value >= 0 else { return nil }
            nums.append(value)
        }
        while nums.count < 3 {
            nums.append(0)
        }
        return SemVer(major: nums[0], minor: nums[1], patch: nums[2], prerelease: prereleasePart)
    }

    public nonisolated static func parseSHA256Text(_ text: String) -> String? {
        var candidate = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if candidate.lowercased().hasPrefix("sha256:") {
            candidate = String(candidate.dropFirst("sha256:".count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let token = candidate
            .split(whereSeparator: { $0.isWhitespace })
            .first
            .map(String.init) ?? ""
        guard token.count == 64 else { return nil }
        let lower = token.lowercased()
        let isHex = lower.unicodeScalars.allSatisfy { scalar in
            (scalar >= "0" && scalar <= "9") || (scalar >= "a" && scalar <= "f")
        }
        return isHex ? lower : nil
    }

    public nonisolated static func sha256Hex(of fileURL: URL) throws -> String {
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

    public nonisolated static func isAllowedDownloadURL(_ url: URL) -> Bool {
        guard url.scheme?.lowercased() == "https",
              let host = url.host?.lowercased()
        else {
            return false
        }
        return allowedDownloadHosts.contains(host)
    }

    private struct GitHubReleaseDTO: Decodable {
        struct Asset: Decodable {
            let name: String
            let browserDownloadURL: String
            let size: Int64?
            let digest: String?

            enum CodingKeys: String, CodingKey {
                case name
                case browserDownloadURL = "browser_download_url"
                case size
                case digest
            }
        }

        let tagName: String
        let name: String?
        let body: String?
        let htmlURL: String
        let draft: Bool
        let prerelease: Bool
        let assets: [Asset]

        enum CodingKeys: String, CodingKey {
            case tagName = "tag_name"
            case name
            case body
            case htmlURL = "html_url"
            case draft
            case prerelease
            case assets
        }
    }

    public nonisolated static func parseLatestRelease(
        _ data: Data,
        currentVersion: String
    ) throws -> AvailableAppUpdate? {
        let dto: GitHubReleaseDTO
        do {
            dto = try JSONDecoder().decode(GitHubReleaseDTO.self, from: data)
        } catch {
            throw AppUpdaterError.invalidReleasePayload("无法解析 GitHub Release 元数据：\(error.localizedDescription)")
        }

        guard !dto.draft, !dto.prerelease else {
            return nil
        }

        let cleanVersion = dto.tagName.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "^[vV]", with: "", options: .regularExpression)
        guard isNewerVersion(cleanVersion, than: currentVersion) else {
            return nil
        }

        guard let htmlURL = URL(string: dto.htmlURL), isAllowedDownloadURL(htmlURL) else {
            throw AppUpdaterError.invalidReleasePayload("Release 页面链接无效或域名不受信任。")
        }

        guard let dmgAsset = dto.assets.first(where: { $0.name == dmgAssetName }),
              let dmgURL = URL(string: dmgAsset.browserDownloadURL),
              isAllowedDownloadURL(dmgURL)
        else {
            throw AppUpdaterError.invalidReleasePayload("未找到有效的 \(dmgAssetName) 安装包。")
        }

        var sha256URL: URL?
        if let shaAsset = dto.assets.first(where: { $0.name == sha256AssetName }),
           let candidateURL = URL(string: shaAsset.browserDownloadURL),
           isAllowedDownloadURL(candidateURL)
        {
            sha256URL = candidateURL
        }

        let expectedDigest = dmgAsset.digest.flatMap(parseSHA256Text)

        return AvailableAppUpdate(
            version: cleanVersion,
            tagName: dto.tagName,
            title: (dto.name?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 } ?? "AcpmRuntime \(dto.tagName)",
            releaseNotes: dto.body ?? "",
            releasePageURL: htmlURL,
            dmgURL: dmgURL,
            dmgSize: dmgAsset.size,
            sha256URL: sha256URL,
            expectedSHA256: expectedDigest
        )
    }

    public nonisolated static func resolveInstallTarget(
        bundleURL: URL = Bundle.main.bundleURL,
        fileManager: FileManager = .default
    ) -> UpdateInstallTarget {
        let resolvedURL = bundleURL.resolvingSymlinksInPath()
        guard resolvedURL.pathExtension == "app" else {
            return .readOnlyOrNonApp(reason: "当前从开发构建运行，无法自动替换应用包；请从 GitHub 下载 DMG 安装。")
        }
        if resolvedURL.path.hasPrefix("/Volumes/") {
            return .readOnlyOrNonApp(reason: "当前正从磁盘映像运行，请先将 AcpmRuntime.app 拖入「应用程序」文件夹后再更新。")
        }
        let parentDir = resolvedURL.deletingLastPathComponent()
        guard fileManager.isWritableFile(atPath: parentDir.path) else {
            return .readOnlyOrNonApp(reason: "当前安装目录（\(parentDir.path)）无写入权限，请手动下载 DMG 替换。")
        }
        return .writableApp(resolvedURL)
    }

    public nonisolated static func extractTeamIdentifier(fromCodesignOutput output: String) -> String? {
        for rawLine in output.components(separatedBy: .newlines) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard line.hasPrefix("TeamIdentifier=") else { continue }
            let value = String(line.dropFirst("TeamIdentifier=".count))
                .trimmingCharacters(in: .whitespaces)
            if value.isEmpty || value == "not set" {
                return nil
            }
            return value
        }
        return nil
    }

    private nonisolated static func resolveHelperScriptURL(
        bundle: Bundle,
        fileManager: FileManager
    ) -> URL? {
        if let resourceURL = bundle.resourceURL {
            let bundled = resourceURL.appendingPathComponent("install-mac-update.sh")
            if fileManager.isReadableFile(atPath: bundled.path) {
                return bundled
            }
        }
        var cursor = bundle.bundleURL.deletingLastPathComponent()
        for _ in 0..<8 {
            let candidate = cursor.appendingPathComponent("scripts/install-mac-update.sh")
            if fileManager.isReadableFile(atPath: candidate.path) {
                return candidate
            }
            cursor.deleteLastPathComponent()
        }
        return nil
    }

    private nonisolated static func extractAndVerifyApp(
        dmgPath: URL,
        stagedAppURL: URL,
        installedURL: URL
    ) throws {
        let fm = FileManager.default
        let attachResult = try runCommand(
            executable: "/usr/bin/hdiutil",
            arguments: ["attach", "-nobrowse", "-readonly", "-plist", dmgPath.path]
        )
        guard attachResult.status == 0 else {
            throw AppUpdaterError.mountFailed(attachResult.combinedOutput)
        }

        let mountPoint = try parseMountPoint(fromPlistData: attachResult.stdout)
        defer {
            _ = try? runCommand(
                executable: "/usr/bin/hdiutil",
                arguments: ["detach", "-force", mountPoint]
            )
        }

        let dmgAppURL = URL(fileURLWithPath: mountPoint, isDirectory: true)
            .appendingPathComponent("AcpmRuntime.app", isDirectory: true)
        guard fm.fileExists(atPath: dmgAppURL.path) else {
            throw AppUpdaterError.missingAppInDMG
        }

        if fm.fileExists(atPath: stagedAppURL.path) {
            try fm.removeItem(at: stagedAppURL)
        }
        let dittoResult = try runCommand(
            executable: "/usr/bin/ditto",
            arguments: [dmgAppURL.path, stagedAppURL.path]
        )
        guard dittoResult.status == 0 else {
            throw AppUpdaterError.mountFailed("复制应用包失败：\(dittoResult.combinedOutput)")
        }

        let stagedPlistURL = stagedAppURL.appendingPathComponent("Contents/Info.plist")
        guard let plistDict = NSDictionary(contentsOf: stagedPlistURL),
              let bundleID = plistDict["CFBundleIdentifier"] as? String,
              bundleID == expectedBundleIdentifier
        else {
            throw AppUpdaterError.signatureVerificationFailed("Bundle Identifier 与 \(expectedBundleIdentifier) 不匹配。")
        }

        let verifyResult = try runCommand(
            executable: "/usr/bin/codesign",
            arguments: ["--verify", "--deep", "--strict", stagedAppURL.path]
        )
        guard verifyResult.status == 0 else {
            throw AppUpdaterError.signatureVerificationFailed(verifyResult.combinedOutput)
        }

        let currentCodesign = try runCommand(
            executable: "/usr/bin/codesign",
            arguments: ["-dv", installedURL.path]
        )
        if let expectedTeam = extractTeamIdentifier(fromCodesignOutput: currentCodesign.combinedOutput) {
            let stagedCodesign = try runCommand(
                executable: "/usr/bin/codesign",
                arguments: ["-dv", stagedAppURL.path]
            )
            let stagedTeam = extractTeamIdentifier(fromCodesignOutput: stagedCodesign.combinedOutput)
            guard stagedTeam == expectedTeam else {
                throw AppUpdaterError.signatureVerificationFailed(
                    "Team ID 不一致（当前 \(expectedTeam)，新包 \(stagedTeam ?? "无")）。"
                )
            }
        }

        _ = try? runCommand(
            executable: "/usr/bin/xattr",
            arguments: ["-dr", "com.apple.quarantine", stagedAppURL.path]
        )
    }

    private nonisolated static func parseMountPoint(fromPlistData data: Data) throws -> String {
        let plist = try PropertyListSerialization.propertyList(from: data, options: [], format: nil)
        guard let dict = plist as? [String: Any],
              let entities = dict["system-entities"] as? [[String: Any]]
        else {
            throw AppUpdaterError.mountFailed("未能解析 hdiutil 挂载点信息。")
        }
        for entity in entities {
            if let path = entity["mount-point"] as? String, !path.isEmpty {
                return path
            }
        }
        throw AppUpdaterError.mountFailed("hdiutil 未返回有效挂载目录。")
    }

    private struct CommandOutput {
        let status: Int32
        let stdout: Data
        let stderr: Data

        var combinedOutput: String {
            let out = String(decoding: stdout, as: UTF8.self)
            let err = String(decoding: stderr, as: UTF8.self)
            let combined = (out + "\n" + err).trimmingCharacters(in: .whitespacesAndNewlines)
            return combined.isEmpty ? "exit \(status)" : combined
        }
    }

    private nonisolated static func runCommand(
        executable: String,
        arguments: [String]
    ) throws -> CommandOutput {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        let outPipe = Pipe()
        let errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe
        try process.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return CommandOutput(status: process.terminationStatus, stdout: outData, stderr: errData)
    }
}
