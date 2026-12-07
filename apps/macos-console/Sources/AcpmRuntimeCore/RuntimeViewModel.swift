import AcpmClient
import AppKit
import Foundation
import Observation

public enum ConsoleTab: String, CaseIterable, Identifiable, Sendable {
    case overview = "概览"
    case models = "模型"
    case playground = "演练台"
    case jobs = "任务"
    case voices = "音色库"

    public var id: String { rawValue }

    public var systemImage: String {
        switch self {
        case .overview: return "gauge.with.dots.needle.33percent"
        case .models: return "cube.box.fill"
        case .playground: return "sparkles.rectangle.stack"
        case .jobs: return "bolt.horizontal.circle"
        case .voices: return "waveform.and.mic"
        }
    }
}

public enum StatusBarVisualState: Sendable, Equatable {
    case offline
    case idle
    case busy
}

public enum AppAppearance: String, CaseIterable, Identifiable, Sendable {
    case system
    case light
    case dark

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .system: return "跟随系统"
        case .light: return "浅色"
        case .dark: return "深色"
        }
    }
}

public enum ToastKind: String, Sendable, Equatable {
    case info
    case success
    case warning
    case error
}

public struct ToastNotification: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let kind: ToastKind
    public let message: String

    public init(id: UUID = UUID(), kind: ToastKind, message: String) {
        self.id = id
        self.kind = kind
        self.message = message
    }
}

public struct MemorySample: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let timestamp: Date
    public let totalMB: UInt64
    public let perModelMB: [String: UInt64]

    public init(
        id: UUID = UUID(),
        timestamp: Date = Date(),
        totalMB: UInt64,
        perModelMB: [String: UInt64] = [:]
    ) {
        self.id = id
        self.timestamp = timestamp
        self.totalMB = totalMB
        self.perModelMB = perModelMB
    }
}

public struct LiveEventItem: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let timestamp: Date
    public let kind: String
    public let summary: String

    public init(id: UUID = UUID(), timestamp: Date = Date(), kind: String, summary: String) {
        self.id = id
        self.timestamp = timestamp
        self.kind = kind
        self.summary = summary
    }
}

@Observable
@MainActor
public final class RuntimeViewModel {
    private static let appearanceDefaultsKey = "acpm.appearance"
    private static let onboardingDefaultsKey = "acpm.hasCompletedOnboarding"

    public var selectedTab: ConsoleTab = .overview
    public var appearance: AppAppearance {
        didSet {
            userDefaults.set(appearance.rawValue, forKey: Self.appearanceDefaultsKey)
        }
    }
    public var hasCompletedOnboarding: Bool {
        didSet {
            userDefaults.set(hasCompletedOnboarding, forKey: Self.onboardingDefaultsKey)
        }
    }
    public var showOnboardingSheet = false
    public var detectedLocalModels: [ModelScanCandidate] = []
    public var isScanningModels = false
    public var modelUpdatesReport: CheckModelUpdatesResponse?
    public var isCheckingModelUpdates = false
    public var availableModelUpdateCount: Int {
        models.filter { $0.updateAvailable }.count
    }

    public var connected = false
    public var isStartingDaemon = false
    public var status: SystemStatusResponse?
    public var models: [ModelStatusInfo] = []
    public var voices: [VoiceProfile] = []
    public var batches: [SpeechBatchState] = []
    public var downloads: [String: ModelDownloadState] = [:]
    public var config: SystemConfigResponse?
    public var runtimes: [RuntimeStatusInfo] = []
    public var busyRuntimeIds: Set<String> = []
    public var recentFailures: [DiagnosticFailure] = []
    public var discovery: RuntimeDiscovery?
    public var memoryHistory: [MemorySample] = []
    public var liveEvents: [LiveEventItem] = []
    public var actionMessage: String?
    public var lastErrorMessage: String?
    public var toast: ToastNotification?
    public var pendingModelIds: Set<String> = []
    public var isUnloadingAll = false
    public var isRestartingDaemon = false

    // Playground — LLM
    public var playgroundSelectedLLMId = "yanmo-correct-4b-cot"
    public var playgroundSystemPrompt = "你是言墨语音输入法纠错助手，请修正用户口述文本中的同音错别字和标点断句，只输出纠错后的最终文本。"
    public var playgroundPrompt = "今天下午三点在会议室开会大家不要忘了带上那个新版本的硬件测试报告哦"
    public var playgroundSeparateReasoning = true
    public var playgroundReasoningText = ""
    public var playgroundAnswerText = ""
    public var playgroundLLMLoading = false
    public var playgroundLLMTtftMs: Double?
    public var playgroundLLMTotalMs: Double?

    // Playground — VAD & ASR
    public var playgroundSelectedAsrId = "qwen3-asr-0.6b"
    public var playgroundAudioPath = ""
    public var playgroundVadResult: VadResponse?
    public var playgroundAsrResult: TranscriptionResponse?
    public var playgroundVadMs: Double?
    public var playgroundAsrMs: Double?
    public var playgroundAudioLoading = false

    // Voices (multi-clip management & matching)
    public var selectedVoiceId: String?
    public var selectedVoiceClips: [VoiceClip] = []
    public var voiceDetailLoading = false
    public var voiceMatchResult: VoiceMatchResponse?
    public var voiceMatchLoading = false

    // Playground — TTS
    public var playgroundTTSText = "你好，这是本地苹果芯片人工智能运行时，正在演示实时音色克隆合成效果。"
    public var playgroundSelectedVoiceId = ""
    public var playgroundTTSLoading = false
    public var playgroundTTSLastDurationMs: Double?
    public var playgroundTTSLastBytes: Int?
    public var playgroundTTSMatchedClipId: String?
    public var playgroundTTSMatchedScore: Float?

    public let daemonSupervisor: DaemonSupervisor
    public let loginItem: LoginItemManager
    public let audioPreviewer: VoiceAudioPreviewer
    public let hardwareRecommendation: HardwareRecommendation
    public let appUpdater: AppUpdater
    public let skillSync: SkillSyncManager
    public var isInstallingAppUpdate = false

    private let userDefaults: UserDefaults
    private var pollingTask: Task<Void, Never>?
    private var eventsTask: Task<Void, Never>?
    private var toastDismissTask: Task<Void, Never>?
    private var playgroundLLMTask: Task<Void, Never>?
    private var activityTracker: ModelActivityTracker
    private var activityExpiryTask: Task<Void, Never>?
    private var hasAttemptedAutoLaunch = false
    private var hasRunStartupSkillSync = false

    public init(
        daemonSupervisor: DaemonSupervisor = DaemonSupervisor(),
        loginItem: LoginItemManager = LoginItemManager(),
        audioPreviewer: VoiceAudioPreviewer = VoiceAudioPreviewer(),
        hardwareRecommendation: HardwareRecommendation = HardwareAdvisor.advise(),
        appUpdater: AppUpdater? = nil,
        skillSync: SkillSyncManager? = nil,
        userDefaults: UserDefaults = .standard,
        runningReleaseDelay: Duration = .seconds(2)
    ) {
        self.daemonSupervisor = daemonSupervisor
        self.loginItem = loginItem
        self.audioPreviewer = audioPreviewer
        self.hardwareRecommendation = hardwareRecommendation
        self.appUpdater = appUpdater ?? AppUpdater(userDefaults: userDefaults)
        self.skillSync = skillSync ?? SkillSyncManager(userDefaults: userDefaults)
        self.userDefaults = userDefaults
        self.activityTracker = ModelActivityTracker(holdDuration: runningReleaseDelay)

        let savedAppearance = userDefaults.string(forKey: Self.appearanceDefaultsKey)
            .flatMap(AppAppearance.init(rawValue:)) ?? .system
        self.appearance = savedAppearance
        self.hasCompletedOnboarding = userDefaults.bool(forKey: Self.onboardingDefaultsKey)
    }

    public func showToast(_ message: String, kind: ToastKind = .info, autoDismissSec: Double? = nil) {
        toastDismissTask?.cancel()
        toast = ToastNotification(kind: kind, message: message)
        switch kind {
        case .error:
            lastErrorMessage = message
        case .info, .success, .warning:
            actionMessage = message
        }
        let duration: Double? = autoDismissSec ?? (kind == .error ? nil : 3.0)
        if let duration {
            toastDismissTask = Task { [weak self] in
                try? await Task.sleep(for: .seconds(duration))
                if !Task.isCancelled {
                    self?.toast = nil
                }
            }
        }
    }

    public func modelPresentation(for model: ModelStatusInfo) -> ModelPresentation {
        activityTracker.presentation(for: model)
    }

    public var displayedActiveRequests: Int {
        let reported = status?.activeRequests ?? 0
        let runningModels = models.filter { modelPresentation(for: $0).effectiveState == "RUNNING" }.count
        return max(reported, runningModels)
    }

    public var statusBarVisualState: StatusBarVisualState {
        if !connected { return .offline }
        let busyModels = models.contains { modelPresentation(for: $0).isBusy }
        let busyDownloads = downloads.values.contains {
            $0.status == .downloading || $0.status == .verifying || $0.status == .queued
        }
        let busyBatches = batches.contains { $0.status == .running || $0.status == .queued }
        if (status?.activeRequests ?? 0) > 0 || busyModels || busyDownloads || busyBatches {
            return .busy
        }
        return .idle
    }

    public var hasActiveRuntimeWork: Bool {
        guard connected else { return false }
        let activeReq = (status?.activeRequests ?? 0) > 0 || (status?.queuedRequests ?? 0) > 0
        let activeJobs = batches.contains { $0.status == .running || $0.status == .queued || $0.status == .paused }
            || downloads.values.contains { $0.status == .downloading || $0.status == .verifying || $0.status == .queued }
        let loadedModels = models.contains { $0.state != "STOPPED" && $0.capability != "diarization" }
        return activeReq || activeJobs || loadedModels
    }

    public var preferredInstalledTtsModel: ModelStatusInfo? {
        models.first(where: { $0.capability == "tts" && $0.installed && $0.state != "STOPPED" })
            ?? models.first(where: { $0.capability == "tts" && $0.installed })
    }

    public func dismissToast() {
        toastDismissTask?.cancel()
        toast = nil
    }

    public func startMonitoring() {
        if !hasAttemptedAutoLaunch {
            hasAttemptedAutoLaunch = true
            Task { [weak self] in
                await self?.ensureDaemonRunningAndRefresh()
            }
        }
        daemonSupervisor.registerSleepHandler {
            guard let client = try? AcpmClient.fromDefaultDiscovery(caller: "acpm-console-sleep") else {
                return
            }
            try? await client.unloadAll(includePinned: false)
        }
        if pollingTask == nil {
            pollingTask = Task { [weak self] in
                while !Task.isCancelled {
                    await self?.refresh()
                    try? await Task.sleep(for: .seconds(2))
                }
            }
        }
        if eventsTask == nil {
            eventsTask = Task { [weak self] in
                while !Task.isCancelled {
                    guard let client = try? AcpmClient.fromDefaultDiscovery(caller: "acpm-console-sse") else {
                        try? await Task.sleep(for: .seconds(2))
                        continue
                    }
                    do {
                        for try await ev in client.systemEventsStream() {
                            if Task.isCancelled { break }
                            self?.applySystemEvent(ev)
                        }
                    } catch {
                        try? await Task.sleep(for: .seconds(2))
                    }
                }
            }
        }
        appUpdater.startPeriodicChecks()
        if !hasRunStartupSkillSync {
            hasRunStartupSkillSync = true
            let syncedCount = skillSync.performStartupCheckAndAutoSync()
            if syncedCount > 0 {
                showToast("已同步 acpm-audio Skill 至 v\(skillSync.bundledVersion)", kind: .success)
            }
        }
    }

    public func refreshSkillStatus() {
        skillSync.refresh()
    }

    public func syncSkillTarget(_ kind: SkillTargetKind, forceOverwrite: Bool = false) {
        do {
            try skillSync.syncTarget(kind, forceOverwriteModified: forceOverwrite)
            showToast("已将 \(kind.displayName) 的 acpm-audio 同步至 v\(skillSync.bundledVersion)", kind: .success)
        } catch {
            showToast(error.localizedDescription, kind: .error)
        }
    }

    public func syncAllOutdatedSkills() {
        do {
            let count = try skillSync.syncAllOutdated(includeModified: false)
            if count > 0 {
                showToast("已同步 \(count) 个目录的 acpm-audio 至 v\(skillSync.bundledVersion)", kind: .success)
            } else {
                showToast("所有已安装的 Skill 均已是最新状态", kind: .info)
            }
        } catch {
            showToast(error.localizedDescription, kind: .error)
        }
    }

    public func stopMonitoring() {
        pollingTask?.cancel()
        pollingTask = nil
        eventsTask?.cancel()
        eventsTask = nil
        playgroundLLMTask?.cancel()
        playgroundLLMTask = nil
        clearActivityTracking()
        appUpdater.stopPeriodicChecks()
    }

    public func checkForUpdates(userInitiated: Bool = true) async {
        await appUpdater.checkForUpdates(userInitiated: userInitiated)
    }

    public func installAvailableUpdate() async {
        let update: AvailableAppUpdate
        switch appUpdater.state {
        case .available(let u):
            update = u
        default:
            return
        }

        do {
            let staged = try await appUpdater.downloadAndStageUpdate(update)
            isInstallingAppUpdate = true
            stopMonitoring()
            audioPreviewer.stop()
            daemonSupervisor.stopManagedDaemonIfOwned()
            try appUpdater.launchStagedInstaller(staged)
            NSApp.terminate(nil)
        } catch is CancellationError {
            isInstallingAppUpdate = false
        } catch {
            isInstallingAppUpdate = false
            showToast("更新失败：\(error.localizedDescription)", kind: .error)
        }
    }

    public func ensureDaemonRunningAndRefresh() async {
        isStartingDaemon = true
        let err = await daemonSupervisor.ensureRunning()
        isStartingDaemon = false
        if let err {
            lastErrorMessage = err
        } else {
            lastErrorMessage = nil
        }
        await refresh()
    }

    public func refresh() async {
        do {
            let disc = try RuntimeDiscovery.discover()
            let client = try AcpmClient(discovery: disc, caller: "acpm-console")
            async let statusTask = client.systemStatus()
            async let modelsTask = client.models()
            async let failuresTask = client.recentFailures()
            async let voicesTask = client.listVoices()
            async let batchesTask = client.listSpeechBatches()
            async let downloadsTask = client.listDownloads()
            async let configTask = client.systemConfig()
            async let runtimesTask = client.listRuntimes()
            async let updatesTask = client.getModelUpdates()

            let (
                nextStatus,
                nextModels,
                nextFailures,
                nextVoices,
                nextBatches,
                nextDownloads,
                nextConfig,
                nextRuntimes,
                nextUpdates,
            ) = try await (
                statusTask,
                modelsTask,
                failuresTask,
                voicesTask,
                batchesTask,
                downloadsTask,
                configTask,
                runtimesTask,
                updatesTask
            )

            if self.discovery != disc { self.discovery = disc }
            if self.status != nextStatus { self.status = nextStatus }
            if self.models != nextModels { self.models = nextModels }
            if self.recentFailures != nextFailures { self.recentFailures = nextFailures }
            if self.voices != nextVoices { self.voices = nextVoices }
            if self.batches != nextBatches { self.batches = nextBatches }
            if self.config != nextConfig { self.config = nextConfig }
            if self.runtimes != nextRuntimes { self.runtimes = nextRuntimes }
            if self.modelUpdatesReport != nextUpdates { self.modelUpdatesReport = nextUpdates }

            var nextTracker = activityTracker
            nextTracker.sync(models: nextModels)
            if nextTracker != activityTracker {
                activityTracker = nextTracker
                scheduleActivityExpiryIfNeeded()
            }

            let installedAsr = nextModels.filter { $0.capability == "asr" && $0.installed }
            if !installedAsr.isEmpty && !installedAsr.contains(where: { $0.id == playgroundSelectedAsrId }) {
                let nonCpu = installedAsr.filter {
                    !($0.selectedVariant?.localizedCaseInsensitiveContains("cpu") ?? false)
                }
                if let preferred = nonCpu.first(where: { $0.id.contains("1.7b") })
                    ?? nonCpu.first
                    ?? installedAsr.first
                {
                    playgroundSelectedAsrId = preferred.id
                }
            }

            if playgroundSelectedVoiceId.isEmpty, let firstVoice = nextVoices.first {
                playgroundSelectedVoiceId = firstVoice.voiceId
            } else if !playgroundSelectedVoiceId.isEmpty,
                      !nextVoices.contains(where: { $0.voiceId == playgroundSelectedVoiceId })
            {
                playgroundSelectedVoiceId = nextVoices.first?.voiceId ?? ""
            }

            let prevSelectedVoiceId = selectedVoiceId
            if selectedVoiceId == nil, let firstVoice = nextVoices.first {
                selectedVoiceId = firstVoice.voiceId
            } else if let curId = selectedVoiceId,
                      !nextVoices.contains(where: { $0.voiceId == curId })
            {
                selectedVoiceId = nextVoices.first?.voiceId
                selectedVoiceClips = []
                voiceMatchResult = nil
            }
            if selectedTab == .voices,
               let activeVoiceId = selectedVoiceId,
               activeVoiceId != prevSelectedVoiceId || selectedVoiceClips.isEmpty
            {
                Task { @MainActor [weak self] in
                    await self?.loadVoiceClips(activeVoiceId)
                }
            }

            var dlMap: [String: ModelDownloadState] = [:]
            for dl in nextDownloads {
                dlMap[dl.modelId] = dl
            }
            if self.downloads != dlMap { self.downloads = dlMap }
            if !self.connected { self.connected = true }
            if self.lastErrorMessage != nil { self.lastErrorMessage = nil }

            var perModel: [String: UInt64] = [:]
            for m in nextModels where m.state != "STOPPED" && m.memory.totalMB > 0 {
                perModel[m.id] = m.memory.totalMB
            }
            self.memoryHistory.append(MemorySample(totalMB: nextStatus.used.totalMB, perModelMB: perModel))
            if self.memoryHistory.count > 150 {
                self.memoryHistory.removeFirst(self.memoryHistory.count - 150)
            }
        } catch {
            clearActivityTracking()
            if self.connected { self.connected = false }
            let errorMessage = error.localizedDescription
            if self.lastErrorMessage != errorMessage {
                self.lastErrorMessage = errorMessage
            }
        }
    }

    private func clearActivityTracking() {
        activityExpiryTask?.cancel()
        activityExpiryTask = nil
        if activityTracker.nextExpiryDate != nil {
            activityTracker.clear()
        }
    }

    private func scheduleActivityExpiryIfNeeded() {
        activityExpiryTask?.cancel()
        guard let expiry = activityTracker.nextExpiryDate else {
            activityExpiryTask = nil
            return
        }
        let delay = max(0.01, expiry.timeIntervalSinceNow)
        activityExpiryTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(delay))
            guard !Task.isCancelled, let self else { return }
            var next = self.activityTracker
            let expired = next.pruneExpired()
            if next != self.activityTracker {
                self.activityTracker = next
            }
            for modelId in expired {
                if let model = self.models.first(where: { $0.id == modelId }),
                   model.state.uppercased() == "WARM"
                {
                    self.appendLiveEvent(kind: "模型状态", summary: "\(modelId) -> WARM (\(model.memory.totalMB) MB)")
                }
            }
            self.scheduleActivityExpiryIfNeeded()
        }
    }

    public func applySystemEvent(_ event: SystemEventEnvelope) {
        switch event {
        case .modelStateChanged(let modelId, let state, let memory, _):
            let nextState = state.uppercased()
            if let idx = models.firstIndex(where: { $0.id == modelId }) {
                let prev = models[idx]
                let prevState = prev.state.uppercased()
                let nextIdleRemaining: UInt64?
                if nextState == "WARM", prev.pinPolicy != "pinned", prev.idleTimeoutSec > 0 {
                    nextIdleRemaining = prevState == "WARM" ? prev.idleRemainingSec : prev.idleTimeoutSec
                } else {
                    nextIdleRemaining = nil
                }

                let updated = ModelStatusInfo(
                    id: prev.id,
                    capability: prev.capability,
                    displayName: prev.displayName,
                    selectedVariant: prev.selectedVariant,
                    runtimeId: prev.runtimeId,
                    installed: prev.installed,
                    state: nextState,
                    pinPolicy: prev.pinPolicy,
                    idleTimeoutSec: prev.idleTimeoutSec,
                    idleRemainingSec: nextIdleRemaining,
                    availableQuants: prev.availableQuants,
                    modelPath: prev.modelPath,
                    memory: memory,
                    mtpPath: prev.mtpPath,
                    mtpEnabled: prev.mtpEnabled,
                    installSource: prev.installSource,
                    installedRevision: prev.installedRevision,
                    availableRevision: prev.availableRevision,
                    updateAvailable: prev.updateAvailable,
                    updateDownloadBytes: prev.updateDownloadBytes,
                    updateReleaseNotes: prev.updateReleaseNotes,
                    updateBlockedReason: prev.updateBlockedReason
                )
                if updated != prev {
                    models[idx] = updated
                }

                var nextTracker = activityTracker
                let visualChanged = nextTracker.recordState(
                    modelId: modelId,
                    previousRawState: prev.state,
                    newState: nextState
                )
                if nextTracker != activityTracker {
                    activityTracker = nextTracker
                    scheduleActivityExpiryIfNeeded()
                }
                if visualChanged {
                    appendLiveEvent(kind: "模型状态", summary: "\(modelId) -> \(nextState) (\(memory.totalMB) MB)")
                }
            } else {
                appendLiveEvent(kind: "模型状态", summary: "\(modelId) -> \(nextState) (\(memory.totalMB) MB)")
            }

        case .failureRecorded(let failure):
            recentFailures.removeAll { $0.requestId == failure.requestId && $0.timestampMs == failure.timestampMs }
            recentFailures.insert(failure, at: 0)
            if recentFailures.count > 20 {
                recentFailures = Array(recentFailures.prefix(20))
            }
            appendLiveEvent(kind: "诊断告警", summary: "\(failure.operation) \(failure.code.rawValue): \(failure.detail)")

        case .batchProgress(let batch):
            if let idx = batches.firstIndex(where: { $0.batchId == batch.batchId }) {
                batches[idx] = batch
            } else {
                batches.insert(batch, at: 0)
            }
            appendLiveEvent(kind: "批量合成", summary: "\(batch.batchId) \(batch.status.rawValue) (\(batch.completed)/\(batch.total))")

        case .downloadProgress(let dl):
            downloads[dl.modelId] = dl
            if dl.status == .completed || dl.status == .failed || dl.status == .cancelled {
                appendLiveEvent(kind: "模型下载", summary: "\(dl.modelId) -> \(dl.status.rawValue)")
                if dl.status == .completed {
                    Task { [weak self] in await self?.refresh() }
                }
            }

        case .configChanged(let tier, let budget):
            if let cur = config {
                config = SystemConfigResponse(
                    budgetTier: tier,
                    budgetOverrideMb: cur.budgetOverrideMb,
                    effectiveBudget: budget,
                    dataDir: cur.dataDir,
                    modelsDir: cur.modelsDir,
                    voicesDir: cur.voicesDir,
                    configPath: cur.configPath,
                    mdnsHostname: cur.mdnsHostname,
                    mdnsBaseUrl: cur.mdnsBaseUrl,
                    httpBaseUrl: cur.httpBaseUrl,
                    downloadProxy: cur.downloadProxy,
                    modelOverrides: cur.modelOverrides,
                    registryUrl: cur.registryUrl,
                    autoCheckModelUpdates: cur.autoCheckModelUpdates,
                    registryLastCheckedAt: cur.registryLastCheckedAt,
                    registrySource: cur.registrySource
                )
            }
            appendLiveEvent(kind: "配置变更", summary: "预算档位切换为 \(tier) (\(budget.totalMB) MB)")

        case .modelUpdatesChecked(_, let updatesAvailable, let modelIds):
            let summary = updatesAvailable > 0
                ? "发现 \(updatesAvailable) 个模型更新：\(modelIds.joined(separator: ", "))"
                : "所有模型权重均已是最新版本"
            appendLiveEvent(kind: "模型更新", summary: summary)
            Task { [weak self] in await self?.refresh() }

        case .unknown(let raw):
            appendLiveEvent(kind: "系统事件", summary: raw)
        }
    }

    private func appendLiveEvent(kind: String, summary: String) {
        liveEvents.insert(LiveEventItem(kind: kind, summary: summary), at: 0)
        if liveEvents.count > 60 {
            liveEvents = Array(liveEvents.prefix(60))
        }
    }

    private func makeClient(caller: String = "acpm-console") -> AcpmClient? {
        try? AcpmClient.fromDefaultDiscovery(caller: caller)
    }

    @discardableResult
    public func scanLocalModels(autoBind: Bool = false) async -> [ModelScanCandidate] {
        guard let client = makeClient() else {
            if autoBind {
                showToast("未连接到 acpmd，无法扫描本地模型", kind: .error)
            }
            return []
        }
        isScanningModels = true
        defer { isScanningModels = false }
        do {
            let resp = try await client.scanModels(autoBind: autoBind)
            detectedLocalModels = resp.candidates
            if !resp.boundModelIds.isEmpty {
                await refresh()
                showToast("已扫描并绑定 \(resp.boundModelIds.count) 个本地模型", kind: .success)
            } else if autoBind {
                showToast(
                    resp.candidates.isEmpty
                        ? "未扫描到新的预置缓存，可在右侧检查器手动绑定目录"
                        : "已发现的本地模型均已绑定",
                    kind: .info
                )
            }
            return resp.candidates
        } catch {
            if autoBind {
                showToast(describeError(error), kind: .error)
            }
            return []
        }
    }

    public func openOnboarding() {
        showOnboardingSheet = true
        Task { _ = await scanLocalModels(autoBind: false) }
    }

    public func completeOnboarding(navigateToPlayground: Bool = true) {
        hasCompletedOnboarding = true
        showOnboardingSheet = false
        if navigateToPlayground {
            selectedTab = .playground
        }
    }

    public func restartDaemon() async {
        guard !isRestartingDaemon else { return }
        isRestartingDaemon = true
        defer { isRestartingDaemon = false }
        daemonSupervisor.stopManagedDaemonIfOwned()
        try? await Task.sleep(for: .milliseconds(450))
        await ensureDaemonRunningAndRefresh()
        if connected {
            showToast("AI 服务已重启并就绪", kind: .success)
        }
    }

    @discardableResult
    public func bindDetectedModels(_ items: [ModelScanCandidate], silent: Bool = false) async -> Int {
        guard let client = makeClient() else {
            showToast("未连接到 acpmd，无法绑定模型路径", kind: .error)
            return 0
        }
        var boundCount = 0
        for item in items {
            do {
                _ = try await client.updateModelConfig(
                    item.modelId,
                    update: UpdateModelConfigRequest(
                        quant: item.detectedQuant,
                        path: item.path
                    )
                )
                boundCount += 1
            } catch {
                showToast("绑定 \(item.modelId) 失败：\(describeError(error))", kind: .error)
            }
        }
        await refresh()
        if boundCount > 0 && !silent {
            showToast("已成功绑定 \(boundCount) 个本地模型目录", kind: .success)
        }
        return boundCount
    }

    @discardableResult
    public func updateModelPath(_ id: String, path: String) async -> Bool {
        guard let client = makeClient() else { return false }
        pendingModelIds.insert(id)
        defer { pendingModelIds.remove(id) }
        let url = URL(fileURLWithPath: path)
        let quant = ModelPathScanner.detectQuant(in: url)
        do {
            _ = try await client.updateModelConfig(
                id,
                update: UpdateModelConfigRequest(quant: quant, path: path)
            )
            showToast("已绑定 \(id) 至本地目录", kind: .success)
            await refresh()
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            await refresh()
            return false
        }
    }

    public func loadModel(_ id: String) async {
        guard !pendingModelIds.contains(id), let client = makeClient() else { return }
        pendingModelIds.insert(id)
        defer { pendingModelIds.remove(id) }
        do {
            _ = try await client.loadModel(id)
            showToast("已预热 \(id)", kind: .success)
        } catch {
            showToast(describeError(error), kind: .error)
        }
        await refresh()
    }

    public func unloadModel(_ id: String) async {
        guard !pendingModelIds.contains(id), let client = makeClient() else { return }
        pendingModelIds.insert(id)
        defer { pendingModelIds.remove(id) }
        do {
            _ = try await client.unloadModel(id)
            showToast("已卸载 \(id)", kind: .info)
        } catch {
            showToast(describeError(error), kind: .error)
        }
        await refresh()
    }

    public func unloadAll(includePinned: Bool = false) async {
        guard !isUnloadingAll, let client = makeClient() else { return }
        isUnloadingAll = true
        defer { isUnloadingAll = false }
        do {
            try await client.unloadAll(includePinned: includePinned)
            showToast("已释放空闲模型内存", kind: .success)
        } catch {
            showToast(describeError(error), kind: .error)
        }
        await refresh()
    }

    @discardableResult
    public func updateModelConfig(
        _ id: String,
        pinPolicy: String? = nil,
        idleTimeoutSec: UInt64? = nil,
        quant: String? = nil,
        silent: Bool = false
    ) async -> Bool {
        guard let client = makeClient() else { return false }
        do {
            _ = try await client.updateModelConfig(
                id,
                update: UpdateModelConfigRequest(
                    pinPolicy: pinPolicy,
                    idleTimeoutSec: idleTimeoutSec,
                    quant: quant
                )
            )
            if !silent {
                showToast("已保存 \(id) 调度策略", kind: .success)
            }
            await refresh()
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            await refresh()
            return false
        }
    }

    public func startDownload(_ id: String, quant: String? = nil) async {
        guard !pendingModelIds.contains(id), let client = makeClient() else { return }
        pendingModelIds.insert(id)
        defer { pendingModelIds.remove(id) }
        do {
            let st = try await client.startModelDownload(id, quant: quant)
            downloads[id] = st
            showToast("已加入下载队列：\(id)", kind: .info)
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func checkModelUpdates(refreshRemote: Bool = true, userInitiated: Bool = true) async {
        guard !isCheckingModelUpdates, let client = makeClient() else { return }
        isCheckingModelUpdates = true
        defer { isCheckingModelUpdates = false }
        do {
            let report = try await client.checkModelUpdates(refreshRemote: refreshRemote)
            modelUpdatesReport = report
            await refresh()
            if userInitiated {
                if let err = report.remoteError, !err.isEmpty {
                    showToast("远端清单刷新失败：\(err)", kind: .warning)
                } else if report.updatesAvailable > 0 {
                    showToast("发现 \(report.updatesAvailable) 个模型权重更新", kind: .info)
                } else {
                    showToast("所有托管模型权重均已是最新版", kind: .success)
                }
            }
        } catch {
            if userInitiated {
                showToast(describeError(error), kind: .error)
            }
        }
    }

    public func updateModel(_ id: String, switchToManaged: Bool = false) async {
        guard !pendingModelIds.contains(id), let client = makeClient() else { return }
        pendingModelIds.insert(id)
        defer { pendingModelIds.remove(id) }
        do {
            let st = try await client.updateModel(id, quant: nil, switchToManaged: switchToManaged)
            downloads[id] = st
            showToast("已开始增量更新：\(id)", kind: .info)
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    @discardableResult
    public func updateModelMtp(
        _ id: String,
        mtpPath: String? = nil,
        mtpEnabled: Bool? = nil
    ) async -> Bool {
        guard let client = makeClient() else { return false }
        pendingModelIds.insert(id)
        defer { pendingModelIds.remove(id) }
        do {
            _ = try await client.updateModelConfig(
                id,
                update: UpdateModelConfigRequest(
                    mtpPath: mtpPath,
                    mtpEnabled: mtpEnabled
                )
            )
            showToast("已更新 \(id) MTP 配置（下次请求自动热重载）", kind: .success)
            await refresh()
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            await refresh()
            return false
        }
    }

    public func updateModelUpdateSettings(autoCheck: Bool? = nil, registryUrl: String? = nil) async {
        guard let client = makeClient() else { return }
        do {
            let trimmed = registryUrl?.trimmingCharacters(in: .whitespacesAndNewlines)
            let clearUrl = trimmed.map(\.isEmpty) ?? false
            config = try await client.updateSystemConfig(
                UpdateSystemConfigRequest(
                    registryUrl: clearUrl ? nil : trimmed,
                    clearRegistryUrl: clearUrl,
                    autoCheckModelUpdates: autoCheck
                )
            )
            showToast("已保存模型更新设置", kind: .success)
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func cancelDownload(_ id: String) async {
        guard !pendingModelIds.contains(id), let client = makeClient() else { return }
        pendingModelIds.insert(id)
        defer { pendingModelIds.remove(id) }
        do {
            let st = try await client.cancelModelDownload(id)
            downloads[id] = st
            showToast("已取消下载：\(id)", kind: .warning)
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func deleteModel(_ id: String) async {
        guard !pendingModelIds.contains(id), let client = makeClient() else { return }
        pendingModelIds.insert(id)
        defer { pendingModelIds.remove(id) }
        do {
            try await client.deleteModel(id)
            showToast("已删除托管模型文件：\(id)", kind: .info)
        } catch {
            showToast(describeError(error), kind: .error)
        }
        await refresh()
    }

    public func selectVoice(_ voiceId: String?) async {
        selectedVoiceId = voiceId
        voiceMatchResult = nil
        guard let voiceId else {
            selectedVoiceClips = []
            return
        }
        await loadVoiceClips(voiceId)
    }

    public func loadVoiceClips(_ voiceId: String) async {
        guard let client = makeClient() else { return }
        voiceDetailLoading = true
        defer { voiceDetailLoading = false }
        do {
            let detail = try await client.listVoiceClips(voiceId)
            if selectedVoiceId == voiceId {
                selectedVoiceClips = detail.clips
            }
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func registerVoice(
        name: String,
        referenceAudio: String,
        referenceText: String?,
        language: String?,
        notes: String?
    ) async -> Bool {
        let trimmedAudio = referenceAudio.trimmingCharacters(in: .whitespacesAndNewlines)
        return await createVoice(
            name: name,
            filePaths: trimmedAudio.isEmpty ? [] : [trimmedAudio],
            referenceText: referenceText,
            language: language,
            notes: notes,
            tags: [],
            trimSilence: false,
            autoTranscribe: false
        )
    }

    public func createVoice(
        name: String,
        filePaths: [String],
        referenceText: String?,
        language: String?,
        notes: String?,
        tags: [String],
        trimSilence: Bool,
        autoTranscribe: Bool
    ) async -> Bool {
        guard let client = makeClient() else { return false }
        do {
            let cleanedPaths = filePaths
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            let profile = try await client.registerVoice(
                CreateVoiceRequest(
                    name: name,
                    referenceAudio: cleanedPaths.first,
                    referenceText: cleanedPaths.count <= 1 && referenceText?.isEmpty == false ? referenceText : nil,
                    language: language?.isEmpty == true ? nil : language,
                    notes: notes?.isEmpty == true ? nil : notes,
                    tags: tags,
                    trimSilence: trimSilence,
                    autoTranscribe: autoTranscribe
                )
            )
            if cleanedPaths.count > 1 {
                let extraItems = cleanedPaths.dropFirst().map { path in
                    AddVoiceClipItem(
                        referenceAudio: path,
                        tags: tags,
                        trimSilence: trimSilence,
                        autoTranscribe: autoTranscribe
                    )
                }
                _ = try await client.addVoiceClips(profile.voiceId, AddVoiceClipsRequest(clips: extraItems))
            }
            playgroundSelectedVoiceId = profile.voiceId
            selectedVoiceId = profile.voiceId
            showToast("已创建音色：\(profile.name)", kind: .success)
            await refresh()
            await loadVoiceClips(profile.voiceId)
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            return false
        }
    }

    public func updateVoice(
        _ voiceId: String,
        name: String,
        language: String?,
        notes: String?,
        defaultClipId: String? = nil
    ) async -> Bool {
        guard let client = makeClient() else { return false }
        do {
            _ = try await client.updateVoice(
                voiceId,
                UpdateVoiceRequest(
                    name: name,
                    language: language,
                    notes: notes,
                    defaultClipId: defaultClipId
                )
            )
            showToast("已更新音色信息", kind: .success)
            await refresh()
            if selectedVoiceId == voiceId {
                await loadVoiceClips(voiceId)
            }
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            return false
        }
    }

    public func addVoiceClips(
        voiceId: String,
        filePaths: [String],
        referenceText: String? = nil,
        tags: [String] = [],
        style: String? = nil,
        trimSilence: Bool = false,
        autoTranscribe: Bool = false
    ) async -> Bool {
        let cleaned = filePaths
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !cleaned.isEmpty, let client = makeClient() else { return false }
        do {
            let items = cleaned.enumerated().map { idx, path in
                AddVoiceClipItem(
                    referenceAudio: path,
                    referenceText: idx == 0 && referenceText?.isEmpty == false ? referenceText : nil,
                    tags: tags,
                    style: style?.isEmpty == true ? nil : style,
                    trimSilence: trimSilence,
                    autoTranscribe: autoTranscribe
                )
            }
            let res = try await client.addVoiceClips(voiceId, AddVoiceClipsRequest(clips: items))
            showToast(
                "已添加 \(res.added.count) 条片段（去重跳过 \(res.deduplicated.count) 条，失败 \(res.errors.count) 条）",
                kind: res.errors.isEmpty ? .success : .warning
            )
            await refresh()
            await loadVoiceClips(voiceId)
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            return false
        }
    }

    public func importVoiceClips(
        voiceId: String,
        indexPath: String? = nil,
        dirPath: String? = nil,
        trimSilence: Bool = false,
        autoTranscribe: Bool = false,
        updateDuplicates: Bool = false
    ) async -> Bool {
        guard let client = makeClient() else { return false }
        do {
            let res = try await client.importVoiceClips(
                voiceId,
                ImportVoiceClipsRequest(
                    indexPath: indexPath,
                    dirPath: dirPath,
                    trimSilence: trimSilence,
                    autoTranscribe: autoTranscribe,
                    updateIfDuplicate: updateDuplicates
                )
            )
            showToast(
                "导入完成：新增 \(res.importedCount) 条，去重 \(res.deduplicatedCount) 条，失败 \(res.failedCount) 条",
                kind: res.failedCount == 0 ? .success : .warning
            )
            await refresh()
            await loadVoiceClips(voiceId)
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            return false
        }
    }

    public func updateVoiceClip(
        voiceId: String,
        clipId: String,
        referenceText: String? = nil,
        matchText: String? = nil,
        tags: [String]? = nil,
        style: String? = nil,
        notes: String? = nil,
        enabled: Bool? = nil,
        setDefault: Bool? = nil
    ) async -> Bool {
        guard let client = makeClient() else { return false }
        do {
            _ = try await client.updateVoiceClip(
                voiceId,
                clipId: clipId,
                UpdateVoiceClipRequest(
                    referenceText: referenceText,
                    matchText: matchText,
                    tags: tags,
                    style: style,
                    notes: notes,
                    enabled: enabled,
                    setDefault: setDefault
                )
            )
            showToast("已更新片段 \(clipId)", kind: .success)
            await refresh()
            await loadVoiceClips(voiceId)
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            return false
        }
    }

    public func deleteVoiceClip(voiceId: String, clipId: String) async {
        let key = "clip:\(clipId)"
        if audioPreviewer.playingVoiceId == key {
            audioPreviewer.stop()
        }
        guard let client = makeClient() else { return }
        do {
            _ = try await client.deleteVoiceClip(voiceId, clipId: clipId)
            showToast("已删除片段 \(clipId)", kind: .info)
            await refresh()
            await loadVoiceClips(voiceId)
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func togglePlayVoiceSample(_ voiceId: String) async {
        if audioPreviewer.playingVoiceId == voiceId {
            audioPreviewer.stop()
            return
        }
        guard let client = makeClient() else { return }
        do {
            let wav = try await client.downloadVoiceSample(voiceId)
            audioPreviewer.play(voiceId: voiceId, wavData: wav)
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func togglePlayVoiceClipSample(voiceId: String, clipId: String) async {
        let key = "clip:\(clipId)"
        if audioPreviewer.playingVoiceId == key {
            audioPreviewer.stop()
            return
        }
        guard let client = makeClient() else { return }
        do {
            let wav = try await client.downloadVoiceClipSample(voiceId, clipId: clipId)
            audioPreviewer.play(voiceId: key, wavData: wav)
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func previewVoiceMatch(
        voiceId: String,
        text: String,
        tags: [String] = [],
        topK: Int = 5
    ) async {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            showToast("请输入待匹配文本", kind: .warning)
            return
        }
        guard let client = makeClient() else { return }
        voiceMatchLoading = true
        defer { voiceMatchLoading = false }
        do {
            voiceMatchResult = try await client.matchVoiceClips(
                voiceId,
                VoiceMatchRequest(text: trimmed, tags: tags, topK: topK)
            )
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func stopAudioPlayback() {
        audioPreviewer.stop()
    }

    public func deleteVoice(_ voiceId: String) async {
        if audioPreviewer.playingVoiceId == voiceId {
            audioPreviewer.stop()
        }
        guard let client = makeClient() else { return }
        do {
            try await client.deleteVoice(voiceId)
            if selectedVoiceId == voiceId {
                selectedVoiceId = nil
                selectedVoiceClips = []
                voiceMatchResult = nil
            }
            showToast("已删除音色 \(voiceId)", kind: .info)
        } catch {
            showToast(describeError(error), kind: .error)
        }
        await refresh()
    }

    public func submitSpeechBatch(
        voiceId: String?,
        lines: [String],
        outputDir: String,
        modelId: String = "qwen3-tts-1.7b"
    ) async -> Bool {
        let cleaned = lines.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard !cleaned.isEmpty else {
            showToast("请输入至少一句台词文本", kind: .warning)
            return false
        }
        guard let client = makeClient(caller: "acpm-console-batch") else { return false }
        let items = cleaned.enumerated().map { idx, text in
            SpeechBatchItemInput(
                id: String(format: "s%03d", idx + 1),
                text: text,
                outputFile: String(format: "%03d.wav", idx + 1)
            )
        }
        do {
            let st = try await client.createSpeechBatch(
                CreateSpeechBatchRequest(
                    model: modelId,
                    voice: voiceId?.isEmpty == true ? nil : voiceId,
                    outputDir: outputDir,
                    items: items
                )
            )
            showToast("已提交批量合成任务 \(st.batchId)（共 \(st.total) 句）", kind: .success)
            await refresh()
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            return false
        }
    }

    public func pauseBatch(_ batchId: String) async {
        guard let client = makeClient() else { return }
        do {
            _ = try await client.pauseSpeechBatch(batchId)
            showToast("已暂停任务 \(batchId)", kind: .info)
        } catch {
            showToast(describeError(error), kind: .error)
        }
        await refresh()
    }

    public func resumeBatch(_ batchId: String) async {
        guard let client = makeClient() else { return }
        do {
            _ = try await client.resumeSpeechBatch(batchId)
            showToast("已恢复任务 \(batchId)", kind: .success)
        } catch {
            showToast(describeError(error), kind: .error)
        }
        await refresh()
    }

    public func cancelBatch(_ batchId: String) async {
        guard let client = makeClient() else { return }
        do {
            _ = try await client.cancelSpeechBatch(batchId)
            showToast("已取消任务 \(batchId)", kind: .warning)
        } catch {
            showToast(describeError(error), kind: .error)
        }
        await refresh()
    }

    @discardableResult
    public func updateBudgetTier(_ tier: String, silent: Bool = false) async -> Bool {
        guard let client = makeClient() else { return false }
        do {
            config = try await client.updateSystemConfig(
                UpdateSystemConfigRequest(budgetTier: tier, clearBudgetOverride: true)
            )
            if !silent {
                showToast("预算档位已切换至 \(tier)", kind: .success)
            }
            await refresh()
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            await refresh()
            return false
        }
    }

    @discardableResult
    public func updateBudgetOverride(mb: UInt64?, silent: Bool = false) async -> Bool {
        guard let client = makeClient() else { return false }
        do {
            if let mb {
                config = try await client.updateSystemConfig(
                    UpdateSystemConfigRequest(budgetOverrideMb: mb)
                )
                if !silent {
                    showToast("已设置自定义内存预算 \(mb) MB", kind: .success)
                }
            } else {
                config = try await client.updateSystemConfig(
                    UpdateSystemConfigRequest(clearBudgetOverride: true)
                )
                if !silent {
                    showToast("已恢复自动分档预算", kind: .info)
                }
            }
            await refresh()
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            await refresh()
            return false
        }
    }

    public func updateDownloadProxy(_ raw: String) async {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let client = makeClient() else { return }
        do {
            config = try await client.updateSystemConfig(
                UpdateSystemConfigRequest(
                    downloadProxy: trimmed.isEmpty ? nil : trimmed,
                    clearDownloadProxy: trimmed.isEmpty
                )
            )
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func runtime(for model: ModelStatusInfo) -> RuntimeStatusInfo? {
        let rtId: String? = model.runtimeId ?? {
            switch model.capability {
            case "vad", "shot": return "onnx-cpu"
            case "segment": return "python-torch"
            case "llm", "asr", "tts": return "mlx-swift"
            default: return nil
            }
        }()
        guard let rtId else { return nil }
        return runtimes.first { $0.id == rtId }
    }

    public func refreshRuntimes() async {
        guard let client = makeClient() else { return }
        do {
            runtimes = try await client.listRuntimes()
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    private func upsertRuntime(_ st: RuntimeStatusInfo) {
        if let idx = runtimes.firstIndex(where: { $0.id == st.id }) {
            runtimes[idx] = st
        } else {
            runtimes.append(st)
        }
    }

    public func setupRuntime(_ id: String) async {
        guard let client = makeClient() else { return }
        busyRuntimeIds.insert(id)
        defer { busyRuntimeIds.remove(id) }
        do {
            var st = try await client.setupRuntime(id)
            upsertRuntime(st)
            showToast("已启动 \(st.displayName) 托管环境安装 (uv)", kind: .info)
            for _ in 0..<180 {
                if st.setupPhase != .installing {
                    break
                }
                try? await Task.sleep(for: .seconds(2))
                st = try await client.getRuntime(id)
                upsertRuntime(st)
            }
            if st.ready {
                showToast("\(st.displayName) 已就绪", kind: .success)
            } else if let err = st.error, !err.isEmpty {
                showToast(err, kind: .error)
            }
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    @discardableResult
    public func updateRuntimeExecutable(_ id: String, path: String?) async -> Bool {
        guard let client = makeClient() else { return false }
        busyRuntimeIds.insert(id)
        defer { busyRuntimeIds.remove(id) }
        do {
            let trimmed = path?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let req = trimmed.isEmpty
                ? UpdateRuntimeConfigRequest(clearOverride: true)
                : UpdateRuntimeConfigRequest(executablePath: trimmed)
            let updated = try await client.updateRuntime(id, update: req)
            upsertRuntime(updated)
            showToast(
                trimmed.isEmpty ? "已清除自定义路径，恢复自动发现" : "已绑定 \(id) 执行路径",
                kind: trimmed.isEmpty ? .info : .success
            )
            await refresh()
            return true
        } catch {
            showToast(describeError(error), kind: .error)
            await refreshRuntimes()
            return false
        }
    }

    // MARK: - Playground

    public func runPlaygroundLLMStream(modelId: String? = nil) {
        playgroundLLMTask?.cancel()
        guard let client = makeClient(caller: "acpm-playground") else {
            showToast("未连接到 acpmd，无法执行流式推理", kind: .error)
            return
        }
        let targetModel = modelId ?? playgroundSelectedLLMId
        let prompt = playgroundPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else {
            showToast("请输入要测试的提示词或纠错文本", kind: .warning)
            return
        }

        playgroundReasoningText = ""
        playgroundAnswerText = ""
        playgroundLLMTtftMs = nil
        playgroundLLMTotalMs = nil
        playgroundLLMLoading = true

        var messages: [ChatMessage] = []
        let sys = playgroundSystemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sys.isEmpty {
            messages.append(ChatMessage(role: "system", content: sys))
        }
        messages.append(ChatMessage(role: "user", content: prompt))

        let req = ChatCompletionRequest(
            model: targetModel,
            messages: messages,
            stream: true,
            temperature: 0.0,
            maxTokens: 512,
            separateReasoning: playgroundSeparateReasoning
        )

        let start = CFAbsoluteTimeGetCurrent()
        playgroundLLMTask = Task { [weak self] in
            guard let self else { return }
            do {
                for try await delta in client.chatCompletionsStream(req, priority: .interactive) {
                    if Task.isCancelled { break }
                    if self.playgroundLLMTtftMs == nil,
                       (delta.reasoningContent != nil || delta.content != nil)
                    {
                        self.playgroundLLMTtftMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                    }
                    if let r = delta.reasoningContent {
                        self.playgroundReasoningText += r
                    }
                    if let c = delta.content {
                        self.playgroundAnswerText += c
                    }
                }
                self.playgroundLLMTotalMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                self.playgroundLLMLoading = false
                await self.refresh()
            } catch {
                self.playgroundLLMLoading = false
                if !Task.isCancelled {
                    self.showToast(self.describeError(error), kind: .error)
                }
            }
        }
    }

    public func stopPlaygroundLLM() {
        playgroundLLMTask?.cancel()
        playgroundLLMTask = nil
        playgroundLLMLoading = false
    }

    public func runPlaygroundVad(filePath: String) async {
        guard let client = makeClient(caller: "acpm-playground") else {
            showToast("未连接到 acpmd", kind: .error)
            return
        }
        playgroundAudioLoading = true
        defer { playgroundAudioLoading = false }
        let start = CFAbsoluteTimeGetCurrent()
        do {
            let res = try await client.vad(VadRequest(filePath: filePath))
            playgroundVadResult = res
            playgroundVadMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            showToast("CPU VAD 检出 \(res.segments.count) 段语音", kind: .success)
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func runPlaygroundAsr(filePath: String, modelId: String? = nil, runVadFirst: Bool = true) async {
        guard let client = makeClient(caller: "acpm-playground") else {
            showToast("未连接到 acpmd", kind: .error)
            return
        }
        playgroundAudioLoading = true
        defer { playgroundAudioLoading = false }

        if runVadFirst {
            let vadStart = CFAbsoluteTimeGetCurrent()
            if let vadRes = try? await client.vad(VadRequest(filePath: filePath)) {
                playgroundVadResult = vadRes
                playgroundVadMs = (CFAbsoluteTimeGetCurrent() - vadStart) * 1000.0
            }
        }

        let start = CFAbsoluteTimeGetCurrent()
        do {
            let res = try await client.transcribe(
                TranscriptionRequest(
                    model: modelId ?? playgroundSelectedAsrId,
                    filePath: filePath,
                    vadFilter: runVadFirst,
                    timestamps: true
                )
            )
            playgroundAsrResult = res
            playgroundAsrMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            showToast("ASR 转写完成", kind: .success)
            await refresh()
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    public func runPlaygroundTTS(voiceId: String?, text: String) async {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            showToast("请输入要合成的文本", kind: .warning)
            return
        }
        guard let client = makeClient(caller: "acpm-playground") else {
            showToast("未连接到 acpmd", kind: .error)
            return
        }
        playgroundTTSLoading = true
        defer { playgroundTTSLoading = false }
        let ttsModelId = preferredInstalledTtsModel?.id ?? "qwen3-tts-1.7b"
        let start = CFAbsoluteTimeGetCurrent()
        do {
            let speechResp = try await client.speechAudioWithMetadata(
                SpeechRequest(
                    model: ttsModelId,
                    input: trimmed,
                    voice: voiceId?.isEmpty == true ? nil : voiceId
                ),
                priority: .normal
            )
            playgroundTTSLastDurationMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            playgroundTTSLastBytes = speechResp.data.count
            playgroundTTSMatchedClipId = speechResp.matchedClipId
            playgroundTTSMatchedScore = speechResp.matchedClipScore
            audioPreviewer.play(voiceId: "__playground__", wavData: speechResp.data)
            let clipNotice = speechResp.matchedClipId.map { " · 命中 \($0)" } ?? ""
            showToast(
                "音色合成完成（\(HardwareAdvisor.formatBytes(UInt64(speechResp.data.count)))\(clipNotice)），正在试听",
                kind: .success
            )
            await refresh()
        } catch {
            showToast(describeError(error), kind: .error)
        }
    }

    // MARK: - Utilities & Export

    public static func abbreviateHomePath(
        _ path: String,
        homePath: String = FileManager.default.homeDirectoryForCurrentUser.path
    ) -> String {
        if path == homePath { return "~" }
        if path.hasPrefix(homePath + "/") {
            return "~" + String(path.dropFirst(homePath.count))
        }
        return path
    }

    public static func localizedBatchStatus(_ status: SpeechBatchStatus) -> String {
        switch status {
        case .queued: return "排队中"
        case .running: return "运行中"
        case .paused: return "已暂停"
        case .completed: return "已完成"
        case .completedWithErrors: return "部分失败"
        case .cancelled: return "已取消"
        }
    }

    public static func localizedBatchItemState(_ state: SpeechBatchItemState) -> String {
        switch state {
        case .pending: return "等待"
        case .running: return "生成中"
        case .completed: return "完成"
        case .failed: return "失败"
        case .cancelled: return "已取消"
        }
    }

    public static func localizedDownloadStatus(_ status: ModelDownloadStatus) -> String {
        switch status {
        case .queued: return "排队中"
        case .downloading: return "下载中"
        case .verifying: return "校验中"
        case .completed: return "已完成"
        case .failed: return "失败"
        case .cancelled: return "已取消"
        }
    }

    public func exportRedactedDiagnosticsJSON() -> Data? {
        try? DiagnosticsExporter.buildJSONData(
            hardware: hardwareRecommendation,
            connected: connected,
            discovery: discovery,
            status: status,
            models: models,
            config: config,
            recentFailures: recentFailures
        )
    }

    public func copyToPasteboard(_ text: String, notice: String? = nil) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        if let notice {
            showToast(notice, kind: .success)
        }
    }

    public func openDataDirectoryInFinder() {
        guard let path = config?.dataDir else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }

    public func quitRuntime() {
        stopMonitoring()
        audioPreviewer.stop()
        daemonSupervisor.stopManagedDaemonIfOwned()
        NSApplication.shared.terminate(nil)
    }

    private func describeError(_ error: Error) -> String {
        if let acpmErr = error as? AcpmError {
            return "[\(acpmErr.code.rawValue)] \(acpmErr.message)"
        }
        return error.localizedDescription
    }
}
