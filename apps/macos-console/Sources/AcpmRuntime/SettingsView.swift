import AcpmClient
import AcpmRuntimeCore
import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct SettingsView: View {
    @Bindable var viewModel: RuntimeViewModel
    let onOpenOnboarding: () -> Void

    @State private var budgetTierSelection = "balanced"
    @State private var customBudgetEnabled = false
    @State private var customBudgetGB = 16
    @State private var showTierSaved = false
    @State private var showOverrideSaved = false
    @State private var showProxySaved = false
    @State private var proxyInput = ""
    @State private var proxyValidationError: String?
    @State private var registryURLInput = ""
    @State private var showRegistrySaved = false
    @State private var snippetKind: SnippetKind = .curl

    private enum SnippetKind: String, CaseIterable, Identifiable {
        case curl = "curl"
        case python = "Python SDK"
        case swift = "Swift SDK"

        var id: String { rawValue }
    }

    var body: some View {
        TabView {
            generalTab
                .tabItem { Label("通用", systemImage: "gearshape") }

            memoryTab
                .tabItem { Label("内存", systemImage: "memorychip") }

            connectivityTab
                .tabItem { Label("连接", systemImage: "network") }

            skillsTab
                .tabItem { Label("Skill", systemImage: "sparkles") }

            advancedTab
                .tabItem { Label("高级", systemImage: "wrench.and.screwdriver") }
        }
        .padding(AcpmTheme.Spacing.l)
        .frame(width: 640, height: 540)
        .onAppear {
            syncFromConfig()
            proxyInput = viewModel.appUpdater.proxyURLString
            viewModel.refreshSkillStatus()
        }
        .onChange(of: viewModel.config?.budgetTier) { _, _ in syncFromConfig() }
        .onChange(of: viewModel.config?.budgetOverrideMb) { _, _ in syncFromConfig() }
    }

    private var generalTab: some View {
        Form {
            Section("外观主题") {
                LabeledContent("界面外观") {
                    Picker("", selection: $viewModel.appearance) {
                        ForEach(AppAppearance.allCases) { item in
                            Text(item.displayName).tag(item)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 260)
                }
            }

            Section("系统集成") {
                Toggle(
                    "登录 macOS 时自动启动 \(AcpmTheme.productName)",
                    isOn: Binding(
                        get: { viewModel.loginItem.isEnabled },
                        set: { viewModel.loginItem.setEnabled($0) }
                    )
                )

                LabeledContent("自启动状态") {
                    Text(viewModel.loginItem.statusDescription)
                        .foregroundStyle(.secondary)
                }

                if let err = viewModel.loginItem.lastError {
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }

            updateSection

            modelUpdateSection

            Section("快速引导") {
                LabeledContent("本地模型扫描向导") {
                    Button("打开配置向导…") {
                        onOpenOnboarding()
                    }
                }
            }
        }
        .formStyle(.grouped)
    }

    private var updateSection: some View {
        let updater = viewModel.appUpdater
        return Section("软件更新") {
            LabeledContent("当前版本") {
                Text("v\(updater.currentVersion)")
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }

            Toggle(
                "自动检查更新",
                isOn: Binding(
                    get: { updater.autoCheckUpdates },
                    set: { updater.autoCheckUpdates = $0 }
                )
            )

            VStack(alignment: .leading, spacing: 6) {
                LabeledContent("下载代理") {
                    HStack(spacing: AcpmTheme.Spacing.s) {
                        TextField("留空自动走系统代理 / TUN", text: $proxyInput)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption.monospaced())
                            .frame(width: 220)
                            .onSubmit {
                                applyProxySetting()
                            }

                        Button("应用") {
                            applyProxySetting()
                        }
                        .controlSize(.small)

                        if !updater.proxyURLString.isEmpty || !proxyInput.isEmpty {
                            Button("清除") {
                                proxyInput = ""
                                proxyValidationError = nil
                                updater.proxyURLString = ""
                                Task { await viewModel.updateDownloadProxy("") }
                                flashSaved($showProxySaved)
                            }
                            .controlSize(.small)
                        }

                        InlineSavedBadge(visible: showProxySaved)
                    }
                }

                if let err = proxyValidationError {
                    Text(err)
                        .font(.caption2)
                        .foregroundStyle(.orange)
                } else {
                    Text(
                        updater.proxyURLString.isEmpty
                            ? "当前：自动跟随 macOS 系统代理与 TUN，用于软件更新与模型下载（支持 http:// 或 socks5:// host:port）"
                            : "当前指定代理：\(updater.proxyURLString)"
                    )
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                }
            }

            updateStatusRow(updater: updater)

            if case .available(let update) = updater.state,
               case .readOnlyOrNonApp(let reason) = updater.installTarget
            {
                Text(reason)
                    .font(.caption)
                    .foregroundStyle(.orange)
                HStack {
                    Spacer()
                    Button("前往 GitHub 下载…") {
                        NSWorkspace.shared.open(update.releasePageURL)
                    }
                }
            }
        }
    }

    private var modelUpdateSection: some View {
        Section("模型权重更新") {
            Toggle(
                "自动检查模型权重更新",
                isOn: Binding(
                    get: { viewModel.config?.autoCheckModelUpdates ?? true },
                    set: { next in
                        Task { await viewModel.updateModelUpdateSettings(autoCheck: next) }
                    }
                )
            )
            .disabled(!viewModel.connected)

            LabeledContent("Manifest 地址") {
                HStack(spacing: AcpmTheme.Spacing.s) {
                    TextField("留空使用官方 GitHub 清单", text: $registryURLInput)
                        .textFieldStyle(.roundedBorder)
                        .font(.caption.monospaced())
                        .frame(width: 240)
                        .onSubmit {
                            Task {
                                await viewModel.updateModelUpdateSettings(registryUrl: registryURLInput)
                                flashSaved($showRegistrySaved)
                            }
                        }

                    Button("应用") {
                        Task {
                            await viewModel.updateModelUpdateSettings(registryUrl: registryURLInput)
                            flashSaved($showRegistrySaved)
                        }
                    }
                    .controlSize(.small)
                    .disabled(!viewModel.connected)

                    InlineSavedBadge(visible: showRegistrySaved)
                }
            }

            LabeledContent("权重检查状态") {
                HStack(spacing: AcpmTheme.Spacing.s) {
                    if let src = viewModel.config?.registrySource {
                        Text(src)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                    if let checked = viewModel.config?.registryLastCheckedAt {
                        Text(checked)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    Button(viewModel.isCheckingModelUpdates ? "正在检查…" : "立即检查模型更新") {
                        Task { await viewModel.checkModelUpdates(refreshRemote: true, userInitiated: true) }
                    }
                    .disabled(!viewModel.connected || viewModel.isCheckingModelUpdates)
                }
            }
        }
    }

    @ViewBuilder
    private func updateStatusRow(updater: AppUpdater) -> some View {
        switch updater.state {
        case .idle:
            LabeledContent("检查更新") {
                HStack(spacing: AcpmTheme.Spacing.s) {
                    if let last = updater.lastCheckedAt {
                        Text("上次：\(last.formatted(date: .abbreviated, time: .shortened))")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Button("检查更新") {
                        Task { await viewModel.checkForUpdates(userInitiated: true) }
                    }
                }
            }

        case .checking:
            LabeledContent("更新状态") {
                HStack(spacing: AcpmTheme.Spacing.s) {
                    ProgressView().controlSize(.small)
                    Text("正在检查新版本…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

        case .upToDate(let checkedAt):
            LabeledContent("更新状态") {
                HStack(spacing: AcpmTheme.Spacing.s) {
                    Text("已是最新（\(checkedAt.formatted(date: .omitted, time: .shortened))）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("重新检查") {
                        Task { await viewModel.checkForUpdates(userInitiated: true) }
                    }
                }
            }

        case .available(let update):
            VStack(alignment: .leading, spacing: AcpmTheme.Spacing.s) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("发现新版本 v\(update.version)")
                            .font(.callout.weight(.semibold))
                        if let size = update.dmgSize, size > 0 {
                            Text("安装包大小：\(HardwareAdvisor.formatBytes(UInt64(size)))")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    Button("查看更新日志") {
                        NSWorkspace.shared.open(update.releasePageURL)
                    }
                    if updater.installTarget.isWritableApp {
                        Button("下载并安装") {
                            Task { await viewModel.installAvailableUpdate() }
                        }
                        .buttonStyle(.borderedProminent)
                    }
                }
            }

        case .downloading(let update, let progress, let downloadedBytes, let totalBytes, let bytesPerSecond):
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("正在下载 v\(update.version)…")
                        .font(.caption.weight(.medium))
                    Spacer()
                    let downloadedText = HardwareAdvisor.formatBytes(UInt64(max(0, downloadedBytes)))
                    let totalText = totalBytes > 0
                        ? " / \(HardwareAdvisor.formatBytes(UInt64(totalBytes)))"
                        : ""
                    let speedText = bytesPerSecond > 0
                        ? " · \(HardwareAdvisor.formatBytes(UInt64(bytesPerSecond)))/s"
                        : ""
                    Text("\(downloadedText)\(totalText)\(speedText)")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                    Button("取消") {
                        updater.cancelDownload()
                    }
                    .controlSize(.small)
                }
                if totalBytes > 0 {
                    ProgressView(value: progress, total: 1.0)
                } else {
                    ProgressView()
                }
            }

        case .verifying(let update):
            LabeledContent("正在校验") {
                HStack(spacing: AcpmTheme.Spacing.s) {
                    ProgressView().controlSize(.small)
                    Text("正在校验 v\(update.version) 哈希与代码签名…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

        case .installing(let update):
            LabeledContent("准备重启") {
                HStack(spacing: AcpmTheme.Spacing.s) {
                    ProgressView().controlSize(.small)
                    Text("正在安装 v\(update.version) 并重启…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

        case .failed(let message, let releaseURL):
            VStack(alignment: .leading, spacing: 6) {
                Text(message)
                    .font(.caption)
                    .foregroundStyle(.red)
                HStack {
                    Button("重试") {
                        Task { await viewModel.checkForUpdates(userInitiated: true) }
                    }
                    if let releaseURL {
                        Button("前往 GitHub 下载…") {
                            NSWorkspace.shared.open(releaseURL)
                        }
                    }
                }
            }
        }
    }

    private var memoryTab: some View {
        Form {
            Section {
                LabeledContent {
                    HStack(spacing: AcpmTheme.Spacing.s) {
                        Picker("", selection: $budgetTierSelection) {
                            Text("节能").tag("eco")
                            Text("均衡").tag("balanced")
                            Text("性能").tag("performance")
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 240)
                        .onChange(of: budgetTierSelection) { _, next in
                            guard next != viewModel.config?.budgetTier else { return }
                            Task {
                                let ok = await viewModel.updateBudgetTier(next, silent: true)
                                if ok {
                                    customBudgetEnabled = false
                                    flashSaved($showTierSaved)
                                }
                            }
                        }

                        InlineSavedBadge(visible: showTierSaved)
                    }
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("运行档位")
                        Text("更改后立即生效")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                LabeledContent {
                    HStack(spacing: AcpmTheme.Spacing.m) {
                        Toggle("", isOn: $customBudgetEnabled)
                            .labelsHidden()
                            .onChange(of: customBudgetEnabled) { _, enabled in
                                Task {
                                    let mb: UInt64? = enabled ? UInt64(customBudgetGB * 1024) : nil
                                    if await viewModel.updateBudgetOverride(mb: mb, silent: true) {
                                        flashSaved($showOverrideSaved)
                                    }
                                }
                            }

                        if customBudgetEnabled {
                            Stepper(
                                value: $customBudgetGB,
                                in: 4...192,
                                step: 2
                            ) {
                                Text("\(customBudgetGB) GB (\(customBudgetGB * 1024) MB)")
                                    .font(.callout.monospacedDigit())
                            }
                            .onChange(of: customBudgetGB) { _, gb in
                                guard customBudgetEnabled else { return }
                                Task {
                                    if await viewModel.updateBudgetOverride(mb: UInt64(gb * 1024), silent: true) {
                                        flashSaved($showOverrideSaved)
                                    }
                                }
                            }
                        } else {
                            Text("自动跟随档位上限")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }

                        InlineSavedBadge(visible: showOverrideSaved)
                    }
                } label: {
                    Text("自定义内存上限")
                }
            } header: {
                Text("统一内存调度")
            } footer: {
                if let cfg = viewModel.config {
                    Text("当前生效上限：\(cfg.effectiveBudget.totalMB) MB · 主机物理内存：\(viewModel.hardwareRecommendation.ramGB) GB（推荐：\(viewModel.hardwareRecommendation.tier.badgeTitle)）")
                }
            }
        }
        .formStyle(.grouped)
        .disabled(!viewModel.connected)
    }

    private var connectivityTab: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: AcpmTheme.Spacing.m) {
                if let disc = viewModel.discovery {
                    QuickCopyField(
                        label: "局域网 mDNS",
                        value: disc.mdnsBaseUrl ?? "http://acpm.local:18790",
                        copyValue: disc.mdnsBaseUrl ?? "http://acpm.local:18790"
                    ) { viewModel.copyToPasteboard($0) }

                    QuickCopyField(
                        label: "本机 HTTP",
                        value: disc.httpBaseUrl,
                        copyValue: disc.httpBaseUrl
                    ) { viewModel.copyToPasteboard($0) }

                    QuickCopyField(
                        label: "UDS Socket",
                        value: RuntimeViewModel.abbreviateHomePath(disc.nativeIpcPath),
                        copyValue: disc.nativeIpcPath
                    ) { viewModel.copyToPasteboard($0) }

                    QuickCopyField(
                        label: "Bearer Token",
                        value: disc.token,
                        copyValue: disc.token,
                        isSecret: true
                    ) { viewModel.copyToPasteboard($0) }

                    Divider().padding(.vertical, AcpmTheme.Spacing.xs)

                    VStack(alignment: .leading, spacing: AcpmTheme.Spacing.s) {
                        HStack {
                            Text("接入示例")
                                .font(.headline)
                            Spacer()
                            Picker("", selection: $snippetKind) {
                                ForEach(SnippetKind.allCases) { k in
                                    Text(k.rawValue).tag(k)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .frame(width: 240)
                        }

                        QuickCopyField(
                            label: snippetKind.rawValue,
                            value: snippetText(kind: snippetKind, discovery: disc).replacingOccurrences(of: "\n", with: " "),
                            copyValue: snippetText(kind: snippetKind, discovery: disc)
                        ) { viewModel.copyToPasteboard($0) }

                        Text(snippetText(kind: snippetKind, discovery: disc))
                            .font(.caption.monospaced())
                            .textSelection(.enabled)
                            .padding(AcpmTheme.Spacing.m)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: AcpmTheme.innerCornerRadius))
                    }
                } else {
                    EmptyStateCard(
                        systemImage: "network.slash",
                        title: "未读取到运行时连接信息",
                        subtitle: "请先启动本地 AI 服务后再查看跨设备接口与 Bearer Token。"
                    )
                }
            }
            .padding(AcpmTheme.Spacing.xs)
        }
    }

    private var advancedTab: some View {
        Form {
            Section("运行数据目录") {
                if let cfg = viewModel.config {
                    LabeledContent("数据目录") {
                        Text(RuntimeViewModel.abbreviateHomePath(cfg.dataDir))
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                    LabeledContent("模型仓库目录") {
                        Text(RuntimeViewModel.abbreviateHomePath(cfg.modelsDir))
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                    HStack {
                        Spacer()
                        Button("在 Finder 中打开…") {
                            viewModel.openDataDirectoryInFinder()
                        }
                    }
                } else {
                    Text("服务离线，暂无活跃数据目录信息")
                        .foregroundStyle(.secondary)
                }
            }

            Section("维护与诊断") {
                LabeledContent("守护进程控制") {
                    Button(viewModel.isRestartingDaemon ? "正在重启…" : "重启 AI 服务") {
                        Task { await viewModel.restartDaemon() }
                    }
                    .disabled(viewModel.isRestartingDaemon)
                }
                LabeledContent("运行状态导出") {
                    Button("导出脱敏诊断包…") {
                        exportDiagnostics()
                    }
                }
            }

            Section("执行环境 (Runtimes)") {
                if viewModel.runtimes.isEmpty {
                    HStack {
                        Text("暂无运行时状态，请先连接 AI 服务")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("刷新") {
                            Task { await viewModel.refreshRuntimes() }
                        }
                        .controlSize(.small)
                    }
                } else {
                    ForEach(viewModel.runtimes) { rt in
                        let busy = viewModel.busyRuntimeIds.contains(rt.id)
                        let installing = rt.setupPhase == .installing
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: AcpmTheme.Spacing.s) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(rt.displayName)
                                        .font(.callout.weight(.medium))
                                    Text(rt.id)
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                StatusPill(
                                    label: rt.ready ? "就绪" : (installing ? "安装中" : "未就绪"),
                                    color: rt.ready ? .green : (installing ? .blue : .orange),
                                    pulsing: installing
                                )
                            }

                            if let exe = rt.executablePath {
                                Text(RuntimeViewModel.abbreviateHomePath(exe))
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                    .textSelection(.enabled)
                            } else if let err = rt.error {
                                Text(err)
                                    .font(.caption)
                                    .foregroundStyle(.orange)
                            }

                            HStack(spacing: AcpmTheme.Spacing.s) {
                                if rt.canSetup {
                                    Button("安装环境 (uv)") {
                                        Task { await viewModel.setupRuntime(rt.id) }
                                    }
                                    .controlSize(.small)
                                    .disabled(busy || installing)
                                }
                                Button("绑定路径…") {
                                    pickRuntimeExecutable(rt)
                                }
                                .controlSize(.small)
                                .disabled(busy)
                                if rt.executableOverride != nil {
                                    Button("恢复自动") {
                                        Task { _ = await viewModel.updateRuntimeExecutable(rt.id, path: nil) }
                                    }
                                    .controlSize(.small)
                                    .disabled(busy)
                                }
                            }
                        }
                        .padding(.vertical, 4)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .onAppear {
            if viewModel.runtimes.isEmpty {
                Task { await viewModel.refreshRuntimes() }
            }
        }
    }

    private func pickRuntimeExecutable(_ runtime: RuntimeStatusInfo) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.message = "选择 \(runtime.displayName) (\(runtime.id)) 的可执行文件或解释器路径"
        if panel.runModal() == .OK, let url = panel.url {
            Task { _ = await viewModel.updateRuntimeExecutable(runtime.id, path: url.path) }
        }
    }

    private var skillsTab: some View {
        let manager = viewModel.skillSync
        return Form {
            Section("随应用内置 Skill") {
                LabeledContent("Skill 名称") {
                    Text(SkillSyncManager.skillName)
                        .font(.callout.monospaced().weight(.medium))
                }

                LabeledContent("随包版本") {
                    HStack(spacing: AcpmTheme.Spacing.s) {
                        Text("v\(manager.bundledVersion)")
                            .font(.callout.monospacedDigit())
                        if let sha = manager.bundledSHA256 {
                            Text("(\(sha.prefix(10)))")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                        }
                    }
                }

                LabeledContent("托管副本目录") {
                    Text(RuntimeViewModel.abbreviateHomePath(manager.managedSkillURL.path))
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }

                Toggle(
                    "应用启动与更新后自动同步 Skill",
                    isOn: Binding(
                        get: { manager.autoSyncSkills },
                        set: { manager.autoSyncSkills = $0 }
                    )
                )

                if !manager.hasBundledSkill {
                    Text("未找到随包内置的 acpm-audio Skill，请重新下载安装完整应用包。")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }

            Section {
                ForEach(manager.targets) { target in
                    HStack(spacing: AcpmTheme.Spacing.m) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: AcpmTheme.Spacing.s) {
                                Text(target.kind.displayName)
                                    .font(.callout.weight(.medium))
                                skillStatusPill(for: target.status)
                            }
                            HStack(spacing: 6) {
                                Text(RuntimeViewModel.abbreviateHomePath(target.targetURL.path))
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                if target.installMode != .none {
                                    Text("· \(target.installMode.label)")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                                if let installedVer = target.installedVersion {
                                    Text("· v\(installedVer)")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }

                        Spacer()

                        skillActionControl(for: target, disabled: !manager.hasBundledSkill)
                    }
                    .padding(.vertical, 2)
                }
            } header: {
                HStack {
                    Text("Agent Skill 目录状态")
                    Spacer()
                    if let syncedAt = manager.lastSyncedAt {
                        Text("最近同步：\(syncedAt.formatted(date: .omitted, time: .shortened))")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
            } footer: {
                HStack {
                    Text("各 Agent 目录通过托管软链关联至应用维护的副本，之后升级应用即自动保持最新；本地修改会受保护。")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("刷新检测") {
                        viewModel.refreshSkillStatus()
                    }
                    .controlSize(.small)

                    Button("全部同步") {
                        viewModel.syncAllOutdatedSkills()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(!manager.hasBundledSkill || !manager.hasOutdatedTargets)
                }
            }

            if let err = manager.lastError {
                Section("同步告警") {
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }
        }
        .formStyle(.grouped)
    }

    private func skillStatusPill(for status: SkillSyncStatus) -> some View {
        switch status {
        case .synced:
            return StatusPill(label: "已同步", color: .green)
        case .outdated(let installedVersion):
            let suffix = installedVersion.map { " (\($0))" } ?? ""
            return StatusPill(label: "需更新\(suffix)", color: .orange)
        case .locallyModified(let baseVersion):
            return StatusPill(label: "本地已修改 (\(baseVersion))", color: .yellow)
        case .brokenSymlink:
            return StatusPill(label: "软链失效", color: .red)
        case .notInstalled:
            return StatusPill(label: "未安装", color: .secondary)
        }
    }

    @ViewBuilder
    private func skillActionControl(for target: SkillTargetState, disabled: Bool) -> some View {
        switch target.status {
        case .synced:
            if target.installMode == .managedSymlink {
                Text("跟随更新")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                Button("改用托管软链") {
                    viewModel.syncSkillTarget(target.kind, forceOverwrite: true)
                }
                .controlSize(.small)
                .disabled(disabled)
            }
        case .outdated, .brokenSymlink:
            Button("同步") {
                viewModel.syncSkillTarget(target.kind)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .disabled(disabled)
        case .locallyModified:
            Button("覆盖同步") {
                viewModel.syncSkillTarget(target.kind, forceOverwrite: true)
            }
            .controlSize(.small)
            .disabled(disabled)
        case .notInstalled:
            Button("安装") {
                viewModel.syncSkillTarget(target.kind)
            }
            .controlSize(.small)
            .disabled(disabled)
        }
    }

    private func applyProxySetting() {
        let trimmed = proxyInput.trimmingCharacters(in: .whitespacesAndNewlines)
        do {
            _ = try AppUpdater.parseProxyURL(trimmed)
            proxyInput = trimmed
            proxyValidationError = nil
            viewModel.appUpdater.proxyURLString = trimmed
            Task { await viewModel.updateDownloadProxy(trimmed) }
            flashSaved($showProxySaved)
        } catch {
            proxyValidationError = error.localizedDescription
        }
    }

    private func syncFromConfig() {
        guard let cfg = viewModel.config else { return }
        if budgetTierSelection != cfg.budgetTier {
            budgetTierSelection = cfg.budgetTier
        }
        if let ovMb = cfg.budgetOverrideMb {
            customBudgetEnabled = true
            customBudgetGB = max(4, Int((Double(ovMb) / 1024.0).rounded()))
        } else {
            customBudgetEnabled = false
        }
        registryURLInput = cfg.registryUrl ?? ""
    }

    private func flashSaved(_ binding: Binding<Bool>) {
        withAnimation(.easeInOut(duration: 0.2)) {
            binding.wrappedValue = true
        }
        Task {
            try? await Task.sleep(for: .seconds(1.8))
            withAnimation(.easeInOut(duration: 0.25)) {
                binding.wrappedValue = false
            }
        }
    }

    private func exportDiagnostics() {
        guard let data = viewModel.exportRedactedDiagnosticsJSON() else {
            viewModel.showToast("生成诊断包失败", kind: .error)
            return
        }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.json]
        panel.nameFieldStringValue = "acpm-diagnostics.json"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try data.write(to: url, options: .atomic)
                viewModel.showToast("已导出脱敏诊断包：\(url.lastPathComponent)", kind: .success)
            } catch {
                viewModel.showToast("写入失败：\(error.localizedDescription)", kind: .error)
            }
        }
    }

    private func snippetText(kind: SnippetKind, discovery: RuntimeDiscovery) -> String {
        let endpoint = discovery.mdnsBaseUrl ?? discovery.httpBaseUrl
        switch kind {
        case .curl:
            return """
            curl -sS \(endpoint)/v1/chat/completions \\
              -H "Authorization: Bearer \(discovery.token)" \\
              -H "Content-Type: application/json" \\
              -d '{"model":"yanmo-correct-4b-cot","messages":[{"role":"user","content":"测试纠错"}],"separate_reasoning":true}'
            """
        case .python:
            return """
            from acpm_client import AcpmClient
            client = AcpmClient.from_default_discovery(caller="yanmo-ime")
            print(client.vad("/path/to/audio.wav"))
            """
        case .swift:
            return """
            let client = try AcpmClient.fromDefaultDiscovery(caller: "yanmo-ime")
            let res = try await client.vad(VadRequest(filePath: "/path/to/audio.wav"))
            """
        }
    }
}
