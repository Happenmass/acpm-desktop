import AcpmClient
import AcpmRuntimeCore
import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct VoicesTabView: View {
    @Bindable var viewModel: RuntimeViewModel

    @State private var showAddVoiceSheet = false
    @State private var editVoiceTarget: VoiceProfile?
    @State private var deleteTargetVoice: VoiceProfile?
    @State private var addClipsTargetVoice: VoiceProfile?
    @State private var editClipTarget: VoiceClip?
    @State private var deleteClipTarget: VoiceClip?

    @State private var clipSearchText = ""
    @State private var selectedTagFilter: String?
    @State private var matchQueryText = ""
    @State private var matchTagFilter = ""
    @State private var detailDropTargeted = false

    private var selectedVoice: VoiceProfile? {
        if let id = viewModel.selectedVoiceId,
           let found = viewModel.voices.first(where: { $0.voiceId == id })
        {
            return found
        }
        return viewModel.voices.first
    }

    private var filteredClips: [VoiceClip] {
        let q = clipSearchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return viewModel.selectedVoiceClips.filter { clip in
            if let tag = selectedTagFilter, !clip.tags.contains(tag) {
                return false
            }
            if q.isEmpty { return true }
            let hay = [
                clip.clipId,
                clip.referenceText ?? "",
                clip.matchText ?? "",
                clip.source ?? "",
                clip.style ?? "",
                clip.tags.joined(separator: " "),
            ]
            .joined(separator: " ")
            .lowercased()
            return hay.contains(q)
        }
    }

    var body: some View {
        Group {
            if viewModel.voices.isEmpty {
                ScrollView {
                    EmptyStateCard(
                        systemImage: "waveform.and.mic",
                        title: "暂无参考音色",
                        subtitle: "新建音色并添加多条 3–15 秒清晰人声（或导入 index.json 参考库），合成时系统会自动匹配内容最相近的参考音频。",
                        actionTitle: viewModel.connected ? "新建音色" : nil,
                        action: viewModel.connected ? { showAddVoiceSheet = true } : nil
                    )
                    .padding(AcpmTheme.Spacing.xl)
                }
            } else {
                HSplitView {
                    voiceListPane
                        .frame(minWidth: 250, idealWidth: 290, maxWidth: 340)

                    voiceDetailPane
                        .frame(minWidth: 460, maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        }
        .toolbar {
            ToolbarItem(placement: .automatic) {
                Button {
                    showAddVoiceSheet = true
                } label: {
                    Label("新建音色", systemImage: "plus")
                }
                .disabled(!viewModel.connected)
                .help("创建音色并上传一条或多条参考音频")
            }
        }
        .sheet(isPresented: $showAddVoiceSheet) {
            AddVoiceSheet(viewModel: viewModel)
        }
        .sheet(item: $editVoiceTarget) { voice in
            EditVoiceSheet(viewModel: viewModel, voice: voice)
        }
        .sheet(item: $addClipsTargetVoice) { voice in
            AddVoiceClipsSheet(viewModel: viewModel, voice: voice)
        }
        .sheet(item: $editClipTarget) { clip in
            if let voice = selectedVoice {
                EditVoiceClipSheet(viewModel: viewModel, voiceId: voice.voiceId, clip: clip)
            }
        }
        .confirmationDialog(
            "删除参考音色？",
            isPresented: Binding(
                get: { deleteTargetVoice != nil },
                set: { if !$0 { deleteTargetVoice = nil } }
            ),
            presenting: deleteTargetVoice
        ) { target in
            Button("删除音色", role: .destructive) {
                Task { await viewModel.deleteVoice(target.voiceId) }
            }
            Button("取消", role: .cancel) {}
        } message: { target in
            Text("将删除「\(target.name)」(\(target.voiceId)) 及其全部 \(target.clipCount) 条本地音频片段，此操作不可撤销。")
        }
        .confirmationDialog(
            "删除参考片段？",
            isPresented: Binding(
                get: { deleteClipTarget != nil },
                set: { if !$0 { deleteClipTarget = nil } }
            ),
            presenting: deleteClipTarget
        ) { clip in
            Button("删除片段", role: .destructive) {
                if let voiceId = selectedVoice?.voiceId {
                    Task { await viewModel.deleteVoiceClip(voiceId: voiceId, clipId: clip.clipId) }
                }
            }
            Button("取消", role: .cancel) {}
        } message: { clip in
            Text("将永久删除片段 \(clip.clipId) 的音频文件与元数据。")
        }
        .onAppear {
            if let v = selectedVoice, viewModel.selectedVoiceClips.isEmpty {
                Task { await viewModel.selectVoice(v.voiceId) }
            }
        }
    }

    // MARK: - Left Voice List Pane

    private var voiceListPane: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: AcpmTheme.Spacing.s) {
                ForEach(viewModel.voices) { voice in
                    let isSelected = selectedVoice?.voiceId == voice.voiceId
                    Button {
                        selectedTagFilter = nil
                        clipSearchText = ""
                        Task { await viewModel.selectVoice(voice.voiceId) }
                    } label: {
                        GlassCard(
                            padding: AcpmTheme.Spacing.m,
                            tint: isSelected ? AcpmTheme.brandIndigo : nil
                        ) {
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    Text(voice.name)
                                        .font(.headline)
                                        .foregroundStyle(.primary)
                                        .lineLimit(1)
                                    Spacer()
                                    StatusPill(
                                        label: "\(voice.clipCount) 条",
                                        color: voice.clipCount > 0 ? AcpmTheme.brandIndigo : .orange
                                    )
                                }

                                HStack(spacing: AcpmTheme.Spacing.s) {
                                    Text(verbatim: voice.voiceId)
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                    if let lang = voice.language {
                                        Text(lang.uppercased())
                                            .font(.caption2.monospaced())
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    Text(formatDurationSeconds(voice.totalDurationMs))
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.secondary)
                                }

                                if !voice.tags.isEmpty {
                                    Text(voice.tags.prefix(4).joined(separator: " · "))
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                            }
                        }
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(AcpmTheme.Spacing.m)
        }
        .background(Color.primary.opacity(0.015))
    }

    // MARK: - Right Detail Pane

    @ViewBuilder
    private var voiceDetailPane: some View {
        if let voice = selectedVoice {
            ScrollView {
                VStack(alignment: .leading, spacing: AcpmTheme.Spacing.l) {
                    voiceHeaderCard(voice)
                    matchPreviewCard(voice)
                    clipsSectionCard(voice)
                }
                .padding(AcpmTheme.Spacing.xl)
                .frame(maxWidth: .infinity, alignment: .topLeading)
            }
            .overlay {
                if detailDropTargeted {
                    RoundedRectangle(cornerRadius: AcpmTheme.cardCornerRadius)
                        .strokeBorder(AcpmTheme.brandCyan, style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                        .background(AcpmTheme.brandCyan.opacity(0.08))
                        .padding(AcpmTheme.Spacing.m)
                }
            }
            .dropDestination(for: URL.self) { items, _ in
                let paths = items.filter(\.isFileURL).map(\.path)
                guard !paths.isEmpty else { return false }
                Task {
                    await viewModel.addVoiceClips(voiceId: voice.voiceId, filePaths: paths)
                }
                return true
            } isTargeted: { detailDropTargeted = $0 }
        } else {
            ContentUnavailableView(
                "选择一个音色",
                systemImage: "waveform.and.mic",
                description: Text("从左侧选择音色查看与管理全部参考片段")
            )
        }
    }

    private func voiceHeaderCard(_ voice: VoiceProfile) -> some View {
        GlassCard {
            VStack(alignment: .leading, spacing: AcpmTheme.Spacing.m) {
                HStack(alignment: .top, spacing: AcpmTheme.Spacing.m) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: AcpmTheme.Spacing.s) {
                            Text(voice.name)
                                .font(.title2.bold())
                            Text(verbatim: voice.voiceId)
                                .font(.caption.monospaced())
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.primary.opacity(0.07), in: Capsule())
                            if let lang = voice.language {
                                StatusPill(label: lang.uppercased(), color: .teal)
                            }
                        }

                        HStack(spacing: AcpmTheme.Spacing.m) {
                            Text("\(voice.clipCount) 条参考片段")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Text("总时长 \(formatDurationSeconds(voice.totalDurationMs))")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                            if let defId = voice.defaultClipId {
                                Text("默认 \(defId)")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                        }

                        if let notes = voice.notes, !notes.isEmpty {
                            Text("备注：\(notes)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }

                    Spacer()

                    HStack(spacing: AcpmTheme.Spacing.s) {
                        Button("批量添加音频…") {
                            addClipsTargetVoice = voice
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(!viewModel.connected)

                        Button("导入 index.json…") {
                            pickIndexJSONAndImport(voiceId: voice.voiceId)
                        }
                        .buttonStyle(.bordered)
                        .disabled(!viewModel.connected)

                        Button("用于演练台") {
                            viewModel.playgroundSelectedVoiceId = voice.voiceId
                            viewModel.selectedTab = .playground
                        }
                        .buttonStyle(.bordered)

                        Menu {
                            Button("编辑音色信息…") {
                                editVoiceTarget = voice
                            }
                            Button("复制 voice_id") {
                                viewModel.copyToPasteboard(voice.voiceId, notice: "已复制 voice_id")
                            }
                            Button("刷新片段列表") {
                                Task { await viewModel.loadVoiceClips(voice.voiceId) }
                            }
                            Divider()
                            Button("删除音色…", role: .destructive) {
                                deleteTargetVoice = voice
                            }
                        } label: {
                            Image(systemName: "ellipsis.circle")
                        }
                        .menuStyle(.borderlessButton)
                        .fixedSize()
                    }
                    .controlSize(.small)
                }

                if !voice.tags.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(voice.tags, id: \.self) { tag in
                                Button {
                                    selectedTagFilter = (selectedTagFilter == tag) ? nil : tag
                                } label: {
                                    Text("#\(tag)")
                                        .font(.caption2.weight(.medium))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 3)
                                        .background(
                                            selectedTagFilter == tag
                                                ? AcpmTheme.brandIndigo.opacity(0.20)
                                                : Color.primary.opacity(0.06),
                                            in: Capsule()
                                        )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
            }
        }
    }

    private func matchPreviewCard(_ voice: VoiceProfile) -> some View {
        GlassCard(tint: .teal) {
            VStack(alignment: .leading, spacing: AcpmTheme.Spacing.s) {
                HStack {
                    Label("试匹配预览（验证合成时自动挑选的参考音频）", systemImage: "sparkle.magnifyingglass")
                        .font(.headline)
                    Spacer()
                    if let res = viewModel.voiceMatchResult, res.voiceId == voice.voiceId {
                        StatusPill(
                            label: res.fallbackUsed ? "触发兜底回退" : "命中 Top-\(res.candidates.count)",
                            color: res.fallbackUsed ? .orange : .green
                        )
                    }
                }

                HStack(spacing: AcpmTheme.Spacing.s) {
                    TextField("输入任意待合成台词，测试自动匹配效果…", text: $matchQueryText)
                        .textFieldStyle(.roundedBorder)
                    TextField("标签过滤（可选，逗号分隔）", text: $matchTagFilter)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 180)
                    Button {
                        let tags = matchTagFilter
                            .split(whereSeparator: { $0 == "," || $0 == "，" })
                            .map { $0.trimmingCharacters(in: .whitespaces) }
                            .filter { !$0.isEmpty }
                        Task {
                            await viewModel.previewVoiceMatch(
                                voiceId: voice.voiceId,
                                text: matchQueryText,
                                tags: tags
                            )
                        }
                    } label: {
                        if viewModel.voiceMatchLoading {
                            ProgressView().controlSize(.small)
                        } else {
                            Label("测试匹配", systemImage: "play.text.rectangle")
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(
                        !viewModel.connected
                            || viewModel.voiceMatchLoading
                            || voice.clipCount == 0
                            || matchQueryText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    )
                }

                if let res = viewModel.voiceMatchResult, res.voiceId == voice.voiceId, !res.candidates.isEmpty {
                    Divider()
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(Array(res.candidates.enumerated()), id: \.element.clipId) { idx, cand in
                            let playKey = "clip:\(cand.clipId)"
                            let isPlaying = viewModel.audioPreviewer.playingVoiceId == playKey
                            HStack(spacing: AcpmTheme.Spacing.s) {
                                Text("#\(idx + 1)")
                                    .font(.caption.monospacedDigit().bold())
                                    .foregroundStyle(.secondary)
                                    .frame(width: 24, alignment: .leading)
                                Text(verbatim: cand.clipId)
                                    .font(.caption2.monospaced())
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Color.primary.opacity(0.06), in: Capsule())
                                StatusPill(
                                    label: String(format: "%.3f", cand.score),
                                    color: idx == 0 ? .green : .teal
                                )
                                Text(cand.matchText ?? cand.referenceText ?? "（无文本）")
                                    .font(.caption)
                                    .lineLimit(1)
                                Spacer()
                                Button(isPlaying ? "停止" : "试听") {
                                    Task {
                                        await viewModel.togglePlayVoiceClipSample(
                                            voiceId: voice.voiceId,
                                            clipId: cand.clipId
                                        )
                                    }
                                }
                                .controlSize(.mini)
                                .buttonStyle(.bordered)
                            }
                        }
                    }
                }
            }
        }
    }

    private func clipsSectionCard(_ voice: VoiceProfile) -> some View {
        let clips = filteredClips
        return GlassCard {
            VStack(alignment: .leading, spacing: AcpmTheme.Spacing.m) {
                HStack(spacing: AcpmTheme.Spacing.m) {
                    Label("参考片段列表 (\(clips.count)/\(viewModel.selectedVoiceClips.count))", systemImage: "list.bullet.rectangle")
                        .font(.headline)
                    if viewModel.voiceDetailLoading {
                        ProgressView().controlSize(.small)
                    }
                    Spacer()
                    if selectedTagFilter != nil {
                        Button("清除标签过滤") {
                            selectedTagFilter = nil
                        }
                        .font(.caption)
                        .buttonStyle(.link)
                    }
                    TextField("搜索台词、标签、来源或 clip_id…", text: $clipSearchText)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 260)
                }

                if viewModel.selectedVoiceClips.isEmpty && !viewModel.voiceDetailLoading {
                    EmptyStateCard(
                        systemImage: "tray",
                        title: "该音色暂无参考片段",
                        subtitle: "拖入 WAV / M4A / MP3 音频到此面板，或点击上方「批量添加音频…」「导入 index.json…」。"
                    )
                } else if clips.isEmpty {
                    Text("没有匹配当前筛选条件的片段。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.vertical, AcpmTheme.Spacing.m)
                } else {
                    LazyVStack(alignment: .leading, spacing: AcpmTheme.Spacing.s) {
                        ForEach(clips) { clip in
                            clipRowView(voice: voice, clip: clip)
                        }
                    }
                }
            }
        }
    }

    private func clipRowView(voice: VoiceProfile, clip: VoiceClip) -> some View {
        let playKey = "clip:\(clip.clipId)"
        let isPlaying = viewModel.audioPreviewer.playingVoiceId == playKey
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: AcpmTheme.Spacing.s) {
                Button {
                    Task {
                        await viewModel.togglePlayVoiceClipSample(
                            voiceId: voice.voiceId,
                            clipId: clip.clipId
                        )
                    }
                } label: {
                    Image(systemName: isPlaying ? "stop.circle.fill" : "play.circle.fill")
                        .font(.title3)
                        .foregroundStyle(isPlaying ? .purple : AcpmTheme.brandIndigo)
                }
                .buttonStyle(.plain)

                Text(verbatim: clip.clipId)
                    .font(.caption2.monospaced())
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.primary.opacity(0.06), in: Capsule())

                if clip.isDefault {
                    StatusPill(label: "默认", color: .indigo)
                }
                if !clip.enabled {
                    StatusPill(label: "已停用", color: .orange)
                }
                Text("\(clip.durationMs) ms")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)

                if let q = clip.qualityScore {
                    Text(String(format: "质量 %.2f", q))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                if let style = clip.style, !style.isEmpty {
                    Text(style)
                        .font(.caption2)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1)
                        .background(Color.teal.opacity(0.12), in: Capsule())
                }
                ForEach(clip.tags, id: \.self) { tag in
                    Text("#\(tag)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                if let src = clip.source, !src.isEmpty {
                    Text("· \(src)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }

                Spacer()

                HStack(spacing: 6) {
                    if !clip.isDefault {
                        Button("设为默认") {
                            Task {
                                _ = await viewModel.updateVoiceClip(
                                    voiceId: voice.voiceId,
                                    clipId: clip.clipId,
                                    setDefault: true
                                )
                            }
                        }
                        .buttonStyle(.bordered)
                    }

                    Button("编辑") {
                        editClipTarget = clip
                    }
                    .buttonStyle(.bordered)

                    Menu {
                        Button(clip.enabled ? "停用该片段" : "启用该片段") {
                            Task {
                                _ = await viewModel.updateVoiceClip(
                                    voiceId: voice.voiceId,
                                    clipId: clip.clipId,
                                    enabled: !clip.enabled
                                )
                            }
                        }
                        Button("复制 clip_id") {
                            viewModel.copyToPasteboard(clip.clipId, notice: "已复制 clip_id")
                        }
                        Divider()
                        Button("删除片段…", role: .destructive) {
                            deleteClipTarget = clip
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }
                .controlSize(.mini)
            }

            if let refText = clip.referenceText, !refText.isEmpty {
                Text(refText)
                    .font(.caption)
                    .foregroundStyle(clip.enabled ? .primary : .secondary)
                    .textSelection(.enabled)
            } else {
                Text("（未填写参考文本，仅用于兜底或手动指定 clip_id）")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            if let matchText = clip.matchText, !matchText.isEmpty, matchText != clip.referenceText {
                Text("匹配文本：\(matchText)")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(AcpmTheme.Spacing.s)
        .background(
            Color.primary.opacity(clip.isDefault ? 0.045 : 0.025),
            in: RoundedRectangle(cornerRadius: AcpmTheme.innerCornerRadius)
        )
    }

    private func pickIndexJSONAndImport(voiceId: String) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.json, .folder]
        panel.message = "选择 acpm_ref_lib/index.json 或包含音频的目录"
        if panel.runModal() == .OK, let url = panel.url {
            var isDir: ObjCBool = false
            FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir)
            Task {
                if isDir.boolValue {
                    _ = await viewModel.importVoiceClips(voiceId: voiceId, dirPath: url.path)
                } else {
                    _ = await viewModel.importVoiceClips(voiceId: voiceId, indexPath: url.path)
                }
            }
        }
    }

    private func formatDurationSeconds(_ ms: Int64) -> String {
        let secs = Double(ms) / 1000.0
        if secs >= 60 {
            let mins = Int(secs) / 60
            let rem = Int(secs) % 60
            return "\(mins)m \(rem)s"
        }
        return String(format: "%.1fs", secs)
    }
}

// MARK: - Sheets

private struct AddVoiceSheet: View {
    @Bindable var viewModel: RuntimeViewModel
    @Environment(\.dismiss) private var dismiss

    @State private var name = ""
    @State private var filePaths: [String] = []
    @State private var referenceText = ""
    @State private var language = "zh"
    @State private var notes = ""
    @State private var tagsText = ""
    @State private var trimSilence = false
    @State private var autoTranscribe = false
    @State private var submitting = false
    @State private var dropTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: AcpmTheme.Spacing.m) {
            Text("新建参考音色")
                .font(.title3.bold())

            TextField("音色名称（必填，如「阳光播客男」）", text: $name)
                .textFieldStyle(.roundedBorder)

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(filePaths.isEmpty ? "可选：先添加一条或多条人声样本（也可创建空音色后导入）" : "已选 \(filePaths.count) 个音频文件")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if !filePaths.isEmpty {
                        Button("清空") { filePaths.removeAll() }
                            .font(.caption)
                            .buttonStyle(.link)
                    }
                    Button("选择音频…") {
                        let panel = NSOpenPanel()
                        panel.canChooseFiles = true
                        panel.canChooseDirectories = false
                        panel.allowsMultipleSelection = true
                        panel.allowedContentTypes = [.audio, .wav, .mp3, .mpeg4Audio]
                        if panel.runModal() == .OK {
                            filePaths = panel.urls.map(\.path)
                            if name.isEmpty, let first = panel.urls.first {
                                name = first.deletingPathExtension().lastPathComponent
                            }
                        }
                    }
                }
                if !filePaths.isEmpty {
                    Text(filePaths.map { URL(fileURLWithPath: $0).lastPathComponent }.joined(separator: ", "))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
            }
            .padding(AcpmTheme.Spacing.s)
            .background(
                dropTargeted ? AcpmTheme.brandCyan.opacity(0.14) : Color.primary.opacity(0.03),
                in: RoundedRectangle(cornerRadius: AcpmTheme.innerCornerRadius)
            )
            .overlay(
                RoundedRectangle(cornerRadius: AcpmTheme.innerCornerRadius)
                    .strokeBorder(
                        dropTargeted ? AcpmTheme.brandCyan : Color.primary.opacity(0.10),
                        style: StrokeStyle(lineWidth: 1, dash: [4, 3])
                    )
            )
            .dropDestination(for: URL.self) { items, _ in
                let paths = items.filter(\.isFileURL).map(\.path)
                guard !paths.isEmpty else { return false }
                filePaths.append(contentsOf: paths)
                if name.isEmpty, let first = items.first {
                    name = first.deletingPathExtension().lastPathComponent
                }
                return true
            } isTargeted: { dropTargeted = $0 }

            if filePaths.count <= 1 {
                TextField("参考文本（单条时可填写台词，或勾选下方自动识别）", text: $referenceText)
                    .textFieldStyle(.roundedBorder)
            }

            HStack {
                TextField("语言 (如 zh / en)", text: $language)
                    .textFieldStyle(.roundedBorder)
                TextField("标签（逗号分隔，可选）", text: $tagsText)
                    .textFieldStyle(.roundedBorder)
            }
            TextField("备注（可选）", text: $notes)
                .textFieldStyle(.roundedBorder)

            HStack(spacing: AcpmTheme.Spacing.l) {
                Toggle("静音裁边 (-45 dBFS)", isOn: $trimSilence)
                Toggle("自动 ASR 补全文本", isOn: $autoTranscribe)
            }
            .controlSize(.small)

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                Button(submitting ? "正在创建…" : "保存创建") {
                    submitting = true
                    let tags = tagsText
                        .split(whereSeparator: { $0 == "," || $0 == "，" })
                        .map { $0.trimmingCharacters(in: .whitespaces) }
                        .filter { !$0.isEmpty }
                    Task {
                        let ok = await viewModel.createVoice(
                            name: name,
                            filePaths: filePaths,
                            referenceText: referenceText,
                            language: language,
                            notes: notes,
                            tags: tags,
                            trimSilence: trimSilence,
                            autoTranscribe: autoTranscribe
                        )
                        submitting = false
                        if ok { dismiss() }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(submitting || name.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(AcpmTheme.Spacing.xl)
        .frame(width: 520)
    }
}

private struct AddVoiceClipsSheet: View {
    @Bindable var viewModel: RuntimeViewModel
    let voice: VoiceProfile
    @Environment(\.dismiss) private var dismiss

    @State private var filePaths: [String] = []
    @State private var referenceText = ""
    @State private var tagsText = ""
    @State private var style = ""
    @State private var trimSilence = false
    @State private var autoTranscribe = false
    @State private var submitting = false

    var body: some View {
        VStack(alignment: .leading, spacing: AcpmTheme.Spacing.m) {
            Text("向「\(voice.name)」批量添加参考片段")
                .font(.title3.bold())

            HStack {
                Text(filePaths.isEmpty ? "请选择一个或多个 WAV / M4A / MP3 文件" : "已选择 \(filePaths.count) 个文件")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button("选择文件…") {
                    let panel = NSOpenPanel()
                    panel.canChooseFiles = true
                    panel.canChooseDirectories = false
                    panel.allowsMultipleSelection = true
                    panel.allowedContentTypes = [.audio, .wav, .mp3, .mpeg4Audio]
                    if panel.runModal() == .OK {
                        filePaths = panel.urls.map(\.path)
                    }
                }
            }

            if filePaths.count == 1 {
                TextField("参考文本（可选）", text: $referenceText)
                    .textFieldStyle(.roundedBorder)
            }

            HStack {
                TextField("标签（逗号分隔，可选）", text: $tagsText)
                    .textFieldStyle(.roundedBorder)
                TextField("风格标签 (如 calm / tense)", text: $style)
                    .textFieldStyle(.roundedBorder)
            }

            HStack(spacing: AcpmTheme.Spacing.l) {
                Toggle("静音裁边 (-45 dBFS)", isOn: $trimSilence)
                Toggle("缺失文本时自动 ASR 补全", isOn: $autoTranscribe)
            }
            .controlSize(.small)

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                Button(submitting ? "正在上传入库…" : "开始添加") {
                    submitting = true
                    let tags = tagsText
                        .split(whereSeparator: { $0 == "," || $0 == "，" })
                        .map { $0.trimmingCharacters(in: .whitespaces) }
                        .filter { !$0.isEmpty }
                    Task {
                        let ok = await viewModel.addVoiceClips(
                            voiceId: voice.voiceId,
                            filePaths: filePaths,
                            referenceText: referenceText,
                            tags: tags,
                            style: style,
                            trimSilence: trimSilence,
                            autoTranscribe: autoTranscribe
                        )
                        submitting = false
                        if ok { dismiss() }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(submitting || filePaths.isEmpty)
            }
        }
        .padding(AcpmTheme.Spacing.xl)
        .frame(width: 500)
    }
}

private struct EditVoiceSheet: View {
    @Bindable var viewModel: RuntimeViewModel
    let voice: VoiceProfile
    @Environment(\.dismiss) private var dismiss

    @State private var name: String
    @State private var language: String
    @State private var notes: String
    @State private var saving = false

    init(viewModel: RuntimeViewModel, voice: VoiceProfile) {
        self.viewModel = viewModel
        self.voice = voice
        _name = State(initialValue: voice.name)
        _language = State(initialValue: voice.language ?? "")
        _notes = State(initialValue: voice.notes ?? "")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: AcpmTheme.Spacing.m) {
            Text("编辑音色信息")
                .font(.title3.bold())
            TextField("音色名称", text: $name)
                .textFieldStyle(.roundedBorder)
            TextField("语言 (zh / en)", text: $language)
                .textFieldStyle(.roundedBorder)
            TextField("备注", text: $notes)
                .textFieldStyle(.roundedBorder)

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                Button(saving ? "保存中…" : "保存") {
                    saving = true
                    Task {
                        let ok = await viewModel.updateVoice(
                            voice.voiceId,
                            name: name,
                            language: language,
                            notes: notes
                        )
                        saving = false
                        if ok { dismiss() }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(saving || name.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(AcpmTheme.Spacing.xl)
        .frame(width: 440)
    }
}

private struct EditVoiceClipSheet: View {
    @Bindable var viewModel: RuntimeViewModel
    let voiceId: String
    let clip: VoiceClip
    @Environment(\.dismiss) private var dismiss

    @State private var referenceText: String
    @State private var matchText: String
    @State private var tagsText: String
    @State private var style: String
    @State private var notes: String
    @State private var enabled: Bool
    @State private var setDefault: Bool
    @State private var saving = false

    init(viewModel: RuntimeViewModel, voiceId: String, clip: VoiceClip) {
        self.viewModel = viewModel
        self.voiceId = voiceId
        self.clip = clip
        _referenceText = State(initialValue: clip.referenceText ?? "")
        _matchText = State(initialValue: clip.matchText ?? "")
        _tagsText = State(initialValue: clip.tags.joined(separator: ", "))
        _style = State(initialValue: clip.style ?? "")
        _notes = State(initialValue: clip.notes ?? "")
        _enabled = State(initialValue: clip.enabled)
        _setDefault = State(initialValue: clip.isDefault)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: AcpmTheme.Spacing.m) {
            Text("编辑片段 \(clip.clipId)")
                .font(.title3.bold())

            VStack(alignment: .leading, spacing: 4) {
                Text("参考文本 (TTS Prompt)")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                TextEditor(text: $referenceText)
                    .font(.body)
                    .frame(height: 76)
                    .padding(4)
                    .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: AcpmTheme.innerCornerRadius))
            }

            TextField("匹配文本（可选，留空时直接复用参考文本）", text: $matchText)
                .textFieldStyle(.roundedBorder)
            HStack {
                TextField("标签（逗号分隔）", text: $tagsText)
                    .textFieldStyle(.roundedBorder)
                TextField("风格 (style)", text: $style)
                    .textFieldStyle(.roundedBorder)
            }
            TextField("备注", text: $notes)
                .textFieldStyle(.roundedBorder)

            HStack(spacing: AcpmTheme.Spacing.l) {
                Toggle("参与匹配", isOn: $enabled)
                Toggle("设为默认兜底片段", isOn: $setDefault)
            }
            .controlSize(.small)

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                Button(saving ? "保存中…" : "保存") {
                    saving = true
                    let tags = tagsText
                        .split(whereSeparator: { $0 == "," || $0 == "，" })
                        .map { $0.trimmingCharacters(in: .whitespaces) }
                        .filter { !$0.isEmpty }
                    Task {
                        let ok = await viewModel.updateVoiceClip(
                            voiceId: voiceId,
                            clipId: clip.clipId,
                            referenceText: referenceText,
                            matchText: matchText,
                            tags: tags,
                            style: style,
                            notes: notes,
                            enabled: enabled,
                            setDefault: setDefault ? true : nil
                        )
                        saving = false
                        if ok { dismiss() }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(saving)
            }
        }
        .padding(AcpmTheme.Spacing.xl)
        .frame(width: 500)
    }
}
