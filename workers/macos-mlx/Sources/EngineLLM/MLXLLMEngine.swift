import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Tokenizers
import WorkerCore

private struct TransformersTokenizerBridge: MLXLMCommon.Tokenizer {
    private let upstream: any Tokenizers.Tokenizer

    init(_ upstream: any Tokenizers.Tokenizer) {
        self.upstream = upstream
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: additionalContext
            )
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

private struct TransformersTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await Tokenizers.AutoTokenizer.from(modelFolder: directory)
        return TransformersTokenizerBridge(upstream)
    }
}

final class PrefixCacheEntry {
    let key: String
    let enableThinking: Bool
    let prefixTokens: [Int]
    let cache: [KVCache]
    let mtpContinuation: MTPDrafterContinuation?
    let estimatedBytes: Int

    init(
        key: String,
        enableThinking: Bool,
        prefixTokens: [Int],
        cache: [KVCache],
        mtpContinuation: MTPDrafterContinuation? = nil,
        estimatedBytes: Int = 0
    ) {
        self.key = key
        self.enableThinking = enableThinking
        self.prefixTokens = prefixTokens
        self.cache = cache
        self.mtpContinuation = mtpContinuation
        self.estimatedBytes = max(0, estimatedBytes)
    }
}

private struct SendableDrafterBox: @unchecked Sendable {
    let model: any MTPDrafterModel
}

/// Thread-safe only when accessed inside `ModelContainer.perform` (which serializes context access).
final class PrefixCacheBox: @unchecked Sendable {
    private let maxSlots: Int
    private let maxTotalBytes: Int
    private var entries: [String: PrefixCacheEntry] = [:]
    private var lruOrder: [String] = []
    private var totalBytes: Int = 0

    init(maxSlots: Int, maxTotalBytes: Int = 512 * 1024 * 1024) {
        self.maxSlots = max(1, maxSlots)
        self.maxTotalBytes = max(1, maxTotalBytes)
    }

    var count: Int { entries.count }
    var currentTotalBytes: Int { totalBytes }

    func get(_ key: String) -> PrefixCacheEntry? {
        guard let entry = entries[key] else { return nil }
        lruOrder.removeAll { $0 == key }
        lruOrder.append(key)
        return entry
    }

    @discardableResult
    func put(_ entry: PrefixCacheEntry) -> Bool {
        guard entry.estimatedBytes <= maxTotalBytes else {
            return false
        }
        if let existing = entries.removeValue(forKey: entry.key) {
            totalBytes = max(0, totalBytes - existing.estimatedBytes)
            lruOrder.removeAll { $0 == entry.key }
        }
        while !lruOrder.isEmpty,
              entries.count >= maxSlots || (totalBytes + entry.estimatedBytes) > maxTotalBytes
        {
            let evicted = lruOrder.removeFirst()
            if let removed = entries.removeValue(forKey: evicted) {
                totalBytes = max(0, totalBytes - removed.estimatedBytes)
            }
        }
        entries[entry.key] = entry
        totalBytes += entry.estimatedBytes
        lruOrder.append(entry.key)
        return true
    }

    func clear() {
        entries.removeAll()
        lruOrder.removeAll()
        totalBytes = 0
    }
}

/// MLX-Swift 4B CoT LLM engine (`Qwen3.5`, `Qwen3`, etc.) with `ModelContainer`,
/// LRU prefix `KVCache` + `MambaCache` snapshots, and raw `<think>...</think>` output.
public actor MLXLLMEngine: LLMEngine {
    public nonisolated let modelId: String
    private var container: ModelContainer?
    private var loadedDirectory: URL?
    private var mtpDrafterBox: SendableDrafterBox?
    private var mtpDrafterDirectory: URL?
    private var mtpLoadError: String?
    private var mtpBlockSize: Int = 2
    private let prefixCacheBox: PrefixCacheBox
    private let maxCacheSlots: Int
    private let maxCacheBytes: Int

    public init(
        modelId: String,
        maxCacheSlots: Int = 4,
        maxCacheBytes: Int = 512 * 1024 * 1024
    ) {
        self.modelId = modelId
        self.maxCacheSlots = max(1, maxCacheSlots)
        self.maxCacheBytes = max(1, maxCacheBytes)
        self.prefixCacheBox = PrefixCacheBox(
            maxSlots: self.maxCacheSlots,
            maxTotalBytes: self.maxCacheBytes
        )
    }

    private static func estimateCacheBytes(
        cache: [KVCache],
        continuation: MTPDrafterContinuation?
    ) -> Int {
        var arrays: [MLXArray] = []
        for entry in cache {
            if let base = entry as? BaseKVCache {
                arrays.append(contentsOf: base.innerState())
            } else {
                arrays.append(contentsOf: entry.state)
            }
        }
        if let continuation {
            for entry in continuation.state.cache {
                if let base = entry as? BaseKVCache {
                    arrays.append(contentsOf: base.innerState())
                } else {
                    arrays.append(contentsOf: entry.state)
                }
            }
            arrays.append(continuation.targetBoundaryHidden)
            if let seedHidden = continuation.state.seedHidden {
                arrays.append(seedHidden)
            }
            if let seedToken = continuation.state.seedToken {
                arrays.append(seedToken)
            }
        }
        guard !arrays.isEmpty else { return 0 }
        return Memory.bufferSize(arrays)
    }

    private static func internalCacheKey(_ cacheKey: String, enableThinking: Bool) -> String {
        "\(cacheKey)\u{0}\(enableThinking ? "1" : "0")"
    }

    private static func runPrefill(
        model: any LanguageModel,
        tokens: [Int],
        into cache: [KVCache],
        params: GenerateParameters,
        drafter: (any MTPDrafterModel)? = nil,
        baseContinuation: MTPDrafterContinuation? = nil
    ) throws -> MTPDrafterContinuation? {
        guard !tokens.isEmpty else { return baseContinuation?.copy() }

        if let chunked = drafter as? any ChunkedResumableMTPDrafterModel {
            return try prefillResumableMTPPrefix(
                target: model,
                drafter: chunked,
                tokens: MLXArray(tokens),
                cache: cache,
                baseContinuation: baseContinuation,
                parameters: params
            )
        }

        let prefixInput = LMInput(tokens: MLXArray(tokens))
        let prep = try model.prepare(
            prefixInput,
            cache: cache,
            state: nil,
            prefill: params.prefill
        )
        if case .tokens(let remaining) = prep {
            _ = withPreparedCache(cache, lengths: remaining.sequenceLengths) {
                model.nextTokenLogits(
                    remaining[text: .newAxis],
                    cache: cache,
                    state: nil
                )
            }
        }
        eval(cache)
        Stream.defaultStream.synchronize()
        return nil
    }

    public func load(from directory: URL) async throws -> Double {
        try await load(from: directory, mtpDrafterDirectory: nil, mtpBlockSize: 2)
    }

    public func load(
        from directory: URL,
        mtpDrafterDirectory: URL?,
        mtpBlockSize: Int = 2
    ) async throws -> Double {
        if GPU.metallib == nil, let metallibURL = MetallibLocator.resolveMetallibURL() {
            GPU.metallib = metallibURL
        }

        let start = DispatchTime.now().uptimeNanoseconds
        let loaded = try await LLMModelFactory.shared.loadContainer(
            from: directory,
            using: TransformersTokenizerLoader()
        )
        self.container = loaded
        self.loadedDirectory = directory
        self.mtpDrafterBox = nil
        self.mtpDrafterDirectory = nil
        self.mtpLoadError = nil
        self.mtpBlockSize = max(2, mtpBlockSize)
        self.prefixCacheBox.clear()

        let fm = FileManager.default
        if let resolvedDrafterURL = mtpDrafterDirectory {
            if fm.fileExists(atPath: resolvedDrafterURL.appendingPathComponent("config.json").path) {
                do {
                    await Qwen35TextMTPRegistration.register()
                    let drafterCtx = try await MTPDrafterModelFactory.shared.load(
                        from: resolvedDrafterURL,
                        using: TransformersTokenizerLoader()
                    )
                    let box = SendableDrafterBox(model: drafterCtx.model)
                    try await loaded.perform { context in
                        try box.model.validateCompatibility(with: context.model)
                    }
                    self.mtpDrafterBox = box
                    self.mtpDrafterDirectory = resolvedDrafterURL
                    self.mtpLoadError = nil
                } catch {
                    let message = String(describing: error)
                    FileHandle.standardError.write(
                        Data("[MLXLLMEngine] MTP drafter disabled: \(message)\n".utf8)
                    )
                    self.mtpDrafterBox = nil
                    self.mtpDrafterDirectory = nil
                    self.mtpLoadError = message
                }
            } else {
                let message = "Missing config.json in MTP drafter directory \(resolvedDrafterURL.path)"
                FileHandle.standardError.write(
                    Data("[MLXLLMEngine] MTP drafter disabled: \(message)\n".utf8)
                )
                self.mtpLoadError = message
            }
        }

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000.0
        return elapsedMs
    }

    public func isMTPEnabled() -> Bool {
        mtpDrafterBox != nil
    }

    public func mtpStatus() -> (enabled: Bool, dir: String?, error: String?) {
        (mtpDrafterBox != nil, mtpDrafterDirectory?.path, mtpLoadError)
    }

    public func cachedPrefixCount() -> Int {
        prefixCacheBox.count
    }

    public func generate(_ request: LLMGenerationRequest) async throws -> LLMGenerationResult {
        try await generateStream(request) { _ in true }
    }

    public func generateStream(
        _ request: LLMGenerationRequest,
        onEvent: @Sendable (LLMStreamEvent) -> Bool
    ) async throws -> LLMGenerationResult {
        guard let container else {
            throw EngineSkeletonError.notWiredForPhase0("LLM engine not loaded")
        }

        let box = self.prefixCacheBox
        let activeDrafterBox = self.mtpDrafterBox
        let activeBlockSize = self.mtpBlockSize
        let startNs = DispatchTime.now().uptimeNanoseconds

        return try await container.perform { context in
            let messages = Self.buildMessages(
                systemPrompt: request.systemPrompt,
                userPrompt: request.prompt
            )
            let fullTokens: [Int]
            do {
                fullTokens = try context.tokenizer.applyChatTemplate(
                    messages: messages,
                    tools: nil,
                    additionalContext: ["enable_thinking": request.enableThinking]
                )
            } catch {
                let rawText = [request.systemPrompt, request.prompt]
                    .compactMap { $0 }
                    .joined(separator: "\n\n")
                fullTokens = context.tokenizer.encode(text: rawText)
            }

            let promptStartsThink = Self.detectPromptStartsInsideThink(
                fullTokens: fullTokens,
                tokenizer: context.tokenizer
            )

            let params = GenerateParameters(
                maxTokens: request.maxTokens,
                temperature: request.temperature,
                topP: request.temperature <= 0 ? 1.0 : 0.95
            )

            var workingCache: [KVCache]? = nil
            var workingContinuation: MTPDrafterContinuation? = nil
            var input = LMInput(tokens: MLXArray(fullTokens))
            var kvCacheHit = false

            if let cacheKey = request.promptCacheKey, !cacheKey.isEmpty {
                let scopedKey = Self.internalCacheKey(cacheKey, enableThinking: request.enableThinking)
                if let cached = box.get(scopedKey),
                   cached.enableThinking == request.enableThinking,
                   fullTokens.starts(with: cached.prefixTokens),
                   fullTokens.count > cached.prefixTokens.count
                {
                    workingCache = cached.cache.map { $0.copy() }
                    workingContinuation = cached.mtpContinuation?.copy()
                    let suffix = Array(fullTokens[cached.prefixTokens.count...])
                    input = LMInput(tokens: MLXArray(suffix))
                    kvCacheHit = true
                } else if let sysPrompt = request.systemPrompt,
                          !sysPrompt.isEmpty,
                          let prefixTokens = Self.resolveSystemPrefixTokens(
                              systemPrompt: sysPrompt,
                              enableThinking: request.enableThinking,
                              fullTokens: fullTokens,
                              tokenizer: context.tokenizer
                          )
                {
                    let prefixCache = try context.model.newCache(parameters: params)
                    let prefixContinuation = try Self.runPrefill(
                        model: context.model,
                        tokens: prefixTokens,
                        into: prefixCache,
                        params: params,
                        drafter: activeDrafterBox?.model
                    )

                    let estimatedBytes = Self.estimateCacheBytes(
                        cache: prefixCache,
                        continuation: prefixContinuation
                    )
                    let stored = box.put(
                        PrefixCacheEntry(
                            key: scopedKey,
                            enableThinking: request.enableThinking,
                            prefixTokens: prefixTokens,
                            cache: prefixCache,
                            mtpContinuation: prefixContinuation,
                            estimatedBytes: estimatedBytes
                        )
                    )
                    if !stored {
                        FileHandle.standardError.write(
                            Data(
                                "[EngineLLM] prefix cache entry '\(scopedKey)' (\(estimatedBytes) bytes) exceeds budget (\(self.maxCacheBytes) bytes); skipped storing\n"
                                    .utf8
                            )
                        )
                    }

                    workingCache = prefixCache.map { $0.copy() }
                    workingContinuation = prefixContinuation?.copy()
                    let suffix = Array(fullTokens[prefixTokens.count...])
                    input = LMInput(tokens: MLXArray(suffix))
                    kvCacheHit = false
                }
            }

            let stopTokenIds = Self.buildStopTokenIds(
                configuration: context.configuration,
                tokenizer: context.tokenizer
            )

            let shouldContinue = onEvent(
                .start(
                    promptTokens: fullTokens.count,
                    kvCacheHit: kvCacheHit,
                    promptStartsThink: promptStartsThink
                )
            )
            var mtpIterator: MTPSpeculativeTokenIterator? = nil
            var plainIterator: TokenIterator? = nil
            let canUseMTP = request.temperature <= 0 && (!kvCacheHit || workingContinuation != nil)
            if canUseMTP, let activeDrafter = activeDrafterBox?.model {
                mtpIterator = try MTPSpeculativeTokenIterator(
                    input: input,
                    mainModel: context.model,
                    drafter: activeDrafter,
                    mainCache: workingCache,
                    mtpContinuation: workingContinuation,
                    parameters: params,
                    blockSize: activeBlockSize
                )
            } else {
                plainIterator = try TokenIterator(
                    input: input,
                    model: context.model,
                    cache: workingCache,
                    parameters: params
                )
            }

            var generatedTokens: [Int] = []
            generatedTokens.reserveCapacity(min(request.maxTokens, 512))
            var firstTokenNs: UInt64?
            var emittedText = ""
            var cancelled = !shouldContinue

            while !cancelled {
                let nextToken: Int? = autoreleasepool {
                    if mtpIterator != nil {
                        return mtpIterator?.next()
                    }
                    return plainIterator?.next()
                }
                guard let token = nextToken else { break }
                if firstTokenNs == nil {
                    firstTokenNs = DispatchTime.now().uptimeNanoseconds
                }
                if stopTokenIds.contains(token) {
                    break
                }
                generatedTokens.append(token)

                let decoded = Self.stripSpecialTokens(
                    context.tokenizer.decode(tokenIds: generatedTokens, skipSpecialTokens: false)
                )
                if !decoded.hasSuffix("\u{FFFD}"),
                   decoded.hasPrefix(emittedText),
                   decoded.count > emittedText.count
                {
                    let chunk = String(decoded.dropFirst(emittedText.count))
                    emittedText = decoded
                    if !chunk.isEmpty && !onEvent(.delta(text: chunk)) {
                        cancelled = true
                        break
                    }
                }
            }

            mtpIterator?.finalizeSpeculativeGeneration()
            Stream.defaultStream.synchronize()
            let endNs = DispatchTime.now().uptimeNanoseconds
            let ttftNs = (firstTokenNs ?? endNs) - startNs
            let decodeNs = firstTokenNs.map { endNs - $0 } ?? 0
            let ttftMs = Double(ttftNs) / 1_000_000.0
            let decodeMs = Double(decodeNs) / 1_000_000.0

            var rawText = Self.stripSpecialTokens(
                context.tokenizer.decode(tokenIds: generatedTokens, skipSpecialTokens: false)
            )
            if !cancelled,
               rawText.hasPrefix(emittedText),
               rawText.count > emittedText.count
            {
                let tailChunk = String(rawText.dropFirst(emittedText.count))
                if !tailChunk.isEmpty {
                    _ = onEvent(.delta(text: tailChunk))
                }
            }

            if promptStartsThink {
                let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.hasPrefix("<think>") {
                    rawText = "<think>\n" + rawText
                }
            }

            let result = LLMGenerationResult(
                rawText: rawText,
                promptTokens: fullTokens.count,
                completionTokens: generatedTokens.count,
                kvCacheHit: kvCacheHit,
                prefillMs: ttftMs,
                decodeMs: decodeMs,
                ttftMs: ttftMs,
                promptStartsThink: promptStartsThink,
                speculativeProposedTokens: mtpIterator?.proposedDraftTokens,
                speculativeAcceptedTokens: mtpIterator?.acceptedDraftTokens,
                speculativePassthroughReason: mtpIterator?.passthroughReason
            )
            if !cancelled {
                _ = onEvent(.done(result: result))
            }
            return result
        }
    }

    public func prefillPrefix(
        systemPrompt: String?,
        userPrefix: String,
        promptCacheKey: String,
        baseCacheKey: String?,
        enableThinking: Bool
    ) async throws -> LLMPrefillResult {
        guard let container else {
            throw EngineSkeletonError.notWiredForPhase0("LLM engine not loaded")
        }
        let cleanKey = promptCacheKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanKey.isEmpty else {
            throw EngineSkeletonError.notWiredForPhase0("Missing promptCacheKey")
        }
        let box = self.prefixCacheBox
        let activeDrafterBox = self.mtpDrafterBox
        let startNs = DispatchTime.now().uptimeNanoseconds

        return try await container.perform { context in
            guard let prefixTokens = Self.resolveUserPrefixTokens(
                systemPrompt: systemPrompt,
                userPrefix: userPrefix,
                enableThinking: enableThinking,
                tokenizer: context.tokenizer
            ) else {
                return LLMPrefillResult(prefixTokens: 0, kvCacheHit: false, prefillMs: 0.0)
            }

            let scopedKey = Self.internalCacheKey(cleanKey, enableThinking: enableThinking)
            if let existing = box.get(scopedKey),
               existing.enableThinking == enableThinking,
               existing.prefixTokens == prefixTokens,
               activeDrafterBox == nil || existing.mtpContinuation != nil
            {
                let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1_000_000.0
                return LLMPrefillResult(
                    prefixTokens: prefixTokens.count,
                    kvCacheHit: true,
                    prefillMs: elapsedMs
                )
            }

            let params = GenerateParameters(maxTokens: 1, temperature: 0.0, topP: 1.0)
            var baseEntry: PrefixCacheEntry? = nil
            if let existing = box.get(scopedKey),
               existing.enableThinking == enableThinking,
               prefixTokens.starts(with: existing.prefixTokens),
               prefixTokens.count > existing.prefixTokens.count,
               activeDrafterBox == nil || existing.mtpContinuation != nil
            {
                baseEntry = existing
            } else if let baseKey = baseCacheKey?.trimmingCharacters(in: .whitespacesAndNewlines),
                      !baseKey.isEmpty
            {
                let scopedBase = Self.internalCacheKey(baseKey, enableThinking: enableThinking)
                if let candidate = box.get(scopedBase),
                   candidate.enableThinking == enableThinking,
                   prefixTokens.starts(with: candidate.prefixTokens),
                   prefixTokens.count > candidate.prefixTokens.count,
                   activeDrafterBox == nil || candidate.mtpContinuation != nil
                {
                    baseEntry = candidate
                }
            }

            let workingCache: [KVCache]
            let tokensToPrefill: [Int]
            let reusedBase: Bool
            if let base = baseEntry {
                workingCache = base.cache.map { $0.copy() }
                tokensToPrefill = Array(prefixTokens[base.prefixTokens.count...])
                reusedBase = true
            } else {
                workingCache = try context.model.newCache(parameters: params)
                tokensToPrefill = prefixTokens
                reusedBase = false
            }

            let newContinuation = try Self.runPrefill(
                model: context.model,
                tokens: tokensToPrefill,
                into: workingCache,
                params: params,
                drafter: activeDrafterBox?.model,
                baseContinuation: baseEntry?.mtpContinuation
            )
            let estimatedBytes = Self.estimateCacheBytes(
                cache: workingCache,
                continuation: newContinuation
            )
            let stored = box.put(
                PrefixCacheEntry(
                    key: scopedKey,
                    enableThinking: enableThinking,
                    prefixTokens: prefixTokens,
                    cache: workingCache,
                    mtpContinuation: newContinuation,
                    estimatedBytes: estimatedBytes
                )
            )
            if !stored {
                FileHandle.standardError.write(
                    Data(
                        "[EngineLLM] prefix cache entry '\(scopedKey)' (\(estimatedBytes) bytes) exceeds budget (\(self.maxCacheBytes) bytes); skipped storing\n"
                            .utf8
                    )
                )
            }
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1_000_000.0
            return LLMPrefillResult(
                prefixTokens: prefixTokens.count,
                kvCacheHit: reusedBase,
                prefillMs: elapsedMs,
                cacheStored: stored
            )
        }
    }

    public func trimCaches() async {
        if let container {
            let box = self.prefixCacheBox
            await container.perform { _ in
                box.clear()
                Memory.clearCache()
            }
        } else {
            prefixCacheBox.clear()
            Memory.clearCache()
        }
    }

    public func unload() async {
        prefixCacheBox.clear()
        mtpDrafterBox = nil
        mtpDrafterDirectory = nil
        mtpLoadError = nil
        container = nil
        loadedDirectory = nil
        Memory.clearCache()
    }

    private static func stripSpecialTokens(_ text: String) -> String {
        var cleaned = text
        for eosStr in ["<|im_end|>", "<|endoftext|>"] {
            cleaned = cleaned.replacingOccurrences(of: eosStr, with: "")
        }
        return cleaned
    }

    private static func buildMessages(systemPrompt: String?, userPrompt: String) -> [[String: any Sendable]] {
        var messages: [[String: any Sendable]] = []
        if let systemPrompt, !systemPrompt.isEmpty {
            messages.append(["role": "system", "content": systemPrompt])
        }
        messages.append(["role": "user", "content": userPrompt])
        return messages
    }

    private static func detectPromptStartsInsideThink(
        fullTokens: [Int],
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> Bool {
        guard !fullTokens.isEmpty else { return false }
        let tail = Array(fullTokens.suffix(12))
        let tailText = tokenizer.decode(tokenIds: tail, skipSpecialTokens: false)
        guard let openRange = tailText.range(of: "<think>", options: .backwards) else {
            return false
        }
        let afterOpen = tailText[openRange.upperBound...]
        return !afterOpen.contains("</think>")
    }

    private static func resolveSystemPrefixTokens(
        systemPrompt: String,
        enableThinking: Bool,
        fullTokens: [Int],
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> [Int]? {
        let msgsA: [[String: any Sendable]] = [
            ["role": "system", "content": systemPrompt],
            ["role": "user", "content": "alpha_probe_1"],
        ]
        let msgsB: [[String: any Sendable]] = [
            ["role": "system", "content": systemPrompt],
            ["role": "user", "content": "zeta_probe_9"],
        ]
        guard let tokensA = try? tokenizer.applyChatTemplate(
            messages: msgsA,
            tools: nil,
            additionalContext: ["enable_thinking": enableThinking]
        ),
              let tokensB = try? tokenizer.applyChatTemplate(
                  messages: msgsB,
                  tools: nil,
                  additionalContext: ["enable_thinking": enableThinking]
              )
        else {
            return nil
        }

        let commonLen = zip(tokensA, tokensB).prefix(while: { $0 == $1 }).count
        guard commonLen >= 4, fullTokens.count > commonLen else {
            return nil
        }
        let prefix = Array(tokensA.prefix(commonLen))
        guard fullTokens.starts(with: prefix) else {
            return nil
        }
        return prefix
    }

    private static func resolveUserPrefixTokens(
        systemPrompt: String?,
        userPrefix: String,
        enableThinking: Bool,
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> [Int]? {
        let probes = [
            "alpha_probe_1",
            "zeta_probe_9",
            "{\"probe\":1}",
            "中文探针",
        ]
        var probeTokenLists: [[Int]] = []
        probeTokenLists.reserveCapacity(probes.count)
        for probe in probes {
            let msgs = buildMessages(systemPrompt: systemPrompt, userPrompt: userPrefix + probe)
            guard let tokens = try? tokenizer.applyChatTemplate(
                messages: msgs,
                tools: nil,
                additionalContext: ["enable_thinking": enableThinking]
            ) else {
                return nil
            }
            probeTokenLists.append(tokens)
        }
        guard var commonCount = probeTokenLists.first?.count else {
            return nil
        }
        let first = probeTokenLists[0]
        for list in probeTokenLists.dropFirst() {
            commonCount = min(commonCount, zip(first, list).prefix(while: { $0 == $1 }).count)
        }
        guard commonCount >= 4 else {
            return nil
        }
        return Array(first.prefix(commonCount))
    }

    private static func buildStopTokenIds(
        configuration: ModelConfiguration,
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> Set<Int> {
        var ids = configuration.eosTokenIds
        if let eosId = tokenizer.eosTokenId {
            ids.insert(eosId)
        }
        if let unkId = tokenizer.unknownTokenId {
            ids.insert(unkId)
        }
        for tok in configuration.extraEOSTokens {
            if let id = tokenizer.convertTokenToId(tok) {
                ids.insert(id)
            }
        }
        for special in ["<|im_end|>", "<|endoftext|>"] {
            if let id = tokenizer.convertTokenToId(special) {
                ids.insert(id)
            }
        }
        return ids
    }
}
