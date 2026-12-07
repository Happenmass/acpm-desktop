import EngineASR
import EngineTTS
import Foundation
import Testing
import WorkerCore

struct WorkerProtocolTests {
    @Test func frameEncodingUsesProtocolPrefix() throws {
        let frame = WorkerFrameEnvelope.stateFrame(
            .warm,
            tsMs: 1234,
            modelLoadMs: 42.5,
            memory: WorkerMemorySnapshot(unifiedMB: 2950),
            ipcEndpoint: "/tmp/test.sock"
        )
        let line = try WorkerFrameEmitter.encodeLine(frame)
        #expect(line.hasPrefix(WorkerFrameEmitter.prefix))
        let jsonPart = String(line.dropFirst(WorkerFrameEmitter.prefix.count))
        let decoded = try JSONDecoder().decode(WorkerFrameEnvelope.self, from: Data(jsonPart.utf8))
        #expect(decoded.state == .warm)
        #expect(decoded.memory?.unifiedMB == 2950)
    }

    @Test func cliOptionsParsesModeAndProbe() throws {
        let opts = try WorkerCLIOptions.parse(arguments: [
            "acpm-worker-mlx",
            "--mode", "tts",
            "--model-id", "qwen3-tts-1.7b",
            "--probe",
        ])
        #expect(opts.mode == .tts)
        #expect(opts.modelId == "qwen3-tts-1.7b")
        #expect(opts.probe)
    }

    @Test func cliOptionsParsesMtpArgumentsAndValidatesBlockSize() throws {
        let defaultOpts = try WorkerCLIOptions.parse(arguments: [
            "acpm-worker-mlx",
            "--mode", "llm",
            "--model-id", "yanmo-correct-4b-cot",
            "--model-dir", "/tmp/llm",
        ])
        #expect(defaultOpts.mtpDir == nil)
        #expect(defaultOpts.mtpBlockSize == 2)

        let mtpOpts = try WorkerCLIOptions.parse(arguments: [
            "acpm-worker-mlx",
            "--mode", "llm",
            "--model-id", "yanmo-correct-4b-cot",
            "--model-dir", "/tmp/llm",
            "--mtp-dir", "/tmp/mtp",
            "--mtp-block-size", "3",
        ])
        #expect(mtpOpts.mtpDir == "/tmp/mtp")
        #expect(mtpOpts.mtpBlockSize == 3)

        #expect(throws: (any Error).self) {
            _ = try WorkerCLIOptions.parse(arguments: [
                "acpm-worker-mlx",
                "--mode", "llm",
                "--model-id", "yanmo-correct-4b-cot",
                "--model-dir", "/tmp/llm",
                "--mtp-block-size", "1",
            ])
        }

        let budgetOpts = try WorkerCLIOptions.parse(arguments: [
            "acpm-worker-mlx",
            "--mode", "llm",
            "--model-id", "yanmo-correct-4b-cot",
            "--model-dir", "/tmp/llm",
            "--kv-cache-slots", "6",
            "--kv-cache-budget-mb", "1536",
            "--memory-limit-mb", "8257",
            "--mlx-cache-limit-mb", "192",
        ])
        #expect(defaultOpts.kvCacheSlots == 4)
        #expect(defaultOpts.memoryLimitMB == nil)
        #expect(defaultOpts.mlxCacheLimitMB == nil)
        #expect(defaultOpts.kvCacheBudgetMB == nil)
        #expect(budgetOpts.kvCacheSlots == 6)
        #expect(budgetOpts.memoryLimitMB == 8257)
        #expect(budgetOpts.mlxCacheLimitMB == 192)
        #expect(budgetOpts.kvCacheBudgetMB == 1536)

        #expect(throws: (any Error).self) {
            _ = try WorkerCLIOptions.parse(arguments: [
                "acpm-worker-mlx",
                "--mode", "llm",
                "--model-id", "yanmo-correct-4b-cot",
                "--model-dir", "/tmp/llm",
                "--kv-cache-budget-mb", "32",
            ])
        }

        #expect(throws: (any Error).self) {
            _ = try WorkerCLIOptions.parse(arguments: [
                "acpm-worker-mlx",
                "--mode", "llm",
                "--model-id", "yanmo-correct-4b-cot",
                "--model-dir", "/tmp/llm",
                "--kv-cache-slots", "0",
            ])
        }
    }

    @Test func memoryBudgetPolicyAndSnapshotRoundTrip() throws {
        let pUnset = WorkerMemoryBudgetPolicy.resolve(memoryLimitMB: nil, environment: [:])
        #expect(pUnset.memoryLimitMB == nil)
        #expect(pUnset.cacheLimitMB == 512)
        #expect(pUnset.softIdleCacheMB == 64)
        #expect(pUnset.kvCacheBudgetMB == 1024)

        let pDefault = WorkerMemoryBudgetPolicy.resolve(memoryLimitMB: 8257, environment: [:])
        #expect(pDefault.memoryLimitMB == 8257)
        #expect(pDefault.cacheLimitMB == 516)
        #expect(pDefault.softIdleCacheMB == 64)
        #expect(pDefault.kvCacheBudgetMB == 1032)

        let pHighMem = WorkerMemoryBudgetPolicy.resolve(memoryLimitMB: 32_768, environment: [:])
        #expect(pHighMem.cacheLimitMB == 1024)
        #expect(pHighMem.softIdleCacheMB == 64)
        #expect(pHighMem.kvCacheBudgetMB == 4096)

        let pSmall = WorkerMemoryBudgetPolicy.resolve(memoryLimitMB: 1024, environment: [:])
        #expect(pSmall.memoryLimitMB == 1024)
        #expect(pSmall.cacheLimitMB == 64)
        #expect(pSmall.softIdleCacheMB == 64)
        #expect(pSmall.kvCacheBudgetMB == 256)

        let pFloor = WorkerMemoryBudgetPolicy.resolve(memoryLimitMB: 256, environment: [:])
        #expect(pFloor.memoryLimitMB == 1024)

        let pEnv = WorkerMemoryBudgetPolicy.resolve(
            memoryLimitMB: 8192,
            environment: [
                "ACPM_MLX_CACHE_LIMIT_MB": "1024",
                "ACPM_MLX_KV_CACHE_BUDGET_MB": "2048",
            ]
        )
        #expect(pEnv.cacheLimitMB == 1024)
        #expect(pEnv.softIdleCacheMB == 256)
        #expect(pEnv.kvCacheBudgetMB == 2048)

        let pExplicit = WorkerMemoryBudgetPolicy.resolve(
            memoryLimitMB: 8192,
            explicitCacheLimitMB: 2048,
            explicitKVCacheBudgetMB: 1536,
            environment: ["ACPM_MLX_CACHE_LIMIT_MB": "512"]
        )
        #expect(pExplicit.cacheLimitMB == 2048)
        #expect(pExplicit.softIdleCacheMB == 512)
        #expect(pExplicit.kvCacheBudgetMB == 1536)

        let snap = WorkerMemorySnapshot(
            unifiedMB: 5100,
            allocator: AllocatorMemorySnapshot(activeMB: 4800, cacheMB: 32, peakMB: 5250)
        )
        let data = try JSONEncoder().encode(snap)
        let decoded = try JSONDecoder().decode(WorkerMemorySnapshot.self, from: data)
        #expect(decoded == snap)

        let legacyJson = Data("{\"unified_mb\":2950}".utf8)
        let legacyDecoded = try JSONDecoder().decode(WorkerMemorySnapshot.self, from: legacyJson)
        #expect(legacyDecoded.unifiedMB == 2950)
        #expect(legacyDecoded.allocator == nil)

        let cmdLegacy = try JSONDecoder().decode(WorkerCommand.self, from: Data("{\"cmd\":\"trim_cache\"}".utf8))
        #expect(cmdLegacy.effectiveLevel == .all)
        let cmdAlloc = try JSONDecoder().decode(
            WorkerCommand.self,
            from: Data("{\"cmd\":\"trim_cache\",\"level\":\"allocator\"}".utf8)
        )
        #expect(cmdAlloc.effectiveLevel == .allocator)
    }

    @Test func voicePromptCacheKeyDeterministic() {
        let a = VoicePromptCacheKey(
            modelId: "qwen3-tts-1.7b",
            referenceAudioSHA256: "abc",
            referenceText: "你好",
            xVectorOnly: false
        )
        let b = VoicePromptCacheKey(
            modelId: "qwen3-tts-1.7b",
            referenceAudioSHA256: "abc",
            referenceText: "你好",
            xVectorOnly: false
        )
        let c = VoicePromptCacheKey(
            modelId: "qwen3-tts-1.7b",
            referenceAudioSHA256: "abc",
            referenceText: "你好!",
            xVectorOnly: false
        )
        #expect(a == b)
        #expect(a != c)

        let engine = MLXTTSEngine(modelId: "qwen3-tts-1.7b")
        #expect(engine.maxVoiceCacheSlots == 64)
    }

    @Test func processMemoryReadsPositivePhysicalFootprint() {
        let bytes = ProcessMemory.physFootprintBytes()
        #expect(bytes > 0)
    }

    @Test func wavWriterProducesValidPCM16Header() throws {
        let samples: [Float] = [0.0, 0.5, -0.5, 1.0, -1.0]
        let wavData = WAVWriter.encodePCM16MonoData(samples: samples, sampleRate: 24_000)
        #expect(wavData.count == 44 + samples.count * 2)
        #expect(String(data: wavData.prefix(4), encoding: .ascii) == "RIFF")
        #expect(String(data: wavData[8..<12], encoding: .ascii) == "WAVE")

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("acpm-wav-test-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let written = try WAVWriter.writePCM16Mono(samples: samples, sampleRate: 24_000, to: tmp)
        #expect(written == wavData.count)
    }

    @Test func cotSplitterAndHostValidationWork() {
        let split1 = CotSplitter.split(
            rawText: "<think>北静应为北京</think>\n\n明天去北京。",
            enabled: true
        )
        #expect(split1.reasoning == "北静应为北京")
        #expect(split1.content == "明天去北京。")

        let splitPrefilled = CotSplitter.split(
            rawText: "思考内容\n</think>\n\n正文",
            enabled: true,
            startsInThink: true
        )
        #expect(splitPrefilled.reasoning == "思考内容")
        #expect(splitPrefilled.content == "正文")

        #expect(WorkerHTTPServer.isAllowedHostHeader("127.0.0.1:18790", mdnsHost: "acpm.local", activeLanIP: "192.168.1.50"))
        #expect(WorkerHTTPServer.isAllowedHostHeader("acpm.local:18790", mdnsHost: "acpm.local", activeLanIP: "192.168.1.50"))
        #expect(WorkerHTTPServer.isAllowedHostHeader("192.168.1.50:18790", mdnsHost: "acpm.local", activeLanIP: "192.168.1.50"))
        #expect(!WorkerHTTPServer.isAllowedHostHeader("evil.example:18790", mdnsHost: "acpm.local", activeLanIP: "192.168.1.50"))
    }

    @Test func qwenStreamingTextSanitizerStripsHeadersAndPreservesSplit() {
        let s1 = QwenStreamingTextSanitizer.sanitize(
            confirmedRaw: "language Chinese<asr_",
            provisionalRaw: "text>你好世界"
        )
        #expect(s1.confirmed == "")
        #expect(s1.provisional == "你好世界")
        #expect(s1.detectedLanguage == "Chinese")

        let s2 = QwenStreamingTextSanitizer.sanitize(
            confirmedRaw: "language Chinese<asr_text>明天",
            provisionalRaw: "开会"
        )
        #expect(s2.confirmed == "明天")
        #expect(s2.provisional == "开会")
        #expect(s2.detectedLanguage == "Chinese")

        let s3 = QwenStreamingTextSanitizer.sanitize(
            confirmedRaw: "",
            provisionalRaw: "language Chinese<asr_"
        )
        #expect(s3.confirmed == "")
        #expect(s3.provisional == "")

        let s4 = QwenStreamingTextSanitizer.sanitize(
            confirmedRaw: "language Chinese<asr_text>第一句 language English<asr_text>",
            provisionalRaw: "hello"
        )
        #expect(s4.confirmed == "第一句 ")
        #expect(s4.provisional == "hello")
        #expect(s4.detectedLanguage == "English")

        let s5 = QwenStreamingTextSanitizer.sanitize(
            confirmedRaw: "language English<asr_text>Check the ",
            provisionalRaw: "language model"
        )
        #expect(s5.confirmed == "Check the ")
        #expect(s5.provisional == "language model")

        let s6 = QwenStreamingTextSanitizer.sanitize(
            confirmedRaw: "language Chinese<asr_text>第一句 ",
            provisionalRaw: "language None<asr_text>"
        )
        #expect(s6.confirmed == "第一句 ")
        #expect(s6.provisional == "")
        #expect(s6.detectedLanguage == "Chinese")

        let s7 = QwenStreamingTextSanitizer.sanitize(
            confirmedRaw: "language None<asr_text>",
            provisionalRaw: ""
        )
        #expect(s7.confirmed == "")
        #expect(s7.provisional == "")
        #expect(s7.detectedLanguage == nil)
    }

    @Test func httpServerHandlesASRStreamRoutesAnd404() async throws {
        let server = WorkerHTTPServer(
            config: WorkerHTTPServerConfig(endpoints: [.tcp(host: "127.0.0.1", port: 0)], token: "test-tok"),
            delegate: MockStreamWorkerDelegate()
        )
        try server.start()
        defer { server.stop() }
        let port = try #require(server.boundTCPPort)

        func post(_ path: String, json: [String: Any]) async throws -> (Int, [String: Any]) {
            var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
            req.httpMethod = "POST"
            req.setValue("Bearer test-tok", forHTTPHeaderField: "Authorization")
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: json)
            let (data, resp) = try await URLSession.shared.data(for: req)
            let http = try #require(resp as? HTTPURLResponse)
            let parsed = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
            return (http.statusCode, parsed)
        }

        let (startStatus, startBody) = try await post("/v1/audio/transcriptions/stream/start", json: [
            "language": "auto",
            "prompt": "Hotwords: 言墨",
        ])
        #expect(startStatus == 200)
        #expect(startBody["session_id"] as? String == "s-http-1")
        #expect(startBody["sample_rate"] as? Int == 16000)

        let pcmB64 = Data([0, 0, 1, 0, 2, 0, 3, 0]).base64EncodedString()
        let (chunkStatus, chunkBody) = try await post("/v1/audio/transcriptions/stream/chunk", json: [
            "session_id": "s-http-1",
            "pcm16_base64": pcmB64,
        ])
        #expect(chunkStatus == 200)
        #expect(chunkBody["confirmed_text"] as? String == "你好")
        #expect(chunkBody["provisional_text"] as? String == "世界")

        let (missingStatus, missingBody) = try await post("/v1/audio/transcriptions/stream/chunk", json: [
            "session_id": "unknown",
            "pcm16_base64": pcmB64,
        ])
        #expect(missingStatus == 404)
        let errObj = missingBody["error"] as? [String: Any]
        #expect(errObj?["detail"] as? String == "STREAM_NOT_FOUND")

        let (finishKeepStatus, finishKeepBody) = try await post("/v1/audio/transcriptions/stream/finish", json: [
            "session_id": "s-http-1",
            "pcm16_base64": pcmB64,
            "close_after": false,
        ])
        #expect(finishKeepStatus == 200)
        #expect(finishKeepBody["text"] as? String == "你好世界")
        #expect(finishKeepBody["language"] as? String == "Chinese")

        let (resetStatus, resetBody) = try await post("/v1/audio/transcriptions/stream/reset", json: [
            "session_id": "s-http-1",
            "prompt": "Context: 前文\nHotwords: 言墨",
        ])
        #expect(resetStatus == 200)
        #expect(resetBody["status"] as? String == "ok")

        let (finishMissingStatus, finishMissingBody) = try await post("/v1/audio/transcriptions/stream/finish", json: [
            "session_id": "unknown",
        ])
        #expect(finishMissingStatus == 404)
        #expect((finishMissingBody["error"] as? [String: Any])?["detail"] as? String == "STREAM_NOT_FOUND")

        let (closeStatus, closeBody) = try await post("/v1/audio/transcriptions/stream/close", json: ["session_id": "s-http-1"])
        #expect(closeStatus == 200)
        #expect(closeBody["status"] as? String == "closed")

        let (prefillStatus, prefillBody) = try await post("/v1/chat/prefill", json: [
            "model": "yanmo-correct-4b-cot",
            "prompt_cache_key": "yanmo-polish-live",
            "base_cache_key": "yanmo-polish",
            "enable_thinking": false,
            "messages": [
                ["role": "system", "content": "sys"],
                ["role": "user", "content": "{\"INSTRUCTION\":\"\","],
            ],
        ])
        #expect(prefillStatus == 200)
        #expect(prefillBody["prefix_tokens"] as? Int == 42)
        #expect(prefillBody["kv_cache_hit"] as? Bool == true)

        let (prefillBadStatus, _) = try await post("/v1/chat/prefill", json: [
            "prompt_cache_key": " ",
            "messages": [["role": "user", "content": "x"]],
        ])
        #expect(prefillBadStatus == 400)
    }
}

private final class MockStreamWorkerDelegate: WorkerServerDelegate, @unchecked Sendable {
    func serverState() async -> String { "warm" }
    func loadedModelsInfo() async -> [[String: Any]] { [] }
    func generateChat(_ request: HTTPChatRequest) async throws -> HTTPChatResponse {
        throw WorkerHTTPError.engineUnavailable("unused")
    }
    func prefillChat(_ request: HTTPChatPrefillRequest) async throws -> HTTPChatPrefillResponse {
        HTTPChatPrefillResponse(
            model: request.model ?? "yanmo-correct-4b-cot",
            prefixTokens: 42,
            kvCacheHit: !request.enableThinking && request.baseCacheKey == "yanmo-polish",
            prefillMs: 3.5
        )
    }
    func transcribeAudio(_ request: HTTPASRRequest) async throws -> ASRTranscriptionResult {
        throw WorkerHTTPError.engineUnavailable("unused")
    }
    func synthesizeSpeech(_ request: HTTPTTSRequest) async throws -> TTSSynthesisResult {
        throw WorkerHTTPError.engineUnavailable("unused")
    }
    func startASRStream(model: String?, language _: String?, prompt _: String?) async throws -> ASRStreamStartResult {
        ASRStreamStartResult(sessionId: "s-http-1", model: model ?? "qwen3-asr-1.7b", sampleRate: 16000)
    }
    func feedASRStreamChunk(sessionId: String, pcm16Data _: Data) async throws -> ASRStreamChunkResult {
        guard sessionId == "s-http-1" else {
            throw WorkerHTTPError.notFound("Unknown or expired ASR stream session '\(sessionId)'")
        }
        return ASRStreamChunkResult(
            sessionId: sessionId,
            confirmedText: "你好",
            provisionalText: "世界",
            language: "Chinese",
            decodeMs: 5.0
        )
    }
    func finishASRStream(sessionId: String, tailPcm16Data _: Data?, closeAfter _: Bool) async throws -> ASRStreamFinishResult {
        guard sessionId == "s-http-1" else {
            throw WorkerHTTPError.notFound("Unknown or expired ASR stream session '\(sessionId)'")
        }
        return ASRStreamFinishResult(
            sessionId: sessionId,
            text: "你好世界",
            language: "Chinese",
            decodeMs: 7.5
        )
    }
    func resetASRStream(sessionId: String, language _: String?, prompt _: String?) async throws {
        guard sessionId == "s-http-1" else {
            throw WorkerHTTPError.notFound("Unknown or expired ASR stream session '\(sessionId)'")
        }
    }
    func closeASRStream(sessionId _: String) async {}
    func clearCaches() async {}
    func requestShutdown() async {}
}
