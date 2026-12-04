import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import WorkerCore

/// MLX-Audio-Swift Qwen3-ASR engine (`qwen3-asr-0.6b` / `qwen3-asr-1.7b`).
public actor MLXASREngine: ASREngine {
    private final class StreamHolder {
        let id: String
        var language: String?
        var prompt: String
        var session: StreamingInferenceSession
        var eventTask: Task<Void, Never>?
        var latestConfirmedRaw = ""
        var latestProvisionalRaw = ""
        var lastDetectedLanguage: String?
        var completedPassCount = 0
        var accumulatedSamples = 0
        var lastFeedTime: Date?
        var endedReceived = false
        var endedRawText = ""
        var passWaiters: [CheckedContinuation<Void, Never>] = []
        var endWaiters: [CheckedContinuation<Void, Never>] = []

        init(id: String, language: String?, prompt: String, session: StreamingInferenceSession) {
            self.id = id
            self.language = language
            self.prompt = prompt
            self.session = session
        }
    }

    public nonisolated let modelId: String
    private var model: Qwen3ASRModel?
    private var loadedDirectory: URL?
    private var activeStream: StreamHolder?

    public init(modelId: String) {
        self.modelId = modelId
    }

    private static func normalizeRequestedLanguage(_ language: String?) -> String? {
        guard let lang = language?.trimmingCharacters(in: .whitespacesAndNewlines),
              !lang.isEmpty,
              lang.lowercased() != "auto"
        else {
            return nil
        }
        return lang
    }

    private static func normalizePrompt(_ prompt: String?) -> String {
        prompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    }

    private static func decodePCM16LE(_ data: Data) -> [Float] {
        var samples = [Float](repeating: 0, count: data.count / 2)
        data.withUnsafeBytes { rawBuf in
            let int16Ptr = rawBuf.bindMemory(to: Int16.self)
            for i in 0..<samples.count {
                let leSample = Int16(littleEndian: int16Ptr[i])
                samples[i] = Float(leSample) / 32768.0
            }
        }
        return samples
    }

    private func makeStreamingSession(model: Qwen3ASRModel, language: String?, prompt: String) -> StreamingInferenceSession {
        let config = StreamingConfig(
            decodeIntervalSeconds: 0.05,
            boundaryDecodeIntervalSeconds: 0.05,
            boundaryBoostSeconds: 0.5,
            encoderWindowOverlapSeconds: 1.0,
            maxCachedWindows: 16,
            delayPreset: .custom(ms: 0),
            language: Self.normalizeRequestedLanguage(language),
            context: Self.normalizePrompt(prompt),
            temperature: 0.0,
            maxTokensPerPass: 256,
            minAgreementPasses: 2,
            boundaryMinAgreementPasses: 2,
            maxDecodeWindows: 1,
            finalizeCompletedWindows: true
        )
        return StreamingInferenceSession(model: model, config: config)
    }

    private func attachEventConsumer(for holder: StreamHolder) {
        holder.eventTask?.cancel()
        let events = holder.session.events
        let streamId = holder.id
        holder.eventTask = Task { [weak self] in
            for await event in events {
                guard let self else { break }
                await self.handleStreamEvent(streamId: streamId, event: event)
            }
        }
    }

    private func handleStreamEvent(streamId: String, event: TranscriptionEvent) {
        guard let holder = activeStream, holder.id == streamId else { return }
        switch event {
        case .provisional(let text):
            holder.latestProvisionalRaw = text
        case .confirmed(let text):
            holder.latestConfirmedRaw = text
        case .displayUpdate(let confirmed, let provisional):
            holder.latestConfirmedRaw = confirmed
            holder.latestProvisionalRaw = provisional
        case .stats:
            holder.completedPassCount += 1
            resumePassWaiters(holder)
        case .ended(let fullText):
            holder.latestConfirmedRaw = fullText
            holder.latestProvisionalRaw = ""
            holder.endedRawText = fullText
            holder.endedReceived = true
            holder.completedPassCount += 1
            resumePassWaiters(holder)
            resumeEndWaiters(holder)
        }
    }

    private func resumePassWaiters(_ holder: StreamHolder) {
        let waiters = holder.passWaiters
        holder.passWaiters.removeAll(keepingCapacity: true)
        for waiter in waiters {
            waiter.resume()
        }
    }

    private func resumeEndWaiters(_ holder: StreamHolder) {
        let waiters = holder.endWaiters
        holder.endWaiters.removeAll(keepingCapacity: true)
        for waiter in waiters {
            waiter.resume()
        }
    }

    private func cancelActiveStream() {
        guard let holder = activeStream else { return }
        activeStream = nil
        holder.eventTask?.cancel()
        holder.eventTask = nil
        holder.session.cancel()
        resumePassWaiters(holder)
        resumeEndWaiters(holder)
    }

    public func load(from directory: URL) async throws -> Double {
        cancelActiveStream()
        if GPU.metallib == nil, let metallibURL = MetallibLocator.resolveMetallibURL() {
            GPU.metallib = metallibURL
        }

        let start = DispatchTime.now().uptimeNanoseconds
        let stagedDir = try ModelDirectoryStager.stageIfMissingTokenizerJSON(directory)
        let loaded = try await Qwen3ASRModel.fromModelDirectory(stagedDir)
        self.model = loaded
        self.loadedDirectory = directory
        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000.0
        return elapsedMs
    }

    public func startStream(language: String?, prompt: String? = nil) async throws -> ASRStreamStartResult {
        guard let model else {
            throw EngineSkeletonError.notWiredForPhase0("ASR engine not loaded")
        }
        cancelActiveStream()

        let normalizedLanguage = Self.normalizeRequestedLanguage(language)
        let normalizedPrompt = Self.normalizePrompt(prompt)
        let sessionId = UUID().uuidString.lowercased()
        let session = makeStreamingSession(model: model, language: normalizedLanguage, prompt: normalizedPrompt)
        let holder = StreamHolder(id: sessionId, language: normalizedLanguage, prompt: normalizedPrompt, session: session)
        activeStream = holder
        attachEventConsumer(for: holder)
        return ASRStreamStartResult(sessionId: sessionId, model: modelId, sampleRate: model.sampleRate)
    }

    public func feedStreamChunk(sessionId: String, pcm16Data: Data) async throws -> ASRStreamChunkResult {
        guard let holder = activeStream, holder.id == sessionId else {
            throw ASREngineError.streamNotFound(sessionId)
        }
        guard !pcm16Data.isEmpty, pcm16Data.count.isMultiple(of: 2) else {
            throw ASREngineError.invalidAudioChunk("PCM16 audio chunk must be non-empty with an even byte length.")
        }

        let samples = Self.decodePCM16LE(pcm16Data)

        // Ensure decodeIntervalSeconds (0.05s) elapses between consecutive passes so feedAudio triggers decode.
        if let lastTime = holder.lastFeedTime {
            let elapsed = Date().timeIntervalSince(lastTime)
            if elapsed < 0.055 {
                try? await Task.sleep(nanoseconds: UInt64((0.055 - elapsed) * 1_000_000_000))
            }
        }
        guard activeStream?.id == sessionId else {
            throw ASREngineError.streamNotFound(sessionId)
        }

        let startNs = DispatchTime.now().uptimeNanoseconds
        let prevAccumulated = holder.accumulatedSamples
        let newAccumulated = prevAccumulated + samples.count
        holder.accumulatedSamples = newAccumulated
        holder.lastFeedTime = Date()
        let beforePassCount = holder.completedPassCount

        holder.session.feedAudio(samples: samples)

        // Wait for the pass to finish inside this call so Metal GPU access stays strictly serialized.
        let expectsPass = newAccumulated >= 400 && (prevAccumulated < 400 || samples.count >= 160)
        if expectsPass {
            let deadline = ContinuousClock.now + .seconds(4)
            while let current = activeStream,
                  current.id == sessionId,
                  current.completedPassCount <= beforePassCount,
                  ContinuousClock.now < deadline
            {
                await withTaskGroup(of: Void.self) { group in
                    group.addTask {
                        await self.waitForNextPass(sessionId: sessionId, targetPass: beforePassCount + 1)
                    }
                    group.addTask {
                        try? await Task.sleep(until: deadline, tolerance: .milliseconds(50))
                    }
                    _ = await group.next()
                    group.cancelAll()
                }
                break
            }
        }

        guard let current = activeStream, current.id == sessionId else {
            throw ASREngineError.streamNotFound(sessionId)
        }
        let decodeMs = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1_000_000.0
        let cleaned = QwenStreamingTextSanitizer.sanitize(
            confirmedRaw: current.latestConfirmedRaw,
            provisionalRaw: current.latestProvisionalRaw
        )
        if let lang = cleaned.detectedLanguage, lang.lowercased() != "none" {
            current.lastDetectedLanguage = lang
        }
        return ASRStreamChunkResult(
            sessionId: sessionId,
            confirmedText: cleaned.confirmed,
            provisionalText: cleaned.provisional,
            language: current.language ?? cleaned.detectedLanguage ?? current.lastDetectedLanguage,
            decodeMs: decodeMs
        )
    }

    private func waitForNextPass(sessionId: String, targetPass: Int) async {
        guard let holder = activeStream, holder.id == sessionId else { return }
        if holder.completedPassCount >= targetPass { return }
        await withCheckedContinuation { continuation in
            guard let latest = activeStream, latest.id == sessionId else {
                continuation.resume()
                return
            }
            if latest.completedPassCount >= targetPass {
                continuation.resume()
                return
            }
            latest.passWaiters.append(continuation)
        }
    }

    public func resetStream(sessionId: String, language: String?, prompt: String? = nil) async throws {
        guard let model else {
            throw EngineSkeletonError.notWiredForPhase0("ASR engine not loaded")
        }
        guard let holder = activeStream, holder.id == sessionId else {
            throw ASREngineError.streamNotFound(sessionId)
        }

        holder.eventTask?.cancel()
        holder.eventTask = nil
        holder.session.cancel()
        resumePassWaiters(holder)
        resumeEndWaiters(holder)

        let effectiveLanguage = Self.normalizeRequestedLanguage(language) ?? holder.language
        let effectivePrompt = prompt.map(Self.normalizePrompt) ?? holder.prompt
        holder.language = effectiveLanguage
        holder.prompt = effectivePrompt
        holder.latestConfirmedRaw = ""
        holder.latestProvisionalRaw = ""
        holder.lastDetectedLanguage = nil
        holder.endedReceived = false
        holder.endedRawText = ""
        holder.completedPassCount = 0
        holder.accumulatedSamples = 0
        holder.lastFeedTime = nil
        holder.session = makeStreamingSession(model: model, language: effectiveLanguage, prompt: effectivePrompt)
        attachEventConsumer(for: holder)
    }

    public func finishStream(sessionId: String, tailPcm16Data: Data?, closeAfter: Bool) async throws -> ASRStreamFinishResult {
        guard let holder = activeStream, holder.id == sessionId else {
            throw ASREngineError.streamNotFound(sessionId)
        }

        var tailSamples: [Float] = []
        if let tailPcm16Data, !tailPcm16Data.isEmpty {
            guard tailPcm16Data.count.isMultiple(of: 2) else {
                throw ASREngineError.invalidAudioChunk("PCM16 tail chunk must have an even byte length.")
            }
            tailSamples = Self.decodePCM16LE(tailPcm16Data)
        }

        if holder.accumulatedSamples == 0 && tailSamples.isEmpty {
            let lang = holder.language
            if closeAfter {
                cancelActiveStream()
                Memory.clearCache()
            }
            return ASRStreamFinishResult(sessionId: sessionId, text: "", language: lang, decodeMs: 0.0)
        }

        let startNs = DispatchTime.now().uptimeNanoseconds
        holder.endedReceived = false
        holder.endedRawText = ""
        holder.session.stop(trailingSamples: tailSamples)

        let deadline = ContinuousClock.now + .seconds(15)
        while let current = activeStream,
              current.id == sessionId,
              !current.endedReceived,
              ContinuousClock.now < deadline
        {
            await withTaskGroup(of: Void.self) { group in
                group.addTask {
                    await self.waitForStreamEnd(sessionId: sessionId)
                }
                group.addTask {
                    try? await Task.sleep(until: deadline, tolerance: .milliseconds(50))
                }
                _ = await group.next()
                group.cancelAll()
            }
        }
        Stream.defaultStream.synchronize()

        guard let current = activeStream, current.id == sessionId else {
            throw ASREngineError.streamNotFound(sessionId)
        }
        let decodeMs = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1_000_000.0
        let rawFinal = current.endedReceived
            ? current.endedRawText
            : (current.latestConfirmedRaw + current.latestProvisionalRaw)
        let cleaned = QwenStreamingTextSanitizer.sanitize(confirmedRaw: rawFinal, provisionalRaw: "")
        if let lang = cleaned.detectedLanguage, lang.lowercased() != "none" {
            current.lastDetectedLanguage = lang
        }
        let finalText = cleaned.confirmed.trimmingCharacters(in: .whitespacesAndNewlines)
        let detectedLang = current.language ?? cleaned.detectedLanguage ?? current.lastDetectedLanguage

        if closeAfter {
            cancelActiveStream()
            Memory.clearCache()
        }

        return ASRStreamFinishResult(
            sessionId: sessionId,
            text: finalText,
            language: detectedLang,
            decodeMs: decodeMs
        )
    }

    private func waitForStreamEnd(sessionId: String) async {
        guard let holder = activeStream, holder.id == sessionId, !holder.endedReceived else { return }
        await withCheckedContinuation { continuation in
            guard let latest = activeStream, latest.id == sessionId, !latest.endedReceived else {
                continuation.resume()
                return
            }
            latest.endWaiters.append(continuation)
        }
    }

    public func closeStream(sessionId: String) async {
        guard let holder = activeStream, holder.id == sessionId else { return }
        cancelActiveStream()
        Memory.clearCache()
    }

    public func transcribe(audioURL: URL, language: String?, prompt: String?) async throws -> ASRTranscriptionResult {
        guard let model else {
            throw EngineSkeletonError.notWiredForPhase0("ASR engine not loaded")
        }

        let (_, audio) = try loadAudioArray(from: audioURL, sampleRate: model.sampleRate)
        let sampleCount = audio.dim(0)
        let durationMs = Int64((Double(sampleCount) / Double(model.sampleRate) * 1000.0).rounded())

        let effectiveLanguage = Self.normalizeRequestedLanguage(language)

        let decodeStart = DispatchTime.now().uptimeNanoseconds
        let output = model.generate(
            audio: audio,
            maxTokens: 4096,
            temperature: 0.0,
            context: prompt ?? "",
            language: effectiveLanguage
        )
        Stream.defaultStream.synchronize()
        let decodeMs = Double(DispatchTime.now().uptimeNanoseconds - decodeStart) / 1_000_000.0

        var parsedSegments: [ASRSegment] = []
        if let rawSegments = output.segments {
            for seg in rawSegments {
                let text = (seg["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let startSec = (seg["start"] as? NSNumber)?.doubleValue ?? 0.0
                let endSec = (seg["end"] as? NSNumber)?.doubleValue ?? (Double(durationMs) / 1000.0)
                parsedSegments.append(
                    ASRSegment(
                        startMs: Int64((startSec * 1000.0).rounded()),
                        endMs: Int64((endSec * 1000.0).rounded()),
                        text: text
                    )
                )
            }
        }

        return ASRTranscriptionResult(
            text: output.text.trimmingCharacters(in: .whitespacesAndNewlines),
            language: output.language,
            durationMs: durationMs,
            segments: parsedSegments,
            decodeMs: decodeMs
        )
    }

    public func trimCaches() async {
        // Never kill an active interactive ASR stream when acpmd trims caches on Warn memory pressure.
        if activeStream == nil {
            model?.clearPrefixCache()
        }
        Memory.clearCache()
    }

    public func unload() async {
        cancelActiveStream()
        model?.clearPrefixCache()
        model = nil
        loadedDirectory = nil
        Memory.clearCache()
    }
}
