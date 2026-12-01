//
//  StreamingInferenceSession.swift
//  MLXAudioSTT
//
//  Created by Prince Canuma on 07/02/2026.
//

import Foundation
import MLX
import MLXNN
import MLXAudioCore
import Tokenizers
import os

// MARK: - Shared State

private struct SessionSharedState: Sendable {
    /// Accumulated text from completed encoder windows — frozen, never re-decoded.
    var completedText: String = ""
    /// Streaming decode state — only covers the current pending (partial) window.
    var confirmedTokenIds: [Int] = []
    var provisionalTokenIds: [Int] = []
    var provisionalFirstSeen: [Date] = []
    var provisionalAgreementCounts: [Int] = []
    var confirmedText: String = ""
    var detectedLanguage: String? = nil
    var isDecoding: Bool = false
}

// MARK: - Decode Pass Parameters

private struct DecodePassParams: Sendable {
    let audioFeatures: MaterializedArray
    let model: UncheckedSendableBox<Qwen3ASRModel>
    let config: StreamingConfig
    let confirmedTokenIds: [Int]
    /// completedText + confirmedText for display (without language header)
    let displayPrefix: String
    let priorDetectedLanguage: String?
    let prevProvisional: [Int]
    let prevFirstSeen: [Date]
    let prevAgreementCounts: [Int]
    let minAgreementPasses: Int
}

private struct FinalizeWindowsParams: Sendable {
    let windows: [(features: MaterializedArray, energy: StreamingEncoder.WindowAudioEnergy?)]
    let model: UncheckedSendableBox<Qwen3ASRModel>
    let config: StreamingConfig
    let totalSamples: Int
    let encodedWindowCount: Int
}

private struct StopSnapshot: Sendable {
    let continuation: AsyncStream<TranscriptionEvent>.Continuation?
    let completedWindows: [(features: MaterializedArray, energy: StreamingEncoder.WindowAudioEnergy?)]?
    let pendingAudioFeatures: MaterializedArray?
    let pendingAudioEnergy: StreamingEncoder.WindowAudioEnergy?
    let confirmedCount: Int
    let totalSamples: Int
    let encodedWindowCount: Int
    let fallbackFinalText: String?
}

private struct CohereStreamingSharedState: Sendable {
    var pendingSamples: [Float] = []
    var totalSamplesFed: Int = 0
    var lastDecodeTime: Date?
    var isDecoding: Bool = false
    var finalizedWindowCount: Int = 0
}

private enum CohereDecodePassKind: Sendable {
    case partial
    case finalWindow
}

private struct CohereDecodePassParams: Sendable {
    let audio: MaterializedArray
    let model: UncheckedSendableBox<CohereTranscribeModel>
    let config: StreamingConfig
    let kind: CohereDecodePassKind
    let confirmedTokenIds: [Int]
    let displayPrefix: String
    let prevProvisional: [Int]
    let prevFirstSeen: [Date]
    let prevAgreementCounts: [Int]
    let minAgreementPasses: Int
    let totalSamples: Int
}

private struct CohereDecodeLaunch: Sendable {
    let samples: [Float]
    let kind: CohereDecodePassKind
    let totalSamples: Int
    let encodedWindowCount: Int
}

private struct MossStreamingSharedState: Sendable {
    var completedText: String = ""
    var provisionalText: String = ""
}

private struct MossAudioStreamingSharedState: Sendable {
    var pendingSamples: [Float] = []
    var pendingStartSample: Int = 0
    var totalSamplesFed: Int = 0
    var lastDecodeTime: Date?
    var isDecoding: Bool = false
    var finalizedWindowCount: Int = 0
}

private enum MossDecodePassKind: Sendable {
    case partial
    case finalWindow
}

private struct MossDecodePassParams: Sendable {
    let audio: MaterializedArray
    let model: UncheckedSendableBox<MossTranscribeDiarizeModel>
    let config: StreamingConfig
    let kind: MossDecodePassKind
    let offsetSeconds: Double
    let totalSamples: Int
    let encodedWindowCount: Int
}

private struct MossDecodeLaunch: Sendable {
    let samples: [Float]
    let kind: MossDecodePassKind
    let offsetSeconds: Double
    let totalSamples: Int
    let encodedWindowCount: Int
}

private protocol StreamingInferenceSessionCore: AnyObject, Sendable {
    var events: AsyncStream<TranscriptionEvent> { get }

    func feedAudio(samples: [Float])
    func stop()
    func stop(trailingSamples: [Float])
    func cancel()
}

private extension StreamingInferenceSessionCore {
    func stop(trailingSamples: [Float]) {
        if !trailingSamples.isEmpty {
            feedAudio(samples: trailingSamples)
        }
        stop()
    }
}

/// Orchestrates streaming speech-to-text inference.
///
/// Streaming decode runs on the current **pending** (partial) encoder window for
/// low-latency feedback. When a full encoder window completes, the session can
/// optionally run a one-shot decode for that completed window
/// (`StreamingConfig.finalizeCompletedWindows`) to improve accuracy, then resets
/// decode state for the next window.
public final class StreamingInferenceSession: @unchecked Sendable {
    private let core: any StreamingInferenceSessionCore

    public let events: AsyncStream<TranscriptionEvent>

    private init(core: any StreamingInferenceSessionCore) {
        self.core = core
        self.events = core.events
    }

    public convenience init(model: Qwen3ASRModel, config: StreamingConfig = StreamingConfig()) {
        self.init(core: QwenStreamingInferenceSessionCore(model: model, config: config))
    }

    public convenience init(model: any STTGenerationModel, config: StreamingConfig = StreamingConfig()) {
        if let qwenModel = model as? Qwen3ASRModel {
            self.init(model: qwenModel, config: config)
        } else if let cohereModel = model as? CohereTranscribeModel {
            self.init(core: CohereStreamingInferenceSessionCore(model: cohereModel, config: config))
        } else if let mossModel = model as? MossTranscribeDiarizeModel {
            self.init(core: MossStreamingInferenceSessionCore(model: mossModel, config: config))
        } else {
            preconditionFailure(
                "StreamingInferenceSession requires Qwen3ASRModel, CohereTranscribeModel, or MossTranscribeDiarizeModel"
            )
        }
    }

    public func feedAudio(samples: [Float]) {
        core.feedAudio(samples: samples)
    }

    public func stop() {
        core.stop()
    }

    public func stop(trailingSamples: [Float]) {
        core.stop(trailingSamples: trailingSamples)
    }

    public func cancel() {
        core.cancel()
    }
}

private final class MossStreamingInferenceSessionCore: @unchecked Sendable, StreamingInferenceSessionCore {
    private let model: MossTranscribeDiarizeModel
    private let config: StreamingConfig
    private let sampleRate: Int
    private let windowSamples: Int
    private let partialWindowSamples: Int
    private let minimumPartialSamples: Int
    private let shared = OSAllocatedUnfairLock(initialState: MossStreamingSharedState())
    private let audioState = OSAllocatedUnfairLock(initialState: MossAudioStreamingSharedState())
    private let sessionLock = OSAllocatedUnfairLock(initialState: 0)

    private var isActive: Bool = false
    private var continuation: AsyncStream<TranscriptionEvent>.Continuation?
    private var decodeTask: Task<Void, Never>?
    private var stopTask: Task<Void, Never>?

    let events: AsyncStream<TranscriptionEvent>

    init(model: MossTranscribeDiarizeModel, config: StreamingConfig = StreamingConfig()) {
        self.model = model
        self.config = config
        self.sampleRate = model.sampleRate
        let windowSeconds = max(3.0, min(6.0, Double(max(1, config.maxDecodeWindows)) * 4.0))
        self.windowSamples = max(model.sampleRate, Int(round(windowSeconds * Double(model.sampleRate))))
        self.minimumPartialSamples = max(model.sampleRate, Int(round(1.25 * Double(model.sampleRate))))
        self.partialWindowSamples = max(
            self.minimumPartialSamples,
            Int(round(min(windowSeconds, 2.5) * Double(model.sampleRate)))
        )

        var continuation: AsyncStream<TranscriptionEvent>.Continuation!
        self.events = AsyncStream { continuation = $0 }
        self.continuation = continuation
        self.isActive = true
    }

    func feedAudio(samples: [Float]) {
        let launch: MossDecodeLaunch? = sessionLock.withLock { _ in
            guard isActive else { return nil }

            let now = Date()
            audioState.withLock { state in
                state.pendingSamples.append(contentsOf: samples)
                state.totalSamplesFed += samples.count
            }

            return audioState.withLock { state -> MossDecodeLaunch? in
                guard !state.isDecoding else { return nil }

                if state.pendingSamples.count >= windowSamples {
                    let window = Array(state.pendingSamples.prefix(windowSamples))
                    let offsetSeconds = Double(state.pendingStartSample) / Double(sampleRate)
                    state.pendingSamples = Array(state.pendingSamples.dropFirst(windowSamples))
                    state.pendingStartSample += windowSamples
                    state.finalizedWindowCount += 1
                    state.isDecoding = true
                    state.lastDecodeTime = now
                    return MossDecodeLaunch(
                        samples: window,
                        kind: .finalWindow,
                        offsetSeconds: offsetSeconds,
                        totalSamples: state.totalSamplesFed,
                        encodedWindowCount: state.finalizedWindowCount
                    )
                }

                guard state.pendingSamples.count >= minimumPartialSamples else { return nil }
                if let lastDecode = state.lastDecodeTime,
                   now.timeIntervalSince(lastDecode) < max(1.0, config.decodeIntervalSeconds)
                {
                    return nil
                }

                state.isDecoding = true
                state.lastDecodeTime = now
                let pendingCount = state.pendingSamples.count
                let partialCount = min(pendingCount, partialWindowSamples)
                let partialStart = pendingCount - partialCount
                let partialSamples = Array(state.pendingSamples[partialStart..<pendingCount])
                return MossDecodeLaunch(
                    samples: partialSamples,
                    kind: .partial,
                    offsetSeconds: Double(state.pendingStartSample + partialStart) / Double(sampleRate),
                    totalSamples: state.totalSamplesFed,
                    encodedWindowCount: state.finalizedWindowCount
                )
            }
        }

        if let launch {
            launchDecodePass(launch)
        }
    }

    private func launchDecodePass(_ launch: MossDecodeLaunch) {
        let params = MossDecodePassParams(
            audio: MLXArray(launch.samples).materialized(),
            model: UncheckedSendableBox(model),
            config: config,
            kind: launch.kind,
            offsetSeconds: launch.offsetSeconds,
            totalSamples: launch.totalSamples,
            encodedWindowCount: launch.encodedWindowCount
        )
        let continuation = self.continuation
        let sharedState = self.shared
        let audioState = self.audioState

        decodeTask = Task.detached {
            defer {
                audioState.withLock { $0.isDecoding = false }
            }

            Self.runDecodePass(
                params: params,
                continuation: continuation,
                sharedState: sharedState
            )
        }
    }

    private static func runDecodePass(
        params: MossDecodePassParams,
        continuation: AsyncStream<TranscriptionEvent>.Continuation?,
        sharedState: OSAllocatedUnfairLock<MossStreamingSharedState>
    ) {
        if Task.isCancelled { return }

        let decodeStart = Date()
        let output: STTOutput
        var liveText = ""
        let currentWindowSeconds = Double(params.audio.dim(0)) / Double(params.model.value.sampleRate)
        let maxTokens: Int?
        switch params.kind {
        case .partial:
            maxTokens = min(params.config.maxTokensPerPass, max(48, Int(ceil(currentWindowSeconds * 16.0))))
        case .finalWindow:
            maxTokens = nil
        }
        let onText: (String) -> Void = { delta in
            guard !Task.isCancelled, !delta.isEmpty else { return }
            liveText += delta
            let provisional = liveText.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !provisional.isEmpty else { return }
            let completed = sharedState.withLock { state -> String in
                state.provisionalText = provisional
                return state.completedText
            }
            yieldMossDisplayUpdate(
                completedText: completed,
                provisionalText: provisional,
                continuation: continuation
            )
        }

        do {
            output = try params.model.value.streamingTranscribeWindow(
                audio: params.audio,
                offsetSeconds: params.offsetSeconds,
                config: params.config,
                maxTokens: maxTokens,
                onText: onText
            )
        } catch {
            return
        }

        if Task.isCancelled { return }

        let text = output.text.trimmingCharacters(in: .whitespacesAndNewlines)
        switch params.kind {
        case .partial:
            let completed = sharedState.withLock { state -> String in
                state.provisionalText = text
                return state.completedText
            }
            yieldMossDisplayUpdate(
                completedText: completed,
                provisionalText: text,
                continuation: continuation
            )

        case .finalWindow:
            let completed = sharedState.withLock { state -> String in
                appendMossText(text, to: &state.completedText)
                state.provisionalText = ""
                return state.completedText
            }
            continuation?.yield(.displayUpdate(
                confirmedText: completed,
                provisionalText: ""
            ))
        }

        let decodeTime = Date().timeIntervalSince(decodeStart)
        let totalAudioSeconds = Double(params.totalSamples) / Double(params.model.value.sampleRate)
        continuation?.yield(.stats(StreamingStats(
            encodedWindowCount: max(params.encodedWindowCount, Int(ceil(totalAudioSeconds / max(currentWindowSeconds, 0.001)))),
            totalAudioSeconds: totalAudioSeconds,
            tokensPerSecond: decodeTime > 0 ? Double(output.generationTokens) / decodeTime : 0,
            realTimeFactor: decodeTime / max(currentWindowSeconds, 0.001),
            peakMemoryGB: output.peakMemoryUsage
        )))
    }

    private static func yieldMossDisplayUpdate(
        completedText: String,
        provisionalText: String,
        continuation: AsyncStream<TranscriptionEvent>.Continuation?
    ) {
        let confirmedText = !completedText.isEmpty
            && !provisionalText.isEmpty
            && !provisionalText.hasPrefix("\n")
            ? completedText + "\n"
            : completedText
        continuation?.yield(.displayUpdate(
            confirmedText: confirmedText,
            provisionalText: provisionalText
        ))
    }

    private static func appendMossText(_ segment: String, to base: inout String) {
        let normalizedSegment = segment.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedSegment.isEmpty else { return }
        if base.isEmpty {
            base = normalizedSegment
        } else {
            base += "\n" + normalizedSegment
        }
    }

    func stop() {
        let stopContext: (
            previousStopTask: Task<Void, Never>?,
            inFlightDecode: Task<Void, Never>?,
            pendingSamples: [Float],
            pendingStartSample: Int,
            totalSamples: Int,
            encodedWindowCount: Int
        )? =
            sessionLock.withLock { _ in
                guard isActive else { return nil }
                isActive = false

                let inFlightDecode = decodeTask
                decodeTask = nil

                let snapshot = audioState.withLock { state in
                    (
                        state.pendingSamples,
                        state.pendingStartSample,
                        state.totalSamplesFed,
                        state.finalizedWindowCount
                    )
                }

                let previousStopTask = stopTask
                stopTask = nil
                return (previousStopTask, inFlightDecode, snapshot.0, snapshot.1, snapshot.2, snapshot.3)
            }

        guard let stopContext else { return }
        stopContext.previousStopTask?.cancel()

        let task = Task.detached {
            [self,
             inFlightDecode = stopContext.inFlightDecode,
             pendingSamples = stopContext.pendingSamples,
             pendingStartSample = stopContext.pendingStartSample,
             totalSamples = stopContext.totalSamples,
             encodedWindowCount = stopContext.encodedWindowCount] in
            await finishStop(
                waitingFor: inFlightDecode,
                pendingSamples: pendingSamples,
                pendingStartSample: pendingStartSample,
                totalSamples: totalSamples,
                encodedWindowCount: encodedWindowCount
            )
        }

        sessionLock.withLock { _ in
            if continuation != nil {
                stopTask = task
            }
        }
    }

    private func finishStop(
        waitingFor inFlightDecode: Task<Void, Never>?,
        pendingSamples: [Float],
        pendingStartSample: Int,
        totalSamples: Int,
        encodedWindowCount: Int
    ) async {
        if let inFlightDecode {
            _ = await inFlightDecode.value
        }

        if Task.isCancelled {
            return
        }

        if !pendingSamples.isEmpty {
            let params = MossDecodePassParams(
                audio: MLXArray(pendingSamples).materialized(),
                model: UncheckedSendableBox(model),
                config: config,
                kind: .finalWindow,
                offsetSeconds: Double(pendingStartSample) / Double(sampleRate),
                totalSamples: totalSamples,
                encodedWindowCount: encodedWindowCount + 1
            )
            Self.runDecodePass(
                params: params,
                continuation: continuation,
                sharedState: shared
            )
        }

        let finalText = shared.withLock { state in
            if state.completedText.isEmpty {
                return state.provisionalText
            }
            return state.completedText
        }

        if Task.isCancelled {
            return
        }

        continuation?.yield(.ended(fullText: finalText))
        continuation?.finish()

        sessionLock.withLock { _ in
            continuation = nil
            stopTask = nil
            audioState.withLock { state in
                state.pendingSamples = []
                state.pendingStartSample = totalSamples
                state.isDecoding = false
            }
        }

        Memory.clearCache()
    }

    func cancel() {
        sessionLock.withLock { _ in
            isActive = false
            decodeTask?.cancel()
            decodeTask = nil
            stopTask?.cancel()
            stopTask = nil
            continuation?.finish()
            continuation = nil
            audioState.withLock { state in
                state.pendingSamples = []
                state.isDecoding = false
            }
        }
    }
}

private final class CohereStreamingInferenceSessionCore: @unchecked Sendable, StreamingInferenceSessionCore {
    private let model: CohereTranscribeModel
    private let config: StreamingConfig
    private let sampleRate: Int
    private let windowSamples: Int
    private let overlapSamples: Int
    private let shared = OSAllocatedUnfairLock(initialState: SessionSharedState())
    private let audioState = OSAllocatedUnfairLock(initialState: CohereStreamingSharedState())
    private let sessionLock = OSAllocatedUnfairLock(initialState: 0)

    private var isActive: Bool = false
    private var continuation: AsyncStream<TranscriptionEvent>.Continuation?
    private var decodeTask: Task<Void, Never>?
    private var stopTask: Task<Void, Never>?

    let events: AsyncStream<TranscriptionEvent>

    init(model: CohereTranscribeModel, config: StreamingConfig = StreamingConfig()) {
        self.model = model
        self.config = config
        self.sampleRate = model.config.sampleRate
        let windowSamples = model.config.sampleRate * 8
        self.windowSamples = windowSamples
        self.overlapSamples = max(
            0,
            min(
                Int(round(config.encoderWindowOverlapSeconds * Double(model.config.sampleRate))),
                max(0, windowSamples - 1)
            )
        )

        var continuation: AsyncStream<TranscriptionEvent>.Continuation!
        self.events = AsyncStream { continuation = $0 }
        self.continuation = continuation
        self.isActive = true
    }

    func feedAudio(samples: [Float]) {
        let launch: CohereDecodeLaunch? = sessionLock.withLock { _ in
            guard isActive else { return nil }

            let now = Date()
            audioState.withLock { state in
                state.pendingSamples.append(contentsOf: samples)
                state.totalSamplesFed += samples.count
            }

            return audioState.withLock { state -> CohereDecodeLaunch? in
                guard !state.isDecoding else { return nil }

                if state.pendingSamples.count >= windowSamples {
                    let window = Array(state.pendingSamples.prefix(windowSamples))
                    let keepStart = max(0, windowSamples - overlapSamples)
                    state.pendingSamples = Array(state.pendingSamples[keepStart...])
                    state.finalizedWindowCount += 1
                    state.isDecoding = true
                    state.lastDecodeTime = now
                    return CohereDecodeLaunch(
                        samples: window,
                        kind: .finalWindow,
                        totalSamples: state.totalSamplesFed,
                        encodedWindowCount: state.finalizedWindowCount
                    )
                }

                guard state.pendingSamples.count >= sampleRate / 2 else { return nil }
                if let lastDecode = state.lastDecodeTime,
                   now.timeIntervalSince(lastDecode) < max(0.2, config.decodeIntervalSeconds)
                {
                    return nil
                }

                state.isDecoding = true
                state.lastDecodeTime = now
                return CohereDecodeLaunch(
                    samples: state.pendingSamples,
                    kind: .partial,
                    totalSamples: state.totalSamplesFed,
                    encodedWindowCount: state.finalizedWindowCount
                )
            }
        }

        if let launch {
            launchDecodePass(launch)
        }
    }

    private func launchDecodePass(_ launch: CohereDecodeLaunch) {
        let snapshot = shared.withLock { state -> ([Int], String, [Int], [Date], [Int]) in
            let prefix = QwenStreamingInferenceSessionCore.concatText(state.completedText, state.confirmedText)
            return (state.confirmedTokenIds,
                    prefix,
                    state.provisionalTokenIds,
                    state.provisionalFirstSeen,
                    state.provisionalAgreementCounts)
        }
        let (confirmedTokenIds, displayPrefix, prevProvisional, prevFirstSeen, prevAgreementCounts) = snapshot
        let params = CohereDecodePassParams(
            audio: MLXArray(launch.samples).materialized(),
            model: UncheckedSendableBox(model),
            config: config,
            kind: launch.kind,
            confirmedTokenIds: launch.kind == .partial ? confirmedTokenIds : [],
            displayPrefix: launch.kind == .partial ? displayPrefix : "",
            prevProvisional: launch.kind == .partial ? prevProvisional : [],
            prevFirstSeen: launch.kind == .partial ? prevFirstSeen : [],
            prevAgreementCounts: launch.kind == .partial ? prevAgreementCounts : [],
            minAgreementPasses: launch.kind == .partial ? max(1, config.minAgreementPasses) : 1,
            totalSamples: launch.totalSamples
        )
        let continuation = self.continuation
        let sharedState = self.shared
        let audioState = self.audioState
        let encodedWindowCount = launch.encodedWindowCount

        decodeTask = Task.detached {
            defer {
                sharedState.withLock { $0.isDecoding = false }
                audioState.withLock { $0.isDecoding = false }
            }

            Self.runDecodePass(
                params: params,
                continuation: continuation,
                sharedState: sharedState,
                encodedWindowCount: encodedWindowCount
            )
        }
    }

    private static func runDecodePass(
        params: CohereDecodePassParams,
        continuation: AsyncStream<TranscriptionEvent>.Continuation?,
        sharedState: OSAllocatedUnfairLock<SessionSharedState>,
        encodedWindowCount: Int
    ) {
        if Task.isCancelled { return }

        let result = params.model.value.streamingDecodeTokenIds(
            audio: params.audio,
            config: params.config,
            confirmedTokenIds: params.confirmedTokenIds
        )

        if Task.isCancelled { return }

        switch params.kind {
        case .partial:
            promoteTokens(
                allTokenIds: result.tokenIds,
                params: params,
                continuation: continuation,
                sharedState: sharedState
            )
        case .finalWindow:
            finalizeWindow(
                tokenIds: result.tokenIds,
                model: params.model.value,
                continuation: continuation,
                sharedState: sharedState
            )
        }

        let totalAudioSeconds = Double(params.totalSamples) / Double(params.model.value.config.sampleRate)
        let tokenCount = max(0, result.tokenIds.count - params.confirmedTokenIds.count)
        continuation?.yield(.stats(StreamingStats(
            encodedWindowCount: max(encodedWindowCount, Int(ceil(totalAudioSeconds / 8.0))),
            totalAudioSeconds: totalAudioSeconds,
            tokensPerSecond: result.decodeTime > 0 ? Double(tokenCount) / result.decodeTime : 0,
            realTimeFactor: result.totalTime / max(totalAudioSeconds, 0.001),
            peakMemoryGB: result.peakMemoryUsage
        )))
    }

    private static func finalizeWindow(
        tokenIds: [Int],
        model: CohereTranscribeModel,
        continuation: AsyncStream<TranscriptionEvent>.Continuation?,
        sharedState: OSAllocatedUnfairLock<SessionSharedState>
    ) {
        let windowText = model.streamingDecodeText(tokens: tokenIds)
        let completedText = sharedState.withLock { state in
            state.completedText = QwenStreamingInferenceSessionCore.concatText(state.completedText, windowText)
            state.confirmedTokenIds = []
            state.provisionalTokenIds = []
            state.provisionalFirstSeen = []
            state.provisionalAgreementCounts = []
            state.confirmedText = ""
            return state.completedText
        }

        continuation?.yield(.displayUpdate(
            confirmedText: completedText,
            provisionalText: ""
        ))
    }

    private static func promoteTokens(
        allTokenIds: [Int],
        params: CohereDecodePassParams,
        continuation: AsyncStream<TranscriptionEvent>.Continuation?,
        sharedState: OSAllocatedUnfairLock<SessionSharedState>
    ) {
        let confirmedCount = params.confirmedTokenIds.count
        let prevProvisional = params.prevProvisional
        let prevFirstSeen = params.prevFirstSeen
        let prevAgreementCounts = params.prevAgreementCounts

        let newProvisional = Array(allTokenIds.dropFirst(min(confirmedCount, allTokenIds.count)))
        let now = Date()
        let delaySeconds = Double(params.config.delayPreset.delayMs) / 1000.0

        var matchLen = 0
        let compareLen = min(prevProvisional.count, newProvisional.count)
        for i in 0..<compareLen {
            if prevProvisional[i] == newProvisional[i] {
                matchLen = i + 1
            } else {
                break
            }
        }

        var nextFirstSeen: [Date] = []
        nextFirstSeen.reserveCapacity(newProvisional.count)
        var nextAgreementCounts: [Int] = []
        nextAgreementCounts.reserveCapacity(newProvisional.count)

        for i in 0..<newProvisional.count {
            if i < matchLen {
                let firstSeen = i < prevFirstSeen.count ? prevFirstSeen[i] : now
                let prevAgreement = i < prevAgreementCounts.count ? prevAgreementCounts[i] : 1
                nextFirstSeen.append(firstSeen)
                nextAgreementCounts.append(max(1, prevAgreement + 1))
            } else {
                nextFirstSeen.append(now)
                nextAgreementCounts.append(1)
            }
        }

        var promotionCount = 0
        for i in 0..<newProvisional.count {
            let hasDelay = i < nextFirstSeen.count && now.timeIntervalSince(nextFirstSeen[i]) >= delaySeconds
            let hasAgreement = i < nextAgreementCounts.count && nextAgreementCounts[i] >= params.minAgreementPasses
            if hasDelay && hasAgreement {
                promotionCount = i + 1
            } else {
                break
            }
        }

        let promoteCount = promotionCount
        let finalProvisional = Array(newProvisional.dropFirst(promoteCount))
        let finalFirstSeen = Array(nextFirstSeen.dropFirst(promoteCount))
        let finalAgreementCounts = Array(nextAgreementCounts.dropFirst(promoteCount))

        let displayPrefix: String = sharedState.withLock { state in
            if promoteCount > 0 {
                let promoted = Array(newProvisional.prefix(promoteCount))
                state.confirmedTokenIds.append(contentsOf: promoted)
                state.confirmedText = params.model.value.streamingDecodeText(tokens: state.confirmedTokenIds)
                continuation?.yield(.confirmed(text: QwenStreamingInferenceSessionCore.concatText(
                    state.completedText,
                    state.confirmedText
                )))
            }
            state.provisionalTokenIds = finalProvisional
            state.provisionalFirstSeen = finalFirstSeen
            state.provisionalAgreementCounts = finalAgreementCounts
            return QwenStreamingInferenceSessionCore.concatText(state.completedText, state.confirmedText)
        }

        let finalProvText = params.model.value.streamingDecodeText(tokens: finalProvisional)
        continuation?.yield(.displayUpdate(
            confirmedText: displayPrefix,
            provisionalText: finalProvText
        ))
    }

    func stop() {
        let stopContext: (
            previousStopTask: Task<Void, Never>?,
            inFlightDecode: Task<Void, Never>?,
            pendingSamples: [Float],
            totalSamples: Int,
            encodedWindowCount: Int
        )? =
            sessionLock.withLock { _ in
                guard isActive else { return nil }
                isActive = false

                let inFlightDecode = decodeTask
                decodeTask = nil

                let snapshot = audioState.withLock { state in
                    (
                        state.pendingSamples,
                        state.totalSamplesFed,
                        state.finalizedWindowCount
                    )
                }

                let previousStopTask = stopTask
                stopTask = nil
                return (previousStopTask, inFlightDecode, snapshot.0, snapshot.1, snapshot.2)
            }

        guard let stopContext else { return }
        stopContext.previousStopTask?.cancel()

        let task = Task.detached {
            [self,
             inFlightDecode = stopContext.inFlightDecode,
             pendingSamples = stopContext.pendingSamples,
             totalSamples = stopContext.totalSamples,
             encodedWindowCount = stopContext.encodedWindowCount] in
            await finishStop(
                waitingFor: inFlightDecode,
                pendingSamples: pendingSamples,
                totalSamples: totalSamples,
                encodedWindowCount: encodedWindowCount
            )
        }

        sessionLock.withLock { _ in
            if continuation != nil {
                stopTask = task
            }
        }
    }

    private func finishStop(
        waitingFor inFlightDecode: Task<Void, Never>?,
        pendingSamples: [Float],
        totalSamples: Int,
        encodedWindowCount: Int
    ) async {
        if let inFlightDecode {
            _ = await inFlightDecode.value
        }

        if Task.isCancelled {
            return
        }

        if !pendingSamples.isEmpty {
            let params = CohereDecodePassParams(
                audio: MLXArray(pendingSamples).materialized(),
                model: UncheckedSendableBox(model),
                config: config,
                kind: .finalWindow,
                confirmedTokenIds: [],
                displayPrefix: "",
                prevProvisional: [],
                prevFirstSeen: [],
                prevAgreementCounts: [],
                minAgreementPasses: 1,
                totalSamples: totalSamples
            )
            Self.runDecodePass(
                params: params,
                continuation: continuation,
                sharedState: shared,
                encodedWindowCount: encodedWindowCount + 1
            )
        }

        let finalText = shared.withLock { state -> String in
            if !state.provisionalTokenIds.isEmpty {
                state.confirmedTokenIds.append(contentsOf: state.provisionalTokenIds)
                state.provisionalTokenIds = []
                state.provisionalFirstSeen = []
                state.provisionalAgreementCounts = []
            }
            state.confirmedText = model.streamingDecodeText(tokens: state.confirmedTokenIds)
            return QwenStreamingInferenceSessionCore.concatText(state.completedText, state.confirmedText)
        }

        if Task.isCancelled {
            return
        }

        continuation?.yield(.ended(fullText: finalText))
        continuation?.finish()

        sessionLock.withLock { _ in
            continuation = nil
            stopTask = nil
            audioState.withLock { state in
                state.pendingSamples = []
                state.isDecoding = false
            }
        }

        Memory.clearCache()
    }

    func cancel() {
        sessionLock.withLock { _ in
            isActive = false
            decodeTask?.cancel()
            decodeTask = nil
            stopTask?.cancel()
            stopTask = nil
            continuation?.finish()
            continuation = nil
            audioState.withLock { state in
                state.pendingSamples = []
                state.isDecoding = false
            }
        }
    }
}

/// Cross-window overlap deduplication, header stripping, and smart CJK/Latin joining
/// for Qwen3-ASR streaming transcription.
public enum QwenStreamingTextMerger {
    private struct ComparableUnit {
        let normalized: String
        let range: Range<String.Index>
        let isCJK: Bool
    }

    private static let syntheticTrailingPunctuation: Set<Character> = ["。", "，", ".", ","]
    private static let sentenceBoundaryPunctuation: Set<Character> = ["。", "！", "？", "，", ".", "!", "?", ","]
    private static let cjkPunctuation: Set<Character> = [
        "。", "，", "！", "？", "、", "；", "：", "「", "」", "『", "』",
        "（", "）", "《", "》", "【", "】", "…", "—", "～", "·"
    ]
    private static let asciiClosingPunctuation: Set<Character> = [
        ",", ".", "!", "?", ";", ":", ")", "]", "}"
    ]

    /// Strip `language <Lang><asr_text>` or bare `<asr_text>` headers from raw Qwen3-ASR output.
    /// `"None"` (case-insensitive) is treated as `language: nil`.
    public static func parseQwenHeader(_ raw: String) -> (language: String?, body: String, hadHeader: Bool) {
        let sanitized = sanitizeStreamSplit(confirmedRaw: raw, provisionalRaw: "")
        return (sanitized.detectedLanguage, sanitized.confirmed, sanitized.hadHeader)
    }

    /// Sanitize `(confirmedRaw, provisionalRaw)` split while preserving boundary and hiding
    /// incomplete trailing `language ...<asr_` prefixes.
    public static func sanitizeStreamSplit(
        confirmedRaw: String,
        provisionalRaw: String
    ) -> (confirmed: String, provisional: String, detectedLanguage: String?, hadHeader: Bool) {
        let combined = confirmedRaw + provisionalRaw
        let chars = Array(combined)
        let splitOffset = confirmedRaw.count
        var kept = Array(repeating: true, count: chars.count)
        var detectedLanguage: String?
        var hadHeader = false

        var idx = 0
        while idx < chars.count {
            guard isHeaderBoundary(chars: chars, at: idx) else {
                idx += 1
                continue
            }
            if let match = matchCompleteHeader(chars: chars, at: idx) {
                hadHeader = true
                if let lang = match.language, lang.lowercased() != "none" {
                    detectedLanguage = lang
                }
                for pos in match.removeRange {
                    kept[pos] = false
                }
                idx = match.nextIndex
                continue
            }
            idx += 1
        }

        // Hide an incomplete `language ...<asr_` prefix currently forming at the tail.
        var lastKeptIndices: [Int] = []
        lastKeptIndices.reserveCapacity(chars.count)
        for i in 0..<chars.count where kept[i] {
            lastKeptIndices.append(i)
        }
        if !lastKeptIndices.isEmpty {
            let tailString = String(lastKeptIndices.map { chars[$0] })
            if let tailStripCount = trailingIncompleteHeaderCount(in: tailString) {
                let startDrop = lastKeptIndices.count - tailStripCount
                for pos in lastKeptIndices[startDrop...] {
                    kept[pos] = false
                }
            }
        }

        var confirmed = ""
        var provisional = ""
        for i in 0..<chars.count where kept[i] {
            if i < splitOffset {
                confirmed.append(chars[i])
            } else {
                provisional.append(chars[i])
            }
        }

        confirmed = trimLeadingSpacesOnly(confirmed)
        if confirmed.isEmpty {
            provisional = trimLeadingSpacesOnly(provisional)
        }
        return (confirmed, provisional, detectedLanguage, hadHeader)
    }

    public static func formatWithLanguageHeader(
        _ body: String,
        detectedLanguage: String?,
        forcedLanguage: String?
    ) -> String {
        guard forcedLanguage == nil,
              let lang = detectedLanguage?.trimmingCharacters(in: .whitespacesAndNewlines),
              !lang.isEmpty,
              lang.lowercased() != "none",
              !body.isEmpty,
              !body.lowercased().hasPrefix("language ")
        else {
            return body
        }
        return "language \(lang)<asr_text>\(body)"
    }

    /// Merge `segment` onto `base`, stripping Qwen headers, deduplicating CJK/Latin overlaps,
    /// cleaning up synthetic trailing punctuation across window boundaries, and joining with smart spacing.
    public static func merge(base: String, segment: String) -> String {
        let baseBody = parseQwenHeader(base).body.trimmingCharacters(in: .whitespacesAndNewlines)
        let segmentBody = parseQwenHeader(segment).body.trimmingCharacters(in: .whitespacesAndNewlines)

        guard !segmentBody.isEmpty else { return baseBody }
        guard !baseBody.isEmpty else { return segmentBody }

        let baseUnits = tokenizeComparableUnits(baseBody)
        let segUnits = tokenizeComparableUnits(segmentBody)

        guard !baseUnits.isEmpty, !segUnits.isEmpty else {
            return joinSmartly(base: baseBody, remainder: segmentBody)
        }

        var dropUnits = 0
        let maxExact = min(64, min(baseUnits.count, segUnits.count))
        if maxExact > 0 {
            for size in stride(from: maxExact, through: 1, by: -1) {
                if unitsSuffixEqualsPrefix(baseUnits, segUnits, size: size) {
                    if size >= 2 {
                        dropUnits = size
                        break
                    }
                    let unit = segUnits[0]
                    if !unit.isCJK && unit.normalized.count >= 2 {
                        dropUnits = 1
                        break
                    }
                }
            }
        }

        if dropUnits == 0 && segUnits.count >= 4 && baseUnits.count >= 3 {
            let maxLeadSkip = min(2, segUnits.count - 3)
            outer: for leadSkip in 1...maxLeadSkip {
                let maxMatch = min(32, min(baseUnits.count, segUnits.count - leadSkip))
                guard maxMatch >= 3 else { continue }
                for size in stride(from: maxMatch, through: 3, by: -1) {
                    if unitsSuffixEqualsSlice(baseUnits, segUnits, segStart: leadSkip, size: size) {
                        dropUnits = leadSkip + size
                        break outer
                    }
                }
            }
        }

        if dropUnits == segUnits.count {
            return baseBody
        }

        var workingBase = baseBody
        let remainder: String

        if dropUnits > 0 {
            let prevEnd = segUnits[dropUnits - 1].range.upperBound
            let nextStart = segUnits[dropUnits].range.lowerBound
            let betweenGap = String(segmentBody[prevEnd..<nextStart])
            let gapHasPunctuation = betweenGap.contains { sentenceBoundaryPunctuation.contains($0) }

            if !gapHasPunctuation {
                workingBase = trimTrailingSyntheticPunctuation(workingBase, lastUnitEnd: baseUnits.last!.range.upperBound)
                remainder = trimLeadingSpacesOnly(String(segmentBody[nextStart...]))
            } else if let lastBaseChar = workingBase.last,
                      !sentenceBoundaryPunctuation.contains(lastBaseChar),
                      !cjkPunctuation.contains(lastBaseChar)
            {
                remainder = trimLeadingSpacesOnly(String(segmentBody[prevEnd...]))
            } else {
                remainder = trimLeadingSpacesOnly(String(segmentBody[nextStart...]))
            }
        } else {
            if let containedRemainder = trimContainedLeadingOverlap(baseBody: baseBody, baseUnits: baseUnits, segmentBody: segmentBody, segUnits: segUnits) {
                if containedRemainder.isEmpty {
                    return baseBody
                }
                remainder = containedRemainder
            } else {
                if shouldSkipDuplicateAppend(baseUnits: baseUnits, segUnits: segUnits) {
                    return baseBody
                }
                remainder = segmentBody
            }
        }

        guard !remainder.isEmpty else { return workingBase }
        return joinSmartly(base: workingBase, remainder: remainder)
    }

    // MARK: - Tokenization & Overlap Helpers

    private static func tokenizeComparableUnits(_ text: String) -> [ComparableUnit] {
        var units: [ComparableUnit] = []
        var idx = text.startIndex
        while idx < text.endIndex {
            let ch = text[idx]
            if isCJKCharacter(ch) {
                let nextIdx = text.index(after: idx)
                units.append(ComparableUnit(normalized: String(ch), range: idx..<nextIdx, isCJK: true))
                idx = nextIdx
                continue
            }
            if isASCIILatinOrDigit(ch) {
                let start = idx
                var end = text.index(after: idx)
                while end < text.endIndex {
                    let c = text[end]
                    if isASCIILatinOrDigit(c) {
                        end = text.index(after: end)
                    } else if (c == "'" || c == "’"),
                              case let afterApostrophe = text.index(after: end),
                              afterApostrophe < text.endIndex,
                              isASCIILatinOrDigit(text[afterApostrophe])
                    {
                        end = text.index(after: afterApostrophe)
                    } else {
                        break
                    }
                }
                let rawToken = String(text[start..<end]).lowercased()
                units.append(ComparableUnit(normalized: rawToken, range: start..<end, isCJK: false))
                idx = end
                continue
            }
            idx = text.index(after: idx)
        }
        return units
    }

    private static func unitsSuffixEqualsPrefix(
        _ base: [ComparableUnit],
        _ seg: [ComparableUnit],
        size: Int
    ) -> Bool {
        unitsSuffixEqualsSlice(base, seg, segStart: 0, size: size)
    }

    private static func unitsSuffixEqualsSlice(
        _ base: [ComparableUnit],
        _ seg: [ComparableUnit],
        segStart: Int,
        size: Int
    ) -> Bool {
        guard size > 0, base.count >= size, segStart + size <= seg.count else { return false }
        let baseStart = base.count - size
        for i in 0..<size {
            if base[baseStart + i].normalized != seg[segStart + i].normalized {
                return false
            }
        }
        return true
    }

    private static func shouldSkipDuplicateAppend(
        baseUnits: [ComparableUnit],
        segUnits: [ComparableUnit]
    ) -> Bool {
        guard !segUnits.isEmpty, baseUnits.count >= segUnits.count else { return false }
        let lookback = min(baseUnits.count, max(segUnits.count * 2, 48))
        let tail = Array(baseUnits.suffix(lookback))
        guard tail.count >= segUnits.count else { return false }
        let suffix = Array(tail.suffix(segUnits.count))
        for i in 0..<segUnits.count where suffix[i].normalized != segUnits[i].normalized {
            return false
        }
        return true
    }

    private static func trimContainedLeadingOverlap(
        baseBody: String,
        baseUnits: [ComparableUnit],
        segmentBody: String,
        segUnits: [ComparableUnit]
    ) -> String? {
        guard segUnits.count >= 8, !baseUnits.isEmpty else { return nil }
        let lookback = min(baseUnits.count, max(segUnits.count * 4, 160))
        let tail = Array(baseUnits.suffix(lookback)).map(\.normalized)
        let segNorms = segUnits.map(\.normalized)
        let minOverlap = min(12, segNorms.count)
        guard minOverlap >= 8 else { return nil }

        for overlap in stride(from: segNorms.count, through: minOverlap, by: -1) {
            let needle = Array(segNorms.prefix(overlap))
            if containsContiguousSubsequence(haystack: tail, needle: needle) {
                if overlap >= segUnits.count {
                    return ""
                }
                let nextStart = segUnits[overlap].range.lowerBound
                return trimLeadingSpacesOnly(String(segmentBody[nextStart...]))
            }
        }
        return nil
    }

    private static func containsContiguousSubsequence(haystack: [String], needle: [String]) -> Bool {
        guard !needle.isEmpty, needle.count <= haystack.count else { return false }
        let maxStart = haystack.count - needle.count
        for start in 0...maxStart {
            var matches = true
            for i in 0..<needle.count where haystack[start + i] != needle[i] {
                matches = false
                break
            }
            if matches { return true }
        }
        return false
    }

    private static func trimTrailingSyntheticPunctuation(
        _ base: String,
        lastUnitEnd: String.Index
    ) -> String {
        guard lastUnitEnd < base.endIndex else { return base }
        let suffix = base[lastUnitEnd...]
        if suffix.allSatisfy({ syntheticTrailingPunctuation.contains($0) || $0.isWhitespace }) {
            return String(base[..<lastUnitEnd])
        }
        return base
    }

    private static func joinSmartly(base: String, remainder: String) -> String {
        guard let lastChar = base.last, let firstChar = remainder.first else {
            return base + remainder
        }
        if lastChar.isWhitespace || firstChar.isWhitespace {
            return base + remainder
        }
        if cjkPunctuation.contains(lastChar)
            || cjkPunctuation.contains(firstChar)
            || asciiClosingPunctuation.contains(firstChar)
        {
            return base + remainder
        }
        if isCJKCharacter(lastChar) && isCJKCharacter(firstChar) {
            return base + remainder
        }
        return base + " " + remainder
    }

    // MARK: - Character & Header Parsing Helpers

    private static func isCJKCharacter(_ ch: Character) -> Bool {
        guard let scalar = ch.unicodeScalars.first else { return false }
        let v = scalar.value
        return (v >= 0x4E00 && v <= 0x9FFF)
            || (v >= 0x3400 && v <= 0x4DBF)
            || (v >= 0x20000 && v <= 0x2A6DF)
            || (v >= 0x2A700 && v <= 0x2EBEF)
            || (v >= 0xF900 && v <= 0xFAFF)
            || (v >= 0x3040 && v <= 0x309F)
            || (v >= 0x30A0 && v <= 0x30FF)
            || (v >= 0xAC00 && v <= 0xD7AF)
            || (v >= 0x1100 && v <= 0x11FF)
    }

    private static func isASCIILatinOrDigit(_ ch: Character) -> Bool {
        guard ch.unicodeScalars.count == 1, let scalar = ch.unicodeScalars.first else { return false }
        return (scalar >= "A" && scalar <= "Z")
            || (scalar >= "a" && scalar <= "z")
            || (scalar >= "0" && scalar <= "9")
    }

    private struct CompleteHeaderMatch {
        let removeRange: Range<Int>
        let nextIndex: Int
        let language: String?
    }

    private static func isHeaderBoundary(chars: [Character], at index: Int) -> Bool {
        if index == 0 { return true }
        return chars[index - 1].isWhitespace || chars[index - 1] == ">"
    }

    private static func matchCompleteHeader(chars: [Character], at start: Int) -> CompleteHeaderMatch? {
        let count = chars.count
        let asrTag = Array("<asr_text>")
        if startsWithASCII(chars: chars, at: start, pattern: asrTag) {
            var end = start + asrTag.count
            while end < count && chars[end] == " " {
                end += 1
            }
            return CompleteHeaderMatch(removeRange: start..<end, nextIndex: end, language: nil)
        }

        let langPrefix = Array("language ")
        guard startsWithASCIICaseInsensitive(chars: chars, at: start, pattern: langPrefix) else {
            return nil
        }

        var cursor = start + langPrefix.count
        while cursor < count && chars[cursor] == " " {
            cursor += 1
        }
        let langStart = cursor
        while cursor < count && isLanguageChar(chars[cursor]) && (cursor - langStart) < 32 {
            cursor += 1
        }
        let rawLang = String(chars[langStart..<cursor]).trimmingCharacters(in: .whitespaces)
        guard !rawLang.isEmpty, startsWithASCII(chars: chars, at: cursor, pattern: asrTag) else {
            return nil
        }

        var end = cursor + asrTag.count
        while end < count && chars[end] == " " {
            end += 1
        }
        return CompleteHeaderMatch(removeRange: start..<end, nextIndex: end, language: rawLang)
    }

    private static func trailingIncompleteHeaderCount(in text: String) -> Int? {
        let lower = text.lowercased()
        let fullTag = "<asr_text>"
        for len in stride(from: min(fullTag.count - 1, lower.count), through: 1, by: -1) {
            let suffix = String(lower.suffix(len))
            if fullTag.hasPrefix(suffix) && !suffix.isEmpty {
                let prefixBeforeTag = String(text.dropLast(len))
                if let langOffset = matchTrailingLanguagePrefixLength(in: prefixBeforeTag) {
                    return len + langOffset
                }
                if len >= 2 {
                    return len
                }
            }
        }

        if let langOffset = matchTrailingLanguagePrefixLength(in: text), langOffset == text.count {
            return langOffset
        }
        return nil
    }

    private static func matchTrailingLanguagePrefixLength(in text: String) -> Int? {
        let chars = Array(text)
        guard !chars.isEmpty else { return nil }
        for idx in (0..<chars.count).reversed() {
            guard idx == 0 || chars[idx - 1].isWhitespace else { continue }
            let suffix = String(chars[idx...])
            let lower = suffix.lowercased()
            if "language".hasPrefix(lower) && !lower.isEmpty {
                return chars.count - idx
            }
            if lower.hasPrefix("language ") {
                let rest = suffix.dropFirst("language ".count)
                if rest.count <= 32 && rest.allSatisfy(isLanguageChar) {
                    return chars.count - idx
                }
            }
        }
        return nil
    }

    private static func isLanguageChar(_ c: Character) -> Bool {
        guard let scalar = c.unicodeScalars.first, c.unicodeScalars.count == 1 else { return false }
        return (scalar >= "A" && scalar <= "Z")
            || (scalar >= "a" && scalar <= "z")
            || c == " "
            || c == "-"
    }

    private static func startsWithASCII(chars: [Character], at index: Int, pattern: [Character]) -> Bool {
        guard index + pattern.count <= chars.count else { return false }
        for i in 0..<pattern.count where chars[index + i] != pattern[i] {
            return false
        }
        return true
    }

    private static func startsWithASCIICaseInsensitive(chars: [Character], at index: Int, pattern: [Character]) -> Bool {
        guard index + pattern.count <= chars.count else { return false }
        for i in 0..<pattern.count where chars[index + i].lowercased() != pattern[i].lowercased() {
            return false
        }
        return true
    }

    private static func trimLeadingSpacesOnly(_ s: String) -> String {
        guard let first = s.firstIndex(where: { $0 != " " && $0 != "\t" }) else {
            return ""
        }
        return String(s[first...])
    }
}

private final class QwenStreamingInferenceSessionCore: @unchecked Sendable, StreamingInferenceSessionCore {
    private let model: Qwen3ASRModel
    private let config: StreamingConfig
    private let melProcessor: IncrementalMelSpectrogram
    private let encoder: StreamingEncoder

    private let shared = OSAllocatedUnfairLock(initialState: SessionSharedState())
    private let sessionLock = OSAllocatedUnfairLock(initialState: 0)

    private var isActive: Bool = false
    private var totalSamplesFed: Int = 0
    private var lastDecodeTime: Date?
    private var boundaryFastDecodeUntil: Date?
    private var hasNewEncoderContent: Bool = false
    /// Number of encoder windows whose text has been frozen into completedText.
    private var frozenWindowCount: Int = 0

    private var continuation: AsyncStream<TranscriptionEvent>.Continuation?
    private var decodeTask: Task<Void, Never>?
    private var stopTask: Task<Void, Never>?

    let events: AsyncStream<TranscriptionEvent>

    init(model: Qwen3ASRModel, config: StreamingConfig = StreamingConfig()) {
        self.model = model
        self.config = config
        let overlapFrames = max(0, Int(round(config.encoderWindowOverlapSeconds * Double(model.sampleRate) / 160.0)))
        self.melProcessor = IncrementalMelSpectrogram(
            sampleRate: model.sampleRate,
            nFft: 400,
            hopLength: 160,
            nMels: model.config.audioConfig.numMelBins,
            melScale: .slaney,
            hannPeriodic: true
        )
        self.encoder = StreamingEncoder(
            encoder: model.audioTower,
            maxCachedWindows: config.maxCachedWindows,
            overlapFrames: overlapFrames,
            normalizePerWindow: true
        )

        var continuation: AsyncStream<TranscriptionEvent>.Continuation!
        self.events = AsyncStream { continuation = $0 }
        self.continuation = continuation
        self.isActive = true
    }

    func feedAudio(samples: [Float]) {
        sessionLock.withLock { _ in
            guard isActive else { return }

            totalSamplesFed += samples.count

            guard let melOutput = melProcessor.processRawLogMel(samples: samples) else { return }

            let newWindows = encoder.feed(
                melFrames: melOutput.logMel,
                frameMeanSquares: melOutput.frameMeanSquares
            )
            if newWindows > 0 || encoder.hasPendingFrames {
                hasNewEncoderContent = true
            }

            let now = Date()
            if newWindows > 0 {
                let boostSeconds = max(0, config.boundaryBoostSeconds)
                if boostSeconds > 0 {
                    boundaryFastDecodeUntil = now.addingTimeInterval(boostSeconds)
                } else {
                    boundaryFastDecodeUntil = nil
                }
            }

            let effectiveDecodeIntervalSeconds: Double
            if let boundaryFastDecodeUntil,
               now < boundaryFastDecodeUntil
            {
                let fastInterval = max(0.05, config.boundaryDecodeIntervalSeconds)
                let normalInterval = max(0.05, config.decodeIntervalSeconds)
                effectiveDecodeIntervalSeconds = min(fastInterval, normalInterval)
            } else {
                boundaryFastDecodeUntil = nil
                effectiveDecodeIntervalSeconds = max(0.05, config.decodeIntervalSeconds)
            }

            let shouldDecode: Bool
            if config.finalizeCompletedWindows, newWindows > 0 {
                shouldDecode = true
            } else if let lastDecode = lastDecodeTime {
                shouldDecode = now.timeIntervalSince(lastDecode) >= effectiveDecodeIntervalSeconds
            } else {
                shouldDecode = hasNewEncoderContent
            }

            if shouldDecode && hasNewEncoderContent {
                let canDecode = shared.withLock { state in
                    guard !state.isDecoding else { return false }
                    state.isDecoding = true
                    return true
                }

                if canDecode {
                    hasNewEncoderContent = false
                    let isBoundaryFinalizePass = config.finalizeCompletedWindows && newWindows > 0
                    if !isBoundaryFinalizePass {
                        lastDecodeTime = now
                    }
                    launchDecodePassLocked()
                }
            }
        }
    }

    // MARK: - Window Completion

    /// When the encoder completes a full window, freeze the current streaming
    /// text and reset decode state — next decode starts fresh on new pending.
    private func freezeCompletedWindowsLocked() {
        let currentWindowCount = encoder.encodedWindowCount
        guard currentWindowCount > frozenWindowCount else { return }

        shared.withLock { state in
            // Promote provisional and freeze everything
            var allTokens = state.confirmedTokenIds
            allTokens.append(contentsOf: state.provisionalTokenIds)
            if let tokenizer = model.tokenizer, !allTokens.isEmpty {
                let rawWindowText = tokenizer.decode(tokens: allTokens)
                let parsed = QwenStreamingTextMerger.parseQwenHeader(rawWindowText)
                if config.language == nil, let lang = parsed.language {
                    state.detectedLanguage = lang
                }
                Self.appendText(parsed.body, to: &state.completedText)
            }
            // Reset — next decode is a fresh start on new pending frames
            state.confirmedTokenIds = []
            state.provisionalTokenIds = []
            state.provisionalFirstSeen = []
            state.provisionalAgreementCounts = []
            state.confirmedText = ""
        }

        frozenWindowCount = currentWindowCount
    }

    private func launchDecodePassLocked() {
        if config.finalizeCompletedWindows {
            let windowsToFinalize = encoder.drainNewlyEncodedWindowsWithEnergy()
            if !windowsToFinalize.isEmpty {
                frozenWindowCount = encoder.encodedWindowCount
                let materializedFeatures = materialize(windowsToFinalize.map(\.features))
                let pairedWindows = zip(materializedFeatures, windowsToFinalize.map(\.energy)).map {
                    (features: $0, energy: $1)
                }

                let params = FinalizeWindowsParams(
                    windows: pairedWindows,
                    model: UncheckedSendableBox(self.model),
                    config: self.config,
                    totalSamples: totalSamplesFed,
                    encodedWindowCount: encoder.encodedWindowCount
                )

                let continuation = self.continuation
                let sharedState = self.shared

                decodeTask = Task.detached {
                    defer {
                        sharedState.withLock { $0.isDecoding = false }
                    }

                    Self.runFinalizeCompletedWindows(
                        params: params,
                        continuation: continuation,
                        sharedState: sharedState
                    )
                }
                return
            }
        } else {
            freezeCompletedWindowsLocked()
        }

        // Only decode the current pending (partial) window
        guard let audioFeatures = encoder.encodePending() else {
            shared.withLock { $0.isDecoding = false }
            return
        }

        let snapshot = shared.withLock { state -> ([Int], String, String?, [Int], [Date], [Int]) in
            let prefix = Self.concatText(state.completedText, state.confirmedText)
            return (state.confirmedTokenIds,
                    prefix,
                    state.detectedLanguage,
                    state.provisionalTokenIds,
                    state.provisionalFirstSeen,
                    state.provisionalAgreementCounts)
        }
        let (confirmedTokenIds, displayPrefix, priorDetectedLanguage, prevProvisional, prevFirstSeen, prevAgreementCounts) = snapshot
        let minAgreementPasses: Int
        if let boundaryFastDecodeUntil,
           Date() < boundaryFastDecodeUntil
        {
            minAgreementPasses = max(1, max(config.minAgreementPasses, config.boundaryMinAgreementPasses))
        } else {
            minAgreementPasses = max(1, config.minAgreementPasses)
        }

        let params = DecodePassParams(
            audioFeatures: audioFeatures.materialized(),
            model: UncheckedSendableBox(self.model),
            config: self.config,
            confirmedTokenIds: confirmedTokenIds,
            displayPrefix: displayPrefix,
            priorDetectedLanguage: priorDetectedLanguage,
            prevProvisional: prevProvisional,
            prevFirstSeen: prevFirstSeen,
            prevAgreementCounts: prevAgreementCounts,
            minAgreementPasses: minAgreementPasses
        )

        let continuation = self.continuation
        let sharedState = self.shared
        let totalSamples = totalSamplesFed
        let encodedWindowCount = encoder.encodedWindowCount

        decodeTask = Task.detached {
            defer {
                sharedState.withLock { $0.isDecoding = false }
            }

            Self.runDecodePass(
                params: params,
                continuation: continuation,
                sharedState: sharedState,
                totalSamples: totalSamples,
                encodedWindowCount: encodedWindowCount
            )
        }
    }

    private static func appendText(_ segment: String, to base: inout String) {
        base = QwenStreamingTextMerger.merge(base: base, segment: segment)
    }

    fileprivate static func concatText(_ a: String, _ b: String) -> String {
        QwenStreamingTextMerger.merge(base: a, segment: b)
    }

    // MARK: - Decode (identical logic for every pass)

    private static func runDecodePass(
        params: DecodePassParams,
        continuation: AsyncStream<TranscriptionEvent>.Continuation?,
        sharedState: OSAllocatedUnfairLock<SessionSharedState>,
        totalSamples: Int,
        encodedWindowCount: Int
    ) {
        if Task.isCancelled { return }

        let model = params.model.value
        let audioFeatures = params.audioFeatures
        guard let tokenizer = model.tokenizer else { return }

        let numAudioTokens = audioFeatures.dim(0)
        guard numAudioTokens > 0 else { return }

        let eosTokenIds = [151645, 151643]
        let confirmedCount = params.confirmedTokenIds.count

        let inputIds = model.buildPrompt(
            numAudioTokens: numAudioTokens,
            context: params.config.context,
            language: params.config.language
        )

        let embeds = model.model.embedTokens(inputIds)
        let inputsEmbeds = model.mergeAudioFeatures(
            inputsEmbeds: embeds,
            audioFeatures: audioFeatures.asType(embeds.dtype),
            inputIds: inputIds
        )

        let cache = model.makeCache()
        var logits = model.callAsFunction(
            inputIds: inputIds,
            inputEmbeddings: inputsEmbeds,
            cache: cache
        )
        eval(logits)

        if Task.isCancelled { return }

        let windowedSeconds = Double(numAudioTokens) / 13.0
        let estimatedTotalTokens = max(48, Int(ceil(windowedSeconds * 18.0)))
        let maxTokens = min(
            params.config.maxTokensPerPass,
            max(estimatedTotalTokens, confirmedCount + 48)
        )

        var allTokenIds: [Int] = params.confirmedTokenIds
        let startTime = Date()

        for token in params.confirmedTokenIds {
            if Task.isCancelled { return }

            let tokenArray = MLXArray([Int32(token)]).expandedDimensions(axis: 0)
            logits = model.callAsFunction(inputIds: tokenArray, cache: cache)
            eval(logits)
        }

        if Task.isCancelled { return }

        let remaining = max(0, maxTokens - confirmedCount)
        for _ in 0..<remaining {
            if Task.isCancelled { return }

            var lastLogits = logits[0..., -1, 0...]
            if params.config.temperature > 0 {
                lastLogits = lastLogits / params.config.temperature
            }
            let nextToken = lastLogits.argMax(axis: -1).item(Int.self)

            if eosTokenIds.contains(nextToken) { break }

            allTokenIds.append(nextToken)

            if allTokenIds.count > confirmedCount {
                let confirmedRaw = confirmedCount > 0 ? tokenizer.decode(tokens: params.confirmedTokenIds) : ""
                let newProvisional = Array(allTokenIds.dropFirst(confirmedCount))
                let provRaw = tokenizer.decode(tokens: newProvisional)
                let sanitized = QwenStreamingTextMerger.sanitizeStreamSplit(
                    confirmedRaw: confirmedRaw,
                    provisionalRaw: provRaw
                )
                let activeLang = params.config.language == nil
                    ? (sanitized.detectedLanguage ?? params.priorDetectedLanguage)
                    : nil
                let emittedConfirmed = QwenStreamingTextMerger.formatWithLanguageHeader(
                    params.displayPrefix,
                    detectedLanguage: activeLang,
                    forcedLanguage: params.config.language
                )
                let headerPrefix = (emittedConfirmed.isEmpty && !sanitized.provisional.isEmpty && activeLang != nil)
                    ? "language \(activeLang!)<asr_text>"
                    : ""
                continuation?.yield(.displayUpdate(
                    confirmedText: headerPrefix + emittedConfirmed,
                    provisionalText: sanitized.provisional
                ))
            }

            let nextTokenArray = MLXArray([Int32(nextToken)]).expandedDimensions(axis: 0)
            logits = model.callAsFunction(inputIds: nextTokenArray, cache: cache)
            eval(logits)
        }

        let decodeTime = Date().timeIntervalSince(startTime)
        let genTokenCount = allTokenIds.count

        Memory.clearCache()

        if Task.isCancelled { return }

        promoteTokens(
            allTokenIds: allTokenIds,
            params: params,
            continuation: continuation,
            sharedState: sharedState,
            tokenizer: tokenizer,
            totalSamples: totalSamples,
            decodeTime: decodeTime,
            genTokenCount: genTokenCount,
            encodedWindowCount: encodedWindowCount
        )
    }

    private static func promoteTokens(
        allTokenIds: [Int],
        params: DecodePassParams,
        continuation: AsyncStream<TranscriptionEvent>.Continuation?,
        sharedState: OSAllocatedUnfairLock<SessionSharedState>,
        tokenizer: any Tokenizers.Tokenizer,
        totalSamples: Int,
        decodeTime: Double,
        genTokenCount: Int,
        encodedWindowCount: Int
    ) {
        let confirmedCount = params.confirmedTokenIds.count
        let prevProvisional = params.prevProvisional
        let prevFirstSeen = params.prevFirstSeen
        let prevAgreementCounts = params.prevAgreementCounts

        let newProvisional = Array(allTokenIds.dropFirst(confirmedCount))

        let now = Date()
        let delaySeconds = Double(params.config.delayPreset.delayMs) / 1000.0

        var matchLen = 0
        let compareLen = min(prevProvisional.count, newProvisional.count)
        for i in 0..<compareLen {
            if prevProvisional[i] == newProvisional[i] {
                matchLen = i + 1
            } else {
                break
            }
        }

        var nextFirstSeen: [Date] = []
        nextFirstSeen.reserveCapacity(newProvisional.count)
        var nextAgreementCounts: [Int] = []
        nextAgreementCounts.reserveCapacity(newProvisional.count)

        for i in 0..<newProvisional.count {
            if i < matchLen {
                let firstSeen = i < prevFirstSeen.count ? prevFirstSeen[i] : now
                let prevAgreement = i < prevAgreementCounts.count ? prevAgreementCounts[i] : 1
                nextFirstSeen.append(firstSeen)
                nextAgreementCounts.append(max(1, prevAgreement + 1))
            } else {
                nextFirstSeen.append(now)
                nextAgreementCounts.append(1)
            }
        }

        let requiredAgreementPasses = max(1, params.minAgreementPasses)
        var promotionCount = 0
        for i in 0..<newProvisional.count {
            let hasDelay = i < nextFirstSeen.count && now.timeIntervalSince(nextFirstSeen[i]) >= delaySeconds
            let hasAgreement = i < nextAgreementCounts.count && nextAgreementCounts[i] >= requiredAgreementPasses
            if hasDelay && hasAgreement {
                promotionCount = i + 1
            } else {
                break
            }
        }

        let promoteCount = promotionCount
        let finalProvisional = Array(newProvisional.dropFirst(promoteCount))
        let finalFirstSeen = Array(nextFirstSeen.dropFirst(promoteCount))
        let finalAgreementCounts = Array(nextAgreementCounts.dropFirst(promoteCount))

        let nextConfirmedTokens = params.confirmedTokenIds + Array(newProvisional.prefix(promoteCount))
        let confirmedRaw = nextConfirmedTokens.isEmpty ? "" : tokenizer.decode(tokens: nextConfirmedTokens)
        let provRaw = finalProvisional.isEmpty ? "" : tokenizer.decode(tokens: finalProvisional)
        let sanitized = QwenStreamingTextMerger.sanitizeStreamSplit(
            confirmedRaw: confirmedRaw,
            provisionalRaw: provRaw
        )

        let (emittedPrefix, activeLang): (String, String?) = sharedState.withLock { state in
            if params.config.language == nil, let lang = sanitized.detectedLanguage {
                state.detectedLanguage = lang
            }
            if promoteCount > 0 {
                let promoted = Array(newProvisional.prefix(promoteCount))
                state.confirmedTokenIds.append(contentsOf: promoted)
                state.confirmedText = sanitized.confirmed
                let bodyConfirmed = Self.concatText(state.completedText, state.confirmedText)
                let formattedConfirmed = QwenStreamingTextMerger.formatWithLanguageHeader(
                    bodyConfirmed,
                    detectedLanguage: state.detectedLanguage,
                    forcedLanguage: params.config.language
                )
                continuation?.yield(.confirmed(text: formattedConfirmed))
            }
            state.provisionalTokenIds = finalProvisional
            state.provisionalFirstSeen = finalFirstSeen
            state.provisionalAgreementCounts = finalAgreementCounts
            let bodyConfirmed = Self.concatText(state.completedText, state.confirmedText)
            return (bodyConfirmed, state.detectedLanguage)
        }

        let formattedConfirmed = QwenStreamingTextMerger.formatWithLanguageHeader(
            emittedPrefix,
            detectedLanguage: activeLang,
            forcedLanguage: params.config.language
        )
        let headerOnlyPrefix = (formattedConfirmed.isEmpty && !sanitized.provisional.isEmpty && params.config.language == nil && activeLang != nil)
            ? "language \(activeLang!)<asr_text>"
            : ""
        continuation?.yield(.displayUpdate(
            confirmedText: headerOnlyPrefix + formattedConfirmed,
            provisionalText: sanitized.provisional
        ))

        let totalAudioSeconds = Double(totalSamples) / 16000.0
        let tps = decodeTime > 0 ? Double(genTokenCount) / decodeTime : 0
        continuation?.yield(.stats(StreamingStats(
            encodedWindowCount: encodedWindowCount,
            totalAudioSeconds: totalAudioSeconds,
            tokensPerSecond: tps,
            realTimeFactor: 0,
            peakMemoryGB: Double(Memory.peakMemory) / 1e9
        )))
    }

    private static func runFinalizeCompletedWindows(
        params: FinalizeWindowsParams,
        continuation: AsyncStream<TranscriptionEvent>.Continuation?,
        sharedState: OSAllocatedUnfairLock<SessionSharedState>
    ) {
        if Task.isCancelled { return }

        let model = params.model.value
        guard let tokenizer = model.tokenizer else { return }

        let windows = params.windows
        guard !windows.isEmpty else { return }

        var totalDecodeTime: Double = 0
        var totalGeneratedTokens: Int = 0
        let (streamedFallbackForFirstWindow, initialDetectedLanguage): (String?, String?) = sharedState.withLock { state in
            var streamTokens = state.confirmedTokenIds
            streamTokens.append(contentsOf: state.provisionalTokenIds)
            let fallbackBody: String?
            if streamTokens.isEmpty {
                fallbackBody = nil
            } else {
                let parsed = QwenStreamingTextMerger.parseQwenHeader(tokenizer.decode(tokens: streamTokens))
                fallbackBody = parsed.body.isEmpty ? nil : parsed.body
            }
            return (fallbackBody, state.detectedLanguage)
        }

        var rollingLanguage = initialDetectedLanguage

        for (idx, window) in windows.enumerated() {
            if Task.isCancelled { return }

            let audioFeatures = window.features
            let numAudioTokens = audioFeatures.dim(0)
            if numAudioTokens <= 0 { continue }

            let startTime = Date()
            let decoded = decodeWindowWithRecovery(
                model: model,
                tokenizer: tokenizer,
                audioFeatures: audioFeatures,
                energy: window.energy,
                confirmedCount: 0,
                config: params.config,
                priorDetectedLanguage: rollingLanguage
            )
            if Task.isCancelled { return }

            let decodeTime = Date().timeIntervalSince(startTime)
            totalDecodeTime += decodeTime
            totalGeneratedTokens += decoded.tokenIds.count

            let selectedBody: String
            if !decoded.body.isEmpty {
                selectedBody = decoded.body
                if params.config.language == nil, let lang = decoded.language {
                    rollingLanguage = lang
                }
            } else if idx == 0, let fallback = streamedFallbackForFirstWindow, !fallback.isEmpty {
                selectedBody = fallback
            } else {
                selectedBody = ""
            }

            let capturedLang = rollingLanguage
            let emittedCompleted: String = sharedState.withLock { state in
                if params.config.language == nil, let lang = capturedLang {
                    state.detectedLanguage = lang
                }
                if !selectedBody.isEmpty {
                    Self.appendText(selectedBody, to: &state.completedText)
                }
                state.confirmedTokenIds = []
                state.provisionalTokenIds = []
                state.provisionalFirstSeen = []
                state.provisionalAgreementCounts = []
                state.confirmedText = ""
                return QwenStreamingTextMerger.formatWithLanguageHeader(
                    state.completedText,
                    detectedLanguage: state.detectedLanguage,
                    forcedLanguage: params.config.language
                )
            }

            continuation?.yield(.displayUpdate(
                confirmedText: emittedCompleted,
                provisionalText: ""
            ))
        }

        Memory.clearCache()

        let totalAudioSeconds = Double(params.totalSamples) / 16000.0
        let tps = totalDecodeTime > 0 ? Double(totalGeneratedTokens) / totalDecodeTime : 0
        continuation?.yield(.stats(StreamingStats(
            encodedWindowCount: params.encodedWindowCount,
            totalAudioSeconds: totalAudioSeconds,
            tokensPerSecond: tps,
            realTimeFactor: 0,
            peakMemoryGB: Double(Memory.peakMemory) / 1e9
        )))
    }

    public func stop() {
        stop(trailingSamples: [])
    }

    func stop(trailingSamples: [Float]) {
        sessionLock.withLock { _ in
            guard isActive else { return }
            isActive = false

            if !trailingSamples.isEmpty {
                totalSamplesFed += trailingSamples.count
                if let melOutput = melProcessor.processRawLogMel(samples: trailingSamples) {
                    _ = encoder.feed(
                        melFrames: melOutput.logMel,
                        frameMeanSquares: melOutput.frameMeanSquares
                    )
                }
            }

            let inFlightDecode = decodeTask
            decodeTask = nil

            stopTask?.cancel()
            stopTask = Task.detached { [self] in
                await finishStop(waitingFor: inFlightDecode)
            }
        }
    }

    private func finishStop(waitingFor inFlightDecode: Task<Void, Never>?) async {
        if let inFlightDecode {
            _ = await inFlightDecode.value
        }

        if Task.isCancelled {
            return
        }

        let snapshot: StopSnapshot = sessionLock.withLock { _ in
            if let melOutput = melProcessor.flushRawLogMel() {
                _ = encoder.feed(
                    melFrames: melOutput.logMel,
                    frameMeanSquares: melOutput.frameMeanSquares
                )
            }

            let completedWindows: [(features: MLXArray, energy: StreamingEncoder.WindowAudioEnergy?)]
            if config.finalizeCompletedWindows {
                completedWindows = encoder.drainNewlyEncodedWindowsWithEnergy()
                frozenWindowCount = encoder.encodedWindowCount
            } else {
                completedWindows = []
                // Freeze any windows completed since last decode
                freezeCompletedWindowsLocked()
            }

            let continuation = self.continuation
            let totalSamples = totalSamplesFed
            let encodedWindowCount = encoder.encodedWindowCount

            let pairedCompleted: [(features: MaterializedArray, energy: StreamingEncoder.WindowAudioEnergy?)]?
            if completedWindows.isEmpty {
                pairedCompleted = nil
            } else {
                let mats = materialize(completedWindows.map(\.features))
                pairedCompleted = zip(mats, completedWindows.map(\.energy)).map {
                    (features: $0, energy: $1)
                }
            }

            if let pending = encoder.encodePendingWithEnergy(),
               pending.features.dim(0) > 0,
               model.tokenizer != nil
            {
                let confirmedCount = shared.withLock { $0.confirmedTokenIds.count }
                return StopSnapshot(
                    continuation: continuation,
                    completedWindows: pairedCompleted,
                    pendingAudioFeatures: pending.features.materialized(),
                    pendingAudioEnergy: pending.energy,
                    confirmedCount: confirmedCount,
                    totalSamples: totalSamples,
                    encodedWindowCount: encodedWindowCount,
                    fallbackFinalText: nil
                )
            }

            let fallbackFinalText = shared.withLock { state in
                if !state.provisionalTokenIds.isEmpty {
                    state.confirmedTokenIds.append(contentsOf: state.provisionalTokenIds)
                    state.provisionalTokenIds = []
                    state.provisionalFirstSeen = []
                    state.provisionalAgreementCounts = []
                }
                if let tokenizer = model.tokenizer, !state.confirmedTokenIds.isEmpty {
                    let parsed = QwenStreamingTextMerger.parseQwenHeader(tokenizer.decode(tokens: state.confirmedTokenIds))
                    if config.language == nil, let lang = parsed.language {
                        state.detectedLanguage = lang
                    }
                    state.confirmedText = parsed.body
                }
                let finalBody = Self.concatText(state.completedText, state.confirmedText)
                return QwenStreamingTextMerger.formatWithLanguageHeader(
                    finalBody,
                    detectedLanguage: state.detectedLanguage,
                    forcedLanguage: config.language
                )
            }

            return StopSnapshot(
                continuation: continuation,
                completedWindows: pairedCompleted,
                pendingAudioFeatures: nil,
                pendingAudioEnergy: nil,
                confirmedCount: 0,
                totalSamples: totalSamples,
                encodedWindowCount: encodedWindowCount,
                fallbackFinalText: fallbackFinalText
            )
        }

        if Task.isCancelled {
            return
        }

        if let completedWindows = snapshot.completedWindows,
           !completedWindows.isEmpty,
           let tokenizer = model.tokenizer
        {
            var rollingLanguage = shared.withLock { $0.detectedLanguage }
            for window in completedWindows {
                if Task.isCancelled { return }

                let audioFeatures = window.features
                if audioFeatures.dim(0) <= 0 { continue }
                let decoded = Self.decodeWindowWithRecovery(
                    model: model,
                    tokenizer: tokenizer,
                    audioFeatures: audioFeatures,
                    energy: window.energy,
                    confirmedCount: 0,
                    config: config,
                    priorDetectedLanguage: rollingLanguage
                )
                if Task.isCancelled { return }

                if config.language == nil, let lang = decoded.language {
                    rollingLanguage = lang
                }

                let capturedLang = rollingLanguage
                shared.withLock { state in
                    if config.language == nil, let lang = capturedLang {
                        state.detectedLanguage = lang
                    }
                    if !decoded.body.isEmpty {
                        Self.appendText(decoded.body, to: &state.completedText)
                    }
                    state.confirmedTokenIds = []
                    state.provisionalTokenIds = []
                    state.provisionalFirstSeen = []
                    state.provisionalAgreementCounts = []
                    state.confirmedText = ""
                }
            }

            Memory.clearCache()
        }

        let finalText: String
        if let audioFeatures = snapshot.pendingAudioFeatures,
           let tokenizer = model.tokenizer
        {
            let priorLang = shared.withLock { $0.detectedLanguage }
            let startTime = Date()
            let decoded = Self.decodeWindowWithRecovery(
                model: model,
                tokenizer: tokenizer,
                audioFeatures: audioFeatures,
                energy: snapshot.pendingAudioEnergy,
                confirmedCount: snapshot.confirmedCount,
                config: config,
                priorDetectedLanguage: priorLang
            )
            if Task.isCancelled {
                return
            }

            let decodeTime = Date().timeIntervalSince(startTime)
            Memory.clearCache()

            finalText = shared.withLock { state in
                if config.language == nil, let lang = decoded.language {
                    state.detectedLanguage = lang
                }
                state.confirmedTokenIds = decoded.tokenIds
                state.provisionalTokenIds = []
                state.provisionalFirstSeen = []
                state.provisionalAgreementCounts = []
                state.confirmedText = decoded.body
                let body = decoded.body.isEmpty
                    ? state.completedText
                    : Self.concatText(state.completedText, decoded.body)
                return QwenStreamingTextMerger.formatWithLanguageHeader(
                    body,
                    detectedLanguage: state.detectedLanguage,
                    forcedLanguage: config.language
                )
            }

            let totalAudioSeconds = Double(snapshot.totalSamples) / 16000.0
            let tps = decodeTime > 0 ? Double(decoded.tokenIds.count) / decodeTime : 0
            snapshot.continuation?.yield(.stats(StreamingStats(
                encodedWindowCount: snapshot.encodedWindowCount,
                totalAudioSeconds: totalAudioSeconds,
                tokensPerSecond: tps,
                realTimeFactor: 0,
                peakMemoryGB: Double(Memory.peakMemory) / 1e9
            )))
        } else {
            finalText = snapshot.fallbackFinalText ?? shared.withLock { state in
                if !state.provisionalTokenIds.isEmpty {
                    state.confirmedTokenIds.append(contentsOf: state.provisionalTokenIds)
                    state.provisionalTokenIds = []
                    state.provisionalFirstSeen = []
                    state.provisionalAgreementCounts = []
                }
                if let tokenizer = model.tokenizer, !state.confirmedTokenIds.isEmpty {
                    let parsed = QwenStreamingTextMerger.parseQwenHeader(tokenizer.decode(tokens: state.confirmedTokenIds))
                    if config.language == nil, let lang = parsed.language {
                        state.detectedLanguage = lang
                    }
                    state.confirmedText = parsed.body
                }
                let body = Self.concatText(state.completedText, state.confirmedText)
                return QwenStreamingTextMerger.formatWithLanguageHeader(
                    body,
                    detectedLanguage: state.detectedLanguage,
                    forcedLanguage: config.language
                )
            }
        }

        if Task.isCancelled {
            return
        }

        snapshot.continuation?.yield(.ended(fullText: finalText))
        snapshot.continuation?.finish()

        sessionLock.withLock { _ in
            self.continuation = nil
            stopTask = nil
            encoder.reset()
            melProcessor.reset()
            boundaryFastDecodeUntil = nil
        }

        Memory.clearCache()
    }

    public func cancel() {
        sessionLock.withLock { _ in
            isActive = false
            decodeTask?.cancel()
            decodeTask = nil
            stopTask?.cancel()
            stopTask = nil
            continuation?.finish()
            continuation = nil
            encoder.reset()
            melProcessor.reset()
            boundaryFastDecodeUntil = nil
        }
    }

    private static func decodeWindowWithRecovery(
        model: Qwen3ASRModel,
        tokenizer: any Tokenizers.Tokenizer,
        audioFeatures: MLXArray,
        energy: StreamingEncoder.WindowAudioEnergy?,
        confirmedCount: Int,
        config: StreamingConfig,
        priorDetectedLanguage: String?
    ) -> (tokenIds: [Int], language: String?, body: String) {
        let primaryTokens = decodeAllTokenIds(
            model: model,
            audioFeatures: audioFeatures,
            confirmedCount: confirmedCount,
            config: config
        )
        if Task.isCancelled { return ([], nil, "") }

        let primaryParsed = QwenStreamingTextMerger.parseQwenHeader(tokenizer.decode(tokens: primaryTokens))
        let primaryBody = primaryParsed.body.trimmingCharacters(in: .whitespacesAndNewlines)
        if !primaryBody.isEmpty {
            return (primaryTokens, primaryParsed.language, primaryBody)
        }

        guard energy?.hasLikelySpeech == true else {
            return ([], nil, "")
        }

        let validPrior = priorDetectedLanguage.flatMap { lang -> String? in
            let trimmed = lang.trimmingCharacters(in: .whitespacesAndNewlines)
            return (!trimmed.isEmpty && trimmed.lowercased() != "none") ? trimmed : nil
        }

        // Retry A: force the previously detected session language when language was auto and model emitted language None.
        if config.language == nil, let priorLang = validPrior {
            let retryATokens = decodeAllTokenIds(
                model: model,
                audioFeatures: audioFeatures,
                confirmedCount: 0,
                config: config,
                languageOverride: priorLang
            )
            if Task.isCancelled { return ([], nil, "") }
            let retryAParsed = QwenStreamingTextMerger.parseQwenHeader(tokenizer.decode(tokens: retryATokens))
            let retryABody = retryAParsed.body.trimmingCharacters(in: .whitespacesAndNewlines)
            if !retryABody.isEmpty {
                return (retryATokens, retryAParsed.language ?? priorLang, retryABody)
            }
        }

        // Retry B: drop hotword/context prompt when English-heavy hotwords skew language detection on a short tail window.
        if !config.context.isEmpty {
            let forcedOrPrior = config.language ?? validPrior
            let retryBTokens = decodeAllTokenIds(
                model: model,
                audioFeatures: audioFeatures,
                confirmedCount: 0,
                config: config,
                languageOverride: forcedOrPrior,
                contextOverride: ""
            )
            if Task.isCancelled { return ([], nil, "") }
            let retryBParsed = QwenStreamingTextMerger.parseQwenHeader(tokenizer.decode(tokens: retryBTokens))
            let retryBBody = retryBParsed.body.trimmingCharacters(in: .whitespacesAndNewlines)
            if !retryBBody.isEmpty {
                return (retryBTokens, retryBParsed.language ?? forcedOrPrior, retryBBody)
            }
        }

        return ([], nil, "")
    }

    private static func decodeAllTokenIds(
        model: Qwen3ASRModel,
        audioFeatures: MLXArray,
        confirmedCount: Int,
        config: StreamingConfig,
        languageOverride: String? = nil,
        contextOverride: String? = nil
    ) -> [Int] {
        if Task.isCancelled { return [] }

        let numAudioTokens = audioFeatures.dim(0)
        let eosTokenIds = [151645, 151643]

        let inputIds = model.buildPrompt(
            numAudioTokens: numAudioTokens,
            context: contextOverride ?? config.context,
            language: languageOverride ?? config.language
        )

        let embeds = model.model.embedTokens(inputIds)
        let inputsEmbeds = model.mergeAudioFeatures(
            inputsEmbeds: embeds,
            audioFeatures: audioFeatures.asType(embeds.dtype),
            inputIds: inputIds
        )

        let cache = model.makeCache()
        var logits = model.callAsFunction(
            inputIds: inputIds,
            inputEmbeddings: inputsEmbeds,
            cache: cache
        )
        eval(logits)

        let windowedSeconds = Double(numAudioTokens) / 13.0
        let estimatedTotalTokens = max(48, Int(ceil(windowedSeconds * 18.0)))
        let maxTokens = min(
            config.maxTokensPerPass,
            max(estimatedTotalTokens, confirmedCount + 48)
        )

        var allTokenIds: [Int] = []
        allTokenIds.reserveCapacity(maxTokens)

        for _ in 0..<maxTokens {
            if Task.isCancelled { return [] }

            var lastLogits = logits[0..., -1, 0...]
            if config.temperature > 0 {
                lastLogits = lastLogits / config.temperature
            }
            let nextToken = lastLogits.argMax(axis: -1).item(Int.self)

            if eosTokenIds.contains(nextToken) { break }
            allTokenIds.append(nextToken)

            let nextTokenArray = MLXArray([Int32(nextToken)]).expandedDimensions(axis: 0)
            logits = model.callAsFunction(inputIds: nextTokenArray, cache: cache)
            eval(logits)
        }

        return allTokenIds
    }
}
