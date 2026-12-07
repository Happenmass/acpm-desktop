// Copyright © 2026 Apple Inc.

import Foundation
import MLX

/// Additive extension protocol for resumable MTP drafters that can advance their
/// private cache chunk-by-chunk alongside target prefill, avoiding full-prompt
/// hidden-state and vocabulary-logit materialization.
public protocol ChunkedResumableMTPDrafterModel: ResumableMTPDrafterModel {
    /// Stream a target prompt chunk into the drafter's private cache.
    ///
    /// - Returns: A detached contiguous `[B, 1, hidden]` boundary hidden state
    ///   for the final token of `chunkTokens`, or `nil` if alignment fails.
    func advanceDrafterChunk(
        target: any LanguageModel,
        chunkTokens: MLXArray,
        chunkTargetHidden: MLXArray,
        incomingBoundaryHidden: MLXArray?,
        positionDeltas: MLXArray?,
        state: inout MTPDrafterState
    ) -> MLXArray?

    /// Prime the first speculative seed from the canonical boundary hidden
    /// state and the target's sampled bonus token.
    func primeDrafterBonus(
        target: any LanguageModel,
        bonusToken: MLXArray,
        boundaryHidden: MLXArray,
        positionDeltas: MLXArray?,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> Bool
}

package func prefillChunkRanges(total: Int, prefill: PrefillParameters) -> [Range<Int>] {
    guard total > 0 else { return [] }
    guard let chunkLen = prefill.chunkLength(forChunking: total) else {
        return [0 ..< total]
    }
    let step = max(1, chunkLen)
    var ranges: [Range<Int>] = []
    ranges.reserveCapacity((total + step - 1) / step)
    var start = 0
    while start < total {
        let end = min(start + step, total)
        ranges.append(start ..< end)
        start = end
    }
    return ranges
}

/// Shared chunk-streaming driver used by both `prefillResumableMTPPrefix` and
/// `MTPSpeculativeTokenIterator.prepareStreamingResumableMTP`.
///
/// Even if the drafter fails or becomes misaligned mid-prefill, this driver
/// flips `drafterActive = false` and finishes prefilling all remaining chunks
/// into `cache` so the target KV cache is never left truncated.
package func streamChunkedMTPChunks(
    target: any LanguageModel,
    drafter: any ChunkedResumableMTPDrafterModel,
    batchTokens: MLXArray,
    ranges: [Range<Int>],
    cache: [KVCache],
    drafterState: inout MTPDrafterState,
    incomingBoundaryHidden: MLXArray?,
    drafterInitiallyActive: Bool,
    targetState: inout LMOutput.State?,
    persistentStateFilter: (LMOutput.State?) -> LMOutput.State?,
    commitProcessedTokens: (Int) -> Void = { _ in },
    onProgress: (Int) -> Void = { _ in },
    clearCachePerChunk: Bool = true
) throws -> (boundaryHidden: MLXArray?, drafterActive: Bool) {
    var boundaryHidden = incomingBoundaryHidden
    var drafterActive = drafterInitiallyActive

    for range in ranges {
        try Task.checkCancellation()
        autoreleasepool {
            let chunkTokens = batchTokens[0..., range]
            let currentPersistent = persistentStateFilter(targetState)
            let chunkHidden: MLXArray?
            let positionDeltas: MLXArray?

            if drafterActive {
                if drafter.targetLayerIds == nil,
                    currentPersistent == nil,
                    let hiddenModel = target as? any HiddenStateLanguageModel
                {
                    chunkHidden = hiddenModel.hiddenStates(chunkTokens, cache: cache)
                    positionDeltas = nil
                } else {
                    var chunkState = currentPersistent ?? LMOutput.State()
                    chunkState[mtpEmitFlagKey] = true
                    chunkState[mtpTargetLayerIdsKey] = drafter.targetLayerIds
                    let out = target.nextTokenLogits(
                        LMInput.Text(tokens: chunkTokens),
                        cache: cache,
                        state: chunkState)
                    targetState = persistentStateFilter(out.state)
                    chunkHidden = out.state?[mtpLastHiddenStatesKey]
                    positionDeltas = out.state?[mtpPositionDeltasKey]
                }
            } else {
                let out = target.nextTokenLogits(
                    LMInput.Text(tokens: chunkTokens),
                    cache: cache,
                    state: currentPersistent)
                targetState = persistentStateFilter(out.state)
                chunkHidden = nil
                positionDeltas = nil
            }
            commitProcessedTokens(range.count)

            if drafterActive {
                if let chunkHidden,
                    chunkHidden.dim(1) >= range.count,
                    let nextBoundary = drafter.advanceDrafterChunk(
                        target: target,
                        chunkTokens: chunkTokens,
                        chunkTargetHidden: chunkHidden,
                        incomingBoundaryHidden: boundaryHidden,
                        positionDeltas: positionDeltas,
                        state: &drafterState)
                {
                    boundaryHidden = nextBoundary
                    eval(cache)
                    eval(drafterState.cache)
                    eval(nextBoundary)
                } else {
                    drafterActive = false
                    boundaryHidden = nil
                    eval(cache)
                }
            } else {
                eval(cache)
            }

            onProgress(range.upperBound)
            if clearCachePerChunk {
                Memory.clearCache()
            }
        }
    }

    return (boundaryHidden: boundaryHidden, drafterActive: drafterActive)
}

/// Stream a prompt or suffix into both `target`'s KV cache and `drafter`'s
/// private cache in balanced chunks, without projecting intermediate chunks
/// through the vocabulary head or fabricating a dummy bonus token.
///
/// Guarantees `cache` receives all `tokens` even when drafter alignment fails
/// (`nil` return), so prefix caches never store half-populated target KV state.
public func prefillResumableMTPPrefix(
    target: any LanguageModel,
    drafter: any ChunkedResumableMTPDrafterModel,
    tokens: MLXArray,
    cache: [KVCache],
    baseContinuation: MTPDrafterContinuation? = nil,
    parameters: GenerateParameters = .init()
) throws -> MTPDrafterContinuation? {
    let batchTokens = normalizedMTPTokenBatch(tokens)
    let total = batchTokens.dim(-1)
    guard total > 0 else { return baseContinuation?.copy() }

    let leaves = KVCacheTree.leaves(in: cache)
    let attentionLeaves = leaves.filter(\.isAttentionCache)
    let trackedOffsets = attentionLeaves.isEmpty
        ? leaves.map(\.cache.offset)
        : attentionLeaves.map(\.cache.offset)
    let targetCacheOffset = trackedOffsets.min() ?? 0
    let targetOffsetsAligned = trackedOffsets.allSatisfy { $0 == targetCacheOffset }

    var drafterState: MTPDrafterState
    var boundaryHidden: MLXArray?
    var targetProcessedTotal: Int
    var drafterActive: Bool

    if let base = baseContinuation {
        let copied = base.copy()
        drafterState = copied.state
        boundaryHidden = copied.targetBoundaryHidden
        targetProcessedTotal = copied.targetProcessedTokenCount + total
        drafterActive =
            copied.targetProcessedTokenCount == targetCacheOffset
            && targetOffsetsAligned
            && drafterState.proposalAppended == 0
            && drafterState.cache.allSatisfy { $0.offset == drafterState.nextPosition }
            && copied.targetBoundaryHidden.dim(1) == 1
    } else {
        drafterState = drafter.makeState(parameters: parameters)
        boundaryHidden = nil
        targetProcessedTotal = total
        drafterActive = targetCacheOffset == 0 && targetOffsetsAligned
    }

    let ranges = prefillChunkRanges(total: total, prefill: parameters.prefill)
    var targetState: LMOutput.State? = nil
    let streamResult = try streamChunkedMTPChunks(
        target: target,
        drafter: drafter,
        batchTokens: batchTokens,
        ranges: ranges,
        cache: cache,
        drafterState: &drafterState,
        incomingBoundaryHidden: boundaryHidden,
        drafterInitiallyActive: drafterActive,
        targetState: &targetState,
        persistentStateFilter: { $0 },
        clearCachePerChunk: ranges.count > 1)

    Stream.defaultStream.synchronize()
    guard streamResult.drafterActive, let finalBoundary = streamResult.boundaryHidden else {
        return nil
    }
    return MTPDrafterContinuation(
        state: drafterState,
        targetBoundaryHidden: finalBoundary,
        targetProcessedTokenCount: targetProcessedTotal)
}
