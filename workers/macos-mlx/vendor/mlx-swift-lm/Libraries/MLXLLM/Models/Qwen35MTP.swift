// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen35MTPPredictor: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding?
    @ModuleInfo(key: "fc") var fc: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen35DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "pre_fc_norm_embedding") var preFCNormEmbedding: RMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFCNormHidden: RMSNorm

    init(_ args: Qwen35TextConfiguration) {
        var mtpArgs = args
        mtpArgs.hiddenLayers = max(args.mtpNumHiddenLayers, 1)
        mtpArgs.fullAttentionInterval = 1
        let layerTypes = Array(
            repeating: HybridAttentionSchedule.fullAttention, count: mtpArgs.hiddenLayers)
        mtpArgs.layerTypes = layerTypes
        mtpArgs.resolvedLayerTypes = layerTypes

        if args.mtpUseDedicatedEmbeddings {
            _embedTokens.wrappedValue = Embedding(
                embeddingCount: args.vocabularySize,
                dimensions: args.hiddenSize
            )
        }
        _fc.wrappedValue = Linear(args.hiddenSize * 2, args.hiddenSize, bias: false)
        _layers.wrappedValue = (0 ..< mtpArgs.hiddenLayers).map {
            Qwen35DecoderLayer(mtpArgs, layerIdx: $0, forceFullAttention: true)
        }
        _norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _preFCNormEmbedding.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _preFCNormHidden.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    func newCache() -> [KVCache] {
        layers.map { _ in KVCacheSimple() }
    }

    func callAsFunction(
        inputsEmbeds: MLXArray,
        hiddenStates previousHidden: MLXArray,
        cache: [KVCache],
        positionOffset: Int
    ) -> MLXArray {
        var hiddenStates = concatenated(
            [preFCNormEmbedding(inputsEmbeds), preFCNormHidden(previousHidden)], axis: -1)
        hiddenStates = fc(hiddenStates)

        precondition(cache.count == layers.count, "Qwen MTP cache/layer count mismatch")
        for (layer, layerCache) in zip(layers, cache) {
            let faMask = createAttentionMask(h: hiddenStates, cache: layerCache)
            hiddenStates = layer(
                hiddenStates,
                attentionMask: faMask,
                ssmMask: nil,
                cache: layerCache,
                positionOffset: positionOffset)
        }

        return norm(hiddenStates)
    }
}

public final class Qwen35MTPDraftModel: Module, ChunkedResumableMTPDrafterModel {
    public let configuration: Qwen35TextConfiguration
    public let maximumBlockSize: Int? = 2
    public let requiresSharedTargetKV = false
    public let requiresPromptPrefill = true
    public let requiresGreedySampling = true
    private let checkpointPolicy: Qwen35CheckpointPolicy

    @ModuleInfo(key: "mtp") var mtp: Qwen35MTPPredictor

    public convenience init(
        _ configuration: Qwen35TextConfiguration,
        preconvertedNorms: Bool = false
    ) {
        self.init(
            configuration,
            checkpointPolicy: .init(
                modelType: configuration.modelType,
                preconvertedNorms: preconvertedNorms))
    }

    private init(
        _ configuration: Qwen35TextConfiguration, checkpointPolicy: Qwen35CheckpointPolicy
    ) {
        self.configuration = configuration
        self.checkpointPolicy = checkpointPolicy
        _mtp.wrappedValue = Qwen35MTPPredictor(configuration)
        super.init()
    }

    public convenience init(
        _ configuration: Qwen35Configuration,
        preconvertedNorms: Bool = false
    ) {
        self.init(
            configuration.textConfig,
            checkpointPolicy: .init(
                modelType: configuration.modelType,
                preconvertedNorms: preconvertedNorms))
    }

    public func validateCompatibility(with target: any LanguageModel) throws {
        let targetConfiguration: Qwen35TextConfiguration
        switch target {
        case let target as Qwen35Model:
            targetConfiguration = target.languageModel.configuration
        case let target as Qwen35TextModel:
            targetConfiguration = target.configuration
        default:
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Qwen35MTPDraftModel",
                expected: "a Qwen3.5 text target",
                actual: String(describing: type(of: target))
            )
        }

        guard
            targetConfiguration.hiddenSize == configuration.hiddenSize,
            targetConfiguration.vocabularySize == configuration.vocabularySize
        else {
            throw MTPDrafterCompatibilityError.incompatibleTarget(
                drafter: "Qwen35MTPDraftModel",
                expected: "a Qwen3.5 text target with hidden size \(configuration.hiddenSize) "
                    + "and vocabulary size \(configuration.vocabularySize)",
                actual: "\(type(of: target)) with hidden size \(targetConfiguration.hiddenSize) "
                    + "and vocabulary size \(targetConfiguration.vocabularySize)"
            )
        }
    }

    public func makeState(parameters: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: mtp.newCache())
    }

    public func advanceDrafterChunk(
        target: any LanguageModel,
        chunkTokens: MLXArray,
        chunkTargetHidden: MLXArray,
        incomingBoundaryHidden: MLXArray?,
        positionDeltas _: MLXArray?,
        state: inout MTPDrafterState
    ) -> MLXArray? {
        let chunk = normalizedMTPTokenBatch(chunkTokens)
        let chunkLength = chunk.dim(-1)
        guard chunkLength > 0,
            chunkTargetHidden.dim(1) >= chunkLength,
            state.proposalAppended == 0,
            state.cache.allSatisfy({ $0.offset == state.nextPosition })
        else { return nil }

        let nextBoundary = contiguous(
            chunkTargetHidden[0..., (chunkLength - 1) ..< chunkLength, 0...])
        let (targetEmbedTokens, _) = targetEmbeddingAndHead(target)
        let inputEmbedding = mtp.embedTokens ?? targetEmbedTokens

        if let incomingBoundaryHidden {
            guard incomingBoundaryHidden.dim(1) == 1 else { return nil }
            let hiddens: MLXArray
            if chunkLength == 1 {
                hiddens = incomingBoundaryHidden
            } else {
                hiddens = concatenated(
                    [incomingBoundaryHidden, chunkTargetHidden[0..., ..<(chunkLength - 1), 0...]],
                    axis: 1)
            }
            _ = mtp(
                inputsEmbeds: inputEmbedding(chunk),
                hiddenStates: hiddens,
                cache: state.cache,
                positionOffset: state.nextPosition)
            state.nextPosition += chunkLength
        } else {
            guard state.nextPosition == 0 else { return nil }
            if chunkLength > 1 {
                let shiftedTokens = chunk[0..., 1...]
                let hiddens = chunkTargetHidden[0..., ..<(chunkLength - 1), 0...]
                _ = mtp(
                    inputsEmbeds: inputEmbedding(shiftedTokens),
                    hiddenStates: hiddens,
                    cache: state.cache,
                    positionOffset: 0)
                state.nextPosition = chunkLength - 1
            }
        }

        state.seedToken = nil
        state.seedHidden = nil
        state.proposalAppended = 0
        guard state.cache.allSatisfy({ $0.offset == state.nextPosition }) else {
            return nil
        }
        return nextBoundary
    }

    public func primeDrafterBonus(
        target: any LanguageModel,
        bonusToken: MLXArray,
        boundaryHidden: MLXArray,
        positionDeltas _: MLXArray?,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> Bool {
        guard boundaryHidden.dim(1) == 1,
            state.proposalAppended == 0,
            state.cache.allSatisfy({ $0.offset == state.nextPosition })
        else { return false }

        let (targetEmbedTokens, lmHead) = targetEmbeddingAndHead(target)
        let inputEmbedding = mtp.embedTokens ?? targetEmbedTokens
        let bonus = normalizedMTPColumn(bonusToken)
        let mtpHidden = mtp(
            inputsEmbeds: inputEmbedding(bonus),
            hiddenStates: boundaryHidden,
            cache: state.cache,
            positionOffset: state.nextPosition)
        state.nextPosition += 1
        state.seedHidden = contiguous(mtpHidden[0..., (-1)..., 0...])
        state.seedToken = sampleMTPSeed(
            hidden: state.seedHidden!, targetEmbedTokens: targetEmbedTokens,
            lmHead: lmHead, sampler: sampler)
        state.proposalAppended = 0
        return state.cache.allSatisfy { $0.offset == state.nextPosition }
    }

    public func prepareDrafterState(
        target: any LanguageModel,
        promptTokens: MLXArray,
        targetHidden: MLXArray,
        firstBonus: MLXArray,
        positionDeltas: MLXArray?,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        let prompt = normalizedMTPTokenBatch(promptTokens)
        guard prompt.dim(-1) > 0 else { return }
        state.nextPosition = 0
        guard
            let boundary = advanceDrafterChunk(
                target: target,
                chunkTokens: prompt,
                chunkTargetHidden: targetHidden,
                incomingBoundaryHidden: nil,
                positionDeltas: positionDeltas,
                state: &state)
        else { return }
        _ = primeDrafterBonus(
            target: target,
            bonusToken: firstBonus,
            boundaryHidden: boundary,
            positionDeltas: positionDeltas,
            state: &state,
            sampler: sampler)
    }

    public func finalizeDrafterState(
        target _: any LanguageModel,
        targetBoundaryHidden _: MLXArray,
        targetProcessedTokenCount: Int,
        discardedTargetTokens: Int,
        positionDeltas _: MLXArray?,
        state: inout MTPDrafterState
    ) -> Bool {
        finalizeShiftedMTPDrafterState(
            targetProcessedTokenCount: targetProcessedTokenCount,
            discardedTargetTokens: discardedTargetTokens,
            state: &state)
    }

    public func resumeDrafterState(
        target: any LanguageModel,
        suffixTokens: MLXArray,
        suffixTargetHidden: MLXArray,
        targetBoundaryHidden: MLXArray,
        firstBonus: MLXArray,
        positionDeltas: MLXArray?,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> Bool {
        guard
            let nextBoundary = advanceDrafterChunk(
                target: target,
                chunkTokens: suffixTokens,
                chunkTargetHidden: suffixTargetHidden,
                incomingBoundaryHidden: targetBoundaryHidden,
                positionDeltas: positionDeltas,
                state: &state)
        else { return false }
        return primeDrafterBonus(
            target: target,
            bonusToken: firstBonus,
            boundaryHidden: nextBoundary,
            positionDeltas: positionDeltas,
            state: &state,
            sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel,
        lastToken: MLXArray,
        lastHidden: MLXArray,
        sharedKV: [String: (MLXArray, MLXArray)],
        positionDeltas: MLXArray?,
        queryOffset: Int,
        blockSize: Int,
        sampler: any LogitSampler
    ) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(
            target: target,
            lastToken: lastToken,
            lastHidden: lastHidden,
            sharedKV: sharedKV,
            positionDeltas: positionDeltas,
            queryOffset: queryOffset,
            blockSize: blockSize,
            state: &state,
            sampler: sampler)
    }

    public func draftBlock(
        target: any LanguageModel,
        lastToken: MLXArray,
        lastHidden: MLXArray,
        sharedKV _: [String: (MLXArray, MLXArray)],
        positionDeltas _: MLXArray?,
        queryOffset: Int,
        blockSize: Int,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> MLXArray {
        let (targetEmbedTokens, lmHead) = targetEmbeddingAndHead(target)
        let inputEmbedding = mtp.embedTokens ?? targetEmbedTokens

        if let seed = state.seedToken {
            state.seedToken = nil
            state.seedHidden = nil
            state.proposalAppended = 0
            return seed
        }

        state.proposalAppended = blockSize - 1
        let proposed = draftMTPTokenBlock(
            targetEmbedTokens: targetEmbedTokens,
            lmHead: lmHead,
            inputEmbedding: inputEmbedding,
            lastToken: lastToken,
            lastHidden: lastHidden,
            queryOffset: queryOffset,
            blockSize: blockSize,
            sampler: sampler,
            cache: state.cache
        ) { inputsEmbeds, hiddenStates, cache, positionOffset in
            mtp(
                inputsEmbeds: inputsEmbeds,
                hiddenStates: hiddenStates,
                cache: cache,
                positionOffset: positionOffset)
        }
        state.nextPosition += state.proposalAppended
        return proposed
    }

    public func commitDrafterState(
        target: any LanguageModel,
        targetHidden: MLXArray,
        draftTokens: MLXArray,
        acceptedCount: Int,
        finalToken: MLXArray,
        positionDeltas _: MLXArray?,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        let keepAppended = Swift.min(acceptedCount, state.proposalAppended)
        let trim = state.proposalAppended - keepAppended
        if trim > 0 {
            trimPromptCache(state.cache, numTokens: trim)
            state.nextPosition -= trim
        }

        var tokens = [MLXArray]()
        var hiddens = [MLXArray]()
        for index in keepAppended ..< acceptedCount {
            tokens.append(draftTokens[0..., index ..< (index + 1)])
            hiddens.append(targetHidden[0..., index ..< (index + 1), 0...])
        }
        tokens.append(normalizedMTPColumn(finalToken))
        hiddens.append(targetHidden[0..., acceptedCount ..< (acceptedCount + 1), 0...])

        let (targetEmbedTokens, lmHead) = targetEmbeddingAndHead(target)
        let inputEmbedding = mtp.embedTokens ?? targetEmbedTokens
        let committedTokens = concatenated(tokens, axis: 1)
        let committedHidden = concatenated(hiddens, axis: 1)
        let mtpHidden = mtp(
            inputsEmbeds: inputEmbedding(committedTokens),
            hiddenStates: committedHidden,
            cache: state.cache,
            positionOffset: state.nextPosition)
        state.nextPosition += committedTokens.dim(1)
        state.seedHidden = contiguous(mtpHidden[0..., (-1)..., 0...])
        state.seedToken = sampleMTPSeed(
            hidden: state.seedHidden!, targetEmbedTokens: targetEmbedTokens,
            lmHead: lmHead, sampler: sampler)
        state.proposalAppended = 0
    }

    public var excludedCheckpointNamespaces: [String] {
        checkpointPolicy.excludedCheckpointNamespaces
    }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        try checkpointPolicy.prepare(
            checkpoint, mtpNumHiddenLayers: configuration.mtpNumHiddenLayers,
            numExperts: configuration.numExperts)
    }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try sanitize(weights: weights, metadata: [:])
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) throws -> [String:
        MLXArray]
    {
        try prepareCheckpoint(.init(weights: weights, metadata: metadata)).weights
    }

    private func targetEmbeddingAndHead(_ target: any LanguageModel) -> (Embedding, Linear?) {
        if let model = target as? Qwen35Model {
            return (model.languageModel.model.embedTokens, model.languageModel.lmHead)
        }
        if let model = target as? Qwen35TextModel {
            return (model.model.embedTokens, model.lmHead)
        }
        fatalError(
            "Qwen35MTPDraftModel requires a Qwen35 target, got \(type(of: target))")
    }
}

extension Qwen35MTPDraftModel: ModelConversionMetadataProvider {
    public var modelConversionMetadata: [String: String] {
        [Qwen35CheckpointPolicy.normMetadataKey: "scale"]
    }
}
