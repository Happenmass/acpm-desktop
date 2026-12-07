@testable import EngineLLM
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
import WorkerCore

struct MTPChunkedPrefillTests {
    private static func emitHiddenStates(
        target: Qwen35TextModel,
        tokens: MLXArray,
        cache: [KVCache]
    ) -> MLXArray {
        var emit = LMOutput.State()
        emit[mtpEmitFlagKey] = true
        let out = target.nextTokenLogits(
            LMInput.Text(tokens: tokens[.newAxis, 0...]),
            cache: cache,
            state: emit
        )
        return out.state![mtpLastHiddenStatesKey]!
    }

    private static func makeSyntheticQwen35Config() throws -> Qwen35TextConfiguration {
        let json = """
        {
          "model_type": "qwen3_5_text",
          "hidden_size": 64,
          "num_hidden_layers": 2,
          "intermediate_size": 128,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 32,
          "linear_num_value_heads": 2,
          "linear_num_key_heads": 2,
          "linear_key_head_dim": 32,
          "linear_value_head_dim": 32,
          "linear_conv_kernel_dim": 4,
          "vocab_size": 128,
          "full_attention_interval": 2,
          "layer_types": ["linear_attention", "full_attention"],
          "mtp_num_hidden_layers": 1,
          "mtp_use_dedicated_embeddings": false,
          "tie_word_embeddings": true
        }
        """
        return try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
    }

    @Test func chunkedMTPPrefillAndResumeMatchesOneShotAndPlainGreedy() throws {
        if let metallibURL = MetallibLocator.resolveMetallibURL() {
            GPU.metallib = metallibURL
        }
        let config = try Self.makeSyntheticQwen35Config()
        let target = Qwen35TextModel(config)
        let drafter = Qwen35MTPDraftModel(config, preconvertedNorms: true)
        eval(target)
        eval(drafter)

        let promptInts = [1, 5, 9, 12, 3, 7, 15, 22, 4, 8]
        let suffixInts = [11, 14, 19, 2, 6, 10]
        let promptTokens = MLXArray(promptInts.map(Int32.init))
        let suffixTokens = MLXArray(suffixInts.map(Int32.init))
        let bonus = MLXArray([Int32(25)])
        let secondBonus = MLXArray([Int32(31)])
        let sampler = ArgMaxSampler()

        // 1. One-shot cold + finalize + resume
        let oneShotCache = try target.newCache(parameters: nil)
        let oneShotHidden = Self.emitHiddenStates(target: target, tokens: promptTokens, cache: oneShotCache)
        var oneShotState = drafter.makeState(parameters: nil)
        drafter.prepareDrafterState(
            target: target,
            promptTokens: promptTokens,
            targetHidden: oneShotHidden,
            firstBonus: bonus,
            positionDeltas: nil,
            state: &oneShotState,
            sampler: sampler
        )
        let oneShotSeed = oneShotState.seedToken!.item(Int.self)
        let finalizedOK = drafter.finalizeDrafterState(
            target: target,
            targetBoundaryHidden: contiguous(oneShotHidden[0..., (-1)..., 0...]),
            targetProcessedTokenCount: promptInts.count,
            discardedTargetTokens: 0,
            positionDeltas: nil,
            state: &oneShotState
        )
        #expect(finalizedOK)
        #expect(oneShotState.nextPosition == promptInts.count - 1)

        let oneShotSuffixHidden = Self.emitHiddenStates(target: target, tokens: suffixTokens, cache: oneShotCache)
        let resumedOK = drafter.resumeDrafterState(
            target: target,
            suffixTokens: suffixTokens,
            suffixTargetHidden: oneShotSuffixHidden,
            targetBoundaryHidden: contiguous(oneShotHidden[0..., (-1)..., 0...]),
            firstBonus: secondBonus,
            positionDeltas: nil,
            state: &oneShotState,
            sampler: sampler
        )
        #expect(resumedOK)
        let oneShotResumedSeed = oneShotState.seedToken!.item(Int.self)

        // 2. Streaming chunked prefix prefill + resume (stepSize = 4, 3)
        let chunkedCache = try target.newCache(parameters: nil)
        var coldParams = GenerateParameters(maxTokens: 8, temperature: 0.0)
        coldParams.prefill = PrefillParameters(stepSize: 4, chunking: .balanced)
        let coldCont = try prefillResumableMTPPrefix(
            target: target,
            drafter: drafter,
            tokens: promptTokens,
            cache: chunkedCache,
            baseContinuation: nil,
            parameters: coldParams
        )
        let cont = try #require(coldCont)
        #expect(cont.targetProcessedTokenCount == promptInts.count)
        #expect(cont.targetBoundaryHidden.shape == [1, 1, 64])
        #expect(cont.state.nextPosition == promptInts.count - 1)
        #expect(cont.state.cache.allSatisfy { $0.offset == promptInts.count - 1 })
        let chunkedCacheCopy = chunkedCache.map { $0.copy() }

        var coldPrimed = cont.copy().state
        let primedColdOK = drafter.primeDrafterBonus(
            target: target,
            bonusToken: bonus,
            boundaryHidden: cont.targetBoundaryHidden,
            positionDeltas: nil,
            state: &coldPrimed,
            sampler: sampler
        )
        #expect(primedColdOK)
        #expect(coldPrimed.seedToken!.item(Int.self) == oneShotSeed)

        // Stream suffix over warm continuation
        var warmParams = GenerateParameters(maxTokens: 8, temperature: 0.0)
        warmParams.prefill = PrefillParameters(stepSize: 3, chunking: .balanced)
        let warmCont = try prefillResumableMTPPrefix(
            target: target,
            drafter: drafter,
            tokens: suffixTokens,
            cache: chunkedCache,
            baseContinuation: cont,
            parameters: warmParams
        )
        let cont2 = try #require(warmCont)
        #expect(cont2.targetProcessedTokenCount == promptInts.count + suffixInts.count)
        #expect(cont2.state.nextPosition == promptInts.count + suffixInts.count - 1)

        var warmPrimed = cont2.copy().state
        let primedWarmOK = drafter.primeDrafterBonus(
            target: target,
            bonusToken: secondBonus,
            boundaryHidden: cont2.targetBoundaryHidden,
            positionDeltas: nil,
            state: &warmPrimed,
            sampler: sampler
        )
        #expect(primedWarmOK)
        #expect(warmPrimed.seedToken!.item(Int.self) == oneShotResumedSeed)

        // 3. Explicit m=1 cold first chunk followed by m=3 second chunk vs 4-token one-shot
        let m1Tokens = MLXArray([Int32(1), 5, 9, 12])
        let m1OneShotCache = try target.newCache(parameters: nil)
        let m1OneShotHidden = Self.emitHiddenStates(target: target, tokens: m1Tokens, cache: m1OneShotCache)
        var m1OneShotState = drafter.makeState(parameters: nil)
        drafter.prepareDrafterState(
            target: target,
            promptTokens: m1Tokens,
            targetHidden: m1OneShotHidden,
            firstBonus: bonus,
            positionDeltas: nil,
            state: &m1OneShotState,
            sampler: sampler
        )

        let m1StreamCache = try target.newCache(parameters: nil)
        var m1Params = GenerateParameters(maxTokens: 8, temperature: 0.0)
        m1Params.prefill = PrefillParameters(stepSize: 1, chunking: .remainder)
        let m1Cont = try #require(try prefillResumableMTPPrefix(
            target: target,
            drafter: drafter,
            tokens: m1Tokens,
            cache: m1StreamCache,
            baseContinuation: nil,
            parameters: m1Params
        ))
        var m1Primed = m1Cont.copy().state
        #expect(drafter.primeDrafterBonus(
            target: target,
            bonusToken: bonus,
            boundaryHidden: m1Cont.targetBoundaryHidden,
            positionDeltas: nil,
            state: &m1Primed,
            sampler: sampler
        ))
        #expect(m1Primed.seedToken!.item(Int.self) == m1OneShotState.seedToken!.item(Int.self))

        // 4. End-to-end MTPSpeculativeTokenIterator (chunked stepSize=4) matches plain TokenIterator greedy output
        let fullInputTokens = MLXArray((promptInts + suffixInts).map(Int32.init))
        var genParams = GenerateParameters(maxTokens: 10, temperature: 0.0)
        genParams.prefill = PrefillParameters(stepSize: 4, chunking: .balanced)

        let plainIter = try TokenIterator(
            input: LMInput(tokens: fullInputTokens),
            model: target,
            parameters: genParams
        )
        let plainTokens = Array(plainIter)

        let mtpIter = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: fullInputTokens),
            mainModel: target,
            drafter: drafter,
            parameters: genParams,
            blockSize: 2
        )
        let mtpTokens = Array(mtpIter)
        #expect(mtpTokens == plainTokens)

        // 5. End-to-end warm continuation + chunked suffix prefill inside MTPSpeculativeTokenIterator
        var warmGenParams = warmParams
        warmGenParams.maxTokens = genParams.maxTokens
        let warmMtpIter = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: suffixTokens),
            mainModel: target,
            drafter: drafter,
            mainCache: chunkedCacheCopy,
            mtpContinuation: cont.copy(),
            parameters: warmGenParams,
            blockSize: 2
        )
        var warmGenerated: [Int] = []
        var warmIter = warmMtpIter
        while let tok = warmIter.next() {
            warmGenerated.append(tok)
        }
        #expect(warmGenerated == plainTokens)
        #expect(warmIter.passthroughReason == nil)
    }

    @Test func prefillResumableMTPPrefixCompletesTargetCacheOnDrafterMisalignment() throws {
        if let metallibURL = MetallibLocator.resolveMetallibURL() {
            GPU.metallib = metallibURL
        }
        let config = try Self.makeSyntheticQwen35Config()
        let target = Qwen35TextModel(config)
        let drafter = Qwen35MTPDraftModel(config, preconvertedNorms: true)
        eval(target)
        eval(drafter)

        let promptInts = [1, 5, 9, 12, 3, 7, 15, 22, 4, 8]
        let suffixInts = [11, 14, 19, 2, 6, 10]
        let promptTokens = MLXArray(promptInts.map(Int32.init))
        let suffixTokens = MLXArray(suffixInts.map(Int32.init))

        // Deliberately pre-advance target cache beyond drafter expectation so prefill falls back cleanly.
        let corruptedBase = MTPDrafterContinuation(
            state: MTPDrafterState(cache: drafter.makeState(parameters: nil).cache, nextPosition: 99),
            targetBoundaryHidden: MLXArray.zeros([1, 1, 64]),
            targetProcessedTokenCount: 0
        )

        let cache = try target.newCache(parameters: nil)
        var params = GenerateParameters(maxTokens: 10, temperature: 0.0)
        params.prefill = PrefillParameters(stepSize: 4, chunking: .balanced)

        let resultCont = try prefillResumableMTPPrefix(
            target: target,
            drafter: drafter,
            tokens: promptTokens,
            cache: cache,
            baseContinuation: corruptedBase,
            parameters: params
        )
        #expect(resultCont == nil)
        // Target KV cache MUST still have processed all prompt tokens instead of being truncated.
        let attentionCaches = cache.filter { !($0 is MambaCache) }
        #expect(!attentionCaches.isEmpty)
        #expect(attentionCaches.allSatisfy { $0.offset == promptInts.count })

        let fullPlain = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray((promptInts + suffixInts).map(Int32.init))),
            model: target,
            parameters: params
        ))
        let resumedPlain = Array(try TokenIterator(
            input: LMInput(tokens: suffixTokens),
            model: target,
            cache: cache,
            parameters: params
        ))
        #expect(resumedPlain == fullPlain)
    }

    @Test func prefixCacheBoxEnforcesLimitsAndPreservesExistingOnOversizedUpdate() {
        let mb = 1024 * 1024
        let box = PrefixCacheBox(maxSlots: 4, maxTotalBytes: 512 * mb)

        #expect(box.put(PrefixCacheEntry(key: "a", enableThinking: true, prefixTokens: [1], cache: [], estimatedBytes: 200 * mb)))
        #expect(box.put(PrefixCacheEntry(key: "b", enableThinking: true, prefixTokens: [2], cache: [], estimatedBytes: 200 * mb)))
        #expect(box.count == 2)
        #expect(box.currentTotalBytes == 400 * mb)

        // Touch "a" so "b" becomes LRU.
        #expect(box.get("a") != nil)

        // Adding 200 MB exceeds 512 MB cap -> evicts "b", keeps "a".
        #expect(box.put(PrefixCacheEntry(key: "c", enableThinking: true, prefixTokens: [3], cache: [], estimatedBytes: 200 * mb)))
        #expect(box.get("b") == nil)
        #expect(box.get("a") != nil)
        #expect(box.get("c") != nil)
        #expect(box.currentTotalBytes == 400 * mb)

        // Oversized update on EXISTING key "a" (> 512 MB) returns false and preserves old "a"!
        let storedHuge = box.put(PrefixCacheEntry(key: "a", enableThinking: true, prefixTokens: [1, 9], cache: [], estimatedBytes: 600 * mb))
        #expect(!storedHuge)
        #expect(box.get("a")?.prefixTokens == [1])
        #expect(box.count == 2)

        // Slot-count eviction with small entries.
        box.clear()
        for i in 1 ... 5 {
            #expect(box.put(PrefixCacheEntry(key: "k\(i)", enableThinking: false, prefixTokens: [i], cache: [], estimatedBytes: 10 * mb)))
        }
        #expect(box.count == 4)
        #expect(box.get("k1") == nil)
        #expect(box.get("k5") != nil)
    }
}
