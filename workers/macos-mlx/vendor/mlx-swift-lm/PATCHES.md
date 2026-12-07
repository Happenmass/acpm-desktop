# Vendored `mlx-swift-lm` Patches

- Upstream source: `ml-explore/mlx-swift-lm` version `3.33.0` (trimmed to `MLXLMCommon` and `MLXLLM` only; `Tests/`, `IntegrationTesting/`, `MLXVLM`, `MLXEmbedders`, `MLXRerankers`, `MLXFoundationModels`, `MLXGuidedGeneration`, `MLXCXGrammar`, `MLXHuggingFace*`, `BenchmarkHelpers`, `IntegrationTestHelpers`, `MLXScriptedLM` removed).
- Patch 1 (`Libraries/MLXLMCommon/MTPDrafterModel.swift`): Made `MTPDrafterContinuation` (`state`, `targetBoundaryHidden`, `targetProcessedTokenCount`, `init`) `public` and added `public func copy() -> MTPDrafterContinuation`.
- Patch 2 (`Libraries/MLXLMCommon/MTPSpeculativeTokenIterator.swift`): Added `mtpContinuation: MTPDrafterContinuation? = nil` parameter to public `init(...)` and exposed `public mutating func finalizeSpeculativeGeneration()`.
- Patch 3 (`Libraries/MLXLLM/Models/Qwen35.swift`): Updated `nextTokenLogits` (`lastTokenOnly`) so prefill with `mtpEmitFlagKey` still emits full `hiddenStates` while allowing `quantizedVocabularyProjectionInput` to slice redundant prefix rows before the vocabulary projection.
