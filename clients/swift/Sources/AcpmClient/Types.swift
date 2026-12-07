import Foundation

public enum Priority: String, Codable, Sendable {
    case interactive
    case normal
    case batch
}

public enum AcpmErrorCode: String, Codable, Sendable {
    case invalidRequest = "INVALID_REQUEST"
    case unauthorized = "UNAUTHORIZED"
    case forbidden = "FORBIDDEN"
    case notFound = "NOT_FOUND"
    case audioValidationFailed = "AUDIO_VALIDATION_FAILED"
    case modelNotInstalled = "MODEL_NOT_INSTALLED"
    case unsupportedPlatform = "UNSUPPORTED_PLATFORM"
    case insufficientMemory = "INSUFFICIENT_MEMORY"
    case schedulerBusy = "SCHEDULER_BUSY"
    case queueTimeout = "QUEUE_TIMEOUT"
    case workerCrashed = "WORKER_CRASHED"
    case inferenceFailed = "INFERENCE_FAILED"
    case cancelled = "CANCELLED"
    case notImplemented = "NOT_IMPLEMENTED"
}

public struct AcpmError: Error, Codable, Sendable, Equatable {
    public let code: AcpmErrorCode
    public let message: String
    public let requestId: String
    public let stage: String
    public let detail: String
    public let nativeCode: String?
    public let elapsedMs: Int64
    public let retryable: Bool

    enum CodingKeys: String, CodingKey {
        case code
        case message
        case requestId = "request_id"
        case stage
        case detail
        case nativeCode = "native_code"
        case elapsedMs = "elapsed_ms"
        case retryable
    }
}

public struct ApiErrorEnvelope: Codable, Sendable {
    public let error: AcpmError
}

public struct TimingMetrics: Codable, Sendable, Equatable {
    public let queueMs: Double?
    public let modelLoadMs: Double?
    public let prefillMs: Double?
    public let decodeMs: Double?
    public let kvCacheHit: Bool?
    public let voiceCacheHit: Bool?
    public let speculativeProposedTokens: Int?
    public let speculativeAcceptedTokens: Int?
    public let speculativePassthroughReason: String?

    enum CodingKeys: String, CodingKey {
        case queueMs = "queue_ms"
        case modelLoadMs = "model_load_ms"
        case prefillMs = "prefill_ms"
        case decodeMs = "decode_ms"
        case kvCacheHit = "kv_cache_hit"
        case voiceCacheHit = "voice_cache_hit"
        case speculativeProposedTokens = "speculative_proposed_tokens"
        case speculativeAcceptedTokens = "speculative_accepted_tokens"
        case speculativePassthroughReason = "speculative_passthrough_reason"
    }
}

public struct ChatMessage: Codable, Sendable, Equatable {
    public let role: String
    public let content: String
    public let reasoningContent: String?

    enum CodingKeys: String, CodingKey {
        case role
        case content
        case reasoningContent = "reasoning_content"
    }

    public init(role: String, content: String, reasoningContent: String? = nil) {
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
    }
}

public struct ChatCompletionRequest: Codable, Sendable {
    public let model: String
    public let messages: [ChatMessage]
    public let stream: Bool
    public let temperature: Float?
    public let maxTokens: Int?
    public let separateReasoning: Bool
    public let promptCacheKey: String?

    enum CodingKeys: String, CodingKey {
        case model
        case messages
        case stream
        case temperature
        case maxTokens = "max_tokens"
        case separateReasoning = "separate_reasoning"
        case promptCacheKey = "prompt_cache_key"
    }

    public init(
        model: String = "yanmo-correct-4b-cot",
        messages: [ChatMessage],
        stream: Bool = false,
        temperature: Float? = 0.0,
        maxTokens: Int? = 512,
        separateReasoning: Bool = true,
        promptCacheKey: String? = nil
    ) {
        self.model = model
        self.messages = messages
        self.stream = stream
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.separateReasoning = separateReasoning
        self.promptCacheKey = promptCacheKey
    }
}

public struct ChatChoice: Codable, Sendable, Equatable {
    public let index: Int
    public let message: ChatMessage
    public let finishReason: String

    enum CodingKeys: String, CodingKey {
        case index
        case message
        case finishReason = "finish_reason"
    }
}

public struct ChatCompletionResponse: Codable, Sendable, Equatable {
    public let id: String
    public let object: String
    public let created: Int64
    public let model: String
    public let choices: [ChatChoice]
    public let xAcpmTiming: TimingMetrics?

    enum CodingKeys: String, CodingKey {
        case id
        case object
        case created
        case model
        case choices
        case xAcpmTiming = "x_acpm_timing"
    }
}

public struct ChatStreamDelta: Sendable, Equatable {
    public let reasoningContent: String?
    public let content: String?
    public let finishReason: String?

    public init(
        reasoningContent: String? = nil,
        content: String? = nil,
        finishReason: String? = nil
    ) {
        self.reasoningContent = reasoningContent
        self.content = content
        self.finishReason = finishReason
    }
}

public struct PrewarmRequest: Codable, Sendable, Equatable {
    public let models: [String]
    public let promptCacheKeys: [String]?

    enum CodingKeys: String, CodingKey {
        case models
        case promptCacheKeys = "prompt_cache_keys"
    }

    public init(models: [String], promptCacheKeys: [String]? = nil) {
        self.models = models
        self.promptCacheKeys = promptCacheKeys
    }
}

public struct TranscriptionRequest: Codable, Sendable {
    public let model: String
    public let filePath: String
    public let language: String?
    public let vadFilter: Bool
    public let timestamps: Bool
    public let prompt: String?

    enum CodingKeys: String, CodingKey {
        case model
        case filePath = "file_path"
        case language
        case vadFilter = "vad_filter"
        case timestamps
        case prompt
    }

    public init(
        model: String = "qwen3-asr-0.6b",
        filePath: String,
        language: String? = "auto",
        vadFilter: Bool = true,
        timestamps: Bool = true,
        prompt: String? = nil
    ) {
        self.model = model
        self.filePath = filePath
        self.language = language
        self.vadFilter = vadFilter
        self.timestamps = timestamps
        self.prompt = prompt
    }
}

public struct TranscriptSegment: Codable, Sendable, Equatable {
    public let startMs: Int64
    public let endMs: Int64
    public let text: String

    enum CodingKeys: String, CodingKey {
        case startMs = "start_ms"
        case endMs = "end_ms"
        case text
    }
}

public struct TranscriptionResponse: Codable, Sendable, Equatable {
    public let text: String
    public let language: String?
    public let durationMs: Int64
    public let segments: [TranscriptSegment]
    public let xAcpmTiming: TimingMetrics?

    enum CodingKeys: String, CodingKey {
        case text
        case language
        case durationMs = "duration_ms"
        case segments
        case xAcpmTiming = "x_acpm_timing"
    }
}

public struct SpeechRequest: Codable, Sendable {
    public let model: String
    public let input: String
    public let voice: String?
    public let instruct: String?
    public let referenceAudio: String?
    public let referenceText: String?
    public let xVectorOnlyMode: Bool
    public let speed: Float?
    public let responseFormat: String
    public let outputPath: String?
    public let voiceClipId: String?
    public let voiceTags: [String]
    public let excludeClipIds: [String]
    public let excludeSource: String?

    enum CodingKeys: String, CodingKey {
        case model
        case input
        case voice
        case instruct
        case referenceAudio = "reference_audio"
        case referenceText = "reference_text"
        case xVectorOnlyMode = "x_vector_only_mode"
        case speed
        case responseFormat = "response_format"
        case outputPath = "output_path"
        case voiceClipId = "voice_clip_id"
        case voiceTags = "voice_tags"
        case excludeClipIds = "exclude_clip_ids"
        case excludeSource = "exclude_source"
    }

    public init(
        model: String = "qwen3-tts-1.7b",
        input: String,
        voice: String? = nil,
        instruct: String? = nil,
        referenceAudio: String? = nil,
        referenceText: String? = nil,
        xVectorOnlyMode: Bool = false,
        speed: Float? = 1.0,
        responseFormat: String = "wav",
        outputPath: String? = nil,
        voiceClipId: String? = nil,
        voiceTags: [String] = [],
        excludeClipIds: [String] = [],
        excludeSource: String? = nil
    ) {
        self.model = model
        self.input = input
        self.voice = voice
        self.instruct = instruct
        self.referenceAudio = referenceAudio
        self.referenceText = referenceText
        self.xVectorOnlyMode = xVectorOnlyMode
        self.speed = speed
        self.responseFormat = responseFormat
        self.outputPath = outputPath
        self.voiceClipId = voiceClipId
        self.voiceTags = voiceTags
        self.excludeClipIds = excludeClipIds
        self.excludeSource = excludeSource
    }
}

public struct SpeechAudioResponse: Sendable, Equatable {
    public let data: Data
    public let durationMs: Int64?
    public let decodeMs: Double?
    public let voiceCacheHit: Bool?
    public let matchedClipId: String?
    public let matchedClipScore: Float?

    public init(
        data: Data,
        durationMs: Int64? = nil,
        decodeMs: Double? = nil,
        voiceCacheHit: Bool? = nil,
        matchedClipId: String? = nil,
        matchedClipScore: Float? = nil
    ) {
        self.data = data
        self.durationMs = durationMs
        self.decodeMs = decodeMs
        self.voiceCacheHit = voiceCacheHit
        self.matchedClipId = matchedClipId
        self.matchedClipScore = matchedClipScore
    }
}

public struct SpeechFileResponse: Codable, Sendable, Equatable {
    public let outputPath: String
    public let bytes: UInt64
    public let sampleRate: Int
    public let durationMs: Int64
    public let voiceCacheHit: Bool
    public let matchedClipId: String?
    public let matchedClipScore: Float?
    public let xAcpmTiming: TimingMetrics?

    enum CodingKeys: String, CodingKey {
        case outputPath = "output_path"
        case bytes
        case sampleRate = "sample_rate"
        case durationMs = "duration_ms"
        case voiceCacheHit = "voice_cache_hit"
        case matchedClipId = "matched_clip_id"
        case matchedClipScore = "matched_clip_score"
        case xAcpmTiming = "x_acpm_timing"
    }
}

public struct VoiceProfile: Codable, Sendable, Equatable, Identifiable {
    public var id: String { voiceId }
    public let voiceId: String
    public let name: String
    public let referenceText: String?
    public let language: String?
    public let notes: String?
    public let durationMs: Int64
    public let sha256: String
    public let createdAt: String
    public let clipCount: Int
    public let totalDurationMs: Int64
    public let defaultClipId: String?
    public let tags: [String]
    public let updatedAt: String?

    enum CodingKeys: String, CodingKey {
        case voiceId = "voice_id"
        case name
        case referenceText = "reference_text"
        case language
        case notes
        case durationMs = "duration_ms"
        case sha256
        case createdAt = "created_at"
        case clipCount = "clip_count"
        case totalDurationMs = "total_duration_ms"
        case defaultClipId = "default_clip_id"
        case tags
        case updatedAt = "updated_at"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        voiceId = try c.decode(String.self, forKey: .voiceId)
        name = try c.decode(String.self, forKey: .name)
        referenceText = try c.decodeIfPresent(String.self, forKey: .referenceText)
        language = try c.decodeIfPresent(String.self, forKey: .language)
        notes = try c.decodeIfPresent(String.self, forKey: .notes)
        durationMs = try c.decodeIfPresent(Int64.self, forKey: .durationMs) ?? 0
        sha256 = try c.decodeIfPresent(String.self, forKey: .sha256) ?? ""
        createdAt = try c.decode(String.self, forKey: .createdAt)
        clipCount = try c.decodeIfPresent(Int.self, forKey: .clipCount) ?? 0
        totalDurationMs = try c.decodeIfPresent(Int64.self, forKey: .totalDurationMs) ?? durationMs
        defaultClipId = try c.decodeIfPresent(String.self, forKey: .defaultClipId)
        tags = try c.decodeIfPresent([String].self, forKey: .tags) ?? []
        updatedAt = try c.decodeIfPresent(String.self, forKey: .updatedAt)
    }
}

public struct VoiceClip: Codable, Sendable, Equatable, Identifiable {
    public var id: String { clipId }
    public let clipId: String
    public let referenceText: String?
    public let matchText: String?
    public let tags: [String]
    public let style: String?
    public let source: String?
    public let notes: String?
    public let qualityScore: Float?
    public let enabled: Bool
    public let isDefault: Bool
    public let durationMs: Int64
    public let sha256: String
    public let createdAt: String

    enum CodingKeys: String, CodingKey {
        case clipId = "clip_id"
        case referenceText = "reference_text"
        case matchText = "match_text"
        case tags
        case style
        case source
        case notes
        case qualityScore = "quality_score"
        case enabled
        case isDefault = "is_default"
        case durationMs = "duration_ms"
        case sha256
        case createdAt = "created_at"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        clipId = try c.decode(String.self, forKey: .clipId)
        referenceText = try c.decodeIfPresent(String.self, forKey: .referenceText)
        matchText = try c.decodeIfPresent(String.self, forKey: .matchText)
        tags = try c.decodeIfPresent([String].self, forKey: .tags) ?? []
        style = try c.decodeIfPresent(String.self, forKey: .style)
        source = try c.decodeIfPresent(String.self, forKey: .source)
        notes = try c.decodeIfPresent(String.self, forKey: .notes)
        qualityScore = try c.decodeIfPresent(Float.self, forKey: .qualityScore)
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        isDefault = try c.decodeIfPresent(Bool.self, forKey: .isDefault) ?? false
        durationMs = try c.decodeIfPresent(Int64.self, forKey: .durationMs) ?? 0
        sha256 = try c.decodeIfPresent(String.self, forKey: .sha256) ?? ""
        createdAt = try c.decode(String.self, forKey: .createdAt)
    }
}

public struct VoiceDetailResponse: Codable, Sendable, Equatable {
    public let voice: VoiceProfile
    public let clips: [VoiceClip]
}

public struct VoicesListResponse: Codable, Sendable, Equatable {
    public let voices: [VoiceProfile]
}

public struct CreateVoiceRequest: Codable, Sendable, Equatable {
    public let name: String
    public let referenceAudio: String?
    public let referenceText: String?
    public let matchText: String?
    public let language: String?
    public let notes: String?
    public let tags: [String]
    public let style: String?
    public let source: String?
    public let qualityScore: Float?
    public let trimSilence: Bool
    public let autoTranscribe: Bool

    enum CodingKeys: String, CodingKey {
        case name
        case referenceAudio = "reference_audio"
        case referenceText = "reference_text"
        case matchText = "match_text"
        case language
        case notes
        case tags
        case style
        case source
        case qualityScore = "quality_score"
        case trimSilence = "trim_silence"
        case autoTranscribe = "auto_transcribe"
    }

    public init(
        name: String,
        referenceAudio: String? = nil,
        referenceText: String? = nil,
        matchText: String? = nil,
        language: String? = nil,
        notes: String? = nil,
        tags: [String] = [],
        style: String? = nil,
        source: String? = nil,
        qualityScore: Float? = nil,
        trimSilence: Bool = false,
        autoTranscribe: Bool = false
    ) {
        self.name = name
        self.referenceAudio = referenceAudio
        self.referenceText = referenceText
        self.matchText = matchText
        self.language = language
        self.notes = notes
        self.tags = tags
        self.style = style
        self.source = source
        self.qualityScore = qualityScore
        self.trimSilence = trimSilence
        self.autoTranscribe = autoTranscribe
    }
}

public struct UpdateVoiceRequest: Codable, Sendable, Equatable {
    public let name: String?
    public let language: String?
    public let notes: String?
    public let defaultClipId: String?

    enum CodingKeys: String, CodingKey {
        case name
        case language
        case notes
        case defaultClipId = "default_clip_id"
    }

    public init(
        name: String? = nil,
        language: String? = nil,
        notes: String? = nil,
        defaultClipId: String? = nil
    ) {
        self.name = name
        self.language = language
        self.notes = notes
        self.defaultClipId = defaultClipId
    }
}

public struct AddVoiceClipItem: Codable, Sendable, Equatable {
    public let referenceAudio: String
    public let referenceText: String?
    public let matchText: String?
    public let tags: [String]
    public let style: String?
    public let source: String?
    public let notes: String?
    public let qualityScore: Float?
    public let trimSilence: Bool
    public let autoTranscribe: Bool
    public let setDefault: Bool
    public let updateIfDuplicate: Bool

    enum CodingKeys: String, CodingKey {
        case referenceAudio = "reference_audio"
        case referenceText = "reference_text"
        case matchText = "match_text"
        case tags
        case style
        case source
        case notes
        case qualityScore = "quality_score"
        case trimSilence = "trim_silence"
        case autoTranscribe = "auto_transcribe"
        case setDefault = "set_default"
        case updateIfDuplicate = "update_if_duplicate"
    }

    public init(
        referenceAudio: String,
        referenceText: String? = nil,
        matchText: String? = nil,
        tags: [String] = [],
        style: String? = nil,
        source: String? = nil,
        notes: String? = nil,
        qualityScore: Float? = nil,
        trimSilence: Bool = false,
        autoTranscribe: Bool = false,
        setDefault: Bool = false,
        updateIfDuplicate: Bool = false
    ) {
        self.referenceAudio = referenceAudio
        self.referenceText = referenceText
        self.matchText = matchText
        self.tags = tags
        self.style = style
        self.source = source
        self.notes = notes
        self.qualityScore = qualityScore
        self.trimSilence = trimSilence
        self.autoTranscribe = autoTranscribe
        self.setDefault = setDefault
        self.updateIfDuplicate = updateIfDuplicate
    }
}

public struct AddVoiceClipsRequest: Codable, Sendable, Equatable {
    public let clips: [AddVoiceClipItem]?

    public init(clips: [AddVoiceClipItem]) {
        self.clips = clips
    }
}

public struct VoiceImportError: Codable, Sendable, Equatable {
    public let item: String
    public let code: String
    public let message: String
}

public struct AddVoiceClipsResponse: Codable, Sendable, Equatable {
    public let voice: VoiceProfile
    public let added: [VoiceClip]
    public let deduplicated: [VoiceClip]
    public let errors: [VoiceImportError]
}

public struct UpdateVoiceClipRequest: Codable, Sendable, Equatable {
    public let referenceText: String?
    public let matchText: String?
    public let tags: [String]?
    public let style: String?
    public let source: String?
    public let notes: String?
    public let qualityScore: Float?
    public let enabled: Bool?
    public let setDefault: Bool?

    enum CodingKeys: String, CodingKey {
        case referenceText = "reference_text"
        case matchText = "match_text"
        case tags
        case style
        case source
        case notes
        case qualityScore = "quality_score"
        case enabled
        case setDefault = "set_default"
    }

    public init(
        referenceText: String? = nil,
        matchText: String? = nil,
        tags: [String]? = nil,
        style: String? = nil,
        source: String? = nil,
        notes: String? = nil,
        qualityScore: Float? = nil,
        enabled: Bool? = nil,
        setDefault: Bool? = nil
    ) {
        self.referenceText = referenceText
        self.matchText = matchText
        self.tags = tags
        self.style = style
        self.source = source
        self.notes = notes
        self.qualityScore = qualityScore
        self.enabled = enabled
        self.setDefault = setDefault
    }
}

public struct ImportVoiceClipsRequest: Codable, Sendable, Equatable {
    public let indexPath: String?
    public let dirPath: String?
    public let baseDir: String?
    public let trimSilence: Bool
    public let autoTranscribe: Bool
    public let updateIfDuplicate: Bool
    public let defaultTags: [String]

    enum CodingKeys: String, CodingKey {
        case indexPath = "index_path"
        case dirPath = "dir_path"
        case baseDir = "base_dir"
        case trimSilence = "trim_silence"
        case autoTranscribe = "auto_transcribe"
        case updateIfDuplicate = "update_if_duplicate"
        case defaultTags = "default_tags"
    }

    public init(
        indexPath: String? = nil,
        dirPath: String? = nil,
        baseDir: String? = nil,
        trimSilence: Bool = false,
        autoTranscribe: Bool = false,
        updateIfDuplicate: Bool = false,
        defaultTags: [String] = []
    ) {
        self.indexPath = indexPath
        self.dirPath = dirPath
        self.baseDir = baseDir
        self.trimSilence = trimSilence
        self.autoTranscribe = autoTranscribe
        self.updateIfDuplicate = updateIfDuplicate
        self.defaultTags = defaultTags
    }
}

public struct ImportVoiceClipsResponse: Codable, Sendable, Equatable {
    public let voice: VoiceProfile
    public let importedCount: Int
    public let deduplicatedCount: Int
    public let failedCount: Int
    public let importedClipIds: [String]
    public let errors: [VoiceImportError]

    enum CodingKeys: String, CodingKey {
        case voice
        case importedCount = "imported_count"
        case deduplicatedCount = "deduplicated_count"
        case failedCount = "failed_count"
        case importedClipIds = "imported_clip_ids"
        case errors
    }
}

public struct VoiceMatchRequest: Codable, Sendable, Equatable {
    public let text: String
    public let tags: [String]
    public let style: String?
    public let excludeClipIds: [String]
    public let excludeSource: String?
    public let topK: Int?

    enum CodingKeys: String, CodingKey {
        case text
        case tags
        case style
        case excludeClipIds = "exclude_clip_ids"
        case excludeSource = "exclude_source"
        case topK = "top_k"
    }

    public init(
        text: String,
        tags: [String] = [],
        style: String? = nil,
        excludeClipIds: [String] = [],
        excludeSource: String? = nil,
        topK: Int? = 5
    ) {
        self.text = text
        self.tags = tags
        self.style = style
        self.excludeClipIds = excludeClipIds
        self.excludeSource = excludeSource
        self.topK = topK
    }
}

public struct VoiceMatchCandidate: Codable, Sendable, Equatable, Identifiable {
    public var id: String { clipId }
    public let clipId: String
    public let score: Float
    public let lexicalScore: Float
    public let structureScore: Float
    public let tagBonus: Float
    public let qualityBonus: Float
    public let referenceText: String?
    public let matchText: String?
    public let tags: [String]
    public let style: String?
    public let source: String?
    public let durationMs: Int64

    enum CodingKeys: String, CodingKey {
        case clipId = "clip_id"
        case score
        case lexicalScore = "lexical_score"
        case structureScore = "structure_score"
        case tagBonus = "tag_bonus"
        case qualityBonus = "quality_bonus"
        case referenceText = "reference_text"
        case matchText = "match_text"
        case tags
        case style
        case source
        case durationMs = "duration_ms"
    }
}

public struct VoiceMatchResponse: Codable, Sendable, Equatable {
    public let voiceId: String
    public let fallbackUsed: Bool
    public let candidates: [VoiceMatchCandidate]

    enum CodingKeys: String, CodingKey {
        case voiceId = "voice_id"
        case fallbackUsed = "fallback_used"
        case candidates
    }
}

public struct VadRequest: Codable, Sendable, Equatable {
    public let model: String
    public let filePath: String
    public let minSpeechMs: Int64?
    public let minSilenceMs: Int64?

    enum CodingKeys: String, CodingKey {
        case model
        case filePath = "file_path"
        case minSpeechMs = "min_speech_ms"
        case minSilenceMs = "min_silence_ms"
    }

    public init(
        model: String = "speech-vad-pyannote",
        filePath: String,
        minSpeechMs: Int64? = nil,
        minSilenceMs: Int64? = nil
    ) {
        self.model = model
        self.filePath = filePath
        self.minSpeechMs = minSpeechMs
        self.minSilenceMs = minSilenceMs
    }
}

public struct VadSegment: Codable, Sendable, Equatable {
    public let startMs: Int64
    public let endMs: Int64

    enum CodingKeys: String, CodingKey {
        case startMs = "start_ms"
        case endMs = "end_ms"
    }

    public init(startMs: Int64, endMs: Int64) {
        self.startMs = startMs
        self.endMs = endMs
    }
}

public struct VadResponse: Codable, Sendable, Equatable {
    public let segments: [VadSegment]
    public let durationMs: Int64
    public let xAcpmTiming: TimingMetrics?

    enum CodingKeys: String, CodingKey {
        case segments
        case durationMs = "duration_ms"
        case xAcpmTiming = "x_acpm_timing"
    }
}

public struct ShotDetectionRequest: Codable, Sendable, Equatable {
    public let model: String
    public let filePath: String
    public let threshold: Float?
    public let minShotFrames: Int?
    public let detectBlack: Bool
    public let includePredictions: Bool

    enum CodingKeys: String, CodingKey {
        case model
        case filePath = "file_path"
        case threshold
        case minShotFrames = "min_shot_frames"
        case detectBlack = "detect_black"
        case includePredictions = "include_predictions"
    }

    public init(
        model: String = "video-shot-transnetv2",
        filePath: String,
        threshold: Float? = nil,
        minShotFrames: Int? = nil,
        detectBlack: Bool = true,
        includePredictions: Bool = false
    ) {
        self.model = model
        self.filePath = filePath
        self.threshold = threshold
        self.minShotFrames = minShotFrames
        self.detectBlack = detectBlack
        self.includePredictions = includePredictions
    }
}

public struct ShotSegment: Codable, Sendable, Equatable, Identifiable {
    public var id: Int { shotId }
    public let shotId: Int
    public let startFrame: Int
    public let endFrame: Int
    public let safeStartFrame: Int
    public let safeEndFrame: Int
    public let startMs: Int64
    public let endMs: Int64
    public let durationMs: Int64
    public let cutConf: Float
    public let cutSource: String
    public let gradual: Bool
    public let transition: Bool

    enum CodingKeys: String, CodingKey {
        case shotId = "shot_id"
        case startFrame = "start_frame"
        case endFrame = "end_frame"
        case safeStartFrame = "safe_start_frame"
        case safeEndFrame = "safe_end_frame"
        case startMs = "start_ms"
        case endMs = "end_ms"
        case durationMs = "duration_ms"
        case cutConf = "cut_conf"
        case cutSource = "cut_source"
        case gradual
        case transition
    }
}

public struct ShotDetectionResponse: Codable, Sendable, Equatable {
    public let fps: Double
    public let frameCount: Int
    public let durationMs: Int64
    public let threshold: Float
    public let usableShotCount: Int
    public let shots: [ShotSegment]
    public let blackSegments: [[Int]]
    public let reviewWeakPeaks: [Int]
    public let singleFramePredictions: [Float]?
    public let allFramePredictions: [Float]?
    public let xAcpmTiming: TimingMetrics?

    enum CodingKeys: String, CodingKey {
        case fps
        case frameCount = "frame_count"
        case durationMs = "duration_ms"
        case threshold
        case usableShotCount = "usable_shot_count"
        case shots
        case blackSegments = "black_segments"
        case reviewWeakPeaks = "review_weak_peaks"
        case singleFramePredictions = "single_frame_predictions"
        case allFramePredictions = "all_frame_predictions"
        case xAcpmTiming = "x_acpm_timing"
    }
}

public enum SpeechBatchStatus: String, Codable, Sendable {
    case queued
    case running
    case paused
    case completed
    case completedWithErrors = "completed_with_errors"
    case cancelled
}

public enum SpeechBatchItemState: String, Codable, Sendable {
    case pending
    case running
    case completed
    case failed
    case cancelled
}

public struct SpeechBatchItemInput: Codable, Sendable, Equatable {
    public let id: String
    public let text: String
    public let outputFile: String
    public let instruct: String?
    public let voiceClipId: String?
    public let voiceTags: [String]
    public let excludeClipIds: [String]
    public let excludeSource: String?

    enum CodingKeys: String, CodingKey {
        case id
        case text
        case outputFile = "output_file"
        case instruct
        case voiceClipId = "voice_clip_id"
        case voiceTags = "voice_tags"
        case excludeClipIds = "exclude_clip_ids"
        case excludeSource = "exclude_source"
    }

    public init(
        id: String,
        text: String,
        outputFile: String,
        instruct: String? = nil,
        voiceClipId: String? = nil,
        voiceTags: [String] = [],
        excludeClipIds: [String] = [],
        excludeSource: String? = nil
    ) {
        self.id = id
        self.text = text
        self.outputFile = outputFile
        self.instruct = instruct
        self.voiceClipId = voiceClipId
        self.voiceTags = voiceTags
        self.excludeClipIds = excludeClipIds
        self.excludeSource = excludeSource
    }
}

public struct CreateSpeechBatchRequest: Codable, Sendable, Equatable {
    public let model: String
    public let voice: String?
    public let instruct: String?
    public let referenceAudio: String?
    public let referenceText: String?
    public let xVectorOnlyMode: Bool
    public let speed: Float?
    public let outputDir: String
    public let items: [SpeechBatchItemInput]
    public let voiceClipId: String?
    public let voiceTags: [String]
    public let excludeClipIds: [String]
    public let excludeSource: String?

    enum CodingKeys: String, CodingKey {
        case model
        case voice
        case instruct
        case referenceAudio = "reference_audio"
        case referenceText = "reference_text"
        case xVectorOnlyMode = "x_vector_only_mode"
        case speed
        case outputDir = "output_dir"
        case items
        case voiceClipId = "voice_clip_id"
        case voiceTags = "voice_tags"
        case excludeClipIds = "exclude_clip_ids"
        case excludeSource = "exclude_source"
    }

    public init(
        model: String = "qwen3-tts-1.7b",
        voice: String? = nil,
        instruct: String? = nil,
        referenceAudio: String? = nil,
        referenceText: String? = nil,
        xVectorOnlyMode: Bool = false,
        speed: Float? = nil,
        outputDir: String,
        items: [SpeechBatchItemInput],
        voiceClipId: String? = nil,
        voiceTags: [String] = [],
        excludeClipIds: [String] = [],
        excludeSource: String? = nil
    ) {
        self.model = model
        self.voice = voice
        self.instruct = instruct
        self.referenceAudio = referenceAudio
        self.referenceText = referenceText
        self.xVectorOnlyMode = xVectorOnlyMode
        self.speed = speed
        self.outputDir = outputDir
        self.items = items
        self.voiceClipId = voiceClipId
        self.voiceTags = voiceTags
        self.excludeClipIds = excludeClipIds
        self.excludeSource = excludeSource
    }
}

public struct SpeechBatchItemStatus: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let outputPath: String
    public let status: SpeechBatchItemState
    public let bytes: UInt64?
    public let durationMs: Int64?
    public let voiceCacheHit: Bool?
    public let matchedClipId: String?
    public let matchedClipScore: Float?
    public let error: String?

    enum CodingKeys: String, CodingKey {
        case id
        case outputPath = "output_path"
        case status
        case bytes
        case durationMs = "duration_ms"
        case voiceCacheHit = "voice_cache_hit"
        case matchedClipId = "matched_clip_id"
        case matchedClipScore = "matched_clip_score"
        case error
    }

    public init(
        id: String,
        outputPath: String,
        status: SpeechBatchItemState,
        bytes: UInt64? = nil,
        durationMs: Int64? = nil,
        voiceCacheHit: Bool? = nil,
        matchedClipId: String? = nil,
        matchedClipScore: Float? = nil,
        error: String? = nil
    ) {
        self.id = id
        self.outputPath = outputPath
        self.status = status
        self.bytes = bytes
        self.durationMs = durationMs
        self.voiceCacheHit = voiceCacheHit
        self.matchedClipId = matchedClipId
        self.matchedClipScore = matchedClipScore
        self.error = error
    }
}

public struct SpeechBatchState: Codable, Sendable, Equatable, Identifiable {
    public var id: String { batchId }
    public let batchId: String
    public let model: String
    public let status: SpeechBatchStatus
    public let total: Int
    public let completed: Int
    public let failed: Int
    public let createdAt: String
    public let updatedAt: String
    public let items: [SpeechBatchItemStatus]

    enum CodingKeys: String, CodingKey {
        case batchId = "batch_id"
        case model
        case status
        case total
        case completed
        case failed
        case createdAt = "created_at"
        case updatedAt = "updated_at"
        case items
    }

    public init(
        batchId: String,
        model: String,
        status: SpeechBatchStatus,
        total: Int,
        completed: Int,
        failed: Int,
        createdAt: String,
        updatedAt: String,
        items: [SpeechBatchItemStatus]
    ) {
        self.batchId = batchId
        self.model = model
        self.status = status
        self.total = total
        self.completed = completed
        self.failed = failed
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.items = items
    }
}

public struct SpeechBatchesListResponse: Codable, Sendable, Equatable {
    public let batches: [SpeechBatchState]
}

public struct ResourceVectorDTO: Codable, Sendable, Equatable {
    public let unifiedMB: UInt64?
    public let systemRamMB: UInt64?
    public let gpuVramMB: [String: UInt64]?

    enum CodingKeys: String, CodingKey {
        case unifiedMB = "unified_mb"
        case systemRamMB = "system_ram_mb"
        case gpuVramMB = "gpu_vram_mb"
    }

    public init(
        unifiedMB: UInt64? = nil,
        systemRamMB: UInt64? = nil,
        gpuVramMB: [String: UInt64]? = nil
    ) {
        self.unifiedMB = unifiedMB
        self.systemRamMB = systemRamMB
        self.gpuVramMB = gpuVramMB
    }

    public var totalMB: UInt64 {
        let gpu = gpuVramMB?.values.reduce(0, +) ?? 0
        return (unifiedMB ?? 0) + (systemRamMB ?? 0) + gpu
    }
}

public enum ModelInstallSource: String, Codable, Sendable, Equatable {
    case managed
    case localOverride = "local_override"
    case bundled
    case hfCache = "hf_cache"
    case notInstalled = "not_installed"
}

public struct ModelStatusInfo: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let capability: String
    public let displayName: String
    public let selectedVariant: String?
    public let runtimeId: String?
    public let installed: Bool
    public let state: String
    public let pinPolicy: String
    public let idleTimeoutSec: UInt64
    public let idleRemainingSec: UInt64?
    public let availableQuants: [String]?
    public let modelPath: String?
    public let memory: ResourceVectorDTO
    public let mtpPath: String?
    public let mtpEnabled: Bool
    public let installSource: ModelInstallSource?
    public let installedRevision: String?
    public let availableRevision: String?
    public let updateAvailable: Bool
    public let updateDownloadBytes: UInt64?
    public let updateReleaseNotes: String?
    public let updateBlockedReason: String?

    enum CodingKeys: String, CodingKey {
        case id
        case capability
        case displayName = "display_name"
        case selectedVariant = "selected_variant"
        case runtimeId = "runtime_id"
        case installed
        case state
        case pinPolicy = "pin_policy"
        case idleTimeoutSec = "idle_timeout_sec"
        case idleRemainingSec = "idle_remaining_sec"
        case availableQuants = "available_quants"
        case modelPath = "model_path"
        case memory
        case mtpPath = "mtp_path"
        case mtpEnabled = "mtp_enabled"
        case installSource = "install_source"
        case installedRevision = "installed_revision"
        case availableRevision = "available_revision"
        case updateAvailable = "update_available"
        case updateDownloadBytes = "update_download_bytes"
        case updateReleaseNotes = "update_release_notes"
        case updateBlockedReason = "update_blocked_reason"
    }

    public init(
        id: String,
        capability: String,
        displayName: String,
        selectedVariant: String? = nil,
        runtimeId: String? = nil,
        installed: Bool,
        state: String,
        pinPolicy: String,
        idleTimeoutSec: UInt64,
        idleRemainingSec: UInt64? = nil,
        availableQuants: [String]? = nil,
        modelPath: String? = nil,
        memory: ResourceVectorDTO,
        mtpPath: String? = nil,
        mtpEnabled: Bool = false,
        installSource: ModelInstallSource? = nil,
        installedRevision: String? = nil,
        availableRevision: String? = nil,
        updateAvailable: Bool = false,
        updateDownloadBytes: UInt64? = nil,
        updateReleaseNotes: String? = nil,
        updateBlockedReason: String? = nil
    ) {
        self.id = id
        self.capability = capability
        self.displayName = displayName
        self.selectedVariant = selectedVariant
        self.runtimeId = runtimeId
        self.installed = installed
        self.state = state
        self.pinPolicy = pinPolicy
        self.idleTimeoutSec = idleTimeoutSec
        self.idleRemainingSec = idleRemainingSec
        self.availableQuants = availableQuants
        self.modelPath = modelPath
        self.memory = memory
        self.mtpPath = mtpPath
        self.mtpEnabled = mtpEnabled
        self.installSource = installSource
        self.installedRevision = installedRevision
        self.availableRevision = availableRevision
        self.updateAvailable = updateAvailable
        self.updateDownloadBytes = updateDownloadBytes
        self.updateReleaseNotes = updateReleaseNotes
        self.updateBlockedReason = updateBlockedReason
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        capability = try c.decode(String.self, forKey: .capability)
        displayName = try c.decode(String.self, forKey: .displayName)
        selectedVariant = try c.decodeIfPresent(String.self, forKey: .selectedVariant)
        runtimeId = try c.decodeIfPresent(String.self, forKey: .runtimeId)
        installed = try c.decode(Bool.self, forKey: .installed)
        state = try c.decode(String.self, forKey: .state)
        pinPolicy = try c.decode(String.self, forKey: .pinPolicy)
        idleTimeoutSec = try c.decode(UInt64.self, forKey: .idleTimeoutSec)
        idleRemainingSec = try c.decodeIfPresent(UInt64.self, forKey: .idleRemainingSec)
        availableQuants = try c.decodeIfPresent([String].self, forKey: .availableQuants)
        modelPath = try c.decodeIfPresent(String.self, forKey: .modelPath)
        memory = try c.decode(ResourceVectorDTO.self, forKey: .memory)
        mtpPath = try c.decodeIfPresent(String.self, forKey: .mtpPath)
        mtpEnabled = try c.decodeIfPresent(Bool.self, forKey: .mtpEnabled) ?? false
        installSource = try c.decodeIfPresent(ModelInstallSource.self, forKey: .installSource)
        installedRevision = try c.decodeIfPresent(String.self, forKey: .installedRevision)
        availableRevision = try c.decodeIfPresent(String.self, forKey: .availableRevision)
        updateAvailable = try c.decodeIfPresent(Bool.self, forKey: .updateAvailable) ?? false
        updateDownloadBytes = try c.decodeIfPresent(UInt64.self, forKey: .updateDownloadBytes)
        updateReleaseNotes = try c.decodeIfPresent(String.self, forKey: .updateReleaseNotes)
        updateBlockedReason = try c.decodeIfPresent(String.self, forKey: .updateBlockedReason)
    }
}

public struct CheckModelUpdatesRequest: Codable, Sendable, Equatable {
    public let refreshRemote: Bool?

    enum CodingKeys: String, CodingKey {
        case refreshRemote = "refresh_remote"
    }

    public init(refreshRemote: Bool? = nil) {
        self.refreshRemote = refreshRemote
    }
}

public struct UpdateModelRequest: Codable, Sendable, Equatable {
    public let quant: String?
    public let switchToManaged: Bool

    enum CodingKeys: String, CodingKey {
        case quant
        case switchToManaged = "switch_to_managed"
    }

    public init(quant: String? = nil, switchToManaged: Bool = false) {
        self.quant = quant
        self.switchToManaged = switchToManaged
    }
}

public struct ModelUpdateSummary: Codable, Sendable, Equatable, Identifiable {
    public var id: String { modelId }
    public let modelId: String
    public let variantId: String
    public let installSource: ModelInstallSource
    public let installedRevision: String?
    public let availableRevision: String
    public let updateAvailable: Bool
    public let downloadBytes: UInt64
    public let totalBytes: UInt64
    public let changedFiles: Int
    public let reusedFiles: Int
    public let releaseNotes: String?
    public let minRuntimeVersion: String?
    public let blockedReason: String?

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case variantId = "variant_id"
        case installSource = "install_source"
        case installedRevision = "installed_revision"
        case availableRevision = "available_revision"
        case updateAvailable = "update_available"
        case downloadBytes = "download_bytes"
        case totalBytes = "total_bytes"
        case changedFiles = "changed_files"
        case reusedFiles = "reused_files"
        case releaseNotes = "release_notes"
        case minRuntimeVersion = "min_runtime_version"
        case blockedReason = "blocked_reason"
    }

    public init(
        modelId: String,
        variantId: String,
        installSource: ModelInstallSource,
        installedRevision: String? = nil,
        availableRevision: String,
        updateAvailable: Bool,
        downloadBytes: UInt64,
        totalBytes: UInt64,
        changedFiles: Int,
        reusedFiles: Int,
        releaseNotes: String? = nil,
        minRuntimeVersion: String? = nil,
        blockedReason: String? = nil
    ) {
        self.modelId = modelId
        self.variantId = variantId
        self.installSource = installSource
        self.installedRevision = installedRevision
        self.availableRevision = availableRevision
        self.updateAvailable = updateAvailable
        self.downloadBytes = downloadBytes
        self.totalBytes = totalBytes
        self.changedFiles = changedFiles
        self.reusedFiles = reusedFiles
        self.releaseNotes = releaseNotes
        self.minRuntimeVersion = minRuntimeVersion
        self.blockedReason = blockedReason
    }
}

public struct CheckModelUpdatesResponse: Codable, Sendable, Equatable {
    public let checkedAt: String
    public let registrySource: String
    public let registryUrl: String?
    public let remoteRefreshed: Bool
    public let remoteError: String?
    public let updatesAvailable: Int
    public let models: [ModelUpdateSummary]

    enum CodingKeys: String, CodingKey {
        case checkedAt = "checked_at"
        case registrySource = "registry_source"
        case registryUrl = "registry_url"
        case remoteRefreshed = "remote_refreshed"
        case remoteError = "remote_error"
        case updatesAvailable = "updates_available"
        case models
    }

    public init(
        checkedAt: String,
        registrySource: String,
        registryUrl: String? = nil,
        remoteRefreshed: Bool,
        remoteError: String? = nil,
        updatesAvailable: Int,
        models: [ModelUpdateSummary]
    ) {
        self.checkedAt = checkedAt
        self.registrySource = registrySource
        self.registryUrl = registryUrl
        self.remoteRefreshed = remoteRefreshed
        self.remoteError = remoteError
        self.updatesAvailable = updatesAvailable
        self.models = models
    }
}

public enum ModelDownloadStatus: String, Codable, Sendable {
    case queued
    case downloading
    case verifying
    case completed
    case failed
    case cancelled
}

public struct StartDownloadRequest: Codable, Sendable, Equatable {
    public let quant: String?

    public init(quant: String? = nil) {
        self.quant = quant
    }
}

public struct ModelDownloadState: Codable, Sendable, Equatable, Identifiable {
    public var id: String { modelId }
    public let modelId: String
    public let variantId: String
    public let status: ModelDownloadStatus
    public let downloadedBytes: UInt64
    public let totalBytes: UInt64
    public let currentFile: String?
    public let filesCompleted: Int
    public let filesTotal: Int
    public let sha256Verified: Bool
    public let error: String?
    public let updatedAt: String

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case variantId = "variant_id"
        case status
        case downloadedBytes = "downloaded_bytes"
        case totalBytes = "total_bytes"
        case currentFile = "current_file"
        case filesCompleted = "files_completed"
        case filesTotal = "files_total"
        case sha256Verified = "sha256_verified"
        case error
        case updatedAt = "updated_at"
    }

    public init(
        modelId: String,
        variantId: String,
        status: ModelDownloadStatus,
        downloadedBytes: UInt64,
        totalBytes: UInt64,
        currentFile: String? = nil,
        filesCompleted: Int,
        filesTotal: Int,
        sha256Verified: Bool,
        error: String? = nil,
        updatedAt: String
    ) {
        self.modelId = modelId
        self.variantId = variantId
        self.status = status
        self.downloadedBytes = downloadedBytes
        self.totalBytes = totalBytes
        self.currentFile = currentFile
        self.filesCompleted = filesCompleted
        self.filesTotal = filesTotal
        self.sha256Verified = sha256Verified
        self.error = error
        self.updatedAt = updatedAt
    }
}

public struct ModelDownloadsListResponse: Codable, Sendable, Equatable {
    public let downloads: [ModelDownloadState]
}

public struct ModelConfigOverrideSummary: Codable, Sendable, Equatable {
    public let path: String?
    public let mtpPath: String?
    public let mtpEnabled: Bool?
    public let quant: String?
    public let idleTimeoutSec: UInt64?
    public let pinPolicy: String?

    enum CodingKeys: String, CodingKey {
        case path
        case mtpPath = "mtp_path"
        case mtpEnabled = "mtp_enabled"
        case quant
        case idleTimeoutSec = "idle_timeout_sec"
        case pinPolicy = "pin_policy"
    }

    public init(
        path: String? = nil,
        mtpPath: String? = nil,
        mtpEnabled: Bool? = nil,
        quant: String? = nil,
        idleTimeoutSec: UInt64? = nil,
        pinPolicy: String? = nil
    ) {
        self.path = path
        self.mtpPath = mtpPath
        self.mtpEnabled = mtpEnabled
        self.quant = quant
        self.idleTimeoutSec = idleTimeoutSec
        self.pinPolicy = pinPolicy
    }
}

public struct SystemConfigResponse: Codable, Sendable, Equatable {
    public let budgetTier: String
    public let budgetOverrideMb: UInt64?
    public let effectiveBudget: ResourceVectorDTO
    public let dataDir: String
    public let modelsDir: String
    public let voicesDir: String
    public let configPath: String
    public let mdnsHostname: String?
    public let mdnsBaseUrl: String?
    public let httpBaseUrl: String
    public let downloadProxy: String?
    public let modelOverrides: [String: ModelConfigOverrideSummary]
    public let registryUrl: String?
    public let autoCheckModelUpdates: Bool
    public let registryLastCheckedAt: String?
    public let registrySource: String?

    enum CodingKeys: String, CodingKey {
        case budgetTier = "budget_tier"
        case budgetOverrideMb = "budget_override_mb"
        case effectiveBudget = "effective_budget"
        case dataDir = "data_dir"
        case modelsDir = "models_dir"
        case voicesDir = "voices_dir"
        case configPath = "config_path"
        case mdnsHostname = "mdns_hostname"
        case mdnsBaseUrl = "mdns_base_url"
        case httpBaseUrl = "http_base_url"
        case downloadProxy = "download_proxy"
        case modelOverrides = "model_overrides"
        case registryUrl = "registry_url"
        case autoCheckModelUpdates = "auto_check_model_updates"
        case registryLastCheckedAt = "registry_last_checked_at"
        case registrySource = "registry_source"
    }

    public init(
        budgetTier: String,
        budgetOverrideMb: UInt64? = nil,
        effectiveBudget: ResourceVectorDTO,
        dataDir: String,
        modelsDir: String,
        voicesDir: String,
        configPath: String,
        mdnsHostname: String? = nil,
        mdnsBaseUrl: String? = nil,
        httpBaseUrl: String,
        downloadProxy: String? = nil,
        modelOverrides: [String: ModelConfigOverrideSummary] = [:],
        registryUrl: String? = nil,
        autoCheckModelUpdates: Bool = true,
        registryLastCheckedAt: String? = nil,
        registrySource: String? = nil
    ) {
        self.budgetTier = budgetTier
        self.budgetOverrideMb = budgetOverrideMb
        self.effectiveBudget = effectiveBudget
        self.dataDir = dataDir
        self.modelsDir = modelsDir
        self.voicesDir = voicesDir
        self.configPath = configPath
        self.mdnsHostname = mdnsHostname
        self.mdnsBaseUrl = mdnsBaseUrl
        self.httpBaseUrl = httpBaseUrl
        self.downloadProxy = downloadProxy
        self.modelOverrides = modelOverrides
        self.registryUrl = registryUrl
        self.autoCheckModelUpdates = autoCheckModelUpdates
        self.registryLastCheckedAt = registryLastCheckedAt
        self.registrySource = registrySource
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        budgetTier = try c.decode(String.self, forKey: .budgetTier)
        budgetOverrideMb = try c.decodeIfPresent(UInt64.self, forKey: .budgetOverrideMb)
        effectiveBudget = try c.decode(ResourceVectorDTO.self, forKey: .effectiveBudget)
        dataDir = try c.decode(String.self, forKey: .dataDir)
        modelsDir = try c.decode(String.self, forKey: .modelsDir)
        voicesDir = try c.decode(String.self, forKey: .voicesDir)
        configPath = try c.decode(String.self, forKey: .configPath)
        mdnsHostname = try c.decodeIfPresent(String.self, forKey: .mdnsHostname)
        mdnsBaseUrl = try c.decodeIfPresent(String.self, forKey: .mdnsBaseUrl)
        httpBaseUrl = try c.decode(String.self, forKey: .httpBaseUrl)
        downloadProxy = try c.decodeIfPresent(String.self, forKey: .downloadProxy)
        modelOverrides = try c.decodeIfPresent([String: ModelConfigOverrideSummary].self, forKey: .modelOverrides) ?? [:]
        registryUrl = try c.decodeIfPresent(String.self, forKey: .registryUrl)
        autoCheckModelUpdates = try c.decodeIfPresent(Bool.self, forKey: .autoCheckModelUpdates) ?? true
        registryLastCheckedAt = try c.decodeIfPresent(String.self, forKey: .registryLastCheckedAt)
        registrySource = try c.decodeIfPresent(String.self, forKey: .registrySource)
    }
}

public struct UpdateSystemConfigRequest: Codable, Sendable, Equatable {
    public let budgetTier: String?
    public let budgetOverrideMb: UInt64?
    public let clearBudgetOverride: Bool
    public let downloadProxy: String?
    public let clearDownloadProxy: Bool
    public let registryUrl: String?
    public let clearRegistryUrl: Bool
    public let autoCheckModelUpdates: Bool?

    enum CodingKeys: String, CodingKey {
        case budgetTier = "budget_tier"
        case budgetOverrideMb = "budget_override_mb"
        case clearBudgetOverride = "clear_budget_override"
        case downloadProxy = "download_proxy"
        case clearDownloadProxy = "clear_download_proxy"
        case registryUrl = "registry_url"
        case clearRegistryUrl = "clear_registry_url"
        case autoCheckModelUpdates = "auto_check_model_updates"
    }

    public init(
        budgetTier: String? = nil,
        budgetOverrideMb: UInt64? = nil,
        clearBudgetOverride: Bool = false,
        downloadProxy: String? = nil,
        clearDownloadProxy: Bool = false,
        registryUrl: String? = nil,
        clearRegistryUrl: Bool = false,
        autoCheckModelUpdates: Bool? = nil
    ) {
        self.budgetTier = budgetTier
        self.budgetOverrideMb = budgetOverrideMb
        self.clearBudgetOverride = clearBudgetOverride
        self.downloadProxy = downloadProxy
        self.clearDownloadProxy = clearDownloadProxy
        self.registryUrl = registryUrl
        self.clearRegistryUrl = clearRegistryUrl
        self.autoCheckModelUpdates = autoCheckModelUpdates
    }
}

public struct VideoSegmentJobInput: Codable, Sendable, Equatable {
    public let id: String?
    public let startSec: Double
    public let endSec: Double
    public let promptSec: Double?
    public let box: [Float]?
    public let positivePoints: [[Float]]
    public let negativePoints: [[Float]]
    public let outputPath: String?
    public let skipExisting: Bool
    public let returnNpzBase64: Bool

    enum CodingKeys: String, CodingKey {
        case id
        case startSec = "start_sec"
        case endSec = "end_sec"
        case promptSec = "prompt_sec"
        case box
        case positivePoints = "positive_points"
        case negativePoints = "negative_points"
        case outputPath = "output_path"
        case skipExisting = "skip_existing"
        case returnNpzBase64 = "return_npz_base64"
    }

    public init(
        id: String? = nil,
        startSec: Double,
        endSec: Double,
        promptSec: Double? = nil,
        box: [Float]? = nil,
        positivePoints: [[Float]] = [],
        negativePoints: [[Float]] = [],
        outputPath: String? = nil,
        skipExisting: Bool = true,
        returnNpzBase64: Bool = false
    ) {
        self.id = id
        self.startSec = startSec
        self.endSec = endSec
        self.promptSec = promptSec
        self.box = box
        self.positivePoints = positivePoints
        self.negativePoints = negativePoints
        self.outputPath = outputPath
        self.skipExisting = skipExisting
        self.returnNpzBase64 = returnNpzBase64
    }
}

public struct VideoSegmentRequest: Codable, Sendable, Equatable {
    public let model: String
    public let filePath: String
    public let crop: String?
    public let fps: Double?
    public let maskScale: Float
    public let jobs: [VideoSegmentJobInput]

    enum CodingKeys: String, CodingKey {
        case model
        case filePath = "file_path"
        case crop
        case fps
        case maskScale = "mask_scale"
        case jobs
    }

    public init(
        model: String = "video-seg-sam2.1-large",
        filePath: String,
        crop: String? = nil,
        fps: Double? = nil,
        maskScale: Float = 0.5,
        jobs: [VideoSegmentJobInput]
    ) {
        self.model = model
        self.filePath = filePath
        self.crop = crop
        self.fps = fps
        self.maskScale = maskScale
        self.jobs = jobs
    }
}

public struct VideoSegmentJobResult: Codable, Sendable, Equatable {
    public let id: String?
    public let startSec: Double
    public let endSec: Double
    public let startFrame: Int
    public let frameCount: Int
    public let promptFrameOffset: Int
    public let outputPath: String?
    public let skipped: Bool
    public let coverMean: Float
    public let coverMin: Float
    public let emptyFrames: Int
    public let decodeMs: Double
    public let npzBase64: String?

    enum CodingKeys: String, CodingKey {
        case id
        case startSec = "start_sec"
        case endSec = "end_sec"
        case startFrame = "start_frame"
        case frameCount = "frame_count"
        case promptFrameOffset = "prompt_frame_offset"
        case outputPath = "output_path"
        case skipped
        case coverMean = "cover_mean"
        case coverMin = "cover_min"
        case emptyFrames = "empty_frames"
        case decodeMs = "decode_ms"
        case npzBase64 = "npz_base64"
    }
}

public struct VideoSegmentResponse: Codable, Sendable, Equatable {
    public let model: String
    public let device: String
    public let fps: Double
    public let maskWidth: Int
    public let maskHeight: Int
    public let jobs: [VideoSegmentJobResult]
    public let xAcpmTiming: TimingMetrics?

    enum CodingKeys: String, CodingKey {
        case model
        case device
        case fps
        case maskWidth = "mask_width"
        case maskHeight = "mask_height"
        case jobs
        case xAcpmTiming = "x_acpm_timing"
    }
}

public enum RuntimeKind: String, Codable, Sendable, Equatable {
    case nativeBinary = "native_binary"
    case pythonVenv = "python_venv"
}

public enum RuntimeSetupPhase: String, Codable, Sendable, Equatable {
    case idle
    case installing
    case ready
    case failed
}

public struct RuntimeStatusInfo: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let displayName: String
    public let kind: RuntimeKind
    public let ready: Bool
    public let managed: Bool
    public let canSetup: Bool
    public let executablePath: String?
    public let executableOverride: String?
    public let managedDir: String?
    public let uvPath: String?
    public let device: String?
    public let packages: [String: String]
    public let setupPhase: RuntimeSetupPhase
    public let setupMessage: String?
    public let error: String?

    enum CodingKeys: String, CodingKey {
        case id
        case displayName = "display_name"
        case kind
        case ready
        case managed
        case canSetup = "can_setup"
        case executablePath = "executable_path"
        case executableOverride = "executable_override"
        case managedDir = "managed_dir"
        case uvPath = "uv_path"
        case device
        case packages
        case setupPhase = "setup_phase"
        case setupMessage = "setup_message"
        case error
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        displayName = try c.decode(String.self, forKey: .displayName)
        kind = try c.decode(RuntimeKind.self, forKey: .kind)
        ready = try c.decode(Bool.self, forKey: .ready)
        managed = try c.decode(Bool.self, forKey: .managed)
        canSetup = try c.decode(Bool.self, forKey: .canSetup)
        executablePath = try c.decodeIfPresent(String.self, forKey: .executablePath)
        executableOverride = try c.decodeIfPresent(String.self, forKey: .executableOverride)
        managedDir = try c.decodeIfPresent(String.self, forKey: .managedDir)
        uvPath = try c.decodeIfPresent(String.self, forKey: .uvPath)
        device = try c.decodeIfPresent(String.self, forKey: .device)
        packages = try c.decodeIfPresent([String: String].self, forKey: .packages) ?? [:]
        setupPhase = try c.decodeIfPresent(RuntimeSetupPhase.self, forKey: .setupPhase) ?? .idle
        setupMessage = try c.decodeIfPresent(String.self, forKey: .setupMessage)
        error = try c.decodeIfPresent(String.self, forKey: .error)
    }
}

public struct RuntimesListResponse: Codable, Sendable, Equatable {
    public let runtimes: [RuntimeStatusInfo]
}

public struct UpdateRuntimeConfigRequest: Codable, Sendable, Equatable {
    public let executablePath: String?
    public let clearOverride: Bool

    enum CodingKeys: String, CodingKey {
        case executablePath = "executable_path"
        case clearOverride = "clear_override"
    }

    public init(executablePath: String? = nil, clearOverride: Bool = false) {
        self.executablePath = executablePath
        self.clearOverride = clearOverride
    }
}

public struct ModelScanCandidate: Codable, Sendable, Equatable, Identifiable {
    public var id: String { "\(modelId)|\(path)" }
    public let modelId: String
    public let displayName: String
    public let capability: String
    public let path: String
    public let detectedQuant: String?
    public let sourceLabel: String
    public let alreadyInstalled: Bool

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case displayName = "display_name"
        case capability
        case path
        case detectedQuant = "detected_quant"
        case sourceLabel = "source_label"
        case alreadyInstalled = "already_installed"
    }
}

public struct ModelScanRequest: Codable, Sendable, Equatable {
    public let autoBind: Bool

    enum CodingKeys: String, CodingKey {
        case autoBind = "auto_bind"
    }

    public init(autoBind: Bool = false) {
        self.autoBind = autoBind
    }
}

public struct ModelScanResponse: Codable, Sendable, Equatable {
    public let candidates: [ModelScanCandidate]
    public let boundModelIds: [String]

    enum CodingKeys: String, CodingKey {
        case candidates
        case boundModelIds = "bound_model_ids"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        candidates = try c.decodeIfPresent([ModelScanCandidate].self, forKey: .candidates) ?? []
        boundModelIds = try c.decodeIfPresent([String].self, forKey: .boundModelIds) ?? []
    }
}

public struct UpdateModelConfigRequest: Codable, Sendable, Equatable {
    public let pinPolicy: String?
    public let idleTimeoutSec: UInt64?
    public let quant: String?
    public let path: String?
    public let mtpPath: String?
    public let mtpEnabled: Bool?

    enum CodingKeys: String, CodingKey {
        case pinPolicy = "pin_policy"
        case idleTimeoutSec = "idle_timeout_sec"
        case quant
        case path
        case mtpPath = "mtp_path"
        case mtpEnabled = "mtp_enabled"
    }

    public init(
        pinPolicy: String? = nil,
        idleTimeoutSec: UInt64? = nil,
        quant: String? = nil,
        path: String? = nil,
        mtpPath: String? = nil,
        mtpEnabled: Bool? = nil
    ) {
        self.pinPolicy = pinPolicy
        self.idleTimeoutSec = idleTimeoutSec
        self.quant = quant
        self.path = path
        self.mtpPath = mtpPath
        self.mtpEnabled = mtpEnabled
    }
}

public struct UnloadAllRequest: Codable, Sendable, Equatable {
    public let includePinned: Bool

    enum CodingKeys: String, CodingKey {
        case includePinned = "include_pinned"
    }

    public init(includePinned: Bool = false) {
        self.includePinned = includePinned
    }
}

public enum SystemEventEnvelope: Decodable, Sendable, Equatable {
    case modelStateChanged(modelId: String, state: String, memory: ResourceVectorDTO, tsMs: Int64)
    case failureRecorded(DiagnosticFailure)
    case batchProgress(SpeechBatchState)
    case downloadProgress(ModelDownloadState)
    case configChanged(budgetTier: String, budget: ResourceVectorDTO)
    case modelUpdatesChecked(checkedAt: String, updatesAvailable: Int, modelIds: [String])
    case unknown(String)

    private struct EventTag: Decodable {
        let event: String
    }

    private struct ModelStatePayload: Decodable {
        let modelId: String
        let state: String
        let memory: ResourceVectorDTO
        let tsMs: Int64

        enum CodingKeys: String, CodingKey {
            case modelId = "model_id"
            case state
            case memory
            case tsMs = "ts_ms"
        }
    }

    private struct FailurePayload: Decodable {
        let failure: DiagnosticFailure
    }

    private struct BatchPayload: Decodable {
        let batch: SpeechBatchState
    }

    private struct DownloadPayload: Decodable {
        let download: ModelDownloadState
    }

    private struct ConfigPayload: Decodable {
        let budgetTier: String
        let budget: ResourceVectorDTO

        enum CodingKeys: String, CodingKey {
            case budgetTier = "budget_tier"
            case budget
        }
    }

    private struct ModelUpdatesCheckedPayload: Decodable {
        let checkedAt: String
        let updatesAvailable: Int
        let modelIds: [String]

        enum CodingKeys: String, CodingKey {
            case checkedAt = "checked_at"
            case updatesAvailable = "updates_available"
            case modelIds = "model_ids"
        }
    }

    public init(from decoder: Decoder) throws {
        let tag = try EventTag(from: decoder)
        switch tag.event {
        case "model_state_changed":
            let p = try ModelStatePayload(from: decoder)
            self = .modelStateChanged(modelId: p.modelId, state: p.state, memory: p.memory, tsMs: p.tsMs)
        case "failure_recorded":
            let p = try FailurePayload(from: decoder)
            self = .failureRecorded(p.failure)
        case "batch_progress":
            let p = try BatchPayload(from: decoder)
            self = .batchProgress(p.batch)
        case "download_progress":
            let p = try DownloadPayload(from: decoder)
            self = .downloadProgress(p.download)
        case "config_changed":
            let p = try ConfigPayload(from: decoder)
            self = .configChanged(budgetTier: p.budgetTier, budget: p.budget)
        case "model_updates_checked":
            let p = try ModelUpdatesCheckedPayload(from: decoder)
            self = .modelUpdatesChecked(
                checkedAt: p.checkedAt,
                updatesAvailable: p.updatesAvailable,
                modelIds: p.modelIds
            )
        default:
            self = .unknown(tag.event)
        }
    }
}

public struct SystemStatusResponse: Codable, Sendable, Equatable {
    public let platform: String
    public let pid: UInt32
    public let budget: ResourceVectorDTO
    public let used: ResourceVectorDTO
    public let memoryPressure: String
    public let thermalState: String
    public let loadedModels: [ModelStatusInfo]
    public let activeRequests: Int
    public let queuedRequests: Int
    public let callerCounts: [String: UInt64]

    enum CodingKeys: String, CodingKey {
        case platform
        case pid
        case budget
        case used
        case memoryPressure = "memory_pressure"
        case thermalState = "thermal_state"
        case loadedModels = "loaded_models"
        case activeRequests = "active_requests"
        case queuedRequests = "queued_requests"
        case callerCounts = "caller_counts"
    }

    public init(
        platform: String,
        pid: UInt32,
        budget: ResourceVectorDTO,
        used: ResourceVectorDTO,
        memoryPressure: String,
        thermalState: String,
        loadedModels: [ModelStatusInfo],
        activeRequests: Int,
        queuedRequests: Int,
        callerCounts: [String: UInt64]
    ) {
        self.platform = platform
        self.pid = pid
        self.budget = budget
        self.used = used
        self.memoryPressure = memoryPressure
        self.thermalState = thermalState
        self.loadedModels = loadedModels
        self.activeRequests = activeRequests
        self.queuedRequests = queuedRequests
        self.callerCounts = callerCounts
    }
}

public struct DiagnosticFailure: Codable, Sendable, Equatable, Identifiable {
    public var id: String { "\(timestampMs)-\(requestId)" }
    public let timestampMs: Int64
    public let requestId: String
    public let caller: String
    public let modelId: String?
    public let operation: String
    public let stage: String
    public let code: AcpmErrorCode
    public let detail: String
    public let nativeCode: String?
    public let elapsedMs: Int64

    enum CodingKeys: String, CodingKey {
        case timestampMs = "timestamp_ms"
        case requestId = "request_id"
        case caller
        case modelId = "model_id"
        case operation
        case stage
        case code
        case detail
        case nativeCode = "native_code"
        case elapsedMs = "elapsed_ms"
    }

    public init(
        timestampMs: Int64,
        requestId: String,
        caller: String,
        modelId: String? = nil,
        operation: String,
        stage: String,
        code: AcpmErrorCode,
        detail: String,
        nativeCode: String? = nil,
        elapsedMs: Int64
    ) {
        self.timestampMs = timestampMs
        self.requestId = requestId
        self.caller = caller
        self.modelId = modelId
        self.operation = operation
        self.stage = stage
        self.code = code
        self.detail = detail
        self.nativeCode = nativeCode
        self.elapsedMs = elapsedMs
    }
}
