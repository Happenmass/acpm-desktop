import Foundation

public enum WorkerMode: String, Codable, Sendable, CaseIterable {
    case llm
    case asr
    case tts
    case benchmark
    case serveAll = "serve-all"
}

public enum WorkerState: String, Codable, Sendable {
    case stopped = "STOPPED"
    case starting = "STARTING"
    case loading = "LOADING"
    case warm = "WARM"
    case running = "RUNNING"
    case unloading = "UNLOADING"
    case failed = "FAILED"
}

public struct AllocatorMemorySnapshot: Codable, Sendable, Equatable {
    public let activeMB: UInt64
    public let cacheMB: UInt64
    public let peakMB: UInt64

    enum CodingKeys: String, CodingKey {
        case activeMB = "active_mb"
        case cacheMB = "cache_mb"
        case peakMB = "peak_mb"
    }

    public init(activeMB: UInt64, cacheMB: UInt64, peakMB: UInt64) {
        self.activeMB = activeMB
        self.cacheMB = cacheMB
        self.peakMB = peakMB
    }
}

public struct WorkerMemorySnapshot: Codable, Sendable, Equatable {
    public let unifiedMB: UInt64
    public let allocator: AllocatorMemorySnapshot?

    enum CodingKeys: String, CodingKey {
        case unifiedMB = "unified_mb"
        case allocator
    }

    public init(
        unifiedMB: UInt64,
        allocator: AllocatorMemorySnapshot? = nil
    ) {
        self.unifiedMB = unifiedMB
        self.allocator = allocator
    }
}

public struct WorkerMemoryBudgetPolicy: Sendable, Equatable {
    public let memoryLimitMB: UInt64?
    public let cacheLimitMB: UInt64
    public let softIdleCacheMB: UInt64
    public let kvCacheBudgetMB: UInt64

    private static func mbToBytes(_ mb: UInt64) -> Int {
        let (bytes, overflow) = mb.multipliedReportingOverflow(by: 1024 * 1024)
        return overflow ? Int.max : Int(clamping: bytes)
    }

    public var memoryLimitBytes: Int? { memoryLimitMB.map(Self.mbToBytes) }
    public var cacheLimitBytes: Int { Self.mbToBytes(cacheLimitMB) }
    public var softIdleCacheBytes: Int { Self.mbToBytes(softIdleCacheMB) }
    public var kvCacheBudgetBytes: Int { Self.mbToBytes(kvCacheBudgetMB) }

    public init(
        memoryLimitMB: UInt64?,
        cacheLimitMB: UInt64,
        softIdleCacheMB: UInt64,
        kvCacheBudgetMB: UInt64 = 512
    ) {
        self.memoryLimitMB = memoryLimitMB.map { max(1024, $0) }
        self.cacheLimitMB = cacheLimitMB
        self.softIdleCacheMB = min(softIdleCacheMB, cacheLimitMB)
        self.kvCacheBudgetMB = max(64, kvCacheBudgetMB)
    }

    public static func resolve(
        memoryLimitMB: UInt64?,
        explicitCacheLimitMB: UInt64? = nil,
        explicitKVCacheBudgetMB: UInt64? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> WorkerMemoryBudgetPolicy {
        let effectiveMemoryMB = memoryLimitMB.map { max(1024, $0) }
        let refMB = effectiveMemoryMB ?? 8192

        let envCacheMB = environment["ACPM_MLX_CACHE_LIMIT_MB"]
            .flatMap { UInt64($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
        let defaultCacheMB = min(1024, max(64, refMB / 16))
        let hasExplicitCache = explicitCacheLimitMB != nil || envCacheMB != nil
        let resolvedCacheMB = explicitCacheLimitMB ?? envCacheMB ?? defaultCacheMB

        let envSoftIdleMB = environment["ACPM_MLX_SOFT_IDLE_CACHE_MB"]
            .flatMap { UInt64($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
        let defaultSoftIdleMB = hasExplicitCache
            ? min(resolvedCacheMB, max(64, resolvedCacheMB / 4))
            : min(64, resolvedCacheMB)
        let resolvedSoftIdleMB = min(resolvedCacheMB, envSoftIdleMB ?? defaultSoftIdleMB)

        let envKVCacheMB = environment["ACPM_MLX_KV_CACHE_BUDGET_MB"]
            .flatMap { UInt64($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
        let defaultKVCacheMB = min(4096, max(256, refMB / 8))
        let resolvedKVCacheMB = max(64, explicitKVCacheBudgetMB ?? envKVCacheMB ?? defaultKVCacheMB)

        return WorkerMemoryBudgetPolicy(
            memoryLimitMB: effectiveMemoryMB,
            cacheLimitMB: resolvedCacheMB,
            softIdleCacheMB: resolvedSoftIdleMB,
            kvCacheBudgetMB: resolvedKVCacheMB
        )
    }
}

public struct WorkerFrameEnvelope: Codable, Sendable, Equatable {
    public let type: String
    public let state: WorkerState?
    public let tsMs: Int64?
    public let modelLoadMs: Double?
    public let memory: WorkerMemorySnapshot?
    public let ipcEndpoint: String?
    public let kvCacheEntries: Int?
    public let voiceCacheEntries: Int?
    public let stage: String?
    public let detail: String?
    public let nativeCode: String?
    public let fatal: Bool?

    enum CodingKeys: String, CodingKey {
        case type
        case state
        case tsMs = "ts_ms"
        case modelLoadMs = "model_load_ms"
        case memory
        case ipcEndpoint = "ipc_endpoint"
        case kvCacheEntries = "kv_cache_entries"
        case voiceCacheEntries = "voice_cache_entries"
        case stage
        case detail
        case nativeCode = "native_code"
        case fatal
    }

    public static func stateFrame(
        _ state: WorkerState,
        tsMs: Int64 = Int64(Date().timeIntervalSince1970 * 1000),
        modelLoadMs: Double? = nil,
        memory: WorkerMemorySnapshot? = nil,
        ipcEndpoint: String? = nil
    ) -> WorkerFrameEnvelope {
        WorkerFrameEnvelope(
            type: "state",
            state: state,
            tsMs: tsMs,
            modelLoadMs: modelLoadMs,
            memory: memory,
            ipcEndpoint: ipcEndpoint,
            kvCacheEntries: nil,
            voiceCacheEntries: nil,
            stage: nil,
            detail: nil,
            nativeCode: nil,
            fatal: nil
        )
    }

    public static func errorFrame(
        stage: String,
        detail: String,
        nativeCode: String? = nil,
        fatal: Bool = true
    ) -> WorkerFrameEnvelope {
        WorkerFrameEnvelope(
            type: "error",
            state: nil,
            tsMs: nil,
            modelLoadMs: nil,
            memory: nil,
            ipcEndpoint: nil,
            kvCacheEntries: nil,
            voiceCacheEntries: nil,
            stage: stage,
            detail: detail,
            nativeCode: nativeCode,
            fatal: fatal
        )
    }
}

public enum WorkerCommandKind: String, Codable, Sendable {
    case shutdown
    case trimCache = "trim_cache"
}

public enum TrimCacheLevel: String, Codable, Sendable, Equatable {
    case allocator
    case all
}

public struct WorkerCommand: Codable, Sendable, Equatable {
    public let cmd: WorkerCommandKind
    public let level: TrimCacheLevel?

    public var effectiveLevel: TrimCacheLevel { level ?? .all }

    public init(cmd: WorkerCommandKind, level: TrimCacheLevel? = nil) {
        self.cmd = cmd
        self.level = level
    }
}

public struct WorkerCLIOptions: Sendable, Equatable {
    public let mode: WorkerMode
    public let modelId: String
    public let modelDir: String?
    public let mtpDir: String?
    public let mtpBlockSize: Int
    public let ipcPath: String?
    public let authTokenEnv: String
    public let explicitToken: String?
    public let listenAddress: String?
    public let mdnsHost: String?
    public let mdnsServiceName: String
    public let memoryLimitMB: UInt64?
    public let mlxCacheLimitMB: UInt64?
    public let kvCacheBudgetMB: UInt64?
    public let kvCacheSlots: Int
    public let threads: Int
    public let probe: Bool
    public let showHelp: Bool

    // Bundle / benchmark options
    public let llmDir: String?
    public let asrDir: String?
    public let ttsDir: String?
    public let corpusPath: String?
    public let audioPaths: [String]
    public let refAudioPath: String?
    public let refText: String?
    public let outJSONPath: String?
    public let artifactsDir: String?

    public static func parse(arguments: [String]) throws -> WorkerCLIOptions {
        var mode: WorkerMode = .llm
        var modelId = ""
        var modelDir: String?
        var mtpDir: String?
        var mtpBlockSize = 2
        var ipcPath: String?
        var authTokenEnv = "ACPM_WORKER_TOKEN"
        var explicitToken: String?
        var listenAddress: String?
        var mdnsHost: String?
        var mdnsServiceName = "acpm-desktop"
        var memoryLimitMB: UInt64? = nil
        var mlxCacheLimitMB: UInt64? = nil
        var kvCacheBudgetMB: UInt64? = nil
        var kvCacheSlots = 4
        var threads = 4
        var probe = false
        var showHelp = false

        var llmDir: String?
        var asrDir: String?
        var ttsDir: String?
        var corpusPath: String?
        var audioPaths: [String] = []
        var refAudioPath: String?
        var refText: String?
        var outJSONPath: String?
        var artifactsDir: String?

        var idx = 1
        while idx < arguments.count {
            let arg = arguments[idx]
            switch arg {
            case "-h", "--help":
                showHelp = true
            case "--probe":
                probe = true
            case "--mode":
                idx += 1
                guard idx < arguments.count, let parsed = WorkerMode(rawValue: arguments[idx]) else {
                    throw WorkerConfigError.invalidArgument("--mode")
                }
                mode = parsed
            case "--model-id":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--model-id") }
                modelId = arguments[idx]
            case "--model-dir":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--model-dir") }
                modelDir = arguments[idx]
            case "--mtp-dir":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--mtp-dir") }
                mtpDir = arguments[idx]
            case "--mtp-block-size":
                idx += 1
                guard idx < arguments.count, let val = Int(arguments[idx]), val >= 2 else {
                    throw WorkerConfigError.invalidArgument("--mtp-block-size")
                }
                mtpBlockSize = max(2, val)
            case "--ipc-path":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--ipc-path") }
                ipcPath = arguments[idx]
            case "--auth-token-env":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--auth-token-env") }
                authTokenEnv = arguments[idx]
            case "--token":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--token") }
                explicitToken = arguments[idx]
            case "--listen":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--listen") }
                listenAddress = arguments[idx]
            case "--mdns-host":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--mdns-host") }
                mdnsHost = arguments[idx]
            case "--mdns-service-name":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--mdns-service-name") }
                mdnsServiceName = arguments[idx]
            case "--memory-limit-mb":
                idx += 1
                guard idx < arguments.count, let val = UInt64(arguments[idx]) else {
                    throw WorkerConfigError.invalidArgument("--memory-limit-mb")
                }
                memoryLimitMB = val
            case "--mlx-cache-limit-mb":
                idx += 1
                guard idx < arguments.count, let val = UInt64(arguments[idx]) else {
                    throw WorkerConfigError.invalidArgument("--mlx-cache-limit-mb")
                }
                mlxCacheLimitMB = val
            case "--kv-cache-budget-mb":
                idx += 1
                guard idx < arguments.count, let val = UInt64(arguments[idx]), val >= 64 else {
                    throw WorkerConfigError.invalidArgument("--kv-cache-budget-mb")
                }
                kvCacheBudgetMB = val
            case "--kv-cache-slots":
                idx += 1
                guard idx < arguments.count, let val = Int(arguments[idx]), val >= 1 else {
                    throw WorkerConfigError.invalidArgument("--kv-cache-slots")
                }
                kvCacheSlots = val
            case "--threads":
                idx += 1
                guard idx < arguments.count, let val = Int(arguments[idx]), val > 0 else {
                    throw WorkerConfigError.invalidArgument("--threads")
                }
                threads = val
            case "--llm-dir":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--llm-dir") }
                llmDir = arguments[idx]
            case "--asr-dir":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--asr-dir") }
                asrDir = arguments[idx]
            case "--tts-dir":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--tts-dir") }
                ttsDir = arguments[idx]
            case "--corpus":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--corpus") }
                corpusPath = arguments[idx]
            case "--audio":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--audio") }
                audioPaths.append(arguments[idx])
            case "--ref-audio":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--ref-audio") }
                refAudioPath = arguments[idx]
            case "--ref-text":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--ref-text") }
                refText = arguments[idx]
            case "--out-json":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--out-json") }
                outJSONPath = arguments[idx]
            case "--artifacts-dir":
                idx += 1
                guard idx < arguments.count else { throw WorkerConfigError.invalidArgument("--artifacts-dir") }
                artifactsDir = arguments[idx]
            default:
                throw WorkerConfigError.unknownArgument(arg)
            }
            idx += 1
        }

        if !showHelp && modelId.isEmpty {
            switch mode {
            case .llm, .asr, .tts:
                throw WorkerConfigError.missingRequired("--model-id")
            case .benchmark, .serveAll:
                modelId = "acpm-bundle"
            }
        }

        return WorkerCLIOptions(
            mode: mode,
            modelId: modelId,
            modelDir: modelDir,
            mtpDir: mtpDir,
            mtpBlockSize: mtpBlockSize,
            ipcPath: ipcPath,
            authTokenEnv: authTokenEnv,
            explicitToken: explicitToken,
            listenAddress: listenAddress,
            mdnsHost: mdnsHost,
            mdnsServiceName: mdnsServiceName,
            memoryLimitMB: memoryLimitMB,
            mlxCacheLimitMB: mlxCacheLimitMB,
            kvCacheBudgetMB: kvCacheBudgetMB,
            kvCacheSlots: kvCacheSlots,
            threads: threads,
            probe: probe,
            showHelp: showHelp,
            llmDir: llmDir,
            asrDir: asrDir,
            ttsDir: ttsDir,
            corpusPath: corpusPath,
            audioPaths: audioPaths,
            refAudioPath: refAudioPath,
            refText: refText,
            outJSONPath: outJSONPath,
            artifactsDir: artifactsDir
        )
    }
}

public enum WorkerConfigError: Error, Equatable, Sendable {
    case missingRequired(String)
    case invalidArgument(String)
    case unknownArgument(String)
}

public enum WorkerFrameEmitter {
    public static let prefix = "ACPM_FRAME\t"

    public static func encodeLine(_ frame: WorkerFrameEnvelope) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(frame)
        guard let json = String(data: data, encoding: .utf8) else {
            throw CocoaError(.fileWriteInapplicableStringEncoding)
        }
        return prefix + json
    }

    public static func emit(_ frame: WorkerFrameEnvelope) {
        guard let line = try? encodeLine(frame) else { return }
        if let data = (line + "\n").data(using: .utf8) {
            FileHandle.standardOutput.write(data)
        }
    }
}
