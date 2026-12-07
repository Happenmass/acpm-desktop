import Foundation
import MLX
import WorkerCore

/// Centralized process-wide MLX Metal memory governor.
///
/// Separates Metal allocator buffer-pool management (`Memory.memoryLimit`,
/// `Memory.cacheLimit`, and post-request `Memory.clearCache()`) from semantic
/// engine caches (`PrefixCacheBox`, `voiceCache`), ensuring variable-length
/// scratch buffers never accumulate across requests while warm semantic state
/// remains resident.
final class MLXMemoryGovernor: @unchecked Sendable {
    static let shared = MLXMemoryGovernor()

    private let lock = NSLock()
    private var policy = WorkerMemoryBudgetPolicy.resolve(memoryLimitMB: nil)

    private init() {}

    @discardableResult
    func configure(_ newPolicy: WorkerMemoryBudgetPolicy) -> WorkerMemoryBudgetPolicy {
        lock.withLock {
            policy = newPolicy
        }
        if let memBytes = newPolicy.memoryLimitBytes {
            Memory.memoryLimit = memBytes
        }
        Memory.cacheLimit = newPolicy.cacheLimitBytes
        return newPolicy
    }

    func currentPolicy() -> WorkerMemoryBudgetPolicy {
        lock.withLock { policy }
    }

    /// Reclaim excess dead Metal buffer-pool memory after a GPU request finishes,
    /// without disturbing semantic prefix/voice caches.
    func reconcileAfterRequest() {
        let softBytes = lock.withLock { policy.softIdleCacheBytes }
        if Memory.cacheMemory > softBytes {
            Memory.clearCache()
        }
    }

    /// Reclaim all idle Metal buffer-pool slabs on demand without evicting
    /// semantic prefix/voice caches.
    func reclaimAllocatorCache() {
        Memory.clearCache()
    }

    func snapshot() -> WorkerMemorySnapshot {
        let unifiedMB = ProcessMemory.currentUnifiedMB()
        let mlxSnap = Memory.snapshot()
        let bytesPerMB = 1024 * 1024
        return WorkerMemorySnapshot(
            unifiedMB: unifiedMB,
            allocator: AllocatorMemorySnapshot(
                activeMB: UInt64(max(0, mlxSnap.activeMemory) / bytesPerMB),
                cacheMB: UInt64(max(0, mlxSnap.cacheMemory) / bytesPerMB),
                peakMB: UInt64(max(0, mlxSnap.peakMemory) / bytesPerMB)
            )
        )
    }

    func metricsDictionary() -> [String: Any] {
        let snap = snapshot()
        var dict: [String: Any] = [
            "unified_mb": snap.unifiedMB,
        ]
        if let alloc = snap.allocator {
            dict["allocator"] = [
                "active_mb": alloc.activeMB,
                "cache_mb": alloc.cacheMB,
                "peak_mb": alloc.peakMB,
            ]
        }
        return dict
    }
}
