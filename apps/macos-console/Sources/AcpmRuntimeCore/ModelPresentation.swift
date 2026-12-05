import AcpmClient
import Foundation

/// View-ready state for a model derived from raw server status and short-lived activity hysteresis.
public struct ModelPresentation: Sendable, Equatable {
    public let effectiveState: String
    public let idleRemainingSec: UInt64?
    public let isBusy: Bool

    public init(effectiveState: String, idleRemainingSec: UInt64?, isBusy: Bool) {
        self.effectiveState = effectiveState
        self.idleRemainingSec = idleRemainingSec
        self.isBusy = isBusy
    }
}

/// Stabilizes rapid `RUNNING <-> WARM` transitions across streaming chunks and continuous calls
/// without mutating raw server DTOs or duplicating per-model timers.
public struct ModelActivityTracker: Sendable, Equatable {
    public var holdDuration: Duration
    private var holdUntilByModelId: [String: Date] = [:]

    public init(holdDuration: Duration = .seconds(2)) {
        self.holdDuration = holdDuration
    }

    public var nextExpiryDate: Date? {
        holdUntilByModelId.values.min()
    }

    private var holdInterval: TimeInterval {
        let (seconds, attoseconds) = holdDuration.components
        return max(0, Double(seconds) + Double(attoseconds) / 1e18)
    }

    public mutating func clear() {
        holdUntilByModelId.removeAll()
    }

    @discardableResult
    public mutating func pruneExpired(now: Date = Date()) -> [String] {
        let expired = holdUntilByModelId
            .compactMap { $0.value <= now ? $0.key : nil }
            .sorted()
        for modelId in expired {
            holdUntilByModelId.removeValue(forKey: modelId)
        }
        return expired
    }

    /// Records a state transition for `modelId` and returns `true` when the effective visual state changed.
    @discardableResult
    public mutating func recordState(
        modelId: String,
        previousRawState: String?,
        newState: String,
        now: Date = Date()
    ) -> Bool {
        let wasHeld = isHeld(modelId: modelId, now: now)
        let prevEffective = effectiveState(rawState: previousRawState, isHeld: wasHeld)
        let upper = newState.uppercased()

        if upper == "RUNNING" {
            setHold(for: modelId, now: now)
        } else if upper == "WARM", previousRawState?.uppercased() == "RUNNING" || wasHeld {
            setHold(for: modelId, now: now)
        } else {
            holdUntilByModelId.removeValue(forKey: modelId)
        }

        let nowHeld = isHeld(modelId: modelId, now: now)
        let nextEffective = effectiveState(rawState: upper, isHeld: nowHeld)
        return prevEffective != nextEffective
    }

    /// Reconciles active holds against a full polled model list.
    public mutating func sync(models: [ModelStatusInfo], now: Date = Date()) {
        _ = pruneExpired(now: now)
        let validIds = Set(models.map(\.id))
        holdUntilByModelId = holdUntilByModelId.filter { validIds.contains($0.key) }

        for model in models {
            let upper = model.state.uppercased()
            if upper == "RUNNING" {
                setHold(for: model.id, now: now)
            } else if upper != "WARM" {
                holdUntilByModelId.removeValue(forKey: model.id)
            }
        }
    }

    public func presentation(for model: ModelStatusInfo, now: Date = Date()) -> ModelPresentation {
        let effective = effectiveState(rawState: model.state, isHeld: isHeld(modelId: model.id, now: now))
        let idleRemaining = (effective == "WARM" && model.pinPolicy != "pinned") ? model.idleRemainingSec : nil
        let isBusy = effective == "RUNNING" || effective == "LOADING" || effective == "UNLOADING"
        return ModelPresentation(effectiveState: effective, idleRemainingSec: idleRemaining, isBusy: isBusy)
    }

    private mutating func setHold(for modelId: String, now: Date) {
        if holdInterval > 0 {
            holdUntilByModelId[modelId] = now.addingTimeInterval(holdInterval)
        } else {
            holdUntilByModelId.removeValue(forKey: modelId)
        }
    }

    private func isHeld(modelId: String, now: Date) -> Bool {
        guard let until = holdUntilByModelId[modelId] else { return false }
        return until > now
    }

    private func effectiveState(rawState: String?, isHeld: Bool) -> String {
        let upper = (rawState ?? "STOPPED").uppercased()
        if upper == "WARM" && isHeld {
            return "RUNNING"
        }
        return upper
    }
}
