use crate::weight_store::ResolvedModel;
use crate::worker_pool::{
    primary_pool_mb, RequestContext, ReserveOutcome, WarmLookup, WorkerLease, WorkerPool,
};
use acpm_pal::SystemTelemetry;
use acpm_protocol::{
    ApiError, ComputeSlot, ErrorCode, FailureStage, MemoryPressure, Priority, ResourceBudget,
    ResourceVector,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, Notify};
use tracing::info;

struct SlotWaiter {
    seq: u64,
    rank: u8,
    tx: oneshot::Sender<SlotPermit>,
}

struct GateState {
    max_concurrent: usize,
    active: usize,
    next_seq: u64,
    waiters: Vec<SlotWaiter>,
    pending_intents: BTreeMap<u8, usize>,
}

pub struct SlotGate {
    state: Mutex<GateState>,
    intent_notify: Notify,
}

pub struct IntentGuard {
    gate: Arc<SlotGate>,
    rank: u8,
}

impl Drop for IntentGuard {
    fn drop(&mut self) {
        {
            let mut guard = self.gate.state.lock().unwrap();
            if let Some(cnt) = guard.pending_intents.get_mut(&self.rank) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    guard.pending_intents.remove(&self.rank);
                }
            }
            self.gate.dispatch_waiters_locked(&mut guard);
        }
        self.gate.intent_notify.notify_waiters();
    }
}

pub struct SlotPermit {
    gate: Arc<SlotGate>,
    armed: AtomicBool,
}

impl SlotPermit {
    fn new(gate: Arc<SlotGate>) -> Self {
        Self {
            gate,
            armed: AtomicBool::new(true),
        }
    }

    fn disarm(&self) {
        self.armed.store(false, Ordering::SeqCst);
    }
}

impl Drop for SlotPermit {
    fn drop(&mut self) {
        if self.armed.swap(false, Ordering::SeqCst) {
            self.gate.release();
        }
    }
}

impl SlotGate {
    pub fn new(max_concurrent: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateState {
                max_concurrent: max_concurrent.max(1),
                active: 0,
                next_seq: 0,
                waiters: Vec::new(),
                pending_intents: BTreeMap::new(),
            }),
            intent_notify: Notify::new(),
        })
    }

    pub fn set_max_concurrent(&self, max_concurrent: usize) {
        self.state.lock().unwrap().max_concurrent = max_concurrent.max(1);
    }

    pub fn register_intent(self: &Arc<Self>, priority: Priority) -> IntentGuard {
        let rank = priority.retention_rank();
        let mut guard = self.state.lock().unwrap();
        *guard.pending_intents.entry(rank).or_insert(0) += 1;
        IntentGuard {
            gate: Arc::clone(self),
            rank,
        }
    }

    fn has_higher_pending_intent(guard: &GateState, rank: u8) -> bool {
        guard
            .pending_intents
            .iter()
            .any(|(&r, &cnt)| r > rank && cnt > 0)
    }

    pub async fn wait_until_no_higher_intent(&self, priority: Priority, timeout: Duration) -> Result<f64, ()> {
        let rank = priority.retention_rank();
        let start = Instant::now();
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let notified = self.intent_notify.notified();
            {
                let guard = self.state.lock().unwrap();
                if !Self::has_higher_pending_intent(&guard, rank) {
                    return Ok(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                return Err(());
            }
            tokio::select! {
                _ = notified => {}
                _ = tokio::time::sleep(rem) => return Err(()),
            }
        }
    }

    fn dispatch_waiters_locked(self: &Arc<Self>, guard: &mut GateState) {
        guard.waiters.retain(|w| !w.tx.is_closed());
        while guard.active < guard.max_concurrent && !guard.waiters.is_empty() {
            let best_idx = guard
                .waiters
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.rank.cmp(&b.rank).then_with(|| b.seq.cmp(&a.seq)))
                .map(|(idx, _)| idx);

            let Some(idx) = best_idx else {
                break;
            };
            let best_rank = guard.waiters[idx].rank;
            if Self::has_higher_pending_intent(guard, best_rank) {
                break;
            }
            let waiter = guard.waiters.remove(idx);
            let permit = SlotPermit::new(Arc::clone(self));
            match waiter.tx.send(permit) {
                Ok(()) => {
                    guard.active += 1;
                }
                Err(returned) => {
                    returned.disarm();
                }
            }
        }
    }

    pub async fn acquire(
        self: &Arc<Self>,
        priority: Priority,
        timeout: Duration,
    ) -> Result<(SlotPermit, f64), ()> {
        let rank = priority.retention_rank();
        let start = Instant::now();
        let rx = {
            let mut guard = self.state.lock().unwrap();
            if guard.active < guard.max_concurrent
                && !Self::has_higher_pending_intent(&guard, rank)
                && !guard
                    .waiters
                    .iter()
                    .any(|w| !w.tx.is_closed() && w.rank >= rank)
            {
                guard.active += 1;
                return Ok((SlotPermit::new(Arc::clone(self)), 0.0));
            }
            let seq = guard.next_seq;
            guard.next_seq += 1;
            let (tx, rx) = oneshot::channel();
            guard.waiters.push(SlotWaiter { seq, rank, tx });
            rx
        };

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(permit)) => {
                let waited_ms = start.elapsed().as_secs_f64() * 1000.0;
                Ok((permit, waited_ms))
            }
            _ => {
                let mut guard = self.state.lock().unwrap();
                guard.waiters.retain(|w| !w.tx.is_closed());
                self.dispatch_waiters_locked(&mut guard);
                Err(())
            }
        }
    }

    fn release(self: &Arc<Self>) {
        let mut guard = self.state.lock().unwrap();
        guard.active = guard.active.saturating_sub(1);
        self.dispatch_waiters_locked(&mut guard);
    }

    pub fn active_count(&self) -> usize {
        self.state.lock().unwrap().active
    }

    pub fn queued_count(&self) -> usize {
        self.state
            .lock()
            .unwrap()
            .waiters
            .iter()
            .filter(|w| !w.tx.is_closed())
            .count()
    }
}

pub struct ExecutionLease {
    // Field drop order matters: worker drops before compute slot so `in_flight` reaches 0
    // before the next compute waiter wakes and potentially evicts idle workers.
    pub worker: WorkerLease,
    _slot: Option<SlotPermit>,
    pub queue_ms: f64,
}

impl ExecutionLease {
    pub fn endpoint(&self) -> &crate::worker_client::WorkerEndpoint {
        self.worker.endpoint()
    }

    pub fn token(&self) -> &str {
        self.worker.token()
    }

    pub fn pid(&self) -> u32 {
        self.worker.pid()
    }

    pub fn model_load_ms(&self) -> f64 {
        self.worker.model_load_ms
    }
}

pub fn compute_worker_memory_limit_mb(effective_footprint_mb: u64, pool_budget_mb: u64) -> u64 {
    if pool_budget_mb == 0 {
        return effective_footprint_mb.max(1024);
    }
    let headroom_mb = (effective_footprint_mb / 2).max(2048);
    effective_footprint_mb
        .saturating_add(headroom_mb)
        .min(pool_budget_mb)
}

pub struct ExecutionScheduler {
    budget: Arc<RwLock<ResourceBudget>>,
    telemetry: Arc<dyn SystemTelemetry>,
    queue_timeout: Duration,
    gpu_gate: Arc<SlotGate>,
    cpu_gate: Arc<SlotGate>,
}

impl ExecutionScheduler {
    pub fn new(
        budget: ResourceBudget,
        telemetry: Arc<dyn SystemTelemetry>,
        queue_timeout: Duration,
    ) -> Arc<Self> {
        let gpu_gate = SlotGate::new(budget.max_concurrent_gpu);
        let cpu_gate = SlotGate::new(budget.max_concurrent_cpu);
        Arc::new(Self {
            budget: RwLock::new(budget).into(),
            telemetry,
            queue_timeout,
            gpu_gate,
            cpu_gate,
        })
    }

    pub fn update_budget(&self, budget: ResourceBudget) {
        self.gpu_gate.set_max_concurrent(budget.max_concurrent_gpu);
        self.cpu_gate.set_max_concurrent(budget.max_concurrent_cpu);
        *self.budget.write().unwrap() = budget;
    }

    pub fn budget_limits(&self) -> ResourceVector {
        self.budget.read().unwrap().limits.clone()
    }

    pub fn active_requests(&self) -> usize {
        self.gpu_gate.active_count() + self.cpu_gate.active_count()
    }

    pub fn queued_requests(&self, pool: &WorkerPool) -> usize {
        self.gpu_gate.queued_count() + self.cpu_gate.queued_count() + pool.memory_waiter_count()
    }

    fn gate_for_slot(&self, slot: ComputeSlot) -> &Arc<SlotGate> {
        match slot {
            ComputeSlot::Gpu { .. } => &self.gpu_gate,
            ComputeSlot::Cpu => &self.cpu_gate,
        }
    }

    pub async fn acquire_execution(
        &self,
        pool: &Arc<WorkerPool>,
        resolved: &ResolvedModel,
        ctx: &RequestContext,
        operation: &str,
        need_compute_slot: bool,
        mark_running: bool,
    ) -> Result<ExecutionLease, ApiError> {
        let started = Instant::now();
        let deadline = tokio::time::Instant::now() + self.queue_timeout;
        let mut queue_ms = 0.0f64;
        let mut observed_load_ms = 0.0f64;

        if !need_compute_slot {
            self.ensure_warm_worker(
                pool,
                resolved,
                ctx,
                operation,
                started,
                deadline,
                &mut queue_ms,
                &mut observed_load_ms,
            )
            .await?;

            loop {
                let expected_fp = resolved.launch_fingerprint();
                match pool.try_lease_warm(&resolved.entry.id, &expected_fp, mark_running) {
                    WarmLookup::Leased(mut lease) => {
                        if observed_load_ms > 0.0 {
                            lease.model_load_ms = observed_load_ms;
                        }
                        return Ok(ExecutionLease {
                            worker: lease,
                            _slot: None,
                            queue_ms,
                        });
                    }
                    _ => {
                        self.ensure_warm_worker(
                            pool,
                            resolved,
                            ctx,
                            operation,
                            started,
                            deadline,
                            &mut queue_ms,
                            &mut observed_load_ms,
                        )
                        .await?;
                    }
                }
            }
        }

        let _intent = self
            .gate_for_slot(resolved.variant.compute_slot)
            .register_intent(ctx.priority);

        loop {
            // Yield to any higher-priority request preparing/evicting before cold-starting or acquiring.
            let gate = self.gate_for_slot(resolved.variant.compute_slot);
            let rem_intent = deadline.saturating_duration_since(tokio::time::Instant::now());
            let waited_intent = gate
                .wait_until_no_higher_intent(ctx.priority, rem_intent)
                .await
                .map_err(|()| {
                    pool.record_failure(
                        ctx,
                        Some(&resolved.entry.id),
                        operation,
                        FailureStage::SchedulerQueue,
                        ErrorCode::QueueTimeout,
                        "COMPUTE_SLOT_QUEUE_TIMEOUT",
                        "Timed out waiting for higher-priority work.",
                        None,
                        started.elapsed().as_millis() as i64,
                        None,
                    )
                })?;
            queue_ms += waited_intent;

            // Never hold a compute slot while evicting, waiting on memory, or loading model weights.
            self.ensure_warm_worker(
                pool,
                resolved,
                ctx,
                operation,
                started,
                deadline,
                &mut queue_ms,
                &mut observed_load_ms,
            )
            .await?;

            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                return Err(pool.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::SchedulerQueue,
                    ErrorCode::QueueTimeout,
                    "COMPUTE_SLOT_QUEUE_TIMEOUT",
                    "Timed out waiting in priority execution queue.",
                    None,
                    started.elapsed().as_millis() as i64,
                    None,
                ));
            }

            let gate = self.gate_for_slot(resolved.variant.compute_slot);
            let (permit, slot_waited_ms) = gate.acquire(ctx.priority, rem).await.map_err(|()| {
                pool.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::SchedulerQueue,
                    ErrorCode::QueueTimeout,
                    "COMPUTE_SLOT_QUEUE_TIMEOUT",
                    "Timed out waiting in priority execution queue.",
                    None,
                    started.elapsed().as_millis() as i64,
                    None,
                )
            })?;
            queue_ms += slot_waited_ms;

            let expected_fp = resolved.launch_fingerprint();
            match pool.try_lease_warm(&resolved.entry.id, &expected_fp, mark_running) {
                WarmLookup::Leased(mut lease) => {
                    if observed_load_ms > 0.0 {
                        lease.model_load_ms = observed_load_ms;
                    }
                    return Ok(ExecutionLease {
                        worker: lease,
                        _slot: Some(permit),
                        queue_ms,
                    });
                }
                WarmLookup::NotLoaded
                | WarmLookup::WaitStartup(_)
                | WarmLookup::WaitTransition
                | WarmLookup::NeedsStopDead
                | WarmLookup::StaleNeedsReload => {
                    // Worker was evicted or died before we acquired the slot; drop slot immediately
                    // so higher-priority work can proceed while we reload/wait.
                    drop(permit);
                }
            }
        }
    }

    pub async fn acquire_running_execution(
        &self,
        pool: &Arc<WorkerPool>,
        resolved: &ResolvedModel,
        ctx: &RequestContext,
        operation: &str,
        mark_running: bool,
    ) -> Result<Option<ExecutionLease>, ApiError> {
        let started = Instant::now();
        let deadline = tokio::time::Instant::now() + self.queue_timeout;
        let mut queue_ms = 0.0f64;

        loop {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                return Err(pool.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::SchedulerQueue,
                    ErrorCode::QueueTimeout,
                    "COMPUTE_SLOT_QUEUE_TIMEOUT",
                    "Timed out waiting in priority execution queue.",
                    None,
                    started.elapsed().as_millis() as i64,
                    None,
                ));
            }

            let gate = self.gate_for_slot(resolved.variant.compute_slot);
            let (permit, waited_ms) = gate.acquire(ctx.priority, rem).await.map_err(|()| {
                pool.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::SchedulerQueue,
                    ErrorCode::QueueTimeout,
                    "COMPUTE_SLOT_QUEUE_TIMEOUT",
                    "Timed out waiting in priority execution queue.",
                    None,
                    started.elapsed().as_millis() as i64,
                    None,
                )
            })?;
            queue_ms += waited_ms;

            let expected_fp = resolved.launch_fingerprint();
            match pool.try_lease_warm(&resolved.entry.id, &expected_fp, mark_running) {
                WarmLookup::Leased(lease) => {
                    return Ok(Some(ExecutionLease {
                        worker: lease,
                        _slot: Some(permit),
                        queue_ms,
                    }));
                }
                WarmLookup::NotLoaded | WarmLookup::NeedsStopDead => {
                    drop(permit);
                    return Ok(None);
                }
                WarmLookup::StaleNeedsReload => {
                    drop(permit);
                    if !pool.stop_worker_if_idle(&resolved.entry.id).await {
                        Self::await_state_transition(
                            pool, resolved, ctx, operation, started, deadline, &mut queue_ms,
                        )
                        .await?;
                    }
                    return Ok(None);
                }
                WarmLookup::WaitStartup(mut rx) => {
                    drop(permit);
                    let wait_start = Instant::now();
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        return Err(pool.record_failure(
                            ctx,
                            Some(&resolved.entry.id),
                            operation,
                            FailureStage::SchedulerQueue,
                            ErrorCode::QueueTimeout,
                            "WORKER_TRANSITION_TIMEOUT",
                            "Timed out waiting for worker state transition.",
                            None,
                            started.elapsed().as_millis() as i64,
                            None,
                        ));
                    }
                    let _ = tokio::time::timeout(rem, rx.changed()).await;
                    queue_ms += wait_start.elapsed().as_secs_f64() * 1000.0;
                }
                WarmLookup::WaitTransition => {
                    drop(permit);
                    let wait_start = Instant::now();
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        return Err(pool.record_failure(
                            ctx,
                            Some(&resolved.entry.id),
                            operation,
                            FailureStage::SchedulerQueue,
                            ErrorCode::QueueTimeout,
                            "WORKER_TRANSITION_TIMEOUT",
                            "Timed out waiting for worker state transition.",
                            None,
                            started.elapsed().as_millis() as i64,
                            None,
                        ));
                    }
                    tokio::select! {
                        _ = pool.state_notify().notified() => {}
                        _ = tokio::time::sleep(rem) => {}
                    }
                    queue_ms += wait_start.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn ensure_warm_worker(
        &self,
        pool: &Arc<WorkerPool>,
        resolved: &ResolvedModel,
        ctx: &RequestContext,
        operation: &str,
        started: Instant,
        deadline: tokio::time::Instant,
        queue_ms: &mut f64,
        observed_load_ms: &mut f64,
    ) -> Result<(), ApiError> {
        loop {
            let expected_fp = resolved.launch_fingerprint();
            match pool.try_lease_warm(&resolved.entry.id, &expected_fp, false) {
                WarmLookup::Leased(_) => return Ok(()),
                WarmLookup::WaitStartup(rx) => {
                    if Self::await_startup_rx(pool, resolved, ctx, operation, started, deadline, rx, queue_ms)
                        .await?
                    {
                        return Ok(());
                    }
                    continue;
                }
                WarmLookup::WaitTransition => {
                    Self::await_state_transition(pool, resolved, ctx, operation, started, deadline, queue_ms)
                        .await?;
                    continue;
                }
                WarmLookup::NeedsStopDead => {
                    pool.stop_and_remove_worker(&resolved.entry.id).await;
                    continue;
                }
                WarmLookup::StaleNeedsReload => {
                    if !pool.stop_worker_if_idle(&resolved.entry.id).await {
                        Self::await_state_transition(pool, resolved, ctx, operation, started, deadline, queue_ms)
                            .await?;
                    }
                    continue;
                }
                WarmLookup::NotLoaded => {}
            }

            if self.telemetry.memory_pressure() == MemoryPressure::Critical
                && ctx.priority == Priority::Batch
            {
                return Err(pool.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::SchedulerQueue,
                    ErrorCode::InsufficientMemory,
                    "CRITICAL_MEMORY_PRESSURE",
                    "Paused cold start of batch model during critical system memory pressure.",
                    None,
                    started.elapsed().as_millis() as i64,
                    None,
                ));
            }

            let budget_limits = self.budget_limits();
            match pool.reserve_if_admitted(resolved, &budget_limits, ctx) {
                ReserveOutcome::AlreadyWarm => return Ok(()),
                ReserveOutcome::WaitStartup(rx) => {
                    if Self::await_startup_rx(pool, resolved, ctx, operation, started, deadline, rx, queue_ms)
                        .await?
                    {
                        return Ok(());
                    }
                }
                ReserveOutcome::WaitTransition => {
                    Self::await_state_transition(pool, resolved, ctx, operation, started, deadline, queue_ms)
                        .await?;
                }
                ReserveOutcome::NeedsStopDead => {
                    pool.stop_and_remove_worker(&resolved.entry.id).await;
                }
                ReserveOutcome::StaleNeedsReload => {
                    if !pool.stop_worker_if_idle(&resolved.entry.id).await {
                        Self::await_state_transition(pool, resolved, ctx, operation, started, deadline, queue_ms)
                            .await?;
                    }
                }
                ReserveOutcome::Admitted(reservation) => {
                    let spawn_start = Instant::now();
                    let worker_mem_limit_mb = compute_worker_memory_limit_mb(
                        primary_pool_mb(
                            pool.host_profile(),
                            &resolved.variant.compute_slot,
                            &resolved.effective_footprint(),
                        ),
                        primary_pool_mb(
                            pool.host_profile(),
                            &resolved.variant.compute_slot,
                            &budget_limits,
                        ),
                    );
                    let worker = pool
                        .spawn_reserved(
                            reservation,
                            resolved,
                            worker_mem_limit_mb,
                            ctx,
                            operation,
                            started,
                        )
                        .await?;
                    *observed_load_ms = worker
                        .mutable
                        .lock()
                        .unwrap()
                        .model_load_ms
                        .unwrap_or_else(|| spawn_start.elapsed().as_secs_f64() * 1000.0);
                    return Ok(());
                }
                ReserveOutcome::EvictAndRetry(evict_model_ids) => {
                    for victim_id in evict_model_ids {
                        info!(
                            incoming = %resolved.entry.id,
                            victim = %victim_id,
                            "evicting idle worker under memory budget before load"
                        );
                        pool.stop_and_remove_worker(&victim_id).await;
                    }
                }
                ReserveOutcome::RetryMemoryCheckImmediately => {}
                ReserveOutcome::WaitMemory(rx) => {
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        pool.prune_memory_waiters();
                        return Err(pool.record_failure(
                            ctx,
                            Some(&resolved.entry.id),
                            operation,
                            FailureStage::SchedulerQueue,
                            ErrorCode::QueueTimeout,
                            "MEMORY_BUDGET_QUEUE_TIMEOUT",
                            "Timed out waiting for busy models to release memory budget.",
                            None,
                            started.elapsed().as_millis() as i64,
                            None,
                        ));
                    }
                    let wait_start = Instant::now();
                    match tokio::time::timeout(rem, rx).await {
                        Ok(Ok(())) | Ok(Err(_)) => {
                            *queue_ms += wait_start.elapsed().as_secs_f64() * 1000.0;
                        }
                        Err(_) => {
                            pool.prune_memory_waiters();
                            return Err(pool.record_failure(
                                ctx,
                                Some(&resolved.entry.id),
                                operation,
                                FailureStage::SchedulerQueue,
                                ErrorCode::QueueTimeout,
                                "MEMORY_BUDGET_QUEUE_TIMEOUT",
                                "Timed out waiting for busy models to release memory budget.",
                                None,
                                started.elapsed().as_millis() as i64,
                                None,
                            ));
                        }
                    }
                }
                ReserveOutcome::RejectedExceedsBudget(missing_pools) => {
                    return Err(pool.record_failure(
                        ctx,
                        Some(&resolved.entry.id),
                        operation,
                        FailureStage::SchedulerQueue,
                        ErrorCode::InsufficientMemory,
                        "MODEL_EXCEEDS_HOST_BUDGET",
                        &format!(
                            "Model '{}' ({:?}) exceeds available host budget {:?} (overflowing: {:?}).",
                            resolved.entry.id, resolved.variant.footprint, budget_limits, missing_pools
                        ),
                        None,
                        started.elapsed().as_millis() as i64,
                        None,
                    ));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn await_startup_rx(
        pool: &WorkerPool,
        resolved: &ResolvedModel,
        ctx: &RequestContext,
        operation: &str,
        started: Instant,
        deadline: tokio::time::Instant,
        mut rx: crate::worker_pool::StartupWatchRx,
        queue_ms: &mut f64,
    ) -> Result<bool, ApiError> {
        let wait_start = Instant::now();
        loop {
            if let Some(outcome) = rx.borrow().clone() {
                *queue_ms += wait_start.elapsed().as_secs_f64() * 1000.0;
                return match outcome {
                    Ok(_) => Ok(true),
                    Err(err) => Err(err),
                };
            }
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                return Err(pool.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::SchedulerQueue,
                    ErrorCode::QueueTimeout,
                    "WORKER_TRANSITION_TIMEOUT",
                    "Timed out waiting for concurrent worker startup.",
                    None,
                    started.elapsed().as_millis() as i64,
                    None,
                ));
            }
            match tokio::time::timeout(rem, rx.changed()).await {
                Ok(Ok(())) => continue,
                Ok(Err(_)) => {
                    *queue_ms += wait_start.elapsed().as_secs_f64() * 1000.0;
                    return Ok(false);
                }
                Err(_) => {
                    return Err(pool.record_failure(
                        ctx,
                        Some(&resolved.entry.id),
                        operation,
                        FailureStage::SchedulerQueue,
                        ErrorCode::QueueTimeout,
                        "WORKER_TRANSITION_TIMEOUT",
                        "Timed out waiting for concurrent worker startup.",
                        None,
                        started.elapsed().as_millis() as i64,
                        None,
                    ));
                }
            }
        }
    }

    async fn await_state_transition(
        pool: &WorkerPool,
        resolved: &ResolvedModel,
        ctx: &RequestContext,
        operation: &str,
        started: Instant,
        deadline: tokio::time::Instant,
        queue_ms: &mut f64,
    ) -> Result<(), ApiError> {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        if rem.is_zero() {
            return Err(pool.record_failure(
                ctx,
                Some(&resolved.entry.id),
                operation,
                FailureStage::SchedulerQueue,
                ErrorCode::QueueTimeout,
                "WORKER_TRANSITION_TIMEOUT",
                "Timed out waiting for worker state transition.",
                None,
                started.elapsed().as_millis() as i64,
                None,
            ));
        }
        let wait_start = Instant::now();
        tokio::select! {
            _ = pool.state_notify().notified() => {}
            _ = tokio::time::sleep(rem) => {}
        }
        *queue_ms += wait_start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::DiagnosticsStore;
    use crate::runtimes::RuntimeRegistry;
    use crate::weight_store::resolve_installed_model;
    use crate::worker_pool::PriorityWakeQueue;
    use acpm_pal::mock::MockTelemetry;
    use acpm_pal::{RuntimePaths, SystemTelemetry};
    use acpm_protocol::{BudgetTier, PinPolicy};
    use acpm_registry::{compute_default_budget, ModelRegistry};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex as StdMutex;
    use tokio::sync::broadcast;
    use uuid::Uuid;

    fn write_counting_mock_worker(dir: &Path, spawn_log: &Path) -> PathBuf {
        let path = dir.join("mock_worker_sched.py");
        let script = format!(
            r#"#!/usr/bin/env python3
import argparse, json, os, socket, sys, threading

SPAWN_LOG = {spawn_log:?}
parser = argparse.ArgumentParser()
parser.add_argument("--mode", required=True)
parser.add_argument("--model-id", required=True)
parser.add_argument("--model-dir", required=True)
parser.add_argument("--ipc-path", required=True)
parser.add_argument("--auth-token-env", required=True)
parser.add_argument("--memory-limit-mb", type=int, default=4096)
parser.add_argument("--threads", type=int, default=4)
args, _ = parser.parse_known_args()

with open(SPAWN_LOG, "a") as f:
    f.write(args.model_id + "\n")

if os.path.exists(args.ipc_path):
    os.unlink(args.ipc_path)
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(args.ipc_path)
srv.listen(32)
srv.settimeout(0.5)

stop_event = threading.Event()
def stdin_loop():
    for line in sys.stdin:
        if "shutdown" in line.lower():
            stop_event.set()
            break
    stop_event.set()
threading.Thread(target=stdin_loop, daemon=True).start()

print("ACPM_FRAME\t" + json.dumps({{"type":"state","state":"LOADING","ts_ms":2}}), flush=True)
print("ACPM_FRAME\t" + json.dumps({{"type":"state","state":"WARM","ts_ms":3,"model_load_ms":12.0,"memory":{{"unified_mb":2048}}}}), flush=True)
while not stop_event.is_set():
    try:
        conn, _ = srv.accept()
        conn.close()
    except socket.timeout:
        pass
srv.close()
"#
        );
        std::fs::write(&path, script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        path
    }

    fn make_stub_llm_dir(dir: &Path, name: &str) -> PathBuf {
        let mdir = dir.join(name);
        std::fs::create_dir_all(&mdir).unwrap();
        std::fs::write(mdir.join("config.json"), r#"{"quantization":{"bits":8}}"#).unwrap();
        std::fs::write(mdir.join("model.safetensors"), b"stub").unwrap();
        mdir
    }

    #[tokio::test]
    async fn concurrent_cold_start_spawns_only_once() {
        let tmp = std::env::temp_dir().join(format!("acpm-sched-cold-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let spawn_log = tmp.join("spawns.log");
        let mock_bin = write_counting_mock_worker(&tmp, &spawn_log);
        let llm_dir = make_stub_llm_dir(&tmp, "llm-8bit");

        let registry = ModelRegistry::embedded_default().unwrap();
        let telemetry = Arc::new(MockTelemetry::mac_16gb());
        let profile = telemetry.host_profile().unwrap();
        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let (events_tx, _) = broadcast::channel(64);

        let mut cli_runtimes = BTreeMap::new();
        cli_runtimes.insert("mlx-swift".to_string(), mock_bin);
        let runtimes = RuntimeRegistry::new(
            paths.data_dir.clone(),
            cli_runtimes,
            BTreeMap::new(),
            None,
        );
        let uds_dir = std::env::temp_dir().join(format!(
            "sc-{}",
            &Uuid::new_v4().simple().to_string()[..8]
        ));
        let pool = WorkerPool::new(
            runtimes,
            profile.clone(),
            telemetry.clone(),
            diagnostics,
            events_tx,
            Duration::from_secs(10),
            uds_dir,
        );

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "yanmo-correct-4b-cot".to_string(),
            crate::config::ModelOverrideConfig {
                path: llm_dir,
                quant: Some("8bit".to_string()),
                idle_timeout_sec: None,
                pin_policy: Some(PinPolicy::Auto),
                ..Default::default()
            },
        );
        let resolved = Arc::new(
            resolve_installed_model(
                &registry,
                &profile.platform,
                &paths.models_dir,
                &overrides,
                "yanmo-correct-4b-cot",
                None,
                None,
            )
            .unwrap(),
        );

        let budget = compute_default_budget(&profile, BudgetTier::Balanced);
        let scheduler = ExecutionScheduler::new(budget, telemetry, Duration::from_secs(10));

        let mut handles = Vec::new();
        for i in 0..3 {
            let p = Arc::clone(&pool);
            let s = Arc::clone(&scheduler);
            let r = Arc::clone(&resolved);
            handles.push(tokio::spawn(async move {
                let ctx = RequestContext {
                    request_id: format!("r-{i}"),
                    caller: "test".to_string(),
                    priority: Priority::Interactive,
                };
                let lease = s
                    .acquire_execution(&p, &r, &ctx, "concurrent_cold", true, true)
                    .await
                    .unwrap();
                let pid = lease.pid();
                drop(lease);
                pid
            }));
        }

        let mut pids = Vec::new();
        for h in handles {
            pids.push(h.await.unwrap());
        }
        assert_eq!(pids[0], pids[1]);
        assert_eq!(pids[1], pids[2]);

        let log_content = std::fs::read_to_string(&spawn_log).unwrap();
        assert_eq!(log_content.lines().count(), 1);

        pool.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn scheduler_wakes_interactive_before_batch_on_slot_and_memory() {
        // 1) Compute SlotGate priority order
        let gate = SlotGate::new(1);
        let (first, _) = gate
            .acquire(Priority::Normal, Duration::from_secs(2))
            .await
            .unwrap();
        let order = Arc::new(StdMutex::new(Vec::<&'static str>::new()));

        let g1 = Arc::clone(&gate);
        let o1 = Arc::clone(&order);
        let h_batch = tokio::spawn(async move {
            let (_p, _) = g1
                .acquire(Priority::Batch, Duration::from_secs(2))
                .await
                .unwrap();
            o1.lock().unwrap().push("batch");
        });

        let g2 = Arc::clone(&gate);
        let o2 = Arc::clone(&order);
        let h_inter = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            let (_p, _) = g2
                .acquire(Priority::Interactive, Duration::from_secs(2))
                .await
                .unwrap();
            o2.lock().unwrap().push("interactive");
        });

        tokio::time::sleep(Duration::from_millis(45)).await;
        drop(first);
        h_batch.await.unwrap();
        h_inter.await.unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["interactive", "batch"]);

        // 2) PriorityWakeQueue memory order
        let wake_q = PriorityWakeQueue::new();
        let epoch = wake_q.epoch();
        let rx_batch = wake_q.enqueue_if_epoch(epoch, Priority::Batch).unwrap();
        let rx_inter = wake_q.enqueue_if_epoch(epoch, Priority::Interactive).unwrap();

        wake_q.bump_and_wake_highest();
        assert!(tokio::time::timeout(Duration::from_millis(200), rx_inter)
            .await
            .is_ok());

        wake_q.bump_and_wake_highest();
        assert!(tokio::time::timeout(Duration::from_millis(200), rx_batch)
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn multi_job_preemption_runs_interactive_between_warm_batch_jobs() {
        let tmp = std::env::temp_dir().join(format!("acpm-sched-preempt-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let spawn_log = tmp.join("spawns.log");
        let mock_bin = write_counting_mock_worker(&tmp, &spawn_log);
        let llm_dir = make_stub_llm_dir(&tmp, "llm-8bit");
        let tts_dir = make_stub_llm_dir(&tmp, "tts-bf16");

        let registry = ModelRegistry::embedded_default().unwrap();
        let telemetry = Arc::new(MockTelemetry::mac_16gb());
        let profile = telemetry.host_profile().unwrap();
        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let (events_tx, _) = broadcast::channel(64);

        let mut cli_runtimes = BTreeMap::new();
        cli_runtimes.insert("mlx-swift".to_string(), mock_bin);
        let runtimes = RuntimeRegistry::new(
            paths.data_dir.clone(),
            cli_runtimes,
            BTreeMap::new(),
            None,
        );
        let uds_dir = std::env::temp_dir().join(format!(
            "sc-{}",
            &Uuid::new_v4().simple().to_string()[..8]
        ));
        let pool = WorkerPool::new(
            runtimes,
            profile.clone(),
            telemetry.clone(),
            diagnostics,
            events_tx,
            Duration::from_secs(10),
            uds_dir,
        );

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "yanmo-correct-4b-cot".to_string(),
            crate::config::ModelOverrideConfig {
                path: llm_dir,
                quant: Some("8bit".to_string()),
                idle_timeout_sec: None,
                pin_policy: Some(PinPolicy::Auto),
                ..Default::default()
            },
        );
        overrides.insert(
            "qwen3-tts-1.7b".to_string(),
            crate::config::ModelOverrideConfig {
                path: tts_dir,
                quant: Some("bf16".to_string()),
                idle_timeout_sec: None,
                pin_policy: Some(PinPolicy::Auto),
                ..Default::default()
            },
        );

        let llm_resolved = Arc::new(
            resolve_installed_model(
                &registry,
                &profile.platform,
                &paths.models_dir,
                &overrides,
                "yanmo-correct-4b-cot",
                None,
                None,
            )
            .unwrap(),
        );
        let tts_resolved = Arc::new(
            resolve_installed_model(
                &registry,
                &profile.platform,
                &paths.models_dir,
                &overrides,
                "qwen3-tts-1.7b",
                None,
                None,
            )
            .unwrap(),
        );

        let mut budget = compute_default_budget(&profile, BudgetTier::Balanced);
        budget.max_concurrent_gpu = 1;
        budget.limits = ResourceVector::unified(32_768);
        let scheduler = ExecutionScheduler::new(budget, telemetry, Duration::from_secs(10));

        // Prewarm interactive LLM so it stays resident and only contends on GPU slot.
        let pre_ctx = RequestContext {
            request_id: "pre".to_string(),
            caller: "test".to_string(),
            priority: Priority::Interactive,
        };
        let pre_lease = scheduler
            .acquire_execution(&pool, &llm_resolved, &pre_ctx, "prewarm", false, false)
            .await
            .unwrap();
        drop(pre_lease);

        let timeline = Arc::new(StdMutex::new(Vec::<&'static str>::new()));

        let p_b = Arc::clone(&pool);
        let s_b = Arc::clone(&scheduler);
        let t_b = Arc::clone(&tts_resolved);
        let tl_b = Arc::clone(&timeline);
        let (job1_started_tx, job1_started_rx) = oneshot::channel();
        let (job1_proceed_tx, job1_proceed_rx) = oneshot::channel();

        let h_batch = tokio::spawn(async move {
            let ctx = RequestContext {
                request_id: "batch".to_string(),
                caller: "test".to_string(),
                priority: Priority::Batch,
            };
            // Job 1
            let lease1 = s_b
                .acquire_execution(&p_b, &t_b, &ctx, "job1", true, true)
                .await
                .unwrap();
            let pid1 = lease1.pid();
            tl_b.lock().unwrap().push("batch-job1");
            let _ = job1_started_tx.send(());
            let _ = job1_proceed_rx.await;
            drop(lease1);

            // Let interactive waiter queued behind job1 take the GPU slot before job2.
            tokio::task::yield_now().await;
            let lease2 = s_b
                .acquire_execution(&p_b, &t_b, &ctx, "job2", true, true)
                .await
                .unwrap();
            let pid2 = lease2.pid();
            assert_eq!(lease2.model_load_ms(), 0.0);
            tl_b.lock().unwrap().push("batch-job2");
            drop(lease2);
            (pid1, pid2)
        });

        job1_started_rx.await.unwrap();

        let p_i = Arc::clone(&pool);
        let s_i = Arc::clone(&scheduler);
        let l_i = Arc::clone(&llm_resolved);
        let tl_i = Arc::clone(&timeline);
        let h_inter = tokio::spawn(async move {
            let ctx = RequestContext {
                request_id: "inter".to_string(),
                caller: "test".to_string(),
                priority: Priority::Interactive,
            };
            let lease = s_i
                .acquire_execution(&p_i, &l_i, &ctx, "inter", true, true)
                .await
                .unwrap();
            tl_i.lock().unwrap().push("interactive");
            drop(lease);
        });

        // Give interactive task time to enter SlotGate wait queue while job1 holds GPU.
        tokio::time::sleep(Duration::from_millis(30)).await;
        let _ = job1_proceed_tx.send(());

        let (pid1, pid2) = h_batch.await.unwrap();
        h_inter.await.unwrap();
        assert_eq!(pid1, pid2);
        assert_eq!(
            *timeline.lock().unwrap(),
            vec!["batch-job1", "interactive", "batch-job2"]
        );

        pool.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn computes_per_worker_memory_limit_with_headroom_and_budget_cap() {
        // 36 GB host (21,933 MB budget): 4B+MTP (5,505 MB) -> 5505 + 2752 = 8257 MB
        assert_eq!(compute_worker_memory_limit_mb(5505, 21_933), 8257);
        // 36 GB host: ASR 1.7B (2,673 MB) -> 2673 + 2048 (min headroom) = 4721 MB
        assert_eq!(compute_worker_memory_limit_mb(2673, 21_933), 4721);
        // 36 GB host: 9B (9,500 MB) -> 9500 + 4750 = 14,250 MB
        assert_eq!(compute_worker_memory_limit_mb(9500, 21_933), 14_250);
        // 16 GB host (7,800 MB budget): capped at daemon budget
        assert_eq!(compute_worker_memory_limit_mb(5505, 7800), 7800);
        // Small explicit pool budget: respect ceiling instead of overriding with 1024.
        assert_eq!(compute_worker_memory_limit_mb(200, 512), 512);
    }

    #[test]
    fn primary_pool_mb_normalizes_any_platform_and_separates_windows_pools() {
        let mac_profile = acpm_pal::HostProfile {
            platform: "darwin-arm64".to_string(),
            is_unified_memory: true,
            total_system_ram_mb: 36_864,
            metal_recommended_max_ws_mb: Some(27_648),
            gpu_vram_total_mb: BTreeMap::new(),
            cpu_cores: 12,
        };
        // Platform "any" ONNX footprint declaring both unified_mb and system_ram_mb must NOT double-count.
        let any_cpu_fp = ResourceVector {
            unified_mb: 420,
            system_ram_mb: 420,
            gpu_vram_mb: BTreeMap::new(),
            allocator: None,
        };
        assert_eq!(
            primary_pool_mb(&mac_profile, &ComputeSlot::Cpu, &any_cpu_fp),
            420
        );

        // Windows discrete GPU host: 32 GB RAM + 8 GB VRAM. GPU workers cap against VRAM, not RAM+VRAM.
        let mut win_vram = BTreeMap::new();
        win_vram.insert(0, 8192);
        let win_profile = acpm_pal::HostProfile {
            platform: "windows-x64".to_string(),
            is_unified_memory: false,
            total_system_ram_mb: 32_768,
            metal_recommended_max_ws_mb: None,
            gpu_vram_total_mb: win_vram,
            cpu_cores: 16,
        };
        let win_budget = ResourceVector::system_and_gpu(11_468, 0, 6_553);
        let win_gpu_fp = ResourceVector::system_and_gpu(900, 0, 6_200);
        assert_eq!(
            primary_pool_mb(&win_profile, &ComputeSlot::Gpu { device_id: 0 }, &win_budget),
            6_553
        );
        assert_eq!(
            compute_worker_memory_limit_mb(
                primary_pool_mb(&win_profile, &ComputeSlot::Gpu { device_id: 0 }, &win_gpu_fp),
                primary_pool_mb(&win_profile, &ComputeSlot::Gpu { device_id: 0 }, &win_budget),
            ),
            6_553
        );
        assert_eq!(
            primary_pool_mb(&win_profile, &ComputeSlot::Cpu, &any_cpu_fp),
            420
        );
    }
}
