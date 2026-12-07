use crate::diagnostics::DiagnosticsStore;
use crate::runtimes::{RuntimeRegistry, WorkerLaunchSpec, RUNTIME_MLX_SWIFT, RUNTIME_PYTHON_TORCH};
use crate::weight_store::ResolvedModel;
use crate::worker_client::WorkerEndpoint;
use acpm_pal::{HostProfile, SystemTelemetry};
use acpm_protocol::{
    ApiError, BudgetTier, Capability, ComputeSlot, DiagnosticFailure, ErrorCode, FailureStage,
    MemoryPool, MemoryPressure, ModelDownloadState, ModelVariant, PinPolicy, Priority,
    ResourceVector, SpeechBatchState, SpeechFileResponse, TrimCacheLevel, WorkerCommand,
    WorkerFrame, WorkerMode, WorkerState, FRAME_PREFIX,
};
use acpm_scheduler::{plan_admission, AdmissionDecision, AdmissionRequest, LoadedWorkerSnapshot};
use chrono::Utc;
use serde::Serialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{broadcast, mpsc, oneshot, watch, Notify};
use tracing::{info, warn};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SystemEvent {
    ModelStateChanged {
        model_id: String,
        state: WorkerState,
        memory: ResourceVector,
        ts_ms: i64,
    },
    FailureRecorded {
        failure: DiagnosticFailure,
    },
    BatchProgress {
        batch: SpeechBatchState,
    },
    DownloadProgress {
        download: ModelDownloadState,
    },
    ConfigChanged {
        budget_tier: BudgetTier,
        budget: ResourceVector,
    },
    ModelUpdatesChecked {
        checked_at: String,
        updates_available: usize,
        model_ids: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerLaunchFingerprint {
    pub variant_id: String,
    pub model_dir: PathBuf,
    pub mtp_dir: Option<PathBuf>,
    pub installed_revision: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RequestContext {
    pub request_id: String,
    pub caller: String,
    pub priority: Priority,
}

pub enum SpeechOutput {
    File(SpeechFileResponse),
    AudioBytes {
        wav: Vec<u8>,
        duration_ms: i64,
        decode_ms: f64,
        voice_cache_hit: bool,
        queue_ms: f64,
        model_load_ms: f64,
    },
}

#[allow(clippy::too_many_arguments)]
pub fn record_failure(
    diagnostics: &DiagnosticsStore,
    events_tx: &broadcast::Sender<SystemEvent>,
    ctx: &RequestContext,
    model_id: Option<&str>,
    operation: &str,
    stage: FailureStage,
    code: ErrorCode,
    detail: &str,
    message: &str,
    native_code: Option<String>,
    elapsed_ms: i64,
    worker_pid: Option<u32>,
) -> ApiError {
    let failure = DiagnosticFailure {
        timestamp_ms: Utc::now().timestamp_millis(),
        request_id: ctx.request_id.clone(),
        caller: ctx.caller.clone(),
        model_id: model_id.map(ToString::to_string),
        operation: operation.to_string(),
        stage,
        code,
        detail: detail.to_string(),
        native_code: native_code.clone(),
        elapsed_ms,
        worker_pid,
    };
    diagnostics.record(failure.clone());
    let _ = events_tx.send(SystemEvent::FailureRecorded { failure });
    ApiError {
        code,
        message: message.to_string(),
        request_id: ctx.request_id.clone(),
        stage,
        detail: detail.to_string(),
        native_code,
        elapsed_ms,
        retryable: code.default_retryable(),
    }
}

pub fn normalize_resource_for_profile(
    profile: &HostProfile,
    raw: &ResourceVector,
) -> ResourceVector {
    let mut out = raw.clone();
    if profile.is_unified_memory {
        out.unified_mb = if raw.unified_mb > 0 {
            raw.unified_mb
        } else {
            raw.system_ram_mb
        };
        out.system_ram_mb = 0;
    } else {
        out.system_ram_mb = if raw.system_ram_mb > 0 {
            raw.system_ram_mb
        } else {
            raw.unified_mb
        };
        out.unified_mb = 0;
    }
    out
}

pub fn primary_pool_mb(profile: &HostProfile, slot: &ComputeSlot, raw: &ResourceVector) -> u64 {
    let norm = normalize_resource_for_profile(profile, raw);
    if profile.is_unified_memory {
        return norm.unified_mb;
    }
    match slot {
        ComputeSlot::Gpu { device_id } => norm.gpu_vram_mb.get(device_id).copied().unwrap_or(0),
        ComputeSlot::Cpu => norm.system_ram_mb,
    }
}

pub fn worker_mode_for_capability(cap: Capability) -> Option<WorkerMode> {
    match cap {
        Capability::Llm => Some(WorkerMode::Llm),
        Capability::Asr => Some(WorkerMode::Asr),
        Capability::Tts => Some(WorkerMode::Tts),
        Capability::Vad => Some(WorkerMode::Speech),
        Capability::Shot => Some(WorkerMode::Shot),
        Capability::Segment => Some(WorkerMode::Segment),
        Capability::Diarization => None,
    }
}

const ASR_STREAM_PROTECT_TTL_MS: i64 = 10 * 60 * 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReapReason {
    PressureCritical,
    PressureWarnNonInteractive,
    IdleTimeout,
}

fn has_live_asr_stream(st: &ManagedWorkerMutable, now_ms: i64) -> bool {
    st.active_asr_stream
        .as_ref()
        .is_some_and(|(_, touched_at_ms)| now_ms.saturating_sub(*touched_at_ms) < ASR_STREAM_PROTECT_TTL_MS)
}

pub struct ManagedWorkerMutable {
    pub state: WorkerState,
    pub model_load_ms: Option<f64>,
    pub actual_memory: Option<ResourceVector>,
    pub pin_policy: PinPolicy,
    pub idle_timeout_sec: u64,
    pub kv_cache_entries: usize,
    pub voice_cache_entries: usize,
    pub in_flight: usize,
    pub last_active_at_ms: i64,
    pub active_asr_stream: Option<(String, i64)>,
    pub last_error: Option<(FailureStage, String, Option<String>)>,
    pub stale_pending_reload: bool,
    pub warm_baseline_mb: Option<u64>,
    pub last_drift_trim_at: Option<Instant>,
    pub drift_trim_backoff_secs: u64,
}

pub struct ManagedWorker {
    pub model_id: String,
    pub variant: ModelVariant,
    pub runtime_id: String,
    pub fingerprint: WorkerLaunchFingerprint,
    pub expected_footprint_mb: u64,
    pub priority: Priority,
    pub endpoint: WorkerEndpoint,
    pub token: String,
    pub pid: u32,
    pub stdin_tx: mpsc::UnboundedSender<WorkerCommand>,
    pub kill_tx: Mutex<Option<oneshot::Sender<()>>>,
    pub exit_rx: watch::Receiver<Option<Option<i32>>>,
    pub mutable: Mutex<ManagedWorkerMutable>,
}

pub struct LiveWorkerSummary {
    pub state: WorkerState,
    pub memory: ResourceVector,
    pub variant_id: String,
    pub idle_timeout_sec: u64,
    pub pin_policy: PinPolicy,
    pub idle_remaining_sec: Option<u64>,
    pub mtp_enabled: bool,
    pub mtp_path: Option<PathBuf>,
}

pub type StartupWatchRx = watch::Receiver<Option<Result<Arc<ManagedWorker>, ApiError>>>;

enum PoolEntry {
    Active(Arc<ManagedWorker>),
    Starting {
        model_id: String,
        variant: ModelVariant,
        fingerprint: WorkerLaunchFingerprint,
        priority: Priority,
        pin_policy: PinPolicy,
        idle_timeout_sec: u64,
        reservation_id: u64,
        startup_rx: StartupWatchRx,
    },
}

pub struct SpawnReservation {
    pool: Arc<WorkerPool>,
    model_id: String,
    request_id: String,
    reservation_id: u64,
    startup_tx: watch::Sender<Option<Result<Arc<ManagedWorker>, ApiError>>>,
    finished: AtomicBool,
}

impl SpawnReservation {
    pub fn finish(&self, outcome: Result<Arc<ManagedWorker>, ApiError>) {
        if !self.finished.swap(true, Ordering::SeqCst) {
            let _ = self.startup_tx.send(Some(outcome));
        }
    }
}

impl Drop for SpawnReservation {
    fn drop(&mut self) {
        if self.finished.swap(true, Ordering::SeqCst) {
            return;
        }
        let cancelled_err = ApiError::new(
            ErrorCode::QueueTimeout,
            FailureStage::ModelLoad,
            "WORKER_SPAWN_CANCELLED",
            "Worker startup reservation was cancelled before completion.",
            &self.request_id,
        );
        let removed_starting = {
            let mut workers = self.pool.workers.lock().unwrap();
            match workers.get(&self.model_id) {
                Some(PoolEntry::Starting { reservation_id, .. })
                    if *reservation_id == self.reservation_id =>
                {
                    workers.remove(&self.model_id);
                    true
                }
                _ => false,
            }
        };
        let _ = self.startup_tx.send(Some(Err(cancelled_err)));
        if removed_starting {
            self.pool.emit_model_state(
                &self.model_id,
                WorkerState::Stopped,
                ResourceVector::default(),
            );
            self.pool.notify_state_changed();
        }
    }
}

pub enum WarmLookup {
    Leased(WorkerLease),
    WaitStartup(StartupWatchRx),
    WaitTransition,
    NeedsStopDead,
    StaleNeedsReload,
    NotLoaded,
}

pub struct PriorityWaiter {
    seq: u64,
    rank: u8,
    tx: oneshot::Sender<()>,
}

struct PriorityWakeState {
    epoch: u64,
    next_seq: u64,
    waiters: Vec<PriorityWaiter>,
}

pub struct PriorityWakeQueue {
    state: Mutex<PriorityWakeState>,
}

impl Default for PriorityWakeQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl PriorityWakeQueue {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(PriorityWakeState {
                epoch: 0,
                next_seq: 0,
                waiters: Vec::new(),
            }),
        }
    }

    pub fn epoch(&self) -> u64 {
        self.state.lock().unwrap().epoch
    }

    pub fn enqueue_if_epoch(&self, expected_epoch: u64, priority: Priority) -> Option<oneshot::Receiver<()>> {
        let mut guard = self.state.lock().unwrap();
        if guard.epoch != expected_epoch {
            return None;
        }
        let seq = guard.next_seq;
        guard.next_seq += 1;
        let (tx, rx) = oneshot::channel();
        guard.waiters.push(PriorityWaiter {
            seq,
            rank: priority.retention_rank(),
            tx,
        });
        Some(rx)
    }

    pub fn bump_and_wake_highest(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.epoch = guard.epoch.wrapping_add(1);
        guard.waiters.retain(|w| !w.tx.is_closed());
        while !guard.waiters.is_empty() {
            let best_idx = guard
                .waiters
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.rank.cmp(&b.rank).then_with(|| b.seq.cmp(&a.seq)))
                .map(|(idx, _)| idx);
            let Some(idx) = best_idx else {
                break;
            };
            let waiter = guard.waiters.remove(idx);
            if waiter.tx.send(()).is_ok() {
                break;
            }
        }
    }

    pub fn prune_closed(&self) {
        self.state
            .lock()
            .unwrap()
            .waiters
            .retain(|w| !w.tx.is_closed());
    }
}

pub enum ReserveOutcome {
    AlreadyWarm,
    WaitStartup(StartupWatchRx),
    WaitTransition,
    NeedsStopDead,
    StaleNeedsReload,
    Admitted(SpawnReservation),
    EvictAndRetry(Vec<String>),
    WaitMemory(oneshot::Receiver<()>),
    RetryMemoryCheckImmediately,
    RejectedExceedsBudget(Vec<MemoryPool>),
}

pub struct WorkerLease {
    pool: Arc<WorkerPool>,
    worker: Arc<ManagedWorker>,
    pub model_load_ms: f64,
}

impl WorkerLease {
    pub fn endpoint(&self) -> &WorkerEndpoint {
        &self.worker.endpoint
    }

    pub fn token(&self) -> &str {
        &self.worker.token
    }

    pub fn pid(&self) -> u32 {
        self.worker.pid
    }
}

impl Drop for WorkerLease {
    fn drop(&mut self) {
        let now_ms = Utc::now().timestamp_millis();
        let mut emit_state = None;
        {
            let mut st = self.worker.mutable.lock().unwrap();
            st.in_flight = st.in_flight.saturating_sub(1);
            st.last_active_at_ms = now_ms;
            if st.in_flight == 0 && st.state == WorkerState::Running {
                st.state = WorkerState::Warm;
                let mem = st
                    .actual_memory
                    .clone()
                    .unwrap_or_else(|| self.worker.variant.footprint.clone());
                emit_state = Some((WorkerState::Warm, mem));
            }
        }
        if let Some((state, memory)) = emit_state {
            self.pool.emit_model_state(&self.worker.model_id, state, memory);
        }
        self.pool.notify_state_changed();
    }
}

pub struct WorkerPool {
    runtimes: RuntimeRegistry,
    profile: HostProfile,
    telemetry: Arc<dyn SystemTelemetry>,
    diagnostics: Arc<DiagnosticsStore>,
    events_tx: broadcast::Sender<SystemEvent>,
    uds_dir: PathBuf,
    next_worker_seq: AtomicU64,
    next_reservation_seq: AtomicU64,
    startup_timeout: Duration,
    workers: Mutex<HashMap<String, PoolEntry>>,
    state_notify: Arc<Notify>,
    memory_waiters: PriorityWakeQueue,
}

impl WorkerPool {
    pub fn host_profile(&self) -> &HostProfile {
        &self.profile
    }

    pub fn new(
        runtimes: RuntimeRegistry,
        profile: HostProfile,
        telemetry: Arc<dyn SystemTelemetry>,
        diagnostics: Arc<DiagnosticsStore>,
        events_tx: broadcast::Sender<SystemEvent>,
        startup_timeout: Duration,
        uds_dir: PathBuf,
    ) -> Arc<Self> {
        Arc::new(Self {
            runtimes,
            profile,
            telemetry,
            diagnostics,
            events_tx,
            uds_dir,
            next_worker_seq: AtomicU64::new(1),
            next_reservation_seq: AtomicU64::new(1),
            startup_timeout,
            workers: Mutex::new(HashMap::new()),
            state_notify: Arc::new(Notify::new()),
            memory_waiters: PriorityWakeQueue::new(),
        })
    }

    pub fn runtimes(&self) -> &RuntimeRegistry {
        &self.runtimes
    }

    pub fn state_notify(&self) -> &Arc<Notify> {
        &self.state_notify
    }

    pub fn prune_memory_waiters(&self) {
        self.memory_waiters.prune_closed();
    }

    pub fn emit_model_state(&self, model_id: &str, state: WorkerState, memory: ResourceVector) {
        let _ = self.events_tx.send(SystemEvent::ModelStateChanged {
            model_id: model_id.to_string(),
            state,
            memory,
            ts_ms: Utc::now().timestamp_millis(),
        });
    }

    pub fn notify_state_changed(&self) {
        self.state_notify.notify_waiters();
        self.memory_waiters.bump_and_wake_highest();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_failure(
        &self,
        ctx: &RequestContext,
        model_id: Option<&str>,
        operation: &str,
        stage: FailureStage,
        code: ErrorCode,
        detail: &str,
        message: &str,
        native_code: Option<String>,
        elapsed_ms: i64,
        worker_pid: Option<u32>,
    ) -> ApiError {
        record_failure(
            &self.diagnostics,
            &self.events_tx,
            ctx,
            model_id,
            operation,
            stage,
            code,
            detail,
            message,
            native_code,
            elapsed_ms,
            worker_pid,
        )
    }

    pub fn mark_asr_stream_active(&self, model_id: &str, session_id: &str) {
        let now_ms = Utc::now().timestamp_millis();
        let workers = self.workers.lock().unwrap();
        if let Some(PoolEntry::Active(w)) = workers.get(model_id) {
            let mut st = w.mutable.lock().unwrap();
            st.active_asr_stream = Some((session_id.to_string(), now_ms));
            st.last_active_at_ms = now_ms;
        }
    }

    pub fn touch_asr_stream(&self, model_id: &str, session_id: &str) {
        let now_ms = Utc::now().timestamp_millis();
        let workers = self.workers.lock().unwrap();
        if let Some(PoolEntry::Active(w)) = workers.get(model_id) {
            let mut st = w.mutable.lock().unwrap();
            st.active_asr_stream = Some((session_id.to_string(), now_ms));
            st.last_active_at_ms = now_ms;
        }
    }

    pub fn clear_asr_stream(&self, model_id: &str, session_id: Option<&str>) {
        let workers = self.workers.lock().unwrap();
        if let Some(PoolEntry::Active(w)) = workers.get(model_id) {
            let mut st = w.mutable.lock().unwrap();
            let should_clear = match (&st.active_asr_stream, session_id) {
                (None, _) => false,
                (Some(_), None) => true,
                (Some((cur_id, _)), Some(target_id)) => cur_id == target_id,
            };
            if should_clear {
                st.active_asr_stream = None;
            }
            st.last_active_at_ms = Utc::now().timestamp_millis();
        }
    }

    pub fn active_worker_fingerprint(&self, model_id: &str) -> Option<WorkerLaunchFingerprint> {
        let workers = self.workers.lock().unwrap();
        match workers.get(model_id) {
            Some(PoolEntry::Active(w)) => Some(w.fingerprint.clone()),
            Some(PoolEntry::Starting { fingerprint, .. }) => Some(fingerprint.clone()),
            None => None,
        }
    }

    pub fn try_lease_warm(
        self: &Arc<Self>,
        model_id: &str,
        expected_fingerprint: &WorkerLaunchFingerprint,
        mark_running: bool,
    ) -> WarmLookup {
        let existing = {
            let workers = self.workers.lock().unwrap();
            match workers.get(model_id) {
                Some(PoolEntry::Active(w)) => Some(Ok(Arc::clone(w))),
                Some(PoolEntry::Starting {
                    startup_rx,
                    fingerprint,
                    ..
                }) => {
                    if fingerprint != expected_fingerprint {
                        return WarmLookup::WaitTransition;
                    }
                    Some(Err(startup_rx.clone()))
                }
                None => None,
            }
        };

        let Some(entry) = existing else {
            return WarmLookup::NotLoaded;
        };

        let worker = match entry {
            Ok(w) => w,
            Err(rx) => return WarmLookup::WaitStartup(rx),
        };

        let (emit_state, emit_mem) = {
            let mut st = worker.mutable.lock().unwrap();
            if st.stale_pending_reload || worker.fingerprint != *expected_fingerprint {
                return match st.state {
                    WorkerState::Starting | WorkerState::Loading | WorkerState::Unloading => {
                        st.stale_pending_reload = true;
                        WarmLookup::WaitTransition
                    }
                    WorkerState::Stopped | WorkerState::Failed => WarmLookup::NeedsStopDead,
                    WorkerState::Warm | WorkerState::Running => {
                        st.stale_pending_reload = true;
                        WarmLookup::StaleNeedsReload
                    }
                };
            }
            match st.state {
                WorkerState::Warm | WorkerState::Running => {
                    let prev_state = st.state;
                    if mark_running {
                        st.in_flight += 1;
                        st.state = WorkerState::Running;
                    }
                    st.last_active_at_ms = Utc::now().timestamp_millis();
                    let mem = st
                        .actual_memory
                        .clone()
                        .unwrap_or_else(|| worker.variant.footprint.clone());
                    let next_emit = if mark_running && prev_state != WorkerState::Running {
                        Some(st.state)
                    } else {
                        None
                    };
                    (next_emit, mem)
                }
                WorkerState::Starting | WorkerState::Loading | WorkerState::Unloading => {
                    return WarmLookup::WaitTransition;
                }
                WorkerState::Stopped | WorkerState::Failed => {
                    return WarmLookup::NeedsStopDead;
                }
            }
        };

        if let Some(s) = emit_state {
            self.emit_model_state(&worker.model_id, s, emit_mem);
        }

        WarmLookup::Leased(WorkerLease {
            pool: Arc::clone(self),
            worker,
            model_load_ms: 0.0,
        })
    }

    pub fn memory_waiter_count(&self) -> usize {
        let mut guard = self.memory_waiters.state.lock().unwrap();
        guard.waiters.retain(|w| !w.tx.is_closed());
        guard.waiters.len()
    }

    pub fn reserve_if_admitted(
        self: &Arc<Self>,
        resolved: &ResolvedModel,
        budget_limits: &ResourceVector,
        ctx: &RequestContext,
    ) -> ReserveOutcome {
        let expected_fp = resolved.launch_fingerprint();
        let epoch = self.memory_waiters.epoch();
        let mut workers = self.workers.lock().unwrap();
        if let Some(entry) = workers.get(&resolved.entry.id) {
            match entry {
                PoolEntry::Starting {
                    startup_rx,
                    fingerprint,
                    ..
                } => {
                    if fingerprint != &expected_fp {
                        return ReserveOutcome::WaitTransition;
                    }
                    return ReserveOutcome::WaitStartup(startup_rx.clone());
                }
                PoolEntry::Active(w) => {
                    let mut st = w.mutable.lock().unwrap();
                    if st.stale_pending_reload || w.fingerprint != expected_fp {
                        return match st.state {
                            WorkerState::Starting
                            | WorkerState::Loading
                            | WorkerState::Unloading => {
                                st.stale_pending_reload = true;
                                ReserveOutcome::WaitTransition
                            }
                            WorkerState::Stopped | WorkerState::Failed => {
                                ReserveOutcome::NeedsStopDead
                            }
                            WorkerState::Warm | WorkerState::Running => {
                                st.stale_pending_reload = true;
                                ReserveOutcome::StaleNeedsReload
                            }
                        };
                    }
                    return match st.state {
                        WorkerState::Warm | WorkerState::Running => ReserveOutcome::AlreadyWarm,
                        WorkerState::Starting | WorkerState::Loading | WorkerState::Unloading => {
                            ReserveOutcome::WaitTransition
                        }
                        WorkerState::Stopped | WorkerState::Failed => {
                            ReserveOutcome::NeedsStopDead
                        }
                    };
                }
            }
        }

        let snapshots = Self::snapshot_from_map(&self.profile, &workers);
        let effective_fp = resolved.effective_footprint();
        let incoming = AdmissionRequest {
            model_id: resolved.entry.id.clone(),
            footprint: normalize_resource_for_profile(&self.profile, &effective_fp),
        };

        match plan_admission(budget_limits, &snapshots, &incoming) {
            AdmissionDecision::AdmitImmediate => {
                let (startup_tx, startup_rx) = watch::channel(None);
                let reservation_id = self.next_reservation_seq.fetch_add(1, Ordering::SeqCst);
                workers.insert(
                    resolved.entry.id.clone(),
                    PoolEntry::Starting {
                        model_id: resolved.entry.id.clone(),
                        variant: resolved.variant.clone(),
                        fingerprint: expected_fp,
                        priority: resolved.entry.lifecycle.default_priority,
                        pin_policy: resolved.pin_policy,
                        idle_timeout_sec: resolved.idle_timeout_sec,
                        reservation_id,
                        startup_rx,
                    },
                );
                ReserveOutcome::Admitted(SpawnReservation {
                    pool: Arc::clone(self),
                    model_id: resolved.entry.id.clone(),
                    request_id: ctx.request_id.clone(),
                    reservation_id,
                    startup_tx,
                    finished: AtomicBool::new(false),
                })
            }
            AdmissionDecision::EvictAndAdmit { evict_model_ids } => {
                ReserveOutcome::EvictAndRetry(evict_model_ids)
            }
            AdmissionDecision::QueueWait { .. } => {
                match self.memory_waiters.enqueue_if_epoch(epoch, ctx.priority) {
                    Some(rx) => ReserveOutcome::WaitMemory(rx),
                    None => ReserveOutcome::RetryMemoryCheckImmediately,
                }
            }
            AdmissionDecision::RejectedExceedsBudget { missing_pools } => {
                ReserveOutcome::RejectedExceedsBudget(missing_pools)
            }
        }
    }

    fn snapshot_from_map(
        profile: &HostProfile,
        workers: &HashMap<String, PoolEntry>,
    ) -> Vec<LoadedWorkerSnapshot> {
        let now_ms = Utc::now().timestamp_millis();
        workers
            .values()
            .map(|entry| match entry {
                PoolEntry::Active(w) => {
                    let st = w.mutable.lock().unwrap();
                    let in_flight = if matches!(st.state, WorkerState::Starting | WorkerState::Loading)
                        || has_live_asr_stream(&st, now_ms)
                    {
                        st.in_flight.max(1)
                    } else {
                        st.in_flight
                    };
                    LoadedWorkerSnapshot {
                        model_id: w.model_id.clone(),
                        variant_id: w.variant.variant_id.clone(),
                        footprint: normalize_resource_for_profile(profile, &w.variant.footprint),
                        actual_memory: st
                            .actual_memory
                            .as_ref()
                            .map(|m| normalize_resource_for_profile(profile, m)),
                        in_flight,
                        pin_policy: st.pin_policy,
                        priority: w.priority,
                        last_active_at_ms: st.last_active_at_ms,
                    }
                }
                PoolEntry::Starting {
                    model_id,
                    variant,
                    priority,
                    pin_policy,
                    ..
                } => LoadedWorkerSnapshot {
                    model_id: model_id.clone(),
                    variant_id: variant.variant_id.clone(),
                    footprint: normalize_resource_for_profile(profile, &variant.footprint),
                    actual_memory: None,
                    // Reserve starting slots so another cold start cannot overcommit or evict it mid-boot.
                    in_flight: 1,
                    pin_policy: *pin_policy,
                    priority: *priority,
                    last_active_at_ms: now_ms,
                },
            })
            .collect()
    }

    pub async fn spawn_reserved(
        self: &Arc<Self>,
        reservation: SpawnReservation,
        resolved: &ResolvedModel,
        memory_limit_mb: u64,
        ctx: &RequestContext,
        operation: &str,
        start_time: Instant,
    ) -> Result<Arc<ManagedWorker>, ApiError> {
        let Some(mode) = worker_mode_for_capability(resolved.entry.capability) else {
            let err = self.record_failure(
                ctx,
                Some(&resolved.entry.id),
                operation,
                FailureStage::HttpAdmission,
                ErrorCode::NotImplemented,
                "DIARIZATION_DEFERRED",
                "Speaker diarization is deferred in the current phase; only VAD is enabled.",
                None,
                start_time.elapsed().as_millis() as i64,
                None,
            );
            reservation.finish(Err(err.clone()));
            self.remove_starting_if_matches(&resolved.entry.id, reservation.reservation_id);
            return Err(err);
        };

        if let Err(e) = std::fs::create_dir_all(&self.uds_dir) {
            let err = self.record_failure(
                ctx,
                Some(&resolved.entry.id),
                operation,
                FailureStage::WorkerStart,
                ErrorCode::WorkerCrashed,
                "UDS_DIR_CREATE_FAILED",
                &format!("Failed creating worker UDS directory: {e}"),
                None,
                start_time.elapsed().as_millis() as i64,
                None,
            );
            reservation.finish(Err(err.clone()));
            self.remove_starting_if_matches(&resolved.entry.id, reservation.reservation_id);
            return Err(err);
        }

        let seq = self.next_worker_seq.fetch_add(1, Ordering::SeqCst);
        let sock_path = self.uds_dir.join(format!("w-{seq}.sock"));
        let _ = std::fs::remove_file(&sock_path);
        let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());

        let spec = WorkerLaunchSpec {
            mode,
            model_id: resolved.entry.id.clone(),
            model_dir: resolved.model_dir.clone(),
            mtp_dir: resolved.mtp_dir.clone(),
            kv_cache_slots: (resolved.entry.lifecycle.kv_cache_slots > 0)
                .then_some(resolved.entry.lifecycle.kv_cache_slots),
            ipc_path: sock_path.clone(),
            auth_token_env: "ACPM_WORKER_TOKEN".to_string(),
            auth_token: token.clone(),
            memory_limit_mb: memory_limit_mb.max(1024),
            threads: self.profile.cpu_cores.clamp(1, 8),
        };

        let mut cmd = match self.runtimes.build_launch_command(&resolved.variant, &spec) {
            Ok(c) => c,
            Err(launch_err) => {
                let err = self.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::WorkerStart,
                    ErrorCode::WorkerCrashed,
                    launch_err.code,
                    &launch_err.message,
                    None,
                    start_time.elapsed().as_millis() as i64,
                    None,
                );
                reservation.finish(Err(err.clone()));
                self.remove_starting_if_matches(&resolved.entry.id, reservation.reservation_id);
                return Err(err);
            }
        };

        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                Ok(())
            });
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let err = self.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::WorkerStart,
                    ErrorCode::WorkerCrashed,
                    "WORKER_SPAWN_FAILED",
                    &format!(
                        "Failed spawning runtime '{}' for {}: {e}",
                        resolved.variant.effective_runtime_id(),
                        resolved.entry.id
                    ),
                    None,
                    start_time.elapsed().as_millis() as i64,
                    None,
                );
                reservation.finish(Err(err.clone()));
                self.remove_starting_if_matches(&resolved.entry.id, reservation.reservation_id);
                return Err(err);
            }
        };

        let pid = child.id().unwrap_or(0);
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let (stdin_tx, mut stdin_rx) = mpsc::unbounded_channel::<WorkerCommand>();
        if let Some(mut stdin_pipe) = stdin {
            tokio::spawn(async move {
                while let Some(cmd) = stdin_rx.recv().await {
                    let is_shutdown = matches!(cmd, WorkerCommand::Shutdown);
                    if let Ok(mut line) = serde_json::to_vec(&cmd) {
                        line.push(b'\n');
                        if stdin_pipe.write_all(&line).await.is_err() {
                            break;
                        }
                        let _ = stdin_pipe.flush().await;
                    }
                    if is_shutdown {
                        break;
                    }
                }
            });
        }

        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();
        let (exit_tx, exit_rx) = watch::channel(None);

        let endpoint = {
            #[cfg(unix)]
            {
                WorkerEndpoint::Unix(sock_path.clone())
            }
            #[cfg(not(unix))]
            {
                WorkerEndpoint::Tcp(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            }
        };

        let now_ms = Utc::now().timestamp_millis();
        let normalized_fp = normalize_resource_for_profile(&self.profile, &resolved.effective_footprint());
        let expected_footprint_mb = primary_pool_mb(
            &self.profile,
            &resolved.variant.compute_slot,
            &resolved.effective_footprint(),
        );
        let worker = Arc::new(ManagedWorker {
            model_id: resolved.entry.id.clone(),
            variant: resolved.variant.clone(),
            runtime_id: resolved.variant.effective_runtime_id().to_string(),
            fingerprint: resolved.launch_fingerprint(),
            expected_footprint_mb,
            priority: resolved.entry.lifecycle.default_priority,
            endpoint,
            token,
            pid,
            stdin_tx,
            kill_tx: Mutex::new(Some(kill_tx)),
            exit_rx: exit_rx.clone(),
            mutable: Mutex::new(ManagedWorkerMutable {
                state: WorkerState::Starting,
                model_load_ms: None,
                actual_memory: Some(normalized_fp),
                pin_policy: resolved.pin_policy,
                idle_timeout_sec: resolved.idle_timeout_sec,
                kv_cache_entries: 0,
                voice_cache_entries: 0,
                in_flight: 0,
                last_active_at_ms: now_ms,
                active_asr_stream: None,
                last_error: None,
                stale_pending_reload: false,
                warm_baseline_mb: None,
                last_drift_trim_at: None,
                drift_trim_backoff_secs: 60,
            }),
        });

        {
            let mut map = self.workers.lock().unwrap();
            map.insert(
                resolved.entry.id.clone(),
                PoolEntry::Active(Arc::clone(&worker)),
            );
        }
        self.emit_model_state(
            &worker.model_id,
            WorkerState::Starting,
            resolved.variant.footprint.clone(),
        );
        self.state_notify.notify_waiters();

        if let Some(stderr_pipe) = stderr {
            let model_name = worker.model_id.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr_pipe).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        info!(model = %model_name, worker_stderr = %trimmed, "worker log");
                    }
                }
            });
        }

        if let Some(stdout_pipe) = stdout {
            let pool = Arc::clone(self);
            let worker_ref = Arc::clone(&worker);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stdout_pipe).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    if let Some(json_str) = line.strip_prefix(FRAME_PREFIX) {
                        if let Ok(frame) = serde_json::from_str::<WorkerFrame>(json_str) {
                            match frame {
                                WorkerFrame::State {
                                    state,
                                    model_load_ms,
                                    memory,
                                    ..
                                } => {
                                    let emit_mem = {
                                        let mut st = worker_ref.mutable.lock().unwrap();
                                        if st.state != WorkerState::Failed {
                                            st.state = state;
                                        }
                                        if let Some(ms) = model_load_ms {
                                            st.model_load_ms = Some(ms);
                                        }
                                        if let Some(mem) = memory {
                                            st.actual_memory = Some(mem);
                                        }
                                        let mem_for_emit = st
                                            .actual_memory
                                            .clone()
                                            .unwrap_or_else(|| worker_ref.variant.footprint.clone());
                                        if state == WorkerState::Warm && st.warm_baseline_mb.is_none() {
                                            let warm_mb = primary_pool_mb(
                                                &pool.profile,
                                                &worker_ref.variant.compute_slot,
                                                &mem_for_emit,
                                            );
                                            if warm_mb > 0 {
                                                st.warm_baseline_mb = Some(warm_mb);
                                            }
                                        }
                                        mem_for_emit
                                    };
                                    pool.emit_model_state(&worker_ref.model_id, state, emit_mem);
                                    pool.notify_state_changed();
                                }
                                WorkerFrame::Metric {
                                    memory,
                                    kv_cache_entries,
                                    voice_cache_entries,
                                } => {
                                    let mut st = worker_ref.mutable.lock().unwrap();
                                    st.actual_memory = Some(memory);
                                    st.kv_cache_entries = kv_cache_entries;
                                    st.voice_cache_entries = voice_cache_entries;
                                }
                                WorkerFrame::Error {
                                    stage,
                                    detail,
                                    native_code,
                                    fatal,
                                } => {
                                    let emit_mem = {
                                        let mut st = worker_ref.mutable.lock().unwrap();
                                        st.last_error = Some((stage, detail.clone(), native_code));
                                        if fatal {
                                            st.state = WorkerState::Failed;
                                        }
                                        st.actual_memory
                                            .clone()
                                            .unwrap_or_else(|| worker_ref.variant.footprint.clone())
                                    };
                                    if fatal {
                                        pool.emit_model_state(
                                            &worker_ref.model_id,
                                            WorkerState::Failed,
                                            emit_mem,
                                        );
                                    }
                                    pool.state_notify.notify_waiters();
                                }
                            }
                        }
                    } else if !line.trim().is_empty() {
                        info!(model = %worker_ref.model_id, worker_stdout = %line.trim(), "worker info");
                    }
                }
            });
        }

        {
            let pool = Arc::clone(self);
            let worker_ref = Arc::clone(&worker);
            tokio::spawn(async move {
                let status = tokio::select! {
                    res = child.wait() => res.ok(),
                    _ = &mut kill_rx => {
                        let _ = child.kill().await;
                        child.wait().await.ok()
                    }
                };
                let code = status.and_then(|s| s.code());
                let _ = exit_tx.send(Some(code));

                if let WorkerEndpoint::Unix(sock) = &worker_ref.endpoint {
                    let _ = std::fs::remove_file(sock);
                }

                let unexpected = {
                    let mut st = worker_ref.mutable.lock().unwrap();
                    let was_expected =
                        matches!(st.state, WorkerState::Unloading | WorkerState::Stopped);
                    if !was_expected && code != Some(0) {
                        st.state = WorkerState::Failed;
                    } else if was_expected {
                        st.state = WorkerState::Stopped;
                    }
                    !was_expected
                };

                if unexpected {
                    let mut workers = pool.workers.lock().unwrap();
                    if let Some(PoolEntry::Active(cur)) = workers.get(&worker_ref.model_id) {
                        if Arc::ptr_eq(cur, &worker_ref) {
                            workers.remove(&worker_ref.model_id);
                        }
                    }
                    pool.emit_model_state(
                        &worker_ref.model_id,
                        WorkerState::Stopped,
                        ResourceVector::default(),
                    );
                }
                pool.notify_state_changed();
            });
        }

        let deadline = tokio::time::Instant::now() + self.startup_timeout;
        let mut exit_sub = exit_rx;
        loop {
            let (cur_state, cur_err) = {
                let st = worker.mutable.lock().unwrap();
                (st.state, st.last_error.clone())
            };
            match cur_state {
                WorkerState::Warm | WorkerState::Running => {
                    reservation.finish(Ok(Arc::clone(&worker)));
                    return Ok(worker);
                }
                WorkerState::Failed => {
                    let (stage, detail, native) = cur_err.unwrap_or((
                        FailureStage::ModelLoad,
                        "WORKER_REPORTED_FAILURE".to_string(),
                        None,
                    ));
                    self.stop_and_remove_worker(&worker.model_id).await;
                    let err = self.record_failure(
                        ctx,
                        Some(&resolved.entry.id),
                        operation,
                        stage,
                        ErrorCode::WorkerCrashed,
                        &detail,
                        "Worker failed during startup/model load.",
                        native,
                        start_time.elapsed().as_millis() as i64,
                        Some(pid),
                    );
                    reservation.finish(Err(err.clone()));
                    return Err(err);
                }
                _ => {}
            }

            let exit_snapshot = *exit_sub.borrow();
            if let Some(code_opt) = exit_snapshot {
                self.stop_and_remove_worker(&worker.model_id).await;
                let err = self.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::WorkerStart,
                    ErrorCode::WorkerCrashed,
                    "WORKER_EXITED_BEFORE_WARM",
                    &format!(
                        "Worker pid {pid} exited unexpectedly (code={code_opt:?}) before reaching WARM."
                    ),
                    None,
                    start_time.elapsed().as_millis() as i64,
                    Some(pid),
                );
                reservation.finish(Err(err.clone()));
                return Err(err);
            }

            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                self.stop_and_remove_worker(&worker.model_id).await;
                let err = self.record_failure(
                    ctx,
                    Some(&resolved.entry.id),
                    operation,
                    FailureStage::ModelLoad,
                    ErrorCode::QueueTimeout,
                    "WORKER_STARTUP_TIMEOUT",
                    "Timed out waiting for worker to reach WARM state.",
                    None,
                    start_time.elapsed().as_millis() as i64,
                    Some(pid),
                );
                reservation.finish(Err(err.clone()));
                return Err(err);
            }

            tokio::select! {
                _ = self.state_notify.notified() => {}
                _ = exit_sub.changed() => {}
                _ = tokio::time::sleep(remaining) => {}
            }
        }
    }

    fn remove_starting_if_matches(&self, model_id: &str, expected_id: u64) {
        let removed = {
            let mut workers = self.workers.lock().unwrap();
            match workers.get(model_id) {
                Some(PoolEntry::Starting { reservation_id, .. })
                    if *reservation_id == expected_id =>
                {
                    workers.remove(model_id);
                    true
                }
                _ => false,
            }
        };
        if removed {
            self.emit_model_state(model_id, WorkerState::Stopped, ResourceVector::default());
            self.notify_state_changed();
        }
    }

    pub async fn stop_worker_if_idle(&self, model_id: &str) -> bool {
        let now_ms = Utc::now().timestamp_millis();
        let worker = {
            let workers = self.workers.lock().unwrap();
            match workers.get(model_id) {
                Some(PoolEntry::Active(w)) => {
                    let mut st = w.mutable.lock().unwrap();
                    if st.in_flight > 0
                        || matches!(
                            st.state,
                            WorkerState::Starting | WorkerState::Loading | WorkerState::Unloading
                        )
                        || has_live_asr_stream(&st, now_ms)
                    {
                        st.stale_pending_reload = true;
                        None
                    } else {
                        if st.state != WorkerState::Failed {
                            st.state = WorkerState::Unloading;
                        }
                        st.active_asr_stream = None;
                        Some(Arc::clone(w))
                    }
                }
                _ => None,
            }
        };
        let Some(worker) = worker else {
            return false;
        };
        self.shutdown_unloading_worker(model_id, worker).await;
        true
    }

    pub async fn drain_and_stop_worker(&self, model_id: &str, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let status = {
                let workers = self.workers.lock().unwrap();
                match workers.get(model_id) {
                    None => Ok(true),
                    Some(PoolEntry::Starting { .. }) => Err(()),
                    Some(PoolEntry::Active(w)) => {
                        let mut st = w.mutable.lock().unwrap();
                        st.stale_pending_reload = true;
                        let now_ms = Utc::now().timestamp_millis();
                        if st.in_flight == 0
                            && !matches!(
                                st.state,
                                WorkerState::Starting
                                    | WorkerState::Loading
                                    | WorkerState::Unloading
                            )
                            && !has_live_asr_stream(&st, now_ms)
                        {
                            Ok(false)
                        } else {
                            Err(())
                        }
                    }
                }
            };

            match status {
                Ok(true) => return true,
                Ok(false) => {
                    if self.stop_worker_if_idle(model_id).await {
                        return true;
                    }
                }
                Err(()) => {}
            }

            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                return false;
            }
            tokio::select! {
                _ = self.state_notify.notified() => {}
                _ = tokio::time::sleep(rem.min(Duration::from_millis(250))) => {}
            }
        }
    }

    pub async fn stop_and_remove_worker(&self, model_id: &str) {
        let worker = {
            let workers = self.workers.lock().unwrap();
            match workers.get(model_id) {
                Some(PoolEntry::Active(w)) => Some(Arc::clone(w)),
                _ => None,
            }
        };
        let Some(worker) = worker else {
            return;
        };

        {
            let mut st = worker.mutable.lock().unwrap();
            if st.state != WorkerState::Failed {
                st.state = WorkerState::Unloading;
            }
            st.active_asr_stream = None;
        }
        self.shutdown_unloading_worker(model_id, worker).await;
    }

    async fn reap_worker_if_eligible(&self, model_id: &str, reason: ReapReason) -> bool {
        let worker = {
            let workers = self.workers.lock().unwrap();
            match workers.get(model_id) {
                Some(PoolEntry::Active(w)) => Some(Arc::clone(w)),
                _ => None,
            }
        };
        let Some(worker) = worker else {
            return false;
        };

        let now_ms = Utc::now().timestamp_millis();
        let eligible = {
            let mut st = worker.mutable.lock().unwrap();
            if st.in_flight > 0
                || st.state != WorkerState::Warm
                || has_live_asr_stream(&st, now_ms)
            {
                false
            } else {
                let still_due = match reason {
                    ReapReason::PressureCritical => {
                        self.telemetry.memory_pressure() == MemoryPressure::Critical
                    }
                    ReapReason::PressureWarnNonInteractive => {
                        let pressure = self.telemetry.memory_pressure();
                        pressure == MemoryPressure::Critical
                            || (pressure == MemoryPressure::Warn
                                && worker.priority != Priority::Interactive)
                    }
                    ReapReason::IdleTimeout => {
                        st.pin_policy != PinPolicy::Pinned
                            && st.idle_timeout_sec > 0
                            && now_ms.saturating_sub(st.last_active_at_ms)
                                >= (st.idle_timeout_sec as i64) * 1000
                    }
                };
                if still_due {
                    st.state = WorkerState::Unloading;
                    st.active_asr_stream = None;
                    true
                } else {
                    false
                }
            }
        };

        if !eligible {
            return false;
        }

        self.shutdown_unloading_worker(model_id, worker).await;
        true
    }

    #[cfg(test)]
    pub(crate) async fn reap_idle_if_eligible_for_test(&self, model_id: &str) -> bool {
        self.reap_worker_if_eligible(model_id, ReapReason::IdleTimeout)
            .await
    }

    #[cfg(test)]
    pub(crate) fn set_last_active_ms_for_test(&self, model_id: &str, last_active_at_ms: i64) {
        let workers = self.workers.lock().unwrap();
        if let Some(PoolEntry::Active(w)) = workers.get(model_id) {
            let mut st = w.mutable.lock().unwrap();
            st.last_active_at_ms = last_active_at_ms;
        }
    }

    async fn shutdown_unloading_worker(&self, model_id: &str, worker: Arc<ManagedWorker>) {
        self.emit_model_state(
            &worker.model_id,
            WorkerState::Unloading,
            ResourceVector::default(),
        );
        self.state_notify.notify_waiters();

        let _ = worker.stdin_tx.send(WorkerCommand::Shutdown);

        let mut exit_rx = worker.exit_rx.clone();
        let exited = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if exit_rx.borrow().is_some() {
                    break;
                }
                if exit_rx.changed().await.is_err() {
                    break;
                }
            }
        })
        .await
        .is_ok();

        if !exited {
            let kill_sender = worker.kill_tx.lock().unwrap().take();
            if let Some(tx) = kill_sender {
                let _ = tx.send(());
            }
            let _ = tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    if exit_rx.borrow().is_some() {
                        break;
                    }
                    if exit_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
        }

        if let WorkerEndpoint::Unix(sock) = &worker.endpoint {
            let _ = std::fs::remove_file(sock);
        }

        {
            let mut workers = self.workers.lock().unwrap();
            if let Some(PoolEntry::Active(current)) = workers.get(model_id) {
                if Arc::ptr_eq(current, &worker) {
                    workers.remove(model_id);
                }
            }
        }

        self.emit_model_state(
            &worker.model_id,
            WorkerState::Stopped,
            ResourceVector::default(),
        );
        self.notify_state_changed();
    }

    pub async fn stop_workers_for_runtime(&self, runtime_id: &str) {
        let model_ids: Vec<String> = {
            let workers = self.workers.lock().unwrap();
            workers
                .iter()
                .filter_map(|(id, entry)| match entry {
                    PoolEntry::Active(w) if w.variant.effective_runtime_id() == runtime_id => {
                        Some(id.clone())
                    }
                    _ => None,
                })
                .collect()
        };
        for id in model_ids {
            self.stop_and_remove_worker(&id).await;
        }
    }

    pub fn apply_model_config_update(
        &self,
        model_id: &str,
        pin_policy: Option<PinPolicy>,
        idle_timeout_sec: Option<u64>,
    ) {
        let live_emit = {
            let workers = self.workers.lock().unwrap();
            if let Some(PoolEntry::Active(w)) = workers.get(model_id) {
                let mut st = w.mutable.lock().unwrap();
                if let Some(pin) = pin_policy {
                    st.pin_policy = pin;
                }
                if let Some(idle) = idle_timeout_sec {
                    st.idle_timeout_sec = idle;
                }
                Some((
                    st.state,
                    st.actual_memory
                        .clone()
                        .unwrap_or_else(|| w.variant.footprint.clone()),
                ))
            } else {
                None
            }
        };
        if let Some((state, mem)) = live_emit {
            self.emit_model_state(model_id, state, mem);
        }
        self.notify_state_changed();
    }

    pub fn live_summaries(&self) -> HashMap<String, LiveWorkerSummary> {
        let now_ms = Utc::now().timestamp_millis();
        let workers = self.workers.lock().unwrap();
        let mut out = HashMap::new();
        for (model_id, entry) in workers.iter() {
            match entry {
                PoolEntry::Active(w) => {
                    let st = w.mutable.lock().unwrap();
                    let has_stream = has_live_asr_stream(&st, now_ms);
                    let remaining = if st.state == WorkerState::Warm
                        && st.pin_policy != PinPolicy::Pinned
                        && st.idle_timeout_sec > 0
                        && !has_stream
                    {
                        let elapsed =
                            (now_ms.saturating_sub(st.last_active_at_ms).max(0) / 1000) as u64;
                        Some(st.idle_timeout_sec.saturating_sub(elapsed))
                    } else {
                        None
                    };
                    out.insert(
                        model_id.clone(),
                        LiveWorkerSummary {
                            state: st.state,
                            memory: st
                                .actual_memory
                                .clone()
                                .unwrap_or_else(|| w.variant.footprint.clone()),
                            variant_id: w.variant.variant_id.clone(),
                            idle_timeout_sec: st.idle_timeout_sec,
                            pin_policy: st.pin_policy,
                            idle_remaining_sec: remaining,
                            mtp_enabled: w.fingerprint.mtp_dir.is_some(),
                            mtp_path: w.fingerprint.mtp_dir.clone(),
                        },
                    );
                }
                PoolEntry::Starting {
                    variant,
                    fingerprint,
                    idle_timeout_sec,
                    pin_policy,
                    ..
                } => {
                    out.insert(
                        model_id.clone(),
                        LiveWorkerSummary {
                            state: WorkerState::Starting,
                            memory: variant.footprint.clone(),
                            variant_id: variant.variant_id.clone(),
                            idle_timeout_sec: *idle_timeout_sec,
                            pin_policy: *pin_policy,
                            idle_remaining_sec: None,
                            mtp_enabled: fingerprint.mtp_dir.is_some(),
                            mtp_path: fingerprint.mtp_dir.clone(),
                        },
                    );
                }
            }
        }
        out
    }

    pub async fn run_reaper_cycle(&self) {
        let pressure = self.telemetry.memory_pressure();
        let now_ms = Utc::now().timestamp_millis();

        let workers_snapshot: Vec<Arc<ManagedWorker>> = {
            let guard = self.workers.lock().unwrap();
            guard
                .values()
                .filter_map(|e| match e {
                    PoolEntry::Active(w) => Some(Arc::clone(w)),
                    PoolEntry::Starting { .. } => None,
                })
                .collect()
        };

        let mut to_evict: Vec<(String, ReapReason)> = Vec::new();
        for w in workers_snapshot {
            let mut sampled_actual_mb: Option<u64> = None;
            if let Ok(mem) = self.telemetry.process_memory(w.pid) {
                let mem_mb = primary_pool_mb(&self.profile, &w.variant.compute_slot, &mem);
                if mem_mb > 0 {
                    sampled_actual_mb = Some(mem_mb);
                    let mut st = w.mutable.lock().unwrap();
                    st.actual_memory = Some(mem);
                    if st.state == WorkerState::Warm && st.warm_baseline_mb.is_none() {
                        st.warm_baseline_mb = Some(mem_mb);
                    }
                }
            }

            let (
                state,
                in_flight,
                last_active_at_ms,
                pin_policy,
                idle_timeout_sec,
                has_stream,
                actual_mb,
                warm_baseline_mb,
                last_drift_trim_at,
                drift_trim_backoff_secs,
            ) = {
                let mut st = w.mutable.lock().unwrap();
                let live_stream = has_live_asr_stream(&st, now_ms);
                if !live_stream && st.active_asr_stream.is_some() {
                    st.active_asr_stream = None;
                }
                let current_mb = sampled_actual_mb
                    .or_else(|| {
                        st.actual_memory
                            .as_ref()
                            .map(|m| primary_pool_mb(&self.profile, &w.variant.compute_slot, m))
                    })
                    .unwrap_or(w.expected_footprint_mb);
                (
                    st.state,
                    st.in_flight,
                    st.last_active_at_ms,
                    st.pin_policy,
                    st.idle_timeout_sec,
                    live_stream,
                    current_mb,
                    st.warm_baseline_mb,
                    st.last_drift_trim_at,
                    st.drift_trim_backoff_secs,
                )
            };
            if in_flight > 0 || state != WorkerState::Warm || has_stream {
                continue;
            }

            if pressure == MemoryPressure::Critical {
                to_evict.push((w.model_id.clone(), ReapReason::PressureCritical));
                continue;
            }
            if pressure == MemoryPressure::Warn && w.priority != Priority::Interactive {
                to_evict.push((w.model_id.clone(), ReapReason::PressureWarnNonInteractive));
                continue;
            }
            if pin_policy != PinPolicy::Pinned && idle_timeout_sec > 0 {
                let idle_ms = now_ms.saturating_sub(last_active_at_ms);
                if idle_ms >= (idle_timeout_sec as i64) * 1000 {
                    to_evict.push((w.model_id.clone(), ReapReason::IdleTimeout));
                    continue;
                }
            }

            let mut sent_trim = false;
            if pressure == MemoryPressure::Warn && w.priority == Priority::Interactive {
                let _ = w.stdin_tx.send(WorkerCommand::TrimCache {
                    level: Some(TrimCacheLevel::All),
                });
                sent_trim = true;
            }
            if !sent_trim
                && (w.runtime_id == RUNTIME_MLX_SWIFT || w.runtime_id == RUNTIME_PYTHON_TORCH)
            {
                let baseline_mb = warm_baseline_mb.unwrap_or(w.expected_footprint_mb);
                let drift_threshold_mb = baseline_mb.saturating_add((baseline_mb / 4).max(1024));
                if actual_mb <= drift_threshold_mb {
                    if drift_trim_backoff_secs != 60 {
                        w.mutable.lock().unwrap().drift_trim_backoff_secs = 60;
                    }
                } else if last_drift_trim_at
                    .is_none_or(|t| t.elapsed() >= Duration::from_secs(drift_trim_backoff_secs))
                {
                    {
                        let mut st = w.mutable.lock().unwrap();
                        st.last_drift_trim_at = Some(Instant::now());
                        st.drift_trim_backoff_secs =
                            drift_trim_backoff_secs.saturating_mul(2).min(900);
                    }
                    warn!(
                        model = %w.model_id,
                        actual_mb,
                        baseline_mb,
                        drift_threshold_mb,
                        "idle worker exceeded memory drift threshold; requesting allocator cache trim"
                    );
                    let _ = w.stdin_tx.send(WorkerCommand::TrimCache {
                        level: Some(TrimCacheLevel::Allocator),
                    });
                }
            }
        }

        for (id, reason) in to_evict {
            if self.reap_worker_if_eligible(&id, reason).await {
                info!(model = %id, ?pressure, ?reason, "reaping idle worker");
            }
        }
    }

    pub async fn shutdown_all(&self) {
        let model_ids: Vec<String> = {
            let mut guard = self.workers.lock().unwrap();
            let mut active_ids = Vec::new();
            let starting_keys: Vec<String> = guard
                .iter()
                .filter_map(|(k, v)| match v {
                    PoolEntry::Starting { .. } => Some(k.clone()),
                    PoolEntry::Active(_) => {
                        active_ids.push(k.clone());
                        None
                    }
                })
                .collect();
            for k in starting_keys {
                guard.remove(&k);
            }
            active_ids
        };
        for id in model_ids {
            self.stop_and_remove_worker(&id).await;
        }
        let _ = std::fs::remove_dir_all(&self.uds_dir);
    }
}
