use crate::config::{DaemonFileConfig, ModelOverrideConfig};
use crate::diagnostics::DiagnosticsStore;
use crate::model_updates::{
    evaluate_variant_update, resolve_effective_registry_url, validate_registry_url,
};
use crate::pipelines::{asr, chat, tts, video, PipelineEnv};
use crate::runtimes::RuntimeRegistry;
use crate::scheduler::ExecutionScheduler;
use crate::weight_store::{
    inspect_model_installation, read_installed_ledger, resolve_installed_model, scan_local_models,
};
use crate::worker_pool::WorkerPool;
use acpm_pal::{HostProfile, RuntimePaths, SystemTelemetry};
use acpm_protocol::{
    ApiError, AsrStreamChunkRequest, AsrStreamChunkResponse, AsrStreamCloseRequest,
    AsrStreamFinishRequest, AsrStreamFinishResponse, AsrStreamResetRequest, AsrStreamStartRequest,
    AsrStreamStartResponse, AsrStreamStatusResponse, BudgetTier, Capability, ChatCompletionRequest,
    ChatCompletionResponse, ChatPrefillRequest, ChatPrefillResponse, CheckModelUpdatesResponse,
    DiagnosticFailure, ErrorCode, FailureStage, ModelConfigOverrideSummary, ModelDownloadState,
    ModelInstallSource, ModelScanRequest, ModelScanResponse, ModelStatusInfo, ModelUpdateSummary,
    PinPolicy, Priority, ResourceBudget, ResourceVector, RuntimeStatusInfo, ShotDetectionRequest,
    ShotDetectionResponse, SpeechBatchState, SpeechRequest, SystemConfigResponse,
    SystemStatusResponse, TranscriptionRequest, TranscriptionResponse, UpdateModelConfigRequest,
    UpdateRuntimeConfigRequest, UpdateSystemConfigRequest, VadRequest, VadResponse,
    VideoSegmentRequest, VideoSegmentResponse, WorkerState,
};
use acpm_registry::{compute_default_budget, ModelRegistry};
use axum::response::sse::Event;
use chrono::Utc;
use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use tokio::sync::{broadcast, mpsc};
use tracing::warn;

pub use crate::worker_pool::{RequestContext, SpeechOutput, SystemEvent};

pub struct SupervisorConfig {
    pub runtime_cli_overrides: BTreeMap<String, PathBuf>,
    pub runtime_file_overrides: BTreeMap<String, PathBuf>,
    pub worker_sam2_script: Option<PathBuf>,
    pub model_overrides: BTreeMap<String, ModelOverrideConfig>,
    pub budget_tier: BudgetTier,
    pub budget_override_mb: Option<u64>,
    pub download_proxy: Option<String>,
    pub default_idle_timeout_override: Option<u64>,
    pub queue_timeout: Duration,
    pub startup_timeout: Duration,
}

fn compute_effective_budget(
    profile: &HostProfile,
    tier: BudgetTier,
    override_mb: Option<u64>,
) -> ResourceBudget {
    let mut budget = compute_default_budget(profile, tier);
    if let Some(mb) = override_mb {
        if profile.is_unified_memory {
            budget.limits = ResourceVector::unified(mb);
        } else if let Some(vram) = budget.limits.gpu_vram_mb.get_mut(&0) {
            *vram = mb;
        }
    }
    budget
}

fn resolve_bundled_models_root() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let bin_dir = exe.parent()?;
    let candidates = [
        bin_dir.join("models"),
        bin_dir.join("../Resources/models"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

struct SupervisorInner {
    env: Arc<PipelineEnv>,
    telemetry: Arc<dyn SystemTelemetry>,
    diagnostics: Arc<DiagnosticsStore>,
    events_tx: broadcast::Sender<SystemEvent>,
    budget_tier: RwLock<BudgetTier>,
    budget_override_mb: RwLock<Option<u64>>,
    download_proxy: RwLock<Option<String>>,
    registry_url: RwLock<Option<String>>,
    registry_source: RwLock<String>,
    auto_check_model_updates: RwLock<bool>,
    registry_last_checked_at: RwLock<Option<String>>,
    last_remote_error: RwLock<Option<String>>,
    cached_model_updates: RwLock<HashMap<String, ModelUpdateSummary>>,
}

#[derive(Clone)]
pub struct RuntimeSupervisor {
    inner: Arc<SupervisorInner>,
}

impl RuntimeSupervisor {
    pub fn new(
        registry: ModelRegistry,
        profile: HostProfile,
        paths: RuntimePaths,
        telemetry: Arc<dyn SystemTelemetry>,
        diagnostics: Arc<DiagnosticsStore>,
        config: SupervisorConfig,
    ) -> Self {
        let budget = compute_effective_budget(&profile, config.budget_tier, config.budget_override_mb);

        static NEXT_SUPERVISOR_SEQ: AtomicU64 = AtomicU64::new(1);
        let sup_seq = NEXT_SUPERVISOR_SEQ.fetch_add(1, Ordering::SeqCst);
        let (events_tx, _) = broadcast::channel(256);
        let uds_dir = std::env::temp_dir().join(format!("acpm-{}-{sup_seq}", std::process::id()));
        if let Err(err) = std::fs::create_dir_all(&uds_dir) {
            warn!(error = %err, dir = %uds_dir.display(), "failed creating worker UDS directory");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&uds_dir, std::fs::Permissions::from_mode(0o700));
        }

        let runtimes = RuntimeRegistry::new(
            paths.data_dir.clone(),
            config.runtime_cli_overrides,
            config.runtime_file_overrides,
            config.worker_sam2_script,
        );

        let pool = WorkerPool::new(
            runtimes,
            profile.clone(),
            Arc::clone(&telemetry),
            Arc::clone(&diagnostics),
            events_tx.clone(),
            config.startup_timeout,
            uds_dir,
        );

        let scheduler =
            ExecutionScheduler::new(budget, Arc::clone(&telemetry), config.queue_timeout);

        let env = Arc::new(PipelineEnv {
            registry: RwLock::new(Arc::new(registry)),
            profile,
            paths,
            pool,
            scheduler,
            model_overrides: RwLock::new(config.model_overrides),
            caller_counts: Mutex::new(BTreeMap::new()),
            default_idle_timeout_override: config.default_idle_timeout_override,
        });

        Self {
            inner: Arc::new(SupervisorInner {
                env,
                telemetry,
                diagnostics,
                events_tx,
                budget_tier: RwLock::new(config.budget_tier),
                budget_override_mb: RwLock::new(config.budget_override_mb),
                download_proxy: RwLock::new(config.download_proxy),
                registry_url: RwLock::new(None),
                registry_source: RwLock::new("embedded".to_string()),
                auto_check_model_updates: RwLock::new(true),
                registry_last_checked_at: RwLock::new(None),
                last_remote_error: RwLock::new(None),
                cached_model_updates: RwLock::new(HashMap::new()),
            }),
        }
    }

    pub fn download_proxy(&self) -> Option<String> {
        self.inner.download_proxy.read().unwrap().clone()
    }

    pub fn validate_download_proxy_url(raw: &str) -> Result<String, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Download proxy URL must not be empty.".to_string());
        }
        let valid_scheme = ["http://", "https://", "socks5://", "socks5h://"]
            .iter()
            .any(|prefix| trimmed.starts_with(prefix));
        if !valid_scheme {
            return Err(format!(
                "Invalid download proxy '{trimmed}': expected lowercase http://, https://, socks5://, or socks5h:// URL."
            ));
        }
        reqwest::Proxy::all(trimmed)
            .map_err(|e| format!("Invalid download proxy '{trimmed}': {e}"))?;
        Ok(trimmed.to_string())
    }

    pub fn registry(&self) -> Arc<ModelRegistry> {
        self.inner.env.registry()
    }

    pub fn configure_registry_updates(
        &self,
        registry_url: Option<String>,
        registry_source: &str,
        auto_check_model_updates: bool,
    ) {
        *self.inner.registry_url.write().unwrap() = registry_url;
        *self.inner.registry_source.write().unwrap() = registry_source.to_string();
        *self.inner.auto_check_model_updates.write().unwrap() = auto_check_model_updates;
    }

    pub fn replace_registry(&self, next: ModelRegistry, source: &str) {
        self.inner.env.replace_registry(Arc::new(next));
        *self.inner.registry_source.write().unwrap() = source.to_string();
    }

    pub fn registry_url(&self) -> Option<String> {
        self.inner.registry_url.read().unwrap().clone()
    }

    pub fn registry_source(&self) -> String {
        self.inner.registry_source.read().unwrap().clone()
    }

    pub fn auto_check_model_updates(&self) -> bool {
        *self.inner.auto_check_model_updates.read().unwrap()
    }

    pub fn model_overrides_snapshot(&self) -> BTreeMap<String, ModelOverrideConfig> {
        self.inner.env.model_overrides.read().unwrap().clone()
    }

    pub fn clear_model_path_override(&self, model_id: &str) -> Result<(), String> {
        {
            let mut guard = self.inner.env.model_overrides.write().unwrap();
            if let Some(ov) = guard.get_mut(model_id) {
                ov.path = PathBuf::new();
                ov.mtp_path = None;
            }
        }
        self.persist_config_file()
    }

    pub async fn drain_and_unload_for_update(&self, model_id: &str) -> bool {
        self.inner
            .env
            .pool
            .drain_and_stop_worker(model_id, Duration::from_secs(15))
            .await
    }

    fn compute_all_update_summaries(&self) -> Vec<ModelUpdateSummary> {
        let registry = self.registry();
        let overrides = self.model_overrides_snapshot();
        let platform = &self.inner.env.profile.platform;
        let models_dir = &self.inner.env.paths.models_dir;
        let default_idle = self.inner.env.default_idle_timeout_override;
        let cur_ver = env!("CARGO_PKG_VERSION");
        let mut summaries = Vec::new();
        for entry in registry.models() {
            if entry.capability == Capability::Diarization {
                continue;
            }
            let Ok((resolved, installed)) = inspect_model_installation(
                &registry,
                platform,
                models_dir,
                &overrides,
                &entry.id,
                None,
                default_idle,
            ) else {
                continue;
            };
            let ledger = if installed && resolved.install_source == ModelInstallSource::Managed {
                read_installed_ledger(&resolved.model_dir)
            } else {
                None
            };
            summaries.push(evaluate_variant_update(
                entry,
                &resolved.variant,
                &resolved,
                installed,
                ledger.as_ref(),
                cur_ver,
            ));
        }
        summaries
    }

    pub fn record_model_updates_check(
        &self,
        remote_refreshed: bool,
        remote_error: Option<String>,
    ) -> CheckModelUpdatesResponse {
        let checked_at = Utc::now().to_rfc3339();
        let summaries = self.compute_all_update_summaries();
        let mut cache_map = HashMap::new();
        let mut updated_ids = Vec::new();
        for s in &summaries {
            if s.update_available {
                updated_ids.push(s.model_id.clone());
            }
            cache_map.insert(s.model_id.clone(), s.clone());
        }
        *self.inner.cached_model_updates.write().unwrap() = cache_map;
        *self.inner.registry_last_checked_at.write().unwrap() = Some(checked_at.clone());
        *self.inner.last_remote_error.write().unwrap() = remote_error.clone();

        let updates_available = updated_ids.len();
        let _ = self.inner.events_tx.send(SystemEvent::ModelUpdatesChecked {
            checked_at: checked_at.clone(),
            updates_available,
            model_ids: updated_ids,
        });

        CheckModelUpdatesResponse {
            checked_at,
            registry_source: self.registry_source(),
            registry_url: resolve_effective_registry_url(self.registry_url().as_deref()),
            remote_refreshed,
            remote_error,
            updates_available,
            models: summaries,
        }
    }

    pub fn current_model_updates_report(&self) -> CheckModelUpdatesResponse {
        let summaries = self.compute_all_update_summaries();
        let mut cache_map = HashMap::new();
        for s in &summaries {
            cache_map.insert(s.model_id.clone(), s.clone());
        }
        *self.inner.cached_model_updates.write().unwrap() = cache_map;
        let updates_available = summaries.iter().filter(|m| m.update_available).count();
        let checked_at = self
            .inner
            .registry_last_checked_at
            .read()
            .unwrap()
            .clone()
            .unwrap_or_else(|| Utc::now().to_rfc3339());
        let remote_error = self.inner.last_remote_error.read().unwrap().clone();
        CheckModelUpdatesResponse {
            checked_at,
            registry_source: self.registry_source(),
            registry_url: resolve_effective_registry_url(self.registry_url().as_deref()),
            remote_refreshed: false,
            remote_error,
            updates_available,
            models: summaries,
        }
    }

    pub fn profile(&self) -> &HostProfile {
        &self.inner.env.profile
    }

    pub fn paths(&self) -> &RuntimePaths {
        &self.inner.env.paths
    }

    pub fn runtimes(&self) -> &RuntimeRegistry {
        self.inner.env.pool.runtimes()
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<SystemEvent> {
        self.inner.events_tx.subscribe()
    }

    pub fn emit_batch_progress(&self, batch: &SpeechBatchState) {
        let _ = self.inner.events_tx.send(SystemEvent::BatchProgress {
            batch: batch.clone(),
        });
    }

    pub fn emit_download_progress(&self, download: &ModelDownloadState) {
        let _ = self.inner.events_tx.send(SystemEvent::DownloadProgress {
            download: download.clone(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_external_failure(
        &self,
        request_id: &str,
        caller: &str,
        model_id: Option<&str>,
        operation: &str,
        stage: FailureStage,
        code: ErrorCode,
        detail: &str,
        message: &str,
    ) -> ApiError {
        let ctx = RequestContext {
            request_id: request_id.to_string(),
            caller: caller.to_string(),
            priority: Priority::Normal,
        };
        self.inner.env.pool.record_failure(
            &ctx,
            model_id,
            operation,
            stage,
            code,
            detail,
            message,
            None,
            0,
            None,
        )
    }

    pub fn recent_failures(&self, limit: usize) -> Vec<DiagnosticFailure> {
        self.inner.diagnostics.recent(limit)
    }

    pub fn is_external_model_path(&self, model_id: &str) -> bool {
        let overrides = self.inner.env.model_overrides.read().unwrap();
        let Some(ov) = overrides.get(model_id) else {
            return false;
        };
        !ov.path.as_os_str().is_empty() && !ov.path.starts_with(&self.inner.env.paths.models_dir)
    }

    fn persist_config_file(&self) -> Result<(), String> {
        let mut cfg = DaemonFileConfig::load_if_exists(&self.inner.env.paths.config_json)
            .unwrap_or_default();
        cfg.budget_tier = Some(*self.inner.budget_tier.read().unwrap());
        cfg.budget_override_mb = *self.inner.budget_override_mb.read().unwrap();
        cfg.download_proxy = self.inner.download_proxy.read().unwrap().clone();
        cfg.registry_url = self.inner.registry_url.read().unwrap().clone();
        cfg.auto_check_model_updates = Some(*self.inner.auto_check_model_updates.read().unwrap());
        cfg.runtime_overrides = self.runtimes().file_overrides_snapshot();
        cfg.sam2_python = None;
        cfg.model_overrides = self.inner.env.model_overrides.read().unwrap().clone();
        cfg.save_atomic(&self.inner.env.paths.config_json)
    }

    pub fn get_system_config(
        &self,
        http_base_url: String,
        mdns_hostname: Option<String>,
        mdns_base_url: Option<String>,
    ) -> SystemConfigResponse {
        let tier = *self.inner.budget_tier.read().unwrap();
        let override_mb = *self.inner.budget_override_mb.read().unwrap();
        let effective_budget = self.inner.env.scheduler.budget_limits();
        let overrides_map = self.inner.env.model_overrides.read().unwrap();
        let model_overrides = overrides_map
            .iter()
            .map(|(k, v)| {
                let path = if v.path.as_os_str().is_empty() {
                    None
                } else {
                    Some(v.path.display().to_string())
                };
                let mtp_path = v
                    .mtp_path
                    .as_ref()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.display().to_string());
                (
                    k.clone(),
                    ModelConfigOverrideSummary {
                        path,
                        mtp_path,
                        mtp_enabled: v.mtp_enabled,
                        quant: v.quant.clone(),
                        idle_timeout_sec: v.idle_timeout_sec,
                        pin_policy: v.pin_policy,
                    },
                )
            })
            .collect();

        SystemConfigResponse {
            budget_tier: tier,
            budget_override_mb: override_mb,
            effective_budget,
            data_dir: self.inner.env.paths.data_dir.display().to_string(),
            models_dir: self.inner.env.paths.models_dir.display().to_string(),
            voices_dir: self.inner.env.paths.voices_dir.display().to_string(),
            config_path: self.inner.env.paths.config_json.display().to_string(),
            mdns_hostname,
            mdns_base_url,
            http_base_url,
            download_proxy: self.download_proxy(),
            registry_url: self.registry_url(),
            auto_check_model_updates: self.auto_check_model_updates(),
            registry_last_checked_at: self.inner.registry_last_checked_at.read().unwrap().clone(),
            registry_source: Some(self.registry_source()),
            model_overrides,
        }
    }

    pub fn update_system_config(
        &self,
        req: UpdateSystemConfigRequest,
        http_base_url: String,
        mdns_hostname: Option<String>,
        mdns_base_url: Option<String>,
    ) -> Result<SystemConfigResponse, String> {
        let validated_proxy = if req.clear_download_proxy {
            Some(None)
        } else if let Some(raw) = req.download_proxy {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Some(None)
            } else {
                Some(Some(Self::validate_download_proxy_url(trimmed)?))
            }
        } else {
            None
        };

        let validated_registry_url = if req.clear_registry_url {
            Some(None)
        } else if let Some(raw) = req.registry_url {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Some(None)
            } else {
                Some(Some(validate_registry_url(trimmed)?))
            }
        } else {
            None
        };

        let new_tier = {
            let mut tier_guard = self.inner.budget_tier.write().unwrap();
            if let Some(t) = req.budget_tier {
                *tier_guard = t;
            }
            *tier_guard
        };
        let new_override = {
            let mut ov_guard = self.inner.budget_override_mb.write().unwrap();
            if req.clear_budget_override {
                *ov_guard = None;
            } else if let Some(mb) = req.budget_override_mb {
                *ov_guard = Some(mb.max(1024));
            }
            *ov_guard
        };
        if let Some(proxy_update) = validated_proxy {
            *self.inner.download_proxy.write().unwrap() = proxy_update;
        }
        if let Some(reg_update) = validated_registry_url {
            *self.inner.registry_url.write().unwrap() = reg_update;
        }
        if let Some(auto_check) = req.auto_check_model_updates {
            *self.inner.auto_check_model_updates.write().unwrap() = auto_check;
        }

        let new_budget =
            compute_effective_budget(&self.inner.env.profile, new_tier, new_override);
        let new_limits = new_budget.limits.clone();
        self.inner.env.scheduler.update_budget(new_budget);
        self.persist_config_file()?;

        let _ = self.inner.events_tx.send(SystemEvent::ConfigChanged {
            budget_tier: new_tier,
            budget: new_limits,
        });
        Ok(self.get_system_config(http_base_url, mdns_hostname, mdns_base_url))
    }

    pub async fn list_runtimes(&self) -> Vec<RuntimeStatusInfo> {
        self.runtimes().list_runtimes().await
    }

    pub async fn get_runtime(&self, runtime_id: &str) -> Option<RuntimeStatusInfo> {
        self.runtimes().inspect_runtime(runtime_id).await
    }

    pub async fn update_runtime_config(
        &self,
        runtime_id: &str,
        req: UpdateRuntimeConfigRequest,
    ) -> Result<RuntimeStatusInfo, String> {
        let updated = self.runtimes().update_override(runtime_id, req).await?;
        self.persist_config_file()?;
        self.inner
            .env
            .pool
            .stop_workers_for_runtime(runtime_id)
            .await;
        Ok(updated)
    }

    pub async fn start_runtime_setup(&self, runtime_id: &str) -> Result<RuntimeStatusInfo, String> {
        self.runtimes().start_setup(runtime_id).await
    }

    pub fn scan_local_models(&self, req: ModelScanRequest) -> Result<ModelScanResponse, String> {
        let overrides = self.inner.env.model_overrides.read().unwrap().clone();
        let home_dir = std::env::var_os("HOME").map(PathBuf::from);
        let bundled = resolve_bundled_models_root();
        let registry = self.registry();
        let candidates = scan_local_models(
            &registry,
            &self.inner.env.profile.platform,
            &self.inner.env.paths.models_dir,
            &overrides,
            home_dir.as_deref(),
            bundled.as_deref(),
        );

        let mut bound_model_ids = Vec::new();
        if req.auto_bind {
            let mut changed = false;
            {
                let mut guard = self.inner.env.model_overrides.write().unwrap();
                for cand in &candidates {
                    if !cand.already_installed {
                        let entry = guard.entry(cand.model_id.clone()).or_default();
                        if entry.path.as_os_str().is_empty() {
                            entry.path = PathBuf::from(&cand.path);
                            if entry.quant.is_none() {
                                entry.quant = cand.detected_quant.clone();
                            }
                            bound_model_ids.push(cand.model_id.clone());
                            changed = true;
                        }
                    }
                }
            }
            if changed {
                self.persist_config_file()?;
            }
        }

        Ok(ModelScanResponse {
            candidates,
            bound_model_ids,
        })
    }

    pub async fn update_model_config(
        &self,
        model_id: &str,
        req: UpdateModelConfigRequest,
        ctx: &RequestContext,
    ) -> Result<ModelStatusInfo, ApiError> {
        let registry = self.registry();
        let Some(entry) = registry.find_model(model_id) else {
            return Err(self.inner.env.pool.record_failure(
                ctx,
                Some(model_id),
                "update_model_config",
                FailureStage::HttpAdmission,
                ErrorCode::NotFound,
                "UNKNOWN_MODEL_ID",
                &format!("Model '{model_id}' is not registered."),
                None,
                0,
                None,
            ));
        };

        if let Some(ref raw_quant) = req.quant {
            let q = raw_quant.trim();
            if !q.is_empty() {
                let valid = entry.variants.iter().any(|v| {
                    (v.platform == self.inner.env.profile.platform || v.platform == "any")
                        && v.quant.as_deref() == Some(q)
                });
                if !valid {
                    return Err(self.inner.env.pool.record_failure(
                        ctx,
                        Some(model_id),
                        "update_model_config",
                        FailureStage::HttpAdmission,
                        ErrorCode::InvalidRequest,
                        "INVALID_QUANT_VARIANT",
                        &format!("Model '{model_id}' has no compatible variant for quant '{q}'."),
                        None,
                        0,
                        None,
                    ));
                }
            }
        }

        {
            let mut overrides = self.inner.env.model_overrides.write().unwrap();
            let entry_ov = overrides.entry(model_id.to_string()).or_default();
            if let Some(pin) = req.pin_policy {
                entry_ov.pin_policy = Some(pin);
            }
            if let Some(idle) = req.idle_timeout_sec {
                entry_ov.idle_timeout_sec = Some(idle);
            }
            if let Some(ref quant) = req.quant {
                let trimmed = quant.trim();
                entry_ov.quant = if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                };
            }
            if let Some(ref path_str) = req.path {
                let trimmed = path_str.trim();
                entry_ov.path = if trimmed.is_empty() {
                    PathBuf::new()
                } else {
                    PathBuf::from(trimmed)
                };
            }
            if let Some(ref mtp_path_str) = req.mtp_path {
                let trimmed = mtp_path_str.trim();
                entry_ov.mtp_path = if trimmed.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(trimmed))
                };
            }
            if let Some(mtp_enabled) = req.mtp_enabled {
                entry_ov.mtp_enabled = Some(mtp_enabled);
            }
        }

        if let Err(err) = self.persist_config_file() {
            return Err(self.inner.env.pool.record_failure(
                ctx,
                Some(model_id),
                "update_model_config",
                FailureStage::HttpAdmission,
                ErrorCode::InferenceFailed,
                "CONFIG_SAVE_FAILED",
                &err,
                None,
                0,
                None,
            ));
        }

        self.inner.env.pool.apply_model_config_update(
            model_id,
            req.pin_policy,
            req.idle_timeout_sec,
        );

        if let Some(active_fp) = self.inner.env.pool.active_worker_fingerprint(model_id) {
            let overrides_snapshot = self.model_overrides_snapshot();
            let next_fp = resolve_installed_model(
                &registry,
                &self.inner.env.profile.platform,
                &self.inner.env.paths.models_dir,
                &overrides_snapshot,
                model_id,
                None,
                self.inner.env.default_idle_timeout_override,
            )
            .ok()
            .map(|r| r.launch_fingerprint());
            if next_fp.as_ref() != Some(&active_fp) {
                let _ = self
                    .inner
                    .env
                    .pool
                    .drain_and_stop_worker(model_id, Duration::from_secs(10))
                    .await;
            }
        }

        self.list_models_status()
            .into_iter()
            .find(|m| m.id == model_id)
            .ok_or_else(|| {
                self.inner.env.pool.record_failure(
                    ctx,
                    Some(model_id),
                    "update_model_config",
                    FailureStage::ModelPrepare,
                    ErrorCode::NotFound,
                    "UNKNOWN_MODEL_ID",
                    "Model vanished from registry.",
                    None,
                    0,
                    None,
                )
            })
    }

    pub fn list_models_status(&self) -> Vec<ModelStatusInfo> {
        let overrides = self.inner.env.model_overrides.read().unwrap().clone();
        let live = self.inner.env.pool.live_summaries();
        let registry = self.registry();
        let platform = &self.inner.env.profile.platform;
        let cur_ver = env!("CARGO_PKG_VERSION");

        registry
            .models()
            .iter()
            .map(|entry| {
                let inspected = inspect_model_installation(
                    &registry,
                    platform,
                    &self.inner.env.paths.models_dir,
                    &overrides,
                    &entry.id,
                    None,
                    self.inner.env.default_idle_timeout_override,
                )
                .ok();

                let mut available_quants = Vec::new();
                for v in &entry.variants {
                    if v.platform == *platform || v.platform == "any" {
                        if let Some(ref q) = v.quant {
                            if !available_quants.contains(q) {
                                available_quants.push(q.clone());
                            }
                        }
                    }
                }

                let runtime_id = inspected
                    .as_ref()
                    .map(|(r, _)| r.variant.effective_runtime_id().to_string())
                    .or_else(|| {
                        entry
                            .variants
                            .iter()
                            .find(|v| v.platform == *platform || v.platform == "any")
                            .map(|v| v.effective_runtime_id().to_string())
                    });

                let live_entry = live.get(&entry.id);
                let (state, memory, variant_id, idle_sec, pin_policy, idle_remaining_sec) =
                    if let Some(w) = live_entry {
                        (
                            w.state,
                            w.memory.clone(),
                            Some(w.variant_id.clone()),
                            w.idle_timeout_sec,
                            w.pin_policy,
                            w.idle_remaining_sec,
                        )
                    } else {
                        (
                            WorkerState::Stopped,
                            ResourceVector::default(),
                            inspected.as_ref().map(|(r, _)| r.variant.variant_id.clone()),
                            inspected
                                .as_ref()
                                .map(|(r, _)| r.idle_timeout_sec)
                                .unwrap_or(entry.lifecycle.idle_timeout_sec),
                            inspected
                                .as_ref()
                                .map(|(r, _)| r.pin_policy)
                                .unwrap_or(entry.lifecycle.pin_policy),
                            None,
                        )
                    };

                let installed = inspected.as_ref().map(|(_, ok)| *ok).unwrap_or(false);
                let model_path = if installed {
                    inspected
                        .as_ref()
                        .map(|(r, _)| r.model_dir.display().to_string())
                } else {
                    None
                };

                let (mtp_enabled, mtp_path) = if let Some(w) = live_entry {
                    (
                        w.mtp_enabled,
                        w.mtp_path.as_ref().map(|p| p.display().to_string()),
                    )
                } else if installed {
                    let p = inspected.as_ref().and_then(|(r, _)| r.mtp_dir.as_ref());
                    (p.is_some(), p.map(|dir| dir.display().to_string()))
                } else {
                    (false, None)
                };

                let update_summary = inspected.as_ref().map(|(r, ok)| {
                    let ledger = if *ok && r.install_source == ModelInstallSource::Managed {
                        read_installed_ledger(&r.model_dir)
                    } else {
                        None
                    };
                    evaluate_variant_update(entry, &r.variant, r, *ok, ledger.as_ref(), cur_ver)
                });

                ModelStatusInfo {
                    id: entry.id.clone(),
                    capability: entry.capability,
                    display_name: entry.display_name.clone(),
                    selected_variant: variant_id,
                    runtime_id,
                    installed,
                    state,
                    pin_policy,
                    idle_timeout_sec: idle_sec,
                    idle_remaining_sec,
                    available_quants,
                    model_path,
                    mtp_path,
                    mtp_enabled,
                    install_source: inspected.as_ref().map(|(r, ok)| {
                        if *ok {
                            r.install_source
                        } else {
                            ModelInstallSource::NotInstalled
                        }
                    }),
                    installed_revision: update_summary
                        .as_ref()
                        .and_then(|u| u.installed_revision.clone()),
                    available_revision: update_summary
                        .as_ref()
                        .map(|u| u.available_revision.clone()),
                    update_available: update_summary
                        .as_ref()
                        .map(|u| u.update_available)
                        .unwrap_or(false),
                    update_download_bytes: update_summary
                        .as_ref()
                        .filter(|u| u.update_available)
                        .map(|u| u.download_bytes),
                    update_release_notes: update_summary
                        .as_ref()
                        .and_then(|u| u.release_notes.clone()),
                    update_blocked_reason: update_summary
                        .as_ref()
                        .and_then(|u| u.blocked_reason.clone()),
                    memory,
                }
            })
            .collect()
    }

    pub fn system_status(&self) -> SystemStatusResponse {
        let all_models = self.list_models_status();
        let loaded_models: Vec<ModelStatusInfo> = all_models
            .into_iter()
            .filter(|m| m.state != WorkerState::Stopped)
            .collect();
        let used = loaded_models
            .iter()
            .fold(ResourceVector::default(), |acc, m| acc.add(&m.memory));
        let caller_counts = self.inner.env.caller_counts.lock().unwrap().clone();
        let active_requests = self.inner.env.scheduler.active_requests();
        let queued_requests = self
            .inner
            .env
            .scheduler
            .queued_requests(&self.inner.env.pool);
        let budget = self.inner.env.scheduler.budget_limits();

        SystemStatusResponse {
            platform: self.inner.env.profile.platform.clone(),
            pid: std::process::id(),
            budget,
            used,
            memory_pressure: self.inner.telemetry.memory_pressure(),
            thermal_state: self.inner.telemetry.thermal_state(),
            loaded_models,
            active_requests,
            queued_requests,
            caller_counts,
        }
    }

    pub async fn load_model(
        &self,
        model_id: &str,
        quant: Option<&str>,
        ctx: &RequestContext,
    ) -> Result<ModelStatusInfo, ApiError> {
        let resolved = self
            .inner
            .env
            .resolve_model(model_id, quant, ctx, "load_model")?;
        let lease = self
            .inner
            .env
            .scheduler
            .acquire_execution(&self.inner.env.pool, &resolved, ctx, "load_model", false, false)
            .await?;
        drop(lease);
        self.list_models_status()
            .into_iter()
            .find(|m| m.id == model_id)
            .ok_or_else(|| {
                self.inner.env.pool.record_failure(
                    ctx,
                    Some(model_id),
                    "load_model",
                    FailureStage::ModelPrepare,
                    ErrorCode::NotFound,
                    "UNKNOWN_MODEL_ID",
                    "Model vanished from registry.",
                    None,
                    0,
                    None,
                )
            })
    }

    pub async fn unload_model(
        &self,
        model_id: &str,
        ctx: &RequestContext,
    ) -> Result<ModelStatusInfo, ApiError> {
        let _ = self.registry().find_model(model_id).ok_or_else(|| {
            self.inner.env.pool.record_failure(
                ctx,
                Some(model_id),
                "unload_model",
                FailureStage::ModelPrepare,
                ErrorCode::NotFound,
                "UNKNOWN_MODEL_ID",
                &format!("Model '{model_id}' is not registered."),
                None,
                0,
                None,
            )
        })?;
        self.inner.env.pool.stop_and_remove_worker(model_id).await;
        Ok(self
            .list_models_status()
            .into_iter()
            .find(|m| m.id == model_id)
            .unwrap())
    }

    pub async fn prewarm(
        &self,
        models: &[String],
        ctx: &RequestContext,
    ) -> Result<Vec<ModelStatusInfo>, ApiError> {
        let mut results = Vec::with_capacity(models.len());
        for model_id in models {
            results.push(self.load_model(model_id, None, ctx).await?);
        }
        Ok(results)
    }

    pub async fn unload_all(&self, include_pinned: bool) -> Vec<String> {
        let targets: Vec<String> = self
            .inner
            .env
            .pool
            .live_summaries()
            .into_iter()
            .filter(|(_, s)| include_pinned || s.pin_policy != PinPolicy::Pinned)
            .map(|(id, _)| id)
            .collect();
        for id in &targets {
            self.inner.env.pool.stop_and_remove_worker(id).await;
        }
        targets
    }

    pub async fn chat_completion(
        &self,
        req: ChatCompletionRequest,
        ctx: RequestContext,
    ) -> Result<ChatCompletionResponse, ApiError> {
        chat::chat_completion(&self.inner.env, req, ctx).await
    }

    pub async fn chat_completion_stream(
        &self,
        req: ChatCompletionRequest,
        ctx: RequestContext,
    ) -> Result<mpsc::Receiver<Result<Event, Infallible>>, ApiError> {
        chat::chat_completion_stream(&self.inner.env, req, ctx).await
    }

    pub async fn chat_prefill(
        &self,
        req: ChatPrefillRequest,
        ctx: RequestContext,
    ) -> Result<ChatPrefillResponse, ApiError> {
        chat::chat_prefill(&self.inner.env, req, ctx).await
    }

    pub async fn vad(&self, req: VadRequest, ctx: RequestContext) -> Result<VadResponse, ApiError> {
        asr::vad(&self.inner.env, req, ctx).await
    }

    pub async fn segment_video(
        &self,
        req: VideoSegmentRequest,
        ctx: RequestContext,
    ) -> Result<VideoSegmentResponse, ApiError> {
        video::segment_video(&self.inner.env, req, ctx).await
    }

    pub async fn detect_shots(
        &self,
        req: ShotDetectionRequest,
        ctx: RequestContext,
    ) -> Result<ShotDetectionResponse, ApiError> {
        video::detect_shots(&self.inner.env, req, ctx).await
    }

    pub async fn transcribe(
        &self,
        req: TranscriptionRequest,
        ctx: RequestContext,
    ) -> Result<TranscriptionResponse, ApiError> {
        asr::transcribe(&self.inner.env, req, ctx).await
    }

    pub async fn start_asr_stream(
        &self,
        req: AsrStreamStartRequest,
        ctx: RequestContext,
    ) -> Result<AsrStreamStartResponse, ApiError> {
        asr::start_asr_stream(&self.inner.env, req, ctx).await
    }

    pub async fn feed_asr_stream_chunk(
        &self,
        req: AsrStreamChunkRequest,
        ctx: RequestContext,
    ) -> Result<AsrStreamChunkResponse, ApiError> {
        asr::feed_asr_stream_chunk(&self.inner.env, req, ctx).await
    }

    pub async fn reset_asr_stream(
        &self,
        req: AsrStreamResetRequest,
        ctx: RequestContext,
    ) -> Result<AsrStreamStatusResponse, ApiError> {
        asr::reset_asr_stream(&self.inner.env, req, ctx).await
    }

    pub async fn finish_asr_stream(
        &self,
        req: AsrStreamFinishRequest,
        ctx: RequestContext,
    ) -> Result<AsrStreamFinishResponse, ApiError> {
        asr::finish_asr_stream(&self.inner.env, req, ctx).await
    }

    pub async fn close_asr_stream(
        &self,
        req: AsrStreamCloseRequest,
        ctx: RequestContext,
    ) -> Result<AsrStreamStatusResponse, ApiError> {
        asr::close_asr_stream(&self.inner.env, req, ctx).await
    }

    pub async fn synthesize(
        &self,
        req: SpeechRequest,
        ctx: RequestContext,
    ) -> Result<SpeechOutput, ApiError> {
        tts::synthesize(&self.inner.env, req, ctx).await
    }

    pub fn start_reaper_task(&self, interval: Duration) -> tokio::task::JoinHandle<()> {
        let supervisor = self.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                supervisor.run_reaper_cycle().await;
            }
        })
    }

    pub async fn run_reaper_cycle(&self) {
        self.inner.env.pool.run_reaper_cycle().await;
    }

    pub async fn shutdown_all(&self) {
        self.inner.env.pool.shutdown_all().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipelines::asr::encode_mono_pcm16_wav;
    use acpm_pal::mock::MockTelemetry;
    use std::path::Path;
    use uuid::Uuid;

    fn write_mock_worker_script(dir: &Path) -> PathBuf {
        let script = dir.join("mock_worker.py");
        let code = r#"#!/usr/bin/env python3
import json, os, signal, socket, sys, threading

args = sys.argv[1:]
def arg_val(flag, default=""):
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

ipc_path = arg_val("--ipc-path")
stop_event = threading.Event()

def emit(obj):
    sys.stdout.write("ACPM_FRAME\t" + json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({"type": "state", "state": "STARTING", "ts_ms": 1})
emit({"type": "state", "state": "LOADING", "ts_ms": 2})

if os.path.exists(ipc_path):
    os.remove(ipc_path)
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(ipc_path)
srv.listen(8)
srv.settimeout(0.2)

emit({"type": "state", "state": "WARM", "ts_ms": 3, "model_load_ms": 12.5, "memory": {"unified_mb": 2048}})

def stdin_loop():
    for line in sys.stdin:
        if "shutdown" in line:
            stop_event.set()
            break
    stop_event.set()

signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
threading.Thread(target=stdin_loop, daemon=True).start()

while not stop_event.is_set():
    try:
        conn, _ = srv.accept()
        conn.close()
    except socket.timeout:
        pass
    except OSError:
        break

emit({"type": "state", "state": "UNLOADING", "ts_ms": 4})
srv.close()
if os.path.exists(ipc_path):
    os.remove(ipc_path)
sys.exit(0)
"#;
        std::fs::write(&script, code).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        script
    }

    fn setup_fake_model(dir: &Path, name: &str, quant_bits: Option<u64>) -> PathBuf {
        let mdir = dir.join(name);
        std::fs::create_dir_all(&mdir).unwrap();
        let cfg = match quant_bits {
            Some(bits) => format!(r#"{{"quantization":{{"bits":{bits}}}}}"#),
            None => r#"{"torch_dtype":"bfloat16"}"#.to_string(),
        };
        std::fs::write(mdir.join("config.json"), cfg).unwrap();
        std::fs::write(mdir.join("model.safetensors"), b"stub").unwrap();
        mdir
    }

    #[tokio::test]
    async fn idle_ttl_and_budget_eviction_manage_mock_workers() {
        let tmp = std::env::temp_dir().join(format!("acpmd-sup-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let mock_bin = write_mock_worker_script(&tmp);
        let llm_dir = setup_fake_model(&tmp, "llm-8bit", Some(8));
        let tts_dir = setup_fake_model(&tmp, "tts-bf16", None);

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "yanmo-correct-4b-cot".to_string(),
            ModelOverrideConfig {
                path: llm_dir,
                quant: Some("8bit".to_string()),
                idle_timeout_sec: Some(1),
                pin_policy: None,
                ..Default::default()
            },
        );
        overrides.insert(
            "qwen3-tts-1.7b".to_string(),
            ModelOverrideConfig {
                path: tts_dir,
                quant: Some("bf16".to_string()),
                idle_timeout_sec: Some(10),
                pin_policy: None,
                ..Default::default()
            },
        );

        let mut rt_overrides = BTreeMap::new();
        rt_overrides.insert("mlx-swift".to_string(), mock_bin);

        let registry = ModelRegistry::embedded_default().unwrap();
        let profile = MockTelemetry::mac_16gb().host_profile().unwrap();
        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));

        let supervisor = RuntimeSupervisor::new(
            registry,
            profile,
            paths,
            Arc::new(MockTelemetry::mac_16gb()),
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: rt_overrides,
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: None,
                model_overrides: overrides,
                budget_tier: BudgetTier::Balanced,
                budget_override_mb: Some(13000),
                download_proxy: None,
                default_idle_timeout_override: None,
                queue_timeout: Duration::from_secs(10),
                startup_timeout: Duration::from_secs(10),
            },
        );

        let ctx = RequestContext {
            request_id: "r1".to_string(),
            caller: "test".to_string(),
            priority: Priority::Interactive,
        };

        let llm_status = supervisor
            .load_model("yanmo-correct-4b-cot", None, &ctx)
            .await
            .unwrap();
        assert_eq!(llm_status.state, WorkerState::Warm);

        let tts_status = supervisor
            .load_model("qwen3-tts-1.7b", None, &ctx)
            .await
            .unwrap();
        assert_eq!(tts_status.state, WorkerState::Warm);

        let statuses = supervisor.list_models_status();
        let llm_after = statuses
            .iter()
            .find(|m| m.id == "yanmo-correct-4b-cot")
            .unwrap();
        assert_eq!(llm_after.state, WorkerState::Stopped);

        supervisor.unload_all(true).await;
        supervisor
            .load_model("yanmo-correct-4b-cot", None, &ctx)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(1200)).await;
        supervisor.run_reaper_cycle().await;
        let llm_reaped = supervisor
            .list_models_status()
            .into_iter()
            .find(|m| m.id == "yanmo-correct-4b-cot")
            .unwrap();
        assert_eq!(llm_reaped.state, WorkerState::Stopped);

        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    fn write_vad_asr_mock_worker(dir: &Path, log_file: &Path) -> PathBuf {
        let script = dir.join("vad_asr_mock.py");
        let code = format!(
            r#"#!/usr/bin/env python3
import json, os, signal, socket, sys, threading

args = sys.argv[1:]
def arg_val(flag, default=""):
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

mode = arg_val("--mode", "speech")
ipc_path = arg_val("--ipc-path")
log_path = {log_path:?}
stop_event = threading.Event()
asr_idx = [0]

def emit(obj):
    sys.stdout.write("ACPM_FRAME\t" + json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({{"type": "state", "state": "STARTING", "ts_ms": 1}})
emit({{"type": "state", "state": "LOADING", "ts_ms": 2}})
if os.path.exists(ipc_path):
    os.remove(ipc_path)
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(ipc_path)
srv.listen(8)
srv.settimeout(0.1)
mem = {{"system_ram_mb": 140}} if mode == "speech" else {{"unified_mb": 2048}}
emit({{"type": "state", "state": "WARM", "ts_ms": 3, "model_load_ms": 4.0, "memory": mem}})

def handle_conn(conn):
    try:
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return
            buf += chunk
        head, rest = buf.split(b"\r\n\r\n", 1)
        lines = head.decode("utf-8", errors="replace").split("\r\n")
        path = lines[0].split(" ")[1]
        clen = 0
        for l in lines[1:]:
            if l.lower().startswith("content-length:"):
                clen = int(l.split(":", 1)[1].strip())
        while len(rest) < clen:
            chunk = conn.recv(4096)
            if not chunk:
                break
            rest += chunk
        payload = json.loads(rest[:clen].decode("utf-8"))

        if path == "/infer/vad":
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({{"op": "vad", "file": payload["file_path"]}}) + "\n")
            resp = json.dumps({{
                "segments": [
                    {{"start_ms": 1000, "end_ms": 15000}},
                    {{"start_ms": 18000, "end_ms": 33000}}
                ],
                "duration_ms": 34000,
                "x_acpm_timing": {{"queue_ms": 0.0, "decode_ms": 15.0}}
            }}).encode("utf-8")
        elif path == "/infer/asr":
            asr_idx[0] += 1
            n = asr_idx[0]
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({{"op": "asr", "file": payload["file_path"]}}) + "\n")
            resp = json.dumps({{
                "text": f"chunk-{{n}}",
                "language": "zh",
                "duration_ms": 14000,
                "segments": [{{"start_ms": 0, "end_ms": 5000, "text": f"chunk-{{n}}"}}],
                "x_acpm_timing": {{"queue_ms": 0.0, "decode_ms": 20.0}}
            }}).encode("utf-8")
        elif path == "/shutdown":
            resp = b'{{"status":"shutting_down"}}'
            stop_event.set()
        else:
            resp = b'{{"status":"ok"}}'

        http = (
            f"HTTP/1.1 200 OK\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {{len(resp)}}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + resp
        conn.sendall(http)
    finally:
        conn.close()

def stdin_loop():
    for line in sys.stdin:
        if "shutdown" in line:
            stop_event.set()
            break
    stop_event.set()

signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
threading.Thread(target=stdin_loop, daemon=True).start()
while not stop_event.is_set():
    try:
        conn, _ = srv.accept()
        threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()
    except socket.timeout:
        pass
    except OSError:
        break
srv.close()
if os.path.exists(ipc_path):
    os.remove(ipc_path)
sys.exit(0)
"#,
            log_path = log_file.to_string_lossy()
        );
        std::fs::write(&script, code).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        script
    }

    #[tokio::test]
    async fn long_audio_transcribe_uses_vad_chunking() {
        let tmp = std::env::temp_dir().join(format!("acpm-vad-chunk-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let log_file = tmp.join("calls.jsonl");
        let mock_bin = write_vad_asr_mock_worker(&tmp, &log_file);

        let vad_dir = tmp.join("vad-pyannote");
        std::fs::create_dir_all(&vad_dir).unwrap();
        std::fs::write(vad_dir.join("segmentation.onnx"), b"onnx-stub").unwrap();
        let asr_dir = setup_fake_model(&tmp, "asr-8bit", Some(8));

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "speech-vad-pyannote".to_string(),
            ModelOverrideConfig {
                path: vad_dir,
                quant: None,
                idle_timeout_sec: Some(60),
                pin_policy: None,
                ..Default::default()
            },
        );
        overrides.insert(
            "qwen3-asr-1.7b".to_string(),
            ModelOverrideConfig {
                path: asr_dir,
                quant: Some("8bit".to_string()),
                idle_timeout_sec: Some(60),
                pin_policy: None,
                ..Default::default()
            },
        );

        let mut rt_overrides = BTreeMap::new();
        rt_overrides.insert("mlx-swift".to_string(), mock_bin.clone());
        rt_overrides.insert("onnx-cpu".to_string(), mock_bin);

        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let supervisor = RuntimeSupervisor::new(
            ModelRegistry::embedded_default().unwrap(),
            MockTelemetry::mac_16gb().host_profile().unwrap(),
            paths,
            Arc::new(MockTelemetry::mac_16gb()),
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: rt_overrides,
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: None,
                model_overrides: overrides,
                budget_tier: BudgetTier::Balanced,
                budget_override_mb: Some(12000),
                download_proxy: None,
                default_idle_timeout_override: None,
                queue_timeout: Duration::from_secs(10),
                startup_timeout: Duration::from_secs(10),
            },
        );

        let long_wav = tmp.join("long.wav");
        let wav_bytes = encode_mono_pcm16_wav(16_000, &vec![0i16; 16_000 * 34]);
        std::fs::write(&long_wav, wav_bytes).unwrap();

        let resp = supervisor
            .transcribe(
                TranscriptionRequest {
                    model: "qwen3-asr-1.7b".to_string(),
                    file_path: long_wav.to_string_lossy().into_owned(),
                    language: Some("zh".to_string()),
                    vad_filter: true,
                    timestamps: true,
                    prompt: None,
                },
                RequestContext {
                    request_id: "long-asr-1".to_string(),
                    caller: "test".to_string(),
                    priority: Priority::Interactive,
                },
            )
            .await
            .unwrap();

        assert_eq!(resp.text, "chunk-1 chunk-2");
        assert_eq!(resp.duration_ms, 34_000);
        assert_eq!(resp.segments.len(), 2);
        assert_eq!(resp.segments[0].start_ms, 1000);
        assert_eq!(resp.segments[0].end_ms, 6000);
        assert_eq!(resp.segments[1].start_ms, 18000);
        assert_eq!(resp.segments[1].end_ms, 23000);

        let calls: Vec<String> = std::fs::read_to_string(&log_file)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter_map(|v| v.get("op").and_then(|s| s.as_str()).map(ToOwned::to_owned))
            .collect();
        assert_eq!(calls, vec!["vad", "asr", "asr"]);

        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn updates_system_and_model_config_and_persists_to_disk() {
        let tmp = std::env::temp_dir().join(format!("acpm-cfg-live-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let supervisor = RuntimeSupervisor::new(
            ModelRegistry::embedded_default().unwrap(),
            MockTelemetry::mac_16gb().host_profile().unwrap(),
            paths.clone(),
            Arc::new(MockTelemetry::mac_16gb()),
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: BTreeMap::new(),
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: None,
                model_overrides: BTreeMap::new(),
                budget_tier: BudgetTier::Balanced,
                budget_override_mb: None,
                download_proxy: None,
                default_idle_timeout_override: None,
                queue_timeout: Duration::from_secs(5),
                startup_timeout: Duration::from_secs(5),
            },
        );

        let updated_sys = supervisor
            .update_system_config(
                UpdateSystemConfigRequest {
                    budget_tier: Some(BudgetTier::Eco),
                    ..Default::default()
                },
                "http://127.0.0.1:18790".to_string(),
                Some("acpm.local".to_string()),
                Some("http://acpm.local:18790".to_string()),
            )
            .unwrap();
        assert_eq!(updated_sys.budget_tier, BudgetTier::Eco);
        assert_eq!(supervisor.system_status().budget, updated_sys.effective_budget);

        let ctx = RequestContext {
            request_id: "cfg-1".to_string(),
            caller: "test".to_string(),
            priority: Priority::Normal,
        };
        let model_info = supervisor
            .update_model_config(
                "yanmo-correct-4b-cot",
                UpdateModelConfigRequest {
                    pin_policy: Some(PinPolicy::Pinned),
                    idle_timeout_sec: Some(2400),
                    quant: Some("4bit".to_string()),
                    path: None,
                    ..Default::default()
                },
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(model_info.pin_policy, PinPolicy::Pinned);
        assert_eq!(model_info.idle_timeout_sec, 2400);
        assert!(model_info.available_quants.contains(&"4bit".to_string()));

        let reloaded = DaemonFileConfig::load_if_exists(&paths.config_json).unwrap();
        assert_eq!(reloaded.budget_tier, Some(BudgetTier::Eco));
        let ov = reloaded.model_overrides.get("yanmo-correct-4b-cot").unwrap();
        assert_eq!(ov.pin_policy, Some(PinPolicy::Pinned));
        assert_eq!(ov.idle_timeout_sec, Some(2400));
        assert_eq!(ov.quant.as_deref(), Some("4bit"));

        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn segment_video_runs_sam2_worker_protocol_end_to_end_and_reuses_warm_worker() {
        let tmp = std::env::temp_dir().join(format!("acpm-sam2-sup-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let worker_script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../workers/python-sam2/acpm_worker_sam2.py")
            .canonicalize()
            .unwrap();
        let wrapper_script = tmp.join("mock_sam2_wrapper.py");
        std::fs::write(
            &wrapper_script,
            format!(
                "import runpy, sys\nsys.argv = [{:?}, *sys.argv[1:], '--mock-inference']\nrunpy.run_path({:?}, run_name='__main__')\n",
                worker_script.display().to_string(),
                worker_script.display().to_string(),
            ),
        )
        .unwrap();

        let sam2_dir = tmp.join("sam2_weights");
        std::fs::create_dir_all(&sam2_dir).unwrap();
        std::fs::write(sam2_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(sam2_dir.join("video_preprocessor_config.json"), b"{}").unwrap();
        std::fs::write(sam2_dir.join("model.safetensors"), b"stub").unwrap();

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "video-seg-sam2.1-large".to_string(),
            ModelOverrideConfig {
                path: sam2_dir,
                quant: None,
                idle_timeout_sec: Some(60),
                pin_policy: None,
                ..Default::default()
            },
        );

        let python_bin = ["python3", "/usr/bin/python3", "/opt/homebrew/bin/python3"]
            .iter()
            .find_map(|cand| {
                let p = PathBuf::from(cand);
                if p.is_file() {
                    Some(p)
                } else {
                    std::env::var_os("PATH").and_then(|path_env| {
                        std::env::split_paths(&path_env)
                            .map(|d| d.join(cand))
                            .find(|c| c.is_file())
                    })
                }
            })
            .expect("python3 must exist for sam2 supervisor test");

        let mut rt_overrides = BTreeMap::new();
        rt_overrides.insert("python-torch".to_string(), python_bin);

        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let supervisor = RuntimeSupervisor::new(
            ModelRegistry::embedded_default().unwrap(),
            MockTelemetry::mac_36gb().host_profile().unwrap(),
            paths,
            Arc::new(MockTelemetry::mac_36gb()),
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: rt_overrides,
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: Some(wrapper_script),
                model_overrides: overrides,
                budget_tier: BudgetTier::Balanced,
                budget_override_mb: Some(12000),
                download_proxy: None,
                default_idle_timeout_override: None,
                queue_timeout: Duration::from_secs(10),
                startup_timeout: Duration::from_secs(10),
            },
        );

        let dummy_video = tmp.join("clip.mp4");
        std::fs::write(&dummy_video, b"stub").unwrap();
        let out_npz_1 = tmp.join("out_mask_1.npz");
        let out_npz_2 = tmp.join("out_mask_2.npz");

        let resp = supervisor
            .segment_video(
                VideoSegmentRequest {
                    model: "video-seg-sam2.1-large".to_string(),
                    file_path: dummy_video.to_string_lossy().into_owned(),
                    crop: Some("640:360:0:0".to_string()),
                    fps: Some(25.0),
                    mask_scale: 0.5,
                    jobs: vec![
                        acpm_protocol::VideoSegmentJobInput {
                            id: Some("j1".to_string()),
                            start_sec: 0.0,
                            end_sec: 0.4,
                            prompt_sec: None,
                            box_coords: Some([0.1, 0.2, 0.5, 0.6]),
                            positive_points: vec![],
                            negative_points: vec![],
                            output_path: Some(out_npz_1.to_string_lossy().into_owned()),
                            skip_existing: true,
                            return_npz_base64: false,
                        },
                        acpm_protocol::VideoSegmentJobInput {
                            id: Some("j2".to_string()),
                            start_sec: 0.5,
                            end_sec: 0.9,
                            prompt_sec: None,
                            box_coords: Some([0.2, 0.2, 0.6, 0.7]),
                            positive_points: vec![],
                            negative_points: vec![],
                            output_path: Some(out_npz_2.to_string_lossy().into_owned()),
                            skip_existing: true,
                            return_npz_base64: false,
                        },
                    ],
                },
                RequestContext {
                    request_id: "seg-test-1".to_string(),
                    caller: "test".to_string(),
                    priority: Priority::Batch,
                },
            )
            .await
            .unwrap();

        assert_eq!(resp.device, "mock");
        assert_eq!(resp.mask_width, 320);
        assert_eq!(resp.mask_height, 180);
        assert_eq!(resp.jobs.len(), 2);
        assert_eq!(resp.jobs[0].frame_count, 10);
        assert_eq!(resp.jobs[1].frame_count, 10);
        assert!(resp.jobs[0].cover_mean > 0.1);
        assert!(out_npz_1.is_file());
        assert!(out_npz_2.is_file());

        // Worker remains warm after multi-job batch completes.
        let sam2_status = supervisor
            .list_models_status()
            .into_iter()
            .find(|m| m.id == "video-seg-sam2.1-large")
            .unwrap();
        assert_eq!(sam2_status.state, WorkerState::Warm);
        assert_eq!(sam2_status.runtime_id.as_deref(), Some("python-torch"));

        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    struct DynamicPressureTelemetry {
        profile: HostProfile,
        pressure: Arc<Mutex<acpm_protocol::MemoryPressure>>,
    }

    impl SystemTelemetry for DynamicPressureTelemetry {
        fn host_profile(&self) -> Result<HostProfile, acpm_pal::PalError> {
            Ok(self.profile.clone())
        }

        fn process_memory(&self, _pid: u32) -> Result<ResourceVector, acpm_pal::PalError> {
            Ok(ResourceVector::default())
        }

        fn memory_pressure(&self) -> acpm_protocol::MemoryPressure {
            *self.pressure.lock().unwrap()
        }

        fn thermal_state(&self) -> acpm_protocol::ThermalState {
            acpm_protocol::ThermalState::Nominal
        }
    }

    fn write_asr_stream_reaper_mock_worker(dir: &Path, stdin_log: &Path) -> PathBuf {
        let script = dir.join("asr_stream_mock.py");
        let code = format!(
            r#"#!/usr/bin/env python3
import json, os, signal, socket, sys, threading

args = sys.argv[1:]
def arg_val(flag, default=""):
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

ipc_path = arg_val("--ipc-path")
stdin_log = {stdin_log:?}
stop_event = threading.Event()

def emit(obj):
    sys.stdout.write("ACPM_FRAME\t" + json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({{"type": "state", "state": "STARTING", "ts_ms": 1}})
emit({{"type": "state", "state": "LOADING", "ts_ms": 2}})
if os.path.exists(ipc_path):
    os.remove(ipc_path)
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(ipc_path)
srv.listen(8)
srv.settimeout(0.1)
emit({{"type": "state", "state": "WARM", "ts_ms": 3, "model_load_ms": 4.0, "memory": {{"unified_mb": 2048}}}})

def handle_conn(conn):
    try:
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return
            buf += chunk
        head, _ = buf.split(b"\r\n\r\n", 1)
        path = head.decode("utf-8", errors="replace").split("\r\n")[0].split(" ")[1]
        if path == "/infer/asr/stream/start":
            resp = json.dumps({{"session_id": "sess-keep", "model": "qwen3-asr-1.7b", "sample_rate": 16000}}).encode("utf-8")
        elif path == "/infer/asr/stream/close":
            resp = json.dumps({{"session_id": "sess-keep", "status": "closed"}}).encode("utf-8")
        elif path == "/shutdown":
            resp = b'{{"status":"shutting_down"}}'
            stop_event.set()
        else:
            resp = b'{{"status":"ok"}}'
        http = (
            f"HTTP/1.1 200 OK\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {{len(resp)}}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + resp
        conn.sendall(http)
    finally:
        conn.close()

def stdin_loop():
    for line in sys.stdin:
        with open(stdin_log, "a", encoding="utf-8") as f:
            f.write(line)
        if "shutdown" in line:
            stop_event.set()
            break
    stop_event.set()

signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
threading.Thread(target=stdin_loop, daemon=True).start()
while not stop_event.is_set():
    try:
        conn, _ = srv.accept()
        threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()
    except socket.timeout:
        pass
    except OSError:
        break
srv.close()
if os.path.exists(ipc_path):
    os.remove(ipc_path)
sys.exit(0)
"#,
            stdin_log = stdin_log.to_string_lossy()
        );
        std::fs::write(&script, code).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        script
    }

    #[tokio::test]
    async fn active_asr_stream_blocks_reaper_and_trim_and_toctou_rechecks() {
        let tmp = std::env::temp_dir().join(format!("acpmd-stream-reap-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let stdin_log = tmp.join("stdin.log");
        let mock_bin = write_asr_stream_reaper_mock_worker(&tmp, &stdin_log);
        let asr_dir = setup_fake_model(&tmp, "asr-8bit", Some(8));
        let llm_dir = setup_fake_model(&tmp, "llm-8bit", Some(8));

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "qwen3-asr-1.7b".to_string(),
            ModelOverrideConfig {
                path: asr_dir,
                quant: Some("8bit".to_string()),
                idle_timeout_sec: Some(1),
                pin_policy: None,
                ..Default::default()
            },
        );
        overrides.insert(
            "yanmo-correct-4b-cot".to_string(),
            ModelOverrideConfig {
                path: llm_dir,
                quant: Some("8bit".to_string()),
                idle_timeout_sec: Some(1),
                pin_policy: None,
                ..Default::default()
            },
        );

        let mut rt_overrides = BTreeMap::new();
        rt_overrides.insert("mlx-swift".to_string(), mock_bin);

        let pressure = Arc::new(Mutex::new(acpm_protocol::MemoryPressure::Normal));
        let telemetry = Arc::new(DynamicPressureTelemetry {
            profile: MockTelemetry::mac_16gb().profile,
            pressure: Arc::clone(&pressure),
        });
        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let supervisor = RuntimeSupervisor::new(
            ModelRegistry::embedded_default().unwrap(),
            MockTelemetry::mac_16gb().host_profile().unwrap(),
            paths,
            telemetry,
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: rt_overrides,
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: None,
                model_overrides: overrides,
                budget_tier: BudgetTier::Balanced,
                budget_override_mb: Some(16000),
                download_proxy: None,
                default_idle_timeout_override: None,
                queue_timeout: Duration::from_secs(10),
                startup_timeout: Duration::from_secs(10),
            },
        );

        let ctx = RequestContext {
            request_id: "stream-reap-1".to_string(),
            caller: "yanmo-ime".to_string(),
            priority: Priority::Interactive,
        };

        let started = supervisor
            .start_asr_stream(
                AsrStreamStartRequest {
                    model: "qwen3-asr-1.7b".to_string(),
                    language: Some("auto".to_string()),
                    prompt: None,
                },
                ctx.clone(),
            )
            .await
            .unwrap();
        assert_eq!(started.session_id, "sess-keep");

        // Past idle_timeout_sec (1s) and under Warn & Critical pressure, active stream protects worker.
        tokio::time::sleep(Duration::from_millis(1150)).await;
        *pressure.lock().unwrap() = acpm_protocol::MemoryPressure::Warn;
        supervisor.run_reaper_cycle().await;
        *pressure.lock().unwrap() = acpm_protocol::MemoryPressure::Critical;
        supervisor.run_reaper_cycle().await;

        let mid_model = supervisor
            .list_models_status()
            .into_iter()
            .find(|m| m.id == "qwen3-asr-1.7b")
            .unwrap();
        assert_eq!(mid_model.state, WorkerState::Warm);
        assert_eq!(mid_model.idle_remaining_sec, None);
        let stdin_contents = std::fs::read_to_string(&stdin_log).unwrap_or_default();
        assert!(!stdin_contents.contains("trim_cache"));

        // TOCTOU check: load LLM, mark it stale, then refresh last_active_at_ms right before reap check.
        *pressure.lock().unwrap() = acpm_protocol::MemoryPressure::Normal;
        supervisor
            .load_model("yanmo-correct-4b-cot", None, &ctx)
            .await
            .unwrap();
        let now_ms = chrono::Utc::now().timestamp_millis();
        supervisor
            .inner
            .env
            .pool
            .set_last_active_ms_for_test("yanmo-correct-4b-cot", now_ms - 10_000);
        supervisor
            .inner
            .env
            .pool
            .set_last_active_ms_for_test("yanmo-correct-4b-cot", chrono::Utc::now().timestamp_millis());
        assert!(!supervisor
            .inner
            .env
            .pool
            .reap_idle_if_eligible_for_test("yanmo-correct-4b-cot")
            .await);

        // Once stream is closed and idle_timeout elapses, ASR worker is reaped normally.
        supervisor
            .close_asr_stream(
                AsrStreamCloseRequest {
                    model: "qwen3-asr-1.7b".to_string(),
                    session_id: "sess-keep".to_string(),
                },
                ctx,
            )
            .await
            .unwrap();
        let closed_model = supervisor
            .list_models_status()
            .into_iter()
            .find(|m| m.id == "qwen3-asr-1.7b")
            .unwrap();
        assert_eq!(closed_model.state, WorkerState::Warm);
        assert!(closed_model.idle_remaining_sec.is_some());
        supervisor
            .inner
            .env
            .pool
            .set_last_active_ms_for_test("qwen3-asr-1.7b", chrono::Utc::now().timestamp_millis() - 5_000);
        supervisor.run_reaper_cycle().await;
        let final_state = supervisor
            .list_models_status()
            .into_iter()
            .find(|m| m.id == "qwen3-asr-1.7b")
            .unwrap()
            .state;
        assert_eq!(final_state, WorkerState::Stopped);

        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn validates_and_persists_download_proxy_in_system_config() {
        for valid in [
            "http://127.0.0.1:7897",
            "https://proxy.example.com:8443",
            "socks5://127.0.0.1:7897",
            "socks5h://127.0.0.1:1080",
        ] {
            assert!(
                RuntimeSupervisor::validate_download_proxy_url(valid).is_ok(),
                "expected valid proxy: {valid}"
            );
        }
        for invalid in ["", "   ", "ftp://127.0.0.1:21", "HTTP://127.0.0.1:7897", "127.0.0.1:7897"] {
            assert!(
                RuntimeSupervisor::validate_download_proxy_url(invalid).is_err(),
                "expected invalid proxy: {invalid}"
            );
        }

        let tmp = std::env::temp_dir().join(format!("acpm-sup-proxy-{}", Uuid::new_v4()));
        let paths = RuntimePaths::from_data_dir(&tmp);
        std::fs::create_dir_all(&paths.data_dir).unwrap();
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let supervisor = RuntimeSupervisor::new(
            ModelRegistry::embedded_default().unwrap(),
            MockTelemetry::mac_16gb().host_profile().unwrap(),
            paths.clone(),
            Arc::new(MockTelemetry::mac_16gb()),
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: BTreeMap::new(),
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: None,
                model_overrides: BTreeMap::new(),
                budget_tier: BudgetTier::Balanced,
                budget_override_mb: None,
                download_proxy: None,
                default_idle_timeout_override: None,
                queue_timeout: Duration::from_secs(5),
                startup_timeout: Duration::from_secs(5),
            },
        );

        let err = supervisor
            .update_system_config(
                UpdateSystemConfigRequest {
                    download_proxy: Some("ftp://127.0.0.1:21".to_string()),
                    ..Default::default()
                },
                "http://127.0.0.1:18790".to_string(),
                None,
                None,
            )
            .unwrap_err();
        assert!(err.contains("Invalid download proxy"));
        assert_eq!(supervisor.download_proxy(), None);

        let set_res = supervisor
            .update_system_config(
                UpdateSystemConfigRequest {
                    download_proxy: Some("  socks5://127.0.0.1:7897  ".to_string()),
                    ..Default::default()
                },
                "http://127.0.0.1:18790".to_string(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(set_res.download_proxy.as_deref(), Some("socks5://127.0.0.1:7897"));
        let disk_cfg = DaemonFileConfig::load_if_exists(&paths.config_json).unwrap();
        assert_eq!(disk_cfg.download_proxy.as_deref(), Some("socks5://127.0.0.1:7897"));

        let clr_res = supervisor
            .update_system_config(
                UpdateSystemConfigRequest {
                    clear_download_proxy: true,
                    ..Default::default()
                },
                "http://127.0.0.1:18790".to_string(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(clr_res.download_proxy, None);
        let disk_cfg2 = DaemonFileConfig::load_if_exists(&paths.config_json).unwrap();
        assert_eq!(disk_cfg2.download_proxy, None);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn updating_mtp_config_drains_stale_worker_and_relaunches_with_new_args() {
        let tmp = std::env::temp_dir().join(format!("acpm-sup-mtp-reload-{}", Uuid::new_v4()));
        let llm_dir = tmp.join("llm-v17");
        let mtp_dir = tmp.join("mtp-v17");
        std::fs::create_dir_all(&llm_dir).unwrap();
        std::fs::create_dir_all(&mtp_dir).unwrap();
        std::fs::write(llm_dir.join("config.json"), r#"{"quantization":{"bits":8}}"#).unwrap();
        std::fs::write(llm_dir.join("model.safetensors"), b"llm").unwrap();
        std::fs::write(mtp_dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        std::fs::write(mtp_dir.join("model.safetensors"), b"mtp").unwrap();

        let args_log = tmp.join("worker_args.log");
        let mock_bin = tmp.join("mock_worker_args.py");
        let code = format!(
            r#"#!/usr/bin/env python3
import json, os, signal, socket, sys, threading

args = sys.argv[1:]
with open({args_log:?}, "a") as f:
    f.write(" ".join(args) + "\n")

def arg_val(flag, default=""):
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

ipc_path = arg_val("--ipc-path")
stop_event = threading.Event()

def emit(obj):
    sys.stdout.write("ACPM_FRAME\t" + json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({{"type": "state", "state": "STARTING", "ts_ms": 1}})
emit({{"type": "state", "state": "LOADING", "ts_ms": 2}})
if os.path.exists(ipc_path):
    os.remove(ipc_path)
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(ipc_path)
srv.listen(8)
srv.settimeout(0.2)
emit({{"type": "state", "state": "WARM", "ts_ms": 3, "model_load_ms": 5.0, "memory": {{"unified_mb": 2048}}}})

def stdin_loop():
    for line in sys.stdin:
        if "shutdown" in line:
            stop_event.set()
            break
    stop_event.set()

signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
threading.Thread(target=stdin_loop, daemon=True).start()

while not stop_event.is_set():
    try:
        conn, _ = srv.accept()
        conn.close()
    except socket.timeout:
        pass
    except OSError:
        break

emit({{"type": "state", "state": "UNLOADING", "ts_ms": 4}})
"#,
            args_log = args_log.display().to_string()
        );
        std::fs::write(&mock_bin, code).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&mock_bin, std::fs::Permissions::from_mode(0o755));
        }

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "yanmo-correct-4b-cot".to_string(),
            ModelOverrideConfig {
                path: llm_dir,
                mtp_path: Some(mtp_dir.clone()),
                mtp_enabled: Some(true),
                quant: Some("8bit".to_string()),
                ..Default::default()
            },
        );
        let mut rt_overrides = BTreeMap::new();
        rt_overrides.insert("mlx-swift".to_string(), mock_bin);

        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let supervisor = RuntimeSupervisor::new(
            ModelRegistry::embedded_default().unwrap(),
            MockTelemetry::mac_16gb().host_profile().unwrap(),
            paths,
            Arc::new(MockTelemetry::mac_16gb()),
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: rt_overrides,
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: None,
                model_overrides: overrides,
                budget_tier: BudgetTier::Balanced,
                budget_override_mb: Some(13000),
                download_proxy: None,
                default_idle_timeout_override: None,
                queue_timeout: Duration::from_secs(10),
                startup_timeout: Duration::from_secs(10),
            },
        );

        let ctx = RequestContext {
            request_id: "mtp-reload-1".to_string(),
            caller: "test".to_string(),
            priority: Priority::Interactive,
        };

        let s1 = supervisor.load_model("yanmo-correct-4b-cot", None, &ctx).await.unwrap();
        assert!(s1.mtp_enabled);
        assert_eq!(s1.mtp_path.as_deref(), Some(mtp_dir.to_string_lossy().as_ref()));

        // Toggle mtp_enabled=false -> old warm worker must drain & unload immediately.
        let s2 = supervisor
            .update_model_config(
                "yanmo-correct-4b-cot",
                UpdateModelConfigRequest {
                    mtp_enabled: Some(false),
                    ..Default::default()
                },
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(s2.state, WorkerState::Stopped);
        assert!(!s2.mtp_enabled);

        let s3 = supervisor.load_model("yanmo-correct-4b-cot", None, &ctx).await.unwrap();
        assert!(!s3.mtp_enabled);

        // Toggle mtp_enabled=true -> reloads again with --mtp-dir.
        let s4 = supervisor
            .update_model_config(
                "yanmo-correct-4b-cot",
                UpdateModelConfigRequest {
                    mtp_enabled: Some(true),
                    ..Default::default()
                },
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(s4.state, WorkerState::Stopped);

        let s5 = supervisor.load_model("yanmo-correct-4b-cot", None, &ctx).await.unwrap();
        assert!(s5.mtp_enabled);

        let lines: Vec<String> = std::fs::read_to_string(&args_log)
            .unwrap()
            .lines()
            .map(ToString::to_string)
            .collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("--mtp-dir"));
        assert!(!lines[1].contains("--mtp-dir"));
        assert!(lines[2].contains("--mtp-dir"));

        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    struct DynamicMemoryTelemetry {
        profile: HostProfile,
        reported_mb: Arc<Mutex<u64>>,
    }

    impl SystemTelemetry for DynamicMemoryTelemetry {
        fn host_profile(&self) -> Result<HostProfile, acpm_pal::PalError> {
            Ok(self.profile.clone())
        }

        fn process_memory(&self, _pid: u32) -> Result<ResourceVector, acpm_pal::PalError> {
            Ok(ResourceVector::unified(*self.reported_mb.lock().unwrap()))
        }

        fn memory_pressure(&self) -> acpm_protocol::MemoryPressure {
            acpm_protocol::MemoryPressure::Normal
        }

        fn thermal_state(&self) -> acpm_protocol::ThermalState {
            acpm_protocol::ThermalState::Nominal
        }
    }

    #[tokio::test]
    async fn reaper_sends_trim_cache_with_cooldown_on_idle_memory_drift() {
        let tmp = std::env::temp_dir().join(format!("acpm-drift-trim-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let llm_dir = tmp.join("llm-4b");
        std::fs::create_dir_all(&llm_dir).unwrap();
        std::fs::write(llm_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(llm_dir.join("model.safetensors"), b"stub").unwrap();

        let stdin_log = tmp.join("stdin.log");
        let mock_bin = write_asr_stream_reaper_mock_worker(&tmp, &stdin_log);

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "yanmo-correct-4b-cot".to_string(),
            ModelOverrideConfig {
                path: llm_dir,
                quant: Some("8bit".to_string()),
                ..Default::default()
            },
        );
        let mut rt_overrides = BTreeMap::new();
        rt_overrides.insert("mlx-swift".to_string(), mock_bin);

        let reported_mb = Arc::new(Mutex::new(2048));
        let telemetry: Arc<dyn SystemTelemetry> = Arc::new(DynamicMemoryTelemetry {
            profile: MockTelemetry::mac_16gb().host_profile().unwrap(),
            reported_mb: Arc::clone(&reported_mb),
        });
        let paths = RuntimePaths::from_data_dir(&tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let supervisor = RuntimeSupervisor::new(
            ModelRegistry::embedded_default().unwrap(),
            MockTelemetry::mac_16gb().host_profile().unwrap(),
            paths,
            telemetry,
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: rt_overrides,
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: None,
                model_overrides: overrides,
                budget_tier: BudgetTier::Balanced,
                budget_override_mb: Some(16000),
                download_proxy: None,
                default_idle_timeout_override: None,
                queue_timeout: Duration::from_secs(10),
                startup_timeout: Duration::from_secs(10),
            },
        );

        let ctx = RequestContext {
            request_id: "drift-trim-1".to_string(),
            caller: "test".to_string(),
            priority: Priority::Interactive,
        };
        supervisor
            .load_model("yanmo-correct-4b-cot", None, &ctx)
            .await
            .unwrap();

        // Within drift threshold (WARM baseline 2048 + 1024 = 3072) -> no trim_cache.
        supervisor.run_reaper_cycle().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        let initial_stdin = std::fs::read_to_string(&stdin_log).unwrap_or_default();
        assert_eq!(initial_stdin.matches("trim_cache").count(), 0);

        // Exceed baseline threshold -> sends allocator-level trim_cache once, then respects cooldown.
        *reported_mb.lock().unwrap() = 4096;
        supervisor.run_reaper_cycle().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        supervisor.run_reaper_cycle().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        let after_drift = std::fs::read_to_string(&stdin_log).unwrap_or_default();
        assert_eq!(after_drift.matches("trim_cache").count(), 1);
        assert!(after_drift.contains(r#""level":"allocator""#));

        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
