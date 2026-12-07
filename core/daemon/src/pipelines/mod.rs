pub mod asr;
pub mod chat;
pub mod tts;
pub mod video;

use crate::config::ModelOverrideConfig;
use crate::scheduler::{ExecutionLease, ExecutionScheduler};
use crate::weight_store::{resolve_installed_model, ResolveModelError, ResolvedModel};
use crate::worker_client::{post_json, WorkerHttpResponse};
use crate::worker_pool::{RequestContext, WorkerPool};
use acpm_pal::{HostProfile, RuntimePaths};
use acpm_protocol::{ApiError, Capability, ErrorCode, FailureStage};
use acpm_registry::ModelRegistry;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

pub struct PipelineEnv {
    pub registry: RwLock<Arc<ModelRegistry>>,
    pub profile: HostProfile,
    pub paths: RuntimePaths,
    pub pool: Arc<WorkerPool>,
    pub scheduler: Arc<ExecutionScheduler>,
    pub model_overrides: RwLock<BTreeMap<String, ModelOverrideConfig>>,
    pub caller_counts: Mutex<BTreeMap<String, u64>>,
    pub default_idle_timeout_override: Option<u64>,
}

impl PipelineEnv {
    pub fn registry(&self) -> Arc<ModelRegistry> {
        Arc::clone(&self.registry.read().unwrap())
    }

    pub fn replace_registry(&self, next: Arc<ModelRegistry>) {
        *self.registry.write().unwrap() = next;
    }

    pub fn record_caller(&self, caller: &str) {
        let key = if caller.trim().is_empty() {
            "unknown"
        } else {
            caller.trim()
        };
        if let Ok(mut guard) = self.caller_counts.lock() {
            *guard.entry(key.to_string()).or_insert(0) += 1;
        }
    }

    pub fn resolve_model_for_capability(
        &self,
        model_id: &str,
        quant: Option<&str>,
        expected_cap: Capability,
        cap_mismatch_msg: &str,
        ctx: &RequestContext,
        operation: &str,
    ) -> Result<ResolvedModel, ApiError> {
        let resolved = self.resolve_model(model_id, quant, ctx, operation)?;
        if resolved.entry.capability != expected_cap {
            return Err(self.pool.record_failure(
                ctx,
                Some(model_id),
                operation,
                FailureStage::HttpAdmission,
                ErrorCode::InvalidRequest,
                "CAPABILITY_MISMATCH",
                cap_mismatch_msg,
                None,
                0,
                None,
            ));
        }
        Ok(resolved)
    }

    pub fn resolve_model(
        &self,
        model_id: &str,
        quant: Option<&str>,
        ctx: &RequestContext,
        operation: &str,
    ) -> Result<ResolvedModel, ApiError> {
        let overrides = self.model_overrides.read().unwrap().clone();
        let registry = self.registry();
        match resolve_installed_model(
            &registry,
            &self.profile.platform,
            &self.paths.models_dir,
            &overrides,
            model_id,
            quant,
            self.default_idle_timeout_override,
        ) {
            Ok(resolved) => Ok(resolved),
            Err(ResolveModelError::NotFound(id)) => Err(self.pool.record_failure(
                ctx,
                Some(model_id),
                operation,
                FailureStage::ModelPrepare,
                ErrorCode::NotFound,
                "UNKNOWN_MODEL_ID",
                &format!("Model '{id}' is not registered."),
                None,
                0,
                None,
            )),
            Err(ResolveModelError::UnsupportedPlatform { model_id, platform }) => {
                Err(self.pool.record_failure(
                    ctx,
                    Some(&model_id),
                    operation,
                    FailureStage::ModelPrepare,
                    ErrorCode::UnsupportedPlatform,
                    "UNSUPPORTED_PLATFORM",
                    &format!("No compatible variant of '{model_id}' for '{platform}'."),
                    None,
                    0,
                    None,
                ))
            }
            Err(ResolveModelError::NotInstalled {
                model_id,
                variant_id,
                expected_path,
            }) => Err(self.pool.record_failure(
                ctx,
                Some(&model_id),
                operation,
                FailureStage::ModelPrepare,
                ErrorCode::ModelNotInstalled,
                "MISSING_WEIGHT_FILES",
                &format!(
                    "Model '{model_id}' ({variant_id}) is not installed at '{}'.",
                    expected_path.display()
                ),
                None,
                0,
                None,
            )),
        }
    }

    pub async fn discard_failed_worker(&self, model_id: &str) {
        self.pool.stop_and_remove_worker(model_id).await;
    }
}

pub struct WorkerCallMeta {
    pub pid: u32,
    pub queue_ms: f64,
    pub model_load_ms: f64,
}

#[allow(clippy::too_many_arguments)]
pub async fn post_worker_and_release(
    env: &PipelineEnv,
    lease: ExecutionLease,
    worker_path: &str,
    model_id: &str,
    body: &[u8],
    ctx: &RequestContext,
    operation: &str,
    started: Instant,
    client_err_code: ErrorCode,
    http_err_detail: &str,
    allow_404_stream_not_found: bool,
) -> Result<(WorkerHttpResponse, WorkerCallMeta), ApiError> {
    let meta = WorkerCallMeta {
        pid: lease.pid(),
        queue_ms: lease.queue_ms,
        model_load_ms: lease.model_load_ms(),
    };
    let res = post_json(lease.endpoint(), worker_path, lease.token(), &ctx.request_id, body).await;
    drop(lease);

    let resp = match res {
        Ok(r) => r,
        Err(err) => {
            env.discard_failed_worker(model_id).await;
            return Err(env.pool.record_failure(
                ctx,
                Some(model_id),
                operation,
                FailureStage::WorkerIo,
                ErrorCode::WorkerCrashed,
                "WORKER_IPC_FAILED",
                &err,
                None,
                started.elapsed().as_millis() as i64,
                Some(meta.pid),
            ));
        }
    };

    if allow_404_stream_not_found && resp.status == 404 {
        return Err(ApiError::new(
            ErrorCode::NotFound,
            FailureStage::Inference,
            "STREAM_NOT_FOUND",
            "Unknown or expired ASR stream session.",
            &ctx.request_id,
        ));
    }

    if !(200..300).contains(&resp.status) {
        let err_msg = String::from_utf8_lossy(&resp.body).to_string();
        let fatal = resp.status >= 500 && resp.status != 501;
        if fatal {
            env.discard_failed_worker(model_id).await;
        }
        return Err(env.pool.record_failure(
            ctx,
            Some(model_id),
            operation,
            FailureStage::Inference,
            if resp.status == 501 {
                ErrorCode::NotImplemented
            } else if fatal {
                ErrorCode::InferenceFailed
            } else {
                client_err_code
            },
            http_err_detail,
            &err_msg,
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        ));
    }

    Ok((resp, meta))
}
