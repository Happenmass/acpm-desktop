mod batches;
mod config;
mod diagnostics;
mod discovery;
mod downloader;
mod identity;
mod mdns;
mod model_updates;
mod multipart;
mod pipelines;
mod runtimes;
mod scheduler;
mod supervisor;
mod sync_http;
mod sync_state;
mod sync_store;
#[cfg(test)]
mod sync_tests;
mod voice_matcher;
mod voices;
mod weight_store;
mod worker_client;
mod worker_pool;

use acpm_pal::{default_telemetry, HostProfile, RuntimePaths, SystemTelemetry};
use acpm_protocol::{
    AddVoiceClipsRequest, AddVoiceClipsResponse, ApiError, ApiErrorEnvelope,
    AsrStreamChunkRequest, AsrStreamCloseRequest, AsrStreamFinishRequest, AsrStreamResetRequest,
    AsrStreamStartRequest, BudgetTier, ChatCompletionRequest, ChatPrefillRequest,
    CheckModelUpdatesRequest, CreateSpeechBatchRequest, CreateVoiceRequest, DiagnosticFailure,
    ErrorCode, FailureStage, ImportVoiceClipsRequest, ModelDownloadState, ModelScanRequest,
    ModelStatusInfo, Priority, RuntimesListResponse, ShotDetectionRequest, SpeechBatchState,
    SpeechRequest, StartDownloadRequest, TranscriptionRequest, UpdateModelConfigRequest,
    UpdateModelRequest, UpdateRuntimeConfigRequest, UpdateSystemConfigRequest,
    UpdateVoiceClipRequest, UpdateVoiceRequest, VadRequest, VideoSegmentJobInput,
    VideoSegmentRequest, VoiceImportError, VoiceMatchRequest, VoiceProfile,
};
#[cfg(test)]
use acpm_registry::ModelRegistry;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, head, patch, post};
use axum::{Json, Router};
use batches::BatchManager;
use clap::Parser;
use config::{parse_model_path_arg, parse_runtime_path_arg, DaemonFileConfig, ModelOverrideConfig};
use diagnostics::DiagnosticsStore;
use discovery::{DiscoveryGuard, RuntimeDiscovery};
use downloader::DownloadManager;
use futures_util::stream;
use identity::HubIdentity;
use mdns::{build_mdns_instance_name, normalize_mdns_hostname, MdnsAdvertiser, MdnsConfig};
use model_updates::{load_initial_registry, resolve_effective_registry_url, ModelUpdateManager};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use supervisor::{RequestContext, RuntimeSupervisor, SpeechOutput, SupervisorConfig};
use sync_state::{NonceCache, PairingSessionStore};
use sync_store::SyncStore;
use tokio::net::TcpListener;
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::watch;
use tracing::{info, warn};
use uuid::Uuid;
use voices::VoiceStore;

#[derive(Debug, Parser)]
#[command(name = "acpmd", version, about = "Cross-platform acpm-desktop control plane daemon")]
struct Args {
    #[arg(long)]
    data_dir: Option<PathBuf>,

    #[arg(long)]
    host: Option<String>,

    #[arg(long, default_value_t = 18790)]
    port: u16,

    #[arg(long, default_value = "acpm.local")]
    mdns_host: String,

    #[arg(long)]
    mdns_service_name: Option<String>,

    #[arg(long, default_value_t = false)]
    no_mdns: bool,

    #[arg(long, default_value_t = false)]
    no_sync: bool,

    #[arg(long)]
    token: Option<String>,

    #[arg(long)]
    registry: Option<PathBuf>,

    #[arg(long)]
    registry_url: Option<String>,

    #[arg(long, default_value_t = false)]
    no_remote_registry: bool,

    #[arg(long = "model-path")]
    model_paths: Vec<String>,

    #[arg(long = "runtime-path")]
    runtime_paths: Vec<String>,

    #[arg(long)]
    worker_mlx_bin: Option<PathBuf>,

    #[arg(long)]
    worker_speech_bin: Option<PathBuf>,

    #[arg(long)]
    worker_sam2_script: Option<PathBuf>,

    #[arg(long)]
    budget_tier: Option<String>,

    #[arg(long)]
    budget_mb: Option<u64>,

    #[arg(long, default_value_t = 5000)]
    idle_check_interval_ms: u64,

    #[arg(long)]
    default_idle_timeout_sec: Option<u64>,

    #[arg(long, default_value_t = false)]
    headless: bool,
}

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) token: String,
    pub(crate) profile: HostProfile,
    pub(crate) supervisor: RuntimeSupervisor,
    pub(crate) voices: VoiceStore,
    pub(crate) batches: BatchManager,
    pub(crate) downloads: DownloadManager,
    pub(crate) model_updates: ModelUpdateManager,
    pub(crate) http_base_url: String,
    pub(crate) mdns_hostname: Option<String>,
    pub(crate) mdns_base_url: Option<String>,
    pub(crate) active_lan_ip: Arc<RwLock<Option<Ipv4Addr>>>,
    pub(crate) hub_identity: HubIdentity,
    pub(crate) sync_store: SyncStore,
    pub(crate) pairing_sessions: PairingSessionStore,
    pub(crate) nonce_cache: NonceCache,
    pub(crate) sync_enabled: bool,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    platform: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    mdns_hostname: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mdns_base_url: Option<String>,
}

#[derive(Serialize)]
struct ModelsListResponse {
    models: Vec<ModelStatusInfo>,
}

#[derive(Serialize)]
struct FailuresListResponse {
    failures: Vec<DiagnosticFailure>,
}

#[derive(Default, Deserialize)]
struct LoadModelBody {
    #[serde(default)]
    quant: Option<String>,
}

#[derive(Deserialize)]
struct PrewarmBody {
    models: Vec<String>,
}

#[derive(Default, Deserialize)]
struct UnloadAllBody {
    #[serde(default)]
    include_pinned: bool,
}

#[derive(Serialize)]
struct UnloadAllResponse {
    unloaded: Vec<String>,
}

pub(crate) fn api_error_into_response(err: ApiError) -> Response {
    let status = StatusCode::from_u16(err.code.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let req_id = err.request_id.clone();
    let mut resp = (status, Json(ApiErrorEnvelope { error: err })).into_response();
    if let Ok(hv) = HeaderValue::from_str(&req_id) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-ai-request-id"), hv);
    }
    resp
}

pub(crate) fn api_error_response(
    code: ErrorCode,
    stage: FailureStage,
    detail: impl Into<String>,
    message: impl Into<String>,
    request_id: impl Into<String>,
) -> Response {
    api_error_into_response(ApiError::new(code, stage, detail, message, request_id))
}

fn extract_host_name(raw_host: &str) -> Option<String> {
    let trimmed = raw_host.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(after_open) = trimmed.strip_prefix('[') {
        let close_idx = after_open.find(']')?;
        let inner = &after_open[..close_idx];
        let rest = &after_open[close_idx + 1..];
        if !rest.is_empty() && !rest.starts_with(':') {
            return None;
        }
        return Some(inner.to_ascii_lowercase());
    }
    let name = match trimmed.rsplit_once(':') {
        Some((h, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => h,
        Some(_) => return None,
        None => trimmed,
    };
    Some(name.trim_end_matches('.').to_ascii_lowercase())
}

pub(crate) fn is_allowed_local_host(
    host: &str,
    allowed_mdns_host: Option<&str>,
    active_lan_ip: Option<Ipv4Addr>,
) -> bool {
    let Some(name) = extract_host_name(host) else {
        return false;
    };
    if matches!(name.as_str(), "127.0.0.1" | "localhost" | "::1") {
        return true;
    }
    if let Some(mdns) = allowed_mdns_host {
        if name == mdns.trim_end_matches('.').to_ascii_lowercase() {
            return true;
        }
    }
    if let Some(ip) = active_lan_ip {
        if name == ip.to_string() {
            return true;
        }
    }
    false
}

fn load_or_create_token(data_dir: &Path, cli_token: Option<String>) -> std::io::Result<String> {
    if let Some(explicit) = cli_token.filter(|t| !t.trim().is_empty()) {
        return Ok(explicit);
    }
    let token_path = data_dir.join("auth_token");
    if let Ok(existing) = std::fs::read_to_string(&token_path) {
        let trimmed = existing.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    let generated = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let tmp_path = data_dir.join(format!("auth_token.tmp.{}", std::process::id()));
    std::fs::write(&tmp_path, format!("{generated}\n"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
    }
    std::fs::rename(&tmp_path, &token_path)?;
    Ok(generated)
}

pub(crate) fn extract_request_id(headers: &HeaderMap) -> String {
    headers
        .get("X-AI-Request-Id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string())
}

fn extract_request_context(headers: &HeaderMap) -> RequestContext {
    let request_id = extract_request_id(headers);
    let caller_raw = headers
        .get("X-AI-Caller")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("unknown")
        .trim();
    let mut caller: String = caller_raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        .take(64)
        .collect();
    if caller.is_empty() {
        caller = "unknown".to_string();
    }

    let priority = match headers
        .get("X-AI-Priority")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("normal")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "interactive" | "p0" => Priority::Interactive,
        "batch" | "p2" => Priority::Batch,
        _ => Priority::Normal,
    };

    RequestContext {
        request_id,
        caller,
        priority,
    }
}

async fn healthz(State(state): State<AppState>) -> impl IntoResponse {
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        platform: state.profile.platform.clone(),
        mdns_hostname: state.mdns_hostname.clone(),
        mdns_base_url: state.mdns_base_url.clone(),
    })
}

async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    Json(ModelsListResponse {
        models: state.supervisor.list_models_status(),
    })
}

async fn load_model_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let quant = if body.is_empty() {
        None
    } else {
        serde_json::from_slice::<LoadModelBody>(&body)
            .ok()
            .and_then(|b| b.quant)
    };
    match state
        .supervisor
        .load_model(&model_id, quant.as_deref(), &ctx)
        .await
    {
        Ok(info) => (StatusCode::OK, Json(info)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn unload_model_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.supervisor.unload_model(&model_id, &ctx).await {
        Ok(info) => (StatusCode::OK, Json(info)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn prewarm_models_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<PrewarmBody>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.supervisor.prewarm(&payload.models, &ctx).await {
        Ok(models) => (StatusCode::OK, Json(ModelsListResponse { models })).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn system_status(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.supervisor.system_status())
}

async fn system_failures(State(state): State<AppState>) -> impl IntoResponse {
    Json(FailuresListResponse {
        failures: state.supervisor.recent_failures(20),
    })
}

async fn system_events(State(state): State<AppState>) -> impl IntoResponse {
    let rx = state.supervisor.subscribe_events();
    let event_stream = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                    return Some((Ok::<Event, Infallible>(Event::default().data(data)), rx));
                }
                Err(RecvError::Lagged(_)) => continue,
                Err(RecvError::Closed) => return None,
            }
        }
    });
    Sse::new(event_stream).keep_alive(KeepAlive::default())
}

async fn unload_all_handler(
    State(state): State<AppState>,
    body: Bytes,
) -> Response {
    let include_pinned = if body.is_empty() {
        false
    } else {
        serde_json::from_slice::<UnloadAllBody>(&body)
            .map(|b| b.include_pinned)
            .unwrap_or(false)
    };
    let unloaded = state.supervisor.unload_all(include_pinned).await;
    (StatusCode::OK, Json(UnloadAllResponse { unloaded })).into_response()
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<ChatCompletionRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    if payload.stream {
        match state.supervisor.chat_completion_stream(payload, ctx).await {
            Ok(rx) => {
                let sse_stream = stream::unfold(rx, |mut rx| async move {
                    rx.recv().await.map(|item| (item, rx))
                });
                Sse::new(sse_stream)
                    .keep_alive(KeepAlive::default())
                    .into_response()
            }
            Err(err) => api_error_into_response(err),
        }
    } else {
        match state.supervisor.chat_completion(payload, ctx).await {
            Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
            Err(err) => api_error_into_response(err),
        }
    }
}

async fn chat_prefill_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<ChatPrefillRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.supervisor.chat_prefill(payload, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

async fn audio_transcriptions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let content_type_raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_multipart = content_type_raw
        .to_ascii_lowercase()
        .contains("multipart/form-data");

    let mut _temp_guard: Option<TempFileGuard> = None;
    let req: TranscriptionRequest = if is_multipart {
        let Some(boundary) = multipart::extract_boundary(content_type_raw) else {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::HttpAdmission,
                "MISSING_MULTIPART_BOUNDARY",
                "Missing multipart boundary in Content-Type header.",
                ctx.request_id,
            );
        };
        let fields = match multipart::parse_multipart(&body, &boundary) {
            Ok(f) => f,
            Err(msg) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_MULTIPART_BODY",
                    msg,
                    ctx.request_id,
                );
            }
        };

        let mut model: Option<String> = None;
        let mut language: Option<String> = None;
        let mut prompt: Option<String> = None;
        let mut vad_filter = true;
        let mut timestamps = true;
        let mut temp_path: Option<PathBuf> = None;

        for field in fields {
            match field.name.as_str() {
                "model" => {
                    let s = String::from_utf8_lossy(&field.data).trim().to_string();
                    if !s.is_empty() {
                        model = Some(s);
                    }
                }
                "language" => {
                    let s = String::from_utf8_lossy(&field.data).trim().to_string();
                    if !s.is_empty() {
                        language = Some(s);
                    }
                }
                "prompt" => {
                    let s = String::from_utf8_lossy(&field.data).to_string();
                    if !s.is_empty() {
                        prompt = Some(s);
                    }
                }
                "vad_filter" => {
                    vad_filter = String::from_utf8_lossy(&field.data).trim() != "false";
                }
                "timestamps" => {
                    timestamps = String::from_utf8_lossy(&field.data).trim() != "false";
                }
                "file" => {
                    let ext = field
                        .filename
                        .as_deref()
                        .and_then(|f| Path::new(f).extension())
                        .and_then(|e| e.to_str())
                        .filter(|e| !e.is_empty())
                        .unwrap_or("wav");
                    let path = std::env::temp_dir()
                        .join(format!("acpmd-upload-{}.{ext}", Uuid::new_v4()));
                    if let Err(err) = std::fs::write(&path, &field.data) {
                        return api_error_response(
                            ErrorCode::InferenceFailed,
                            FailureStage::AudioValidation,
                            "TEMP_AUDIO_WRITE_FAILED",
                            format!("Failed writing uploaded audio: {err}"),
                            ctx.request_id,
                        );
                    }
                    temp_path = Some(path);
                }
                _ => {}
            }
        }

        let Some(audio_file) = temp_path else {
            return api_error_response(
                ErrorCode::AudioValidationFailed,
                FailureStage::AudioValidation,
                "MISSING_UPLOAD_FILE",
                "Multipart transcription request did not contain a 'file' part.",
                ctx.request_id,
            );
        };
        let resolved_model = model.unwrap_or_else(|| "qwen3-asr-1.7b".to_string());
        let file_path = audio_file.display().to_string();
        _temp_guard = Some(TempFileGuard { path: audio_file });

        TranscriptionRequest {
            model: resolved_model,
            file_path,
            language,
            vad_filter,
            timestamps,
            prompt,
        }
    } else {
        match serde_json::from_slice::<TranscriptionRequest>(&body) {
            Ok(r) => r,
            Err(err) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_TRANSCRIPTION_JSON",
                    format!("Failed parsing transcription JSON: {err}"),
                    ctx.request_id,
                );
            }
        }
    };

    match state.supervisor.transcribe(req, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn audio_transcription_stream_start_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<AsrStreamStartRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.supervisor.start_asr_stream(payload, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn audio_transcription_stream_chunk_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<AsrStreamChunkRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.supervisor.feed_asr_stream_chunk(payload, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn audio_transcription_stream_reset_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<AsrStreamResetRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.supervisor.reset_asr_stream(payload, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn audio_transcription_stream_finish_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<AsrStreamFinishRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.supervisor.finish_asr_stream(payload, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn audio_transcription_stream_close_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<AsrStreamCloseRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.supervisor.close_asr_stream(payload, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

#[derive(Serialize)]
struct VoicesListResponse {
    voices: Vec<VoiceProfile>,
}

#[derive(Serialize)]
struct BatchesListResponse {
    batches: Vec<SpeechBatchState>,
}

async fn audio_speech_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut payload): Json<SpeechRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    let (matched_clip_id, matched_clip_score) = match state.voices.resolve_for_speech(
        &payload.input,
        payload.voice.take(),
        payload.reference_audio.take(),
        payload.reference_text.take(),
        payload.voice_clip_id.take(),
        &payload.voice_tags,
        &payload.exclude_clip_ids,
        payload.exclude_source.as_deref(),
        payload.instruct.as_deref(),
    ) {
        Ok(resolved) => {
            payload.voice = resolved.voice;
            payload.reference_audio = resolved.reference_audio;
            payload.reference_text = resolved.reference_text;
            (resolved.matched_clip_id, resolved.matched_clip_score)
        }
        Err(err) => return api_error_into_response(err.into_api_error(&ctx.request_id)),
    };

    match state.supervisor.synthesize(payload, ctx).await {
        Ok(SpeechOutput::File(mut meta)) => {
            meta.matched_clip_id = matched_clip_id;
            meta.matched_clip_score = matched_clip_score;
            (StatusCode::OK, Json(meta)).into_response()
        }
        Ok(SpeechOutput::AudioBytes {
            wav,
            duration_ms,
            decode_ms,
            voice_cache_hit,
            queue_ms,
            model_load_ms,
        }) => {
            let mut resp = Response::new(Body::from(wav));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("audio/wav"),
            );
            let mut extra_headers = vec![
                ("x-ai-audio-duration-ms", duration_ms.to_string()),
                ("x-ai-timing-decode-ms", format!("{decode_ms:.2}")),
                ("x-ai-timing-queue-ms", format!("{queue_ms:.2}")),
                ("x-ai-timing-model-load-ms", format!("{model_load_ms:.2}")),
                (
                    "x-ai-voice-cache-hit",
                    if voice_cache_hit { "true" } else { "false" }.to_string(),
                ),
            ];
            if let Some(ref clip_id) = matched_clip_id {
                extra_headers.push(("x-ai-matched-clip-id", clip_id.clone()));
            }
            if let Some(score) = matched_clip_score {
                extra_headers.push(("x-ai-matched-score", format!("{score:.4}")));
            }
            for (k, v) in extra_headers {
                if let (Ok(name), Ok(val)) = (
                    HeaderName::from_bytes(k.as_bytes()),
                    HeaderValue::from_str(&v),
                ) {
                    resp.headers_mut().insert(name, val);
                }
            }
            resp
        }
        Err(err) => api_error_into_response(err),
    }
}

fn save_temp_audio(field: &multipart::MultipartField, request_id: &str) -> Result<PathBuf, Response> {
    let ext = field
        .filename
        .as_deref()
        .and_then(|f| Path::new(f).extension())
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty() && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("wav");
    let path = std::env::temp_dir().join(format!("acpmd-upload-{}.{ext}", Uuid::new_v4()));
    if let Err(err) = std::fs::write(&path, &field.data) {
        return Err(api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::AudioValidation,
            "TEMP_AUDIO_WRITE_FAILED",
            format!("Failed writing uploaded audio: {err}"),
            request_id.to_string(),
        ));
    }
    Ok(path)
}

fn parse_multipart_or_err(
    headers: &HeaderMap,
    body: &[u8],
    request_id: &str,
) -> Result<Vec<multipart::MultipartField>, Response> {
    let content_type_raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(boundary) = multipart::extract_boundary(content_type_raw) else {
        return Err(api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::HttpAdmission,
            "MISSING_MULTIPART_BOUNDARY",
            "Missing multipart boundary in Content-Type header.",
            request_id.to_string(),
        ));
    };
    multipart::parse_multipart(body, &boundary).map_err(|msg| {
        api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::HttpAdmission,
            "INVALID_MULTIPART_BODY",
            msg,
            request_id.to_string(),
        )
    })
}

async fn audio_vad_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let content_type_raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_multipart = content_type_raw
        .to_ascii_lowercase()
        .contains("multipart/form-data");

    let mut _temp_guard: Option<TempFileGuard> = None;
    let req: VadRequest = if is_multipart {
        let fields = match parse_multipart_or_err(&headers, &body, &ctx.request_id) {
            Ok(f) => f,
            Err(resp) => return resp,
        };
        let mut model: Option<String> = None;
        let mut min_speech_ms: Option<i64> = None;
        let mut min_silence_ms: Option<i64> = None;
        let mut temp_path: Option<PathBuf> = None;
        for field in fields {
            match field.name.as_str() {
                "model" => {
                    let s = String::from_utf8_lossy(&field.data).trim().to_string();
                    if !s.is_empty() {
                        model = Some(s);
                    }
                }
                "min_speech_ms" => {
                    min_speech_ms = String::from_utf8_lossy(&field.data).trim().parse().ok();
                }
                "min_silence_ms" => {
                    min_silence_ms = String::from_utf8_lossy(&field.data).trim().parse().ok();
                }
                "file" => {
                    let path = match save_temp_audio(&field, &ctx.request_id) {
                        Ok(p) => p,
                        Err(resp) => return resp,
                    };
                    temp_path = Some(path);
                }
                _ => {}
            }
        }
        let Some(audio_file) = temp_path else {
            return api_error_response(
                ErrorCode::AudioValidationFailed,
                FailureStage::AudioValidation,
                "MISSING_UPLOAD_FILE",
                "Multipart VAD request did not contain a 'file' part.",
                ctx.request_id,
            );
        };
        let file_path = audio_file.display().to_string();
        _temp_guard = Some(TempFileGuard { path: audio_file });
        VadRequest {
            model: model.unwrap_or_else(|| "speech-vad-pyannote".to_string()),
            file_path,
            min_speech_ms,
            min_silence_ms,
        }
    } else {
        match serde_json::from_slice::<VadRequest>(&body) {
            Ok(r) => r,
            Err(err) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_VAD_JSON",
                    format!("Failed parsing VAD JSON: {err}"),
                    ctx.request_id,
                );
            }
        }
    };

    match state.supervisor.vad(req, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn video_shots_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let content_type_raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_multipart = content_type_raw
        .to_ascii_lowercase()
        .contains("multipart/form-data");

    let mut _temp_guard: Option<TempFileGuard> = None;
    let req: ShotDetectionRequest = if is_multipart {
        let fields = match parse_multipart_or_err(&headers, &body, &ctx.request_id) {
            Ok(f) => f,
            Err(resp) => return resp,
        };
        let mut model: Option<String> = None;
        let mut threshold: Option<f32> = None;
        let mut min_shot_frames: Option<usize> = None;
        let mut detect_black = true;
        let mut include_predictions = false;
        let mut temp_path: Option<PathBuf> = None;
        for field in fields {
            match field.name.as_str() {
                "model" => {
                    let s = String::from_utf8_lossy(&field.data).trim().to_string();
                    if !s.is_empty() {
                        model = Some(s);
                    }
                }
                "threshold" => {
                    threshold = String::from_utf8_lossy(&field.data).trim().parse().ok();
                }
                "min_shot_frames" => {
                    min_shot_frames = String::from_utf8_lossy(&field.data).trim().parse().ok();
                }
                "detect_black" => {
                    detect_black = String::from_utf8_lossy(&field.data).trim() != "false";
                }
                "include_predictions" => {
                    include_predictions = String::from_utf8_lossy(&field.data).trim() == "true";
                }
                "file" => {
                    let path = match save_temp_audio(&field, &ctx.request_id) {
                        Ok(p) => p,
                        Err(resp) => return resp,
                    };
                    temp_path = Some(path);
                }
                _ => {}
            }
        }
        let Some(video_file) = temp_path else {
            return api_error_response(
                ErrorCode::AudioValidationFailed,
                FailureStage::AudioValidation,
                "MISSING_UPLOAD_FILE",
                "Multipart shot detection request did not contain a 'file' part.",
                ctx.request_id,
            );
        };
        let file_path = video_file.display().to_string();
        _temp_guard = Some(TempFileGuard { path: video_file });
        ShotDetectionRequest {
            model: model.unwrap_or_else(|| "video-shot-transnetv2".to_string()),
            file_path,
            threshold,
            min_shot_frames,
            detect_black,
            include_predictions,
        }
    } else {
        match serde_json::from_slice::<ShotDetectionRequest>(&body) {
            Ok(r) => r,
            Err(err) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_SHOT_JSON",
                    format!("Failed parsing shot detection JSON: {err}"),
                    ctx.request_id,
                );
            }
        }
    };

    match state.supervisor.detect_shots(req, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn video_segments_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let content_type_raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_multipart = content_type_raw
        .to_ascii_lowercase()
        .contains("multipart/form-data");

    let mut _temp_guard: Option<TempFileGuard> = None;
    let req: VideoSegmentRequest = if is_multipart {
        let fields = match parse_multipart_or_err(&headers, &body, &ctx.request_id) {
            Ok(f) => f,
            Err(resp) => return resp,
        };
        let mut model: Option<String> = None;
        let mut crop: Option<String> = None;
        let mut fps: Option<f64> = None;
        let mut mask_scale: f32 = 0.5;
        let mut jobs_raw: Option<String> = None;
        let mut temp_path: Option<PathBuf> = None;

        for field in fields {
            match field.name.as_str() {
                "model" => {
                    let s = String::from_utf8_lossy(&field.data).trim().to_string();
                    if !s.is_empty() {
                        model = Some(s);
                    }
                }
                "crop" => {
                    let s = String::from_utf8_lossy(&field.data).trim().to_string();
                    if !s.is_empty() {
                        crop = Some(s);
                    }
                }
                "fps" => {
                    fps = String::from_utf8_lossy(&field.data).trim().parse().ok();
                }
                "mask_scale" => {
                    if let Ok(v) = String::from_utf8_lossy(&field.data).trim().parse() {
                        mask_scale = v;
                    }
                }
                "jobs" => {
                    jobs_raw = Some(String::from_utf8_lossy(&field.data).to_string());
                }
                "file" => {
                    let path = match save_temp_audio(&field, &ctx.request_id) {
                        Ok(p) => p,
                        Err(resp) => return resp,
                    };
                    temp_path = Some(path);
                }
                _ => {}
            }
        }
        let Some(video_file) = temp_path else {
            return api_error_response(
                ErrorCode::AudioValidationFailed,
                FailureStage::AudioValidation,
                "MISSING_UPLOAD_FILE",
                "Multipart video segmentation request did not contain a 'file' part.",
                ctx.request_id,
            );
        };
        let Some(jobs_json) = jobs_raw else {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::HttpAdmission,
                "MISSING_SEGMENT_JOBS",
                "Multipart video segmentation request did not contain a 'jobs' JSON part.",
                ctx.request_id,
            );
        };
        let mut jobs: Vec<VideoSegmentJobInput> = match serde_json::from_str(&jobs_json) {
            Ok(j) => j,
            Err(err) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_SEGMENT_JOBS_JSON",
                    format!("Failed parsing 'jobs' JSON part: {err}"),
                    ctx.request_id,
                );
            }
        };
        for job in &mut jobs {
            if job.output_path.is_none() {
                job.return_npz_base64 = true;
            }
        }
        let file_path = video_file.display().to_string();
        _temp_guard = Some(TempFileGuard { path: video_file });
        VideoSegmentRequest {
            model: model.unwrap_or_else(|| "video-seg-sam2.1-large".to_string()),
            file_path,
            crop,
            fps,
            mask_scale,
            jobs,
        }
    } else {
        match serde_json::from_slice::<VideoSegmentRequest>(&body) {
            Ok(r) => r,
            Err(err) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_SEGMENT_JSON",
                    format!("Failed parsing video segmentation JSON: {err}"),
                    ctx.request_id,
                );
            }
        }
    };

    match state.supervisor.segment_video(req, ctx).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn diarization_deferred_handler(headers: HeaderMap) -> Response {
    let request_id = extract_request_id(&headers);
    api_error_response(
        ErrorCode::NotImplemented,
        FailureStage::HttpAdmission,
        "DIARIZATION_DEFERRED",
        "Speaker diarization is deferred in the current phase; only VAD is enabled.",
        request_id,
    )
}

fn parse_bool_flag(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn parse_tags_field(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[') {
        if let Ok(parsed) = serde_json::from_str::<Vec<String>>(trimmed) {
            return parsed;
        }
    }
    trimmed
        .split([',', '，'])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn pick_installed_asr_model(supervisor: &RuntimeSupervisor) -> Option<String> {
    let models = supervisor.list_models_status();
    for preferred in ["qwen3-asr-1.7b", "qwen3-asr-0.6b", "sensevoice-small"] {
        if models
            .iter()
            .any(|m| m.id == preferred && m.installed && m.capability == acpm_protocol::Capability::Asr)
        {
            return Some(preferred.to_string());
        }
    }
    models
        .into_iter()
        .find(|m| m.installed && m.capability == acpm_protocol::Capability::Asr)
        .map(|m| m.id)
}

async fn auto_transcribe_clip_if_missing(
    state: &AppState,
    voice_id: &str,
    clip_id: &str,
    language: Option<&str>,
    ctx: &RequestContext,
) {
    let Some(sample_path) = state.voices.clip_sample_path(voice_id, clip_id) else {
        return;
    };
    let Some(asr_model) = pick_installed_asr_model(&state.supervisor) else {
        return;
    };
    let req = TranscriptionRequest {
        model: asr_model,
        file_path: sample_path.to_string_lossy().into_owned(),
        language: language.map(ToOwned::to_owned).or_else(|| Some("auto".to_string())),
        vad_filter: false,
        timestamps: false,
        prompt: None,
    };
    match state.supervisor.transcribe(req, ctx.clone()).await {
        Ok(resp) => {
            let trimmed = resp.text.trim().to_string();
            if !trimmed.is_empty() {
                let _ = state.voices.update_clip(
                    voice_id,
                    clip_id,
                    UpdateVoiceClipRequest {
                        reference_text: Some(trimmed),
                        ..Default::default()
                    },
                );
            }
        }
        Err(err) => {
            tracing::warn!(
                voice_id,
                clip_id,
                error = %err.message,
                "auto_transcribe failed for registered voice clip"
            );
        }
    }
}

fn serve_wav_file(sample_path: &Path, download_name: &str, request_id: &str) -> Response {
    match std::fs::read(sample_path) {
        Ok(bytes) => {
            let mut resp = Response::new(Body::from(bytes));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("audio/wav"),
            );
            if let Ok(cd) =
                HeaderValue::from_str(&format!("inline; filename=\"{download_name}\""))
            {
                resp.headers_mut()
                    .insert(header::CONTENT_DISPOSITION, cd);
            }
            resp
        }
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::AudioValidation,
            "VOICE_SAMPLE_UNREADABLE",
            format!("Failed reading voice sample: {err}"),
            request_id.to_string(),
        ),
    }
}

async fn list_voices_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(VoicesListResponse {
        voices: state.voices.list(),
    })
}

async fn create_voice_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let request_id = ctx.request_id.clone();
    let content_type_raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_multipart = content_type_raw
        .to_ascii_lowercase()
        .contains("multipart/form-data");

    if is_multipart {
        let fields = match parse_multipart_or_err(&headers, &body, &request_id) {
            Ok(f) => f,
            Err(resp) => return resp,
        };
        let mut name = String::new();
        let mut reference_text: Option<String> = None;
        let mut match_text: Option<String> = None;
        let mut language: Option<String> = None;
        let mut notes: Option<String> = None;
        let mut style: Option<String> = None;
        let mut source: Option<String> = None;
        let mut quality_score: Option<f32> = None;
        let mut tags: Vec<String> = Vec::new();
        let mut trim_silence = false;
        let mut auto_transcribe = false;
        let mut audio_parts: Vec<(Vec<u8>, Option<String>)> = Vec::new();

        for field in fields {
            match field.name.as_str() {
                "name" => name = String::from_utf8_lossy(&field.data).to_string(),
                "reference_text" => {
                    reference_text = Some(String::from_utf8_lossy(&field.data).to_string());
                }
                "match_text" => {
                    match_text = Some(String::from_utf8_lossy(&field.data).to_string());
                }
                "language" => language = Some(String::from_utf8_lossy(&field.data).to_string()),
                "notes" => notes = Some(String::from_utf8_lossy(&field.data).to_string()),
                "style" => style = Some(String::from_utf8_lossy(&field.data).to_string()),
                "source" => source = Some(String::from_utf8_lossy(&field.data).to_string()),
                "quality_score" => {
                    quality_score = String::from_utf8_lossy(&field.data).trim().parse::<f32>().ok();
                }
                "tags" => {
                    tags.extend(parse_tags_field(&String::from_utf8_lossy(&field.data)));
                }
                "trim_silence" => {
                    trim_silence = parse_bool_flag(&String::from_utf8_lossy(&field.data));
                }
                "auto_transcribe" => {
                    auto_transcribe = parse_bool_flag(&String::from_utf8_lossy(&field.data));
                }
                "audio" | "file" => {
                    audio_parts.push((field.data, field.filename));
                }
                _ => {}
            }
        }

        if audio_parts.is_empty() {
            return match state.voices.create_empty_voice(name, language, notes).await {
                Ok(profile) => (StatusCode::CREATED, Json(profile)).into_response(),
                Err(err) => api_error_into_response(err.into_api_error(&request_id)),
            };
        }

        let (first_bytes, first_name) = audio_parts.remove(0);
        let lang_for_asr = language.clone();
        let clip_input = voices::NewClipInput {
            reference_text: reference_text.clone(),
            match_text,
            tags: tags.clone(),
            style: style.clone(),
            source: source.clone(),
            notes: notes.clone(),
            quality_score,
            trim_silence,
            set_default: true,
            update_if_duplicate: false,
        };
        let profile = match state
            .voices
            .register_from_bytes_with_options(
                name,
                first_name.as_deref(),
                first_bytes,
                language,
                notes.clone(),
                clip_input,
            )
            .await
        {
            Ok(p) => p,
            Err(err) => return api_error_into_response(err.into_api_error(&request_id)),
        };

        if auto_transcribe && profile.reference_text.is_none() {
            if let Some(ref clip_id) = profile.default_clip_id {
                auto_transcribe_clip_if_missing(
                    &state,
                    &profile.voice_id,
                    clip_id,
                    lang_for_asr.as_deref(),
                    &ctx,
                )
                .await;
            }
        }

        for (extra_bytes, extra_name) in audio_parts {
            let extra_input = voices::NewClipInput {
                tags: tags.clone(),
                style: style.clone(),
                source: source.clone(),
                trim_silence,
                ..Default::default()
            };
            if let Ok(outcome) = state
                .voices
                .add_clip_from_bytes(&profile.voice_id, extra_name.as_deref(), extra_bytes, extra_input)
                .await
            {
                if auto_transcribe && !outcome.deduplicated && outcome.clip.reference_text.is_none() {
                    auto_transcribe_clip_if_missing(
                        &state,
                        &profile.voice_id,
                        &outcome.clip.clip_id,
                        lang_for_asr.as_deref(),
                        &ctx,
                    )
                    .await;
                }
            }
        }

        let latest = state
            .voices
            .get(&profile.voice_id)
            .map(|(p, _)| p)
            .unwrap_or(profile);
        return (StatusCode::CREATED, Json(latest)).into_response();
    }

    let req: CreateVoiceRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(err) => {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::HttpAdmission,
                "INVALID_VOICE_JSON",
                format!("Failed parsing voice JSON: {err}"),
                request_id,
            );
        }
    };

    let Some(ref_audio) = req
        .reference_audio
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
    else {
        return match state
            .voices
            .create_empty_voice(req.name, req.language, req.notes)
            .await
        {
            Ok(profile) => (StatusCode::CREATED, Json(profile)).into_response(),
            Err(err) => api_error_into_response(err.into_api_error(&request_id)),
        };
    };

    let lang_for_asr = req.language.clone();
    let clip_input = voices::NewClipInput {
        reference_text: req.reference_text.clone(),
        match_text: req.match_text,
        tags: req.tags,
        style: req.style,
        source: req.source,
        notes: req.notes.clone(),
        quality_score: req.quality_score,
        trim_silence: req.trim_silence,
        set_default: true,
        update_if_duplicate: false,
    };
    let created = state
        .voices
        .register_from_file_with_options(
            req.name,
            Path::new(&ref_audio),
            req.language,
            req.notes,
            clip_input,
        )
        .await;

    match created {
        Ok(profile) => {
            if req.auto_transcribe && profile.reference_text.is_none() {
                if let Some(ref clip_id) = profile.default_clip_id {
                    auto_transcribe_clip_if_missing(
                        &state,
                        &profile.voice_id,
                        clip_id,
                        lang_for_asr.as_deref(),
                        &ctx,
                    )
                    .await;
                }
            }
            let latest = state
                .voices
                .get(&profile.voice_id)
                .map(|(p, _)| p)
                .unwrap_or(profile);
            (StatusCode::CREATED, Json(latest)).into_response()
        }
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn get_voice_handler(
    State(state): State<AppState>,
    AxumPath(voice_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.voices.get(&voice_id) {
        Some((profile, _)) => (StatusCode::OK, Json(profile)).into_response(),
        None => api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "VOICE_NOT_FOUND",
            format!("Voice '{voice_id}' not found."),
            request_id,
        ),
    }
}

async fn update_voice_handler(
    State(state): State<AppState>,
    AxumPath(voice_id): AxumPath<String>,
    headers: HeaderMap,
    Json(req): Json<UpdateVoiceRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.voices.update_voice(&voice_id, req) {
        Ok(profile) => (StatusCode::OK, Json(profile)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn get_voice_sample_handler(
    State(state): State<AppState>,
    AxumPath(voice_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    let Some(sample_path) = state.voices.sample_path(&voice_id) else {
        return api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "VOICE_NOT_FOUND",
            format!("Voice '{voice_id}' sample not found."),
            request_id,
        );
    };
    serve_wav_file(&sample_path, &format!("{voice_id}.wav"), &request_id)
}

async fn delete_voice_handler(
    State(state): State<AppState>,
    AxumPath(voice_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.voices.delete(&voice_id) {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "VOICE_NOT_FOUND",
            format!("Voice '{voice_id}' not found."),
            request_id,
        ),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn list_voice_clips_handler(
    State(state): State<AppState>,
    AxumPath(voice_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.voices.get_detail(&voice_id) {
        Some(detail) => (StatusCode::OK, Json(detail)).into_response(),
        None => api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "VOICE_NOT_FOUND",
            format!("Voice '{voice_id}' not found."),
            request_id,
        ),
    }
}

async fn add_voice_clips_handler(
    State(state): State<AppState>,
    AxumPath(voice_id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let request_id = ctx.request_id.clone();
    let Some((voice_meta, _)) = state.voices.get(&voice_id) else {
        return api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "VOICE_NOT_FOUND",
            format!("Voice '{voice_id}' not found."),
            request_id,
        );
    };

    let content_type_raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_multipart = content_type_raw
        .to_ascii_lowercase()
        .contains("multipart/form-data");

    let mut added = Vec::new();
    let mut deduplicated = Vec::new();
    let mut errors = Vec::new();

    if is_multipart {
        let fields = match parse_multipart_or_err(&headers, &body, &request_id) {
            Ok(f) => f,
            Err(resp) => return resp,
        };
        let mut reference_text: Option<String> = None;
        let mut match_text: Option<String> = None;
        let mut style: Option<String> = None;
        let mut source: Option<String> = None;
        let mut notes: Option<String> = None;
        let mut quality_score: Option<f32> = None;
        let mut tags: Vec<String> = Vec::new();
        let mut trim_silence = false;
        let mut auto_transcribe = false;
        let mut set_default = false;
        let mut update_if_duplicate = false;
        let mut audio_parts: Vec<(Vec<u8>, Option<String>)> = Vec::new();

        for field in fields {
            match field.name.as_str() {
                "reference_text" => {
                    reference_text = Some(String::from_utf8_lossy(&field.data).to_string());
                }
                "match_text" => {
                    match_text = Some(String::from_utf8_lossy(&field.data).to_string());
                }
                "style" => style = Some(String::from_utf8_lossy(&field.data).to_string()),
                "source" => source = Some(String::from_utf8_lossy(&field.data).to_string()),
                "notes" => notes = Some(String::from_utf8_lossy(&field.data).to_string()),
                "quality_score" => {
                    quality_score = String::from_utf8_lossy(&field.data).trim().parse::<f32>().ok();
                }
                "tags" => tags.extend(parse_tags_field(&String::from_utf8_lossy(&field.data))),
                "trim_silence" => trim_silence = parse_bool_flag(&String::from_utf8_lossy(&field.data)),
                "auto_transcribe" => {
                    auto_transcribe = parse_bool_flag(&String::from_utf8_lossy(&field.data));
                }
                "set_default" => set_default = parse_bool_flag(&String::from_utf8_lossy(&field.data)),
                "update_if_duplicate" => {
                    update_if_duplicate = parse_bool_flag(&String::from_utf8_lossy(&field.data));
                }
                "audio" | "file" => audio_parts.push((field.data, field.filename)),
                _ => {}
            }
        }

        if audio_parts.is_empty() {
            return api_error_response(
                ErrorCode::AudioValidationFailed,
                FailureStage::AudioValidation,
                "MISSING_VOICE_AUDIO",
                "Multipart add-clip request must include at least one 'audio' or 'file' part.",
                request_id,
            );
        }

        for (idx, (bytes, filename)) in audio_parts.into_iter().enumerate() {
            let label = filename
                .clone()
                .unwrap_or_else(|| format!("part_{}", idx + 1));
            let clip_input = voices::NewClipInput {
                reference_text: if idx == 0 { reference_text.clone() } else { None },
                match_text: if idx == 0 { match_text.clone() } else { None },
                tags: tags.clone(),
                style: style.clone(),
                source: source.clone(),
                notes: notes.clone(),
                quality_score,
                trim_silence,
                set_default: set_default && idx == 0,
                update_if_duplicate,
            };
            match state
                .voices
                .add_clip_from_bytes(&voice_id, filename.as_deref(), bytes, clip_input)
                .await
            {
                Ok(mut outcome) => {
                    if auto_transcribe && !outcome.deduplicated && outcome.clip.reference_text.is_none() {
                        auto_transcribe_clip_if_missing(
                            &state,
                            &voice_id,
                            &outcome.clip.clip_id,
                            voice_meta.language.as_deref(),
                            &ctx,
                        )
                        .await;
                        if let Some(detail) = state.voices.get_detail(&voice_id) {
                            if let Some(updated) = detail.clips.into_iter().find(|c| c.clip_id == outcome.clip.clip_id) {
                                outcome.clip = updated;
                            }
                        }
                    }
                    if outcome.deduplicated {
                        deduplicated.push(outcome.clip);
                    } else {
                        added.push(outcome.clip);
                    }
                }
                Err(err) => {
                    errors.push(VoiceImportError {
                        item: label,
                        code: err.code().to_string(),
                        message: err.message().to_string(),
                    });
                }
            }
        }
    } else {
        let req: AddVoiceClipsRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(err) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_ADD_CLIPS_JSON",
                    format!("Failed parsing add-clips JSON: {err}"),
                    request_id,
                );
            }
        };

        let items = if let Some(list) = req.clips {
            list
        } else if let Some(ref_audio) = req.reference_audio {
            vec![acpm_protocol::AddVoiceClipItem {
                reference_audio: ref_audio,
                reference_text: req.reference_text,
                match_text: req.match_text,
                tags: req.tags,
                style: req.style,
                source: req.source,
                notes: req.notes,
                quality_score: req.quality_score,
                trim_silence: req.trim_silence,
                auto_transcribe: req.auto_transcribe,
                set_default: req.set_default,
                update_if_duplicate: req.update_if_duplicate,
            }]
        } else {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::HttpAdmission,
                "MISSING_VOICE_CLIPS",
                "Request must provide 'clips' or 'reference_audio'.",
                request_id,
            );
        };

        for item in items {
            let label = item.reference_audio.clone();
            let auto_asr = item.auto_transcribe;
            let clip_input = voices::NewClipInput {
                reference_text: item.reference_text,
                match_text: item.match_text,
                tags: item.tags,
                style: item.style,
                source: item.source,
                notes: item.notes,
                quality_score: item.quality_score,
                trim_silence: item.trim_silence,
                set_default: item.set_default,
                update_if_duplicate: item.update_if_duplicate,
            };
            match state
                .voices
                .add_clip_from_file(&voice_id, Path::new(&item.reference_audio), clip_input)
                .await
            {
                Ok(mut outcome) => {
                    if auto_asr && !outcome.deduplicated && outcome.clip.reference_text.is_none() {
                        auto_transcribe_clip_if_missing(
                            &state,
                            &voice_id,
                            &outcome.clip.clip_id,
                            voice_meta.language.as_deref(),
                            &ctx,
                        )
                        .await;
                        if let Some(detail) = state.voices.get_detail(&voice_id) {
                            if let Some(updated) = detail.clips.into_iter().find(|c| c.clip_id == outcome.clip.clip_id) {
                                outcome.clip = updated;
                            }
                        }
                    }
                    if outcome.deduplicated {
                        deduplicated.push(outcome.clip);
                    } else {
                        added.push(outcome.clip);
                    }
                }
                Err(err) => {
                    errors.push(VoiceImportError {
                        item: label,
                        code: err.code().to_string(),
                        message: err.message().to_string(),
                    });
                }
            }
        }
    }

    let latest_voice = state
        .voices
        .get(&voice_id)
        .map(|(p, _)| p)
        .unwrap_or(voice_meta);

    let status = if added.is_empty() && deduplicated.is_empty() && !errors.is_empty() {
        StatusCode::BAD_REQUEST
    } else if added.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };
    (
        status,
        Json(AddVoiceClipsResponse {
            voice: latest_voice,
            added,
            deduplicated,
            errors,
        }),
    )
        .into_response()
}

async fn update_voice_clip_handler(
    State(state): State<AppState>,
    AxumPath((voice_id, clip_id)): AxumPath<(String, String)>,
    headers: HeaderMap,
    Json(req): Json<UpdateVoiceClipRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.voices.update_clip(&voice_id, &clip_id, req) {
        Ok(clip) => (StatusCode::OK, Json(clip)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn get_voice_clip_sample_handler(
    State(state): State<AppState>,
    AxumPath((voice_id, clip_id)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    let Some(sample_path) = state.voices.clip_sample_path(&voice_id, &clip_id) else {
        return api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "VOICE_CLIP_NOT_FOUND",
            format!("Clip '{clip_id}' not found in voice '{voice_id}'."),
            request_id,
        );
    };
    serve_wav_file(&sample_path, &format!("{voice_id}-{clip_id}.wav"), &request_id)
}

async fn delete_voice_clip_handler(
    State(state): State<AppState>,
    AxumPath((voice_id, clip_id)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.voices.delete_clip(&voice_id, &clip_id) {
        Ok(profile) => (StatusCode::OK, Json(profile)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn import_voice_clips_handler(
    State(state): State<AppState>,
    AxumPath(voice_id): AxumPath<String>,
    headers: HeaderMap,
    Json(req): Json<ImportVoiceClipsRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    let request_id = ctx.request_id.clone();
    let voice_lang = state
        .voices
        .get(&voice_id)
        .and_then(|(p, _)| p.language);

    match state.voices.import_clips(&voice_id, &req).await {
        Ok(mut resp) => {
            if req.auto_transcribe && !resp.imported_clip_ids.is_empty() {
                for clip_id in &resp.imported_clip_ids {
                    let missing_text = state
                        .voices
                        .get_detail(&voice_id)
                        .and_then(|d| {
                            d.clips
                                .into_iter()
                                .find(|c| c.clip_id == *clip_id)
                                .map(|c| c.reference_text.is_none())
                        })
                        .unwrap_or(false);
                    if missing_text {
                        auto_transcribe_clip_if_missing(
                            &state,
                            &voice_id,
                            clip_id,
                            voice_lang.as_deref(),
                            &ctx,
                        )
                        .await;
                    }
                }
                if let Some((latest, _)) = state.voices.get(&voice_id) {
                    resp.voice = latest;
                }
            }
            (StatusCode::OK, Json(resp)).into_response()
        }
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn match_voice_clips_handler(
    State(state): State<AppState>,
    AxumPath(voice_id): AxumPath<String>,
    headers: HeaderMap,
    Json(req): Json<VoiceMatchRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.voices.match_clips(&voice_id, &req) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn list_speech_batches_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(BatchesListResponse {
        batches: state.batches.list_batches(),
    })
}

async fn create_speech_batch_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<CreateSpeechBatchRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state.batches.create_batch(payload, ctx.caller) {
        Ok(batch) => (StatusCode::ACCEPTED, Json(batch)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&ctx.request_id)),
    }
}

async fn get_speech_batch_handler(
    State(state): State<AppState>,
    AxumPath(batch_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.batches.get_batch(&batch_id) {
        Some(batch) => (StatusCode::OK, Json(batch)).into_response(),
        None => api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "SPEECH_BATCH_NOT_FOUND",
            format!("Speech batch '{batch_id}' not found."),
            request_id,
        ),
    }
}

async fn speech_batch_events_handler(
    State(state): State<AppState>,
    AxumPath(batch_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    let Some((initial, rx)) = state.batches.subscribe_batch(&batch_id) else {
        return api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "SPEECH_BATCH_NOT_FOUND",
            format!("Speech batch '{batch_id}' not found."),
            request_id,
        );
    };

    let is_terminal = |st: &SpeechBatchState| {
        matches!(
            st.status,
            acpm_protocol::SpeechBatchStatus::Completed
                | acpm_protocol::SpeechBatchStatus::CompletedWithErrors
                | acpm_protocol::SpeechBatchStatus::Cancelled
        )
    };

    let event_stream = stream::unfold(
        (Some(initial), Some(rx)),
        move |(initial_opt, mut rx_opt)| async move {
            if let Some(init) = initial_opt {
                let data = serde_json::to_string(&init).unwrap_or_else(|_| "{}".to_string());
                let next_rx = if is_terminal(&init) { None } else { rx_opt };
                return Some((Ok::<Event, Infallible>(Event::default().data(data)), (None, next_rx)));
            }
            let Some(ref mut rx) = rx_opt else {
                return None;
            };
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        let data =
                            serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                        let next_rx = if is_terminal(&ev) { None } else { rx_opt };
                        return Some((
                            Ok::<Event, Infallible>(Event::default().data(data)),
                            (None, next_rx),
                        ));
                    }
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => return None,
                }
            }
        },
    );
    Sse::new(event_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn pause_speech_batch_handler(
    State(state): State<AppState>,
    AxumPath(batch_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.batches.pause_batch(&batch_id) {
        Ok(batch) => (StatusCode::OK, Json(batch)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn resume_speech_batch_handler(
    State(state): State<AppState>,
    AxumPath(batch_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.batches.resume_batch(&batch_id) {
        Ok(batch) => (StatusCode::OK, Json(batch)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn cancel_speech_batch_handler(
    State(state): State<AppState>,
    AxumPath(batch_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.batches.cancel_batch(&batch_id) {
        Ok(batch) => (StatusCode::OK, Json(batch)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

#[derive(Serialize)]
struct DownloadsListResponse {
    downloads: Vec<ModelDownloadState>,
}

#[derive(Default, Deserialize)]
struct DeleteModelQuery {
    #[serde(default)]
    quant: Option<String>,
}

async fn get_system_config_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.supervisor.get_system_config(
        state.http_base_url.clone(),
        state.mdns_hostname.clone(),
        state.mdns_base_url.clone(),
    ))
}

async fn update_system_config_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<UpdateSystemConfigRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.supervisor.update_system_config(
        payload,
        state.http_base_url.clone(),
        state.mdns_hostname.clone(),
        state.mdns_base_url.clone(),
    ) {
        Ok(cfg) => (StatusCode::OK, Json(cfg)).into_response(),
        Err(msg) => api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::HttpAdmission,
            "CONFIG_SAVE_FAILED",
            msg,
            request_id,
        ),
    }
}

async fn list_runtimes_handler(State(state): State<AppState>) -> impl IntoResponse {
    let runtimes = state.supervisor.list_runtimes().await;
    Json(RuntimesListResponse { runtimes })
}

async fn get_runtime_handler(
    State(state): State<AppState>,
    AxumPath(runtime_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.supervisor.get_runtime(&runtime_id).await {
        Some(rt) => (StatusCode::OK, Json(rt)).into_response(),
        None => api_error_response(
            ErrorCode::NotFound,
            FailureStage::HttpAdmission,
            "UNKNOWN_RUNTIME_ID",
            format!("Runtime '{runtime_id}' is not registered."),
            request_id,
        ),
    }
}

async fn update_runtime_config_handler(
    State(state): State<AppState>,
    AxumPath(runtime_id): AxumPath<String>,
    headers: HeaderMap,
    Json(payload): Json<UpdateRuntimeConfigRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state
        .supervisor
        .update_runtime_config(&runtime_id, payload)
        .await
    {
        Ok(rt) => (StatusCode::OK, Json(rt)).into_response(),
        Err(msg) => {
            let code = if msg.starts_with("Unknown runtime") {
                ErrorCode::NotFound
            } else {
                ErrorCode::InvalidRequest
            };
            api_error_response(
                code,
                FailureStage::HttpAdmission,
                "RUNTIME_CONFIG_FAILED",
                msg,
                request_id,
            )
        }
    }
}

async fn setup_runtime_handler(
    State(state): State<AppState>,
    AxumPath(runtime_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.supervisor.start_runtime_setup(&runtime_id).await {
        Ok(rt) => (StatusCode::ACCEPTED, Json(rt)).into_response(),
        Err(msg) => {
            let code = if msg.starts_with("Unknown runtime") {
                ErrorCode::NotFound
            } else {
                ErrorCode::InvalidRequest
            };
            api_error_response(
                code,
                FailureStage::WorkerStart,
                "RUNTIME_SETUP_FAILED",
                msg,
                request_id,
            )
        }
    }
}

async fn scan_models_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let request_id = extract_request_id(&headers);
    let req: ModelScanRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        ModelScanRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_SCAN_JSON",
                    format!("Failed parsing model scan request: {err}"),
                    request_id,
                );
            }
        }
    };
    match state.supervisor.scan_local_models(req) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(msg) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::ModelPrepare,
            "MODEL_SCAN_FAILED",
            msg,
            request_id,
        ),
    }
}

async fn update_model_config_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
    headers: HeaderMap,
    Json(payload): Json<UpdateModelConfigRequest>,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state
        .supervisor
        .update_model_config(&model_id, payload, &ctx)
        .await
    {
        Ok(info) => (StatusCode::OK, Json(info)).into_response(),
        Err(err) => api_error_into_response(err),
    }
}

async fn get_model_updates_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.model_updates.cached_report())
}

async fn check_model_updates_handler(
    State(state): State<AppState>,
    body: Bytes,
) -> Response {
    let refresh_remote = if body.iter().all(|b| b.is_ascii_whitespace()) {
        true
    } else {
        match serde_json::from_slice::<CheckModelUpdatesRequest>(&body) {
            Ok(req) => req.refresh_remote.unwrap_or(true),
            Err(_) => true,
        }
    };
    let report = state.model_updates.check_updates(refresh_remote).await;
    (StatusCode::OK, Json(report)).into_response()
}

async fn start_model_update_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let (quant, switch_to_managed) = if body.iter().all(|b| b.is_ascii_whitespace()) {
        (None, false)
    } else {
        match serde_json::from_slice::<UpdateModelRequest>(&body) {
            Ok(req) => (req.quant, req.switch_to_managed),
            Err(err) => {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::HttpAdmission,
                    "INVALID_UPDATE_REQUEST",
                    format!("Failed parsing model update request: {err}"),
                    ctx.request_id,
                );
            }
        }
    };
    match state.downloads.start_update(
        &model_id,
        quant,
        switch_to_managed,
        ctx.request_id.clone(),
        ctx.caller,
    ) {
        Ok(st) => (StatusCode::ACCEPTED, Json(st)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&ctx.request_id)),
    }
}

async fn list_downloads_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(DownloadsListResponse {
        downloads: state.downloads.list_downloads(),
    })
}

async fn start_download_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctx = extract_request_context(&headers);
    let quant = if body.is_empty() {
        None
    } else {
        serde_json::from_slice::<StartDownloadRequest>(&body)
            .ok()
            .and_then(|r| r.quant)
    };
    match state
        .downloads
        .start_download(&model_id, quant, ctx.request_id.clone(), ctx.caller)
    {
        Ok(st) => (StatusCode::ACCEPTED, Json(st)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&ctx.request_id)),
    }
}

async fn get_download_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.downloads.get_download(&model_id) {
        Some(st) => (StatusCode::OK, Json(st)).into_response(),
        None => api_error_response(
            ErrorCode::NotFound,
            FailureStage::ModelPrepare,
            "DOWNLOAD_NOT_FOUND",
            format!("No download state recorded for '{model_id}'."),
            request_id,
        ),
    }
}

async fn cancel_download_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    match state.downloads.cancel_download(&model_id) {
        Ok(st) => (StatusCode::OK, Json(st)).into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&request_id)),
    }
}

async fn delete_model_handler(
    State(state): State<AppState>,
    AxumPath(model_id): AxumPath<String>,
    Query(query): Query<DeleteModelQuery>,
    headers: HeaderMap,
) -> Response {
    let ctx = extract_request_context(&headers);
    match state
        .downloads
        .delete_model(&model_id, query.quant.as_deref(), &ctx)
        .await
    {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(err) => api_error_into_response(err.into_api_error(&ctx.request_id)),
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sigterm.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    info!("received shutdown signal, stopping acpmd");
}

fn parse_budget_tier(raw: &str) -> Result<BudgetTier, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "eco" => Ok(BudgetTier::Eco),
        "balanced" => Ok(BudgetTier::Balanced),
        "performance" => Ok(BudgetTier::Performance),
        other => Err(format!(
            "invalid --budget-tier '{other}' (expected eco|balanced|performance)"
        )),
    }
}

pub(crate) fn build_app(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/hub/identity", get(sync_http::hub_identity_handler))
        .route("/v1/sync/vaults/register", post(sync_http::register_vault_handler))
        .route(
            "/v1/sync/vaults/:vault_id/changes",
            get(sync_http::get_sync_changes_handler).post(sync_http::push_sync_changes_handler),
        )
        .route(
            "/v1/sync/vaults/:vault_id/blobs/:blob_id",
            head(sync_http::head_sync_blob_handler)
                .put(sync_http::put_sync_blob_handler)
                .get(sync_http::get_sync_blob_handler),
        )
        .route(
            "/v1/pairing/sessions",
            post(sync_http::create_pairing_session_handler),
        )
        .route(
            "/v1/pairing/sessions/:session_id",
            get(sync_http::get_pairing_session_handler),
        )
        .route(
            "/v1/pairing/redeem",
            post(sync_http::redeem_pairing_session_handler),
        )
        .route("/v1/devices", get(sync_http::list_devices_handler))
        .route(
            "/v1/devices/:device_id",
            patch(sync_http::patch_device_handler).delete(sync_http::delete_device_handler),
        )
        .route("/v1/models", get(list_models))
        .route("/v1/models/scan", post(scan_models_handler))
        .route("/v1/models/prewarm", post(prewarm_models_handler))
        .route("/v1/models/updates", get(get_model_updates_handler))
        .route("/v1/models/check-updates", post(check_model_updates_handler))
        .route("/v1/models/downloads", get(list_downloads_handler))
        .route("/v1/models/:id", delete(delete_model_handler))
        .route("/v1/models/:id/load", post(load_model_handler))
        .route("/v1/models/:id/unload", post(unload_model_handler))
        .route("/v1/models/:id/config", patch(update_model_config_handler))
        .route("/v1/models/:id/update", post(start_model_update_handler))
        .route(
            "/v1/models/:id/download",
            get(get_download_handler).post(start_download_handler),
        )
        .route(
            "/v1/models/:id/download/cancel",
            post(cancel_download_handler),
        )
        .route("/v1/system/status", get(system_status))
        .route(
            "/v1/system/config",
            get(get_system_config_handler).patch(update_system_config_handler),
        )
        .route("/v1/system/runtimes", get(list_runtimes_handler))
        .route(
            "/v1/system/runtimes/:id",
            get(get_runtime_handler).patch(update_runtime_config_handler),
        )
        .route("/v1/system/runtimes/:id/setup", post(setup_runtime_handler))
        .route("/v1/system/failures", get(system_failures))
        .route("/v1/system/events", get(system_events))
        .route("/v1/system/unload-all", post(unload_all_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/chat/prefill", post(chat_prefill_handler))
        .route(
            "/v1/audio/transcriptions",
            post(audio_transcriptions_handler),
        )
        .route(
            "/v1/audio/transcriptions/stream/start",
            post(audio_transcription_stream_start_handler),
        )
        .route(
            "/v1/audio/transcriptions/stream/chunk",
            post(audio_transcription_stream_chunk_handler),
        )
        .route(
            "/v1/audio/transcriptions/stream/reset",
            post(audio_transcription_stream_reset_handler),
        )
        .route(
            "/v1/audio/transcriptions/stream/finish",
            post(audio_transcription_stream_finish_handler),
        )
        .route(
            "/v1/audio/transcriptions/stream/close",
            post(audio_transcription_stream_close_handler),
        )
        .route("/v1/audio/speech", post(audio_speech_handler))
        .route("/v1/audio/vad", post(audio_vad_handler))
        .route("/v1/video/shots", post(video_shots_handler))
        .route("/v1/video/segments", post(video_segments_handler))
        .route("/v1/audio/diarization", post(diarization_deferred_handler))
        .route(
            "/v1/audio/voices",
            get(list_voices_handler).post(create_voice_handler),
        )
        .route(
            "/v1/audio/voices/:id",
            get(get_voice_handler)
                .patch(update_voice_handler)
                .delete(delete_voice_handler),
        )
        .route("/v1/audio/voices/:id/sample", get(get_voice_sample_handler))
        .route(
            "/v1/audio/voices/:id/clips",
            get(list_voice_clips_handler).post(add_voice_clips_handler),
        )
        .route(
            "/v1/audio/voices/:id/clips/:clip_id",
            patch(update_voice_clip_handler).delete(delete_voice_clip_handler),
        )
        .route(
            "/v1/audio/voices/:id/clips/:clip_id/sample",
            get(get_voice_clip_sample_handler),
        )
        .route(
            "/v1/audio/voices/:id/import",
            post(import_voice_clips_handler),
        )
        .route("/v1/audio/voices/:id/match", post(match_voice_clips_handler))
        .route(
            "/v1/audio/speech/batches",
            get(list_speech_batches_handler).post(create_speech_batch_handler),
        )
        .route(
            "/v1/audio/speech/batches/:id",
            get(get_speech_batch_handler),
        )
        .route(
            "/v1/audio/speech/batches/:id/events",
            get(speech_batch_events_handler),
        )
        .route(
            "/v1/audio/speech/batches/:id/pause",
            post(pause_speech_batch_handler),
        )
        .route(
            "/v1/audio/speech/batches/:id/resume",
            post(resume_speech_batch_handler),
        )
        .route(
            "/v1/audio/speech/batches/:id/cancel",
            post(cancel_speech_batch_handler),
        )
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            sync_http::security_middleware,
        ))
        .with_state(state)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "acpmd=info".into()),
        )
        .init();

    let args = Args::parse();
    let paths = args
        .data_dir
        .map(RuntimePaths::from_data_dir)
        .unwrap_or_else(RuntimePaths::default_for_current_os);

    std::fs::create_dir_all(&paths.models_dir)?;
    std::fs::create_dir_all(&paths.voices_dir)?;

    let file_cfg = DaemonFileConfig::load_if_exists(&paths.config_json)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    let mut model_overrides: BTreeMap<String, ModelOverrideConfig> = file_cfg.model_overrides;
    for raw in &args.model_paths {
        let (model_id, quant, path) = parse_model_path_arg(raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        let entry = model_overrides.entry(model_id).or_default();
        entry.path = path;
        if quant.is_some() {
            entry.quant = quant;
        }
    }

    let budget_tier = match args.budget_tier.as_deref() {
        Some(raw) => parse_budget_tier(raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?,
        None => file_cfg.budget_tier.unwrap_or(BudgetTier::Balanced),
    };
    let budget_override_mb = args.budget_mb.or(file_cfg.budget_override_mb);
    let mut runtime_cli_overrides = BTreeMap::new();
    for raw in &args.runtime_paths {
        let (rt_id, rt_path) = parse_runtime_path_arg(raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        runtime_cli_overrides.insert(rt_id, rt_path);
    }
    if let Some(p) = args.worker_mlx_bin {
        runtime_cli_overrides.insert("mlx-swift".to_string(), p);
    }
    if let Some(p) = args.worker_speech_bin {
        runtime_cli_overrides.insert("onnx-cpu".to_string(), p);
    }
    let worker_sam2_script = args.worker_sam2_script.or(file_cfg.worker_sam2_script);
    let env_download_proxy = std::env::var("ACPM_DOWNLOAD_PROXY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let download_proxy = file_cfg
        .download_proxy
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(env_download_proxy);

    let telemetry: Arc<dyn SystemTelemetry> = Arc::from(default_telemetry());
    let profile = telemetry.host_profile()?;

    let configured_registry_url = if args.no_remote_registry {
        Some("disabled".to_string())
    } else {
        args.registry_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                file_cfg
                    .registry_url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
    };
    let allow_remote_cache =
        resolve_effective_registry_url(configured_registry_url.as_deref()).is_some();
    let (registry, registry_source) = load_initial_registry(
        args.registry.as_deref(),
        &paths.registry_cache_json,
        allow_remote_cache,
    )?;
    let auto_check_model_updates =
        !args.no_remote_registry && file_cfg.auto_check_model_updates.unwrap_or(true);
    let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));

    let supervisor = RuntimeSupervisor::new(
        registry,
        profile.clone(),
        paths.clone(),
        telemetry,
        diagnostics,
        SupervisorConfig {
            runtime_cli_overrides,
            runtime_file_overrides: file_cfg.runtime_overrides,
            worker_sam2_script,
            model_overrides,
            budget_tier,
            budget_override_mb,
            download_proxy,
            default_idle_timeout_override: args.default_idle_timeout_sec,
            queue_timeout: Duration::from_secs(30),
            startup_timeout: Duration::from_secs(120),
        },
    );
    supervisor.configure_registry_updates(
        configured_registry_url,
        registry_source,
        auto_check_model_updates,
    );

    let voices = VoiceStore::open(&paths.voices_dir)?;
    let batches = BatchManager::new(supervisor.clone(), voices.clone());

    let reaper_interval = Duration::from_millis(args.idle_check_interval_ms.max(250));
    let reaper_handle = supervisor.start_reaper_task(reaper_interval);

    let token = load_or_create_token(&paths.data_dir, args.token)?;
    let hub_identity = HubIdentity::load_or_create(&paths.hub_identity_json)?;
    let sync_store = SyncStore::open(&paths.sync_db)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    let pairing_sessions = PairingSessionStore::new();
    let nonce_cache = NonceCache::new();
    let sync_enabled = !args.no_sync;

    let mdns_enabled = !args.no_mdns;
    let bind_host = args
        .host
        .unwrap_or_else(|| if mdns_enabled { "0.0.0.0" } else { "127.0.0.1" }.to_string());
    let bind_addr: SocketAddr = format!("{bind_host}:{}", args.port).parse()?;
    let tcp_listener = TcpListener::bind(bind_addr).await?;
    let local_addr = tcp_listener.local_addr()?;
    let http_base_url = if local_addr.ip().is_unspecified() {
        if local_addr.is_ipv6() {
            format!("http://[::1]:{}", local_addr.port())
        } else {
            format!("http://127.0.0.1:{}", local_addr.port())
        }
    } else {
        format!("http://{local_addr}")
    };

    let mdns_hostname = if mdns_enabled {
        Some(normalize_mdns_hostname(&args.mdns_host))
    } else {
        None
    };
    let mdns_base_url = mdns_hostname
        .as_ref()
        .map(|h| format!("http://{h}:{}", local_addr.port()));

    let mut mdns_advertiser = mdns_hostname.as_ref().map(|host| {
        let service_name = build_mdns_instance_name(
            args.mdns_service_name.as_deref(),
            host,
            &hub_identity.hub_instance_id,
        );
        MdnsAdvertiser::start(MdnsConfig {
            service_name,
            hostname: host.clone(),
            port: local_addr.port(),
            hub_instance_id: hub_identity.hub_instance_id.clone(),
            server_pubkey_fp: hub_identity.server_pubkey_fp.clone(),
            sync_enabled,
        })
    });
    let active_lan_ip = mdns_advertiser
        .as_ref()
        .map(MdnsAdvertiser::active_ip_handle)
        .unwrap_or_else(|| Arc::new(RwLock::new(None)));

    let discovery = RuntimeDiscovery::new(
        http_base_url.clone(),
        paths.native_ipc_path.display().to_string(),
        token.clone(),
        profile.platform.clone(),
    )
    .with_mdns(mdns_hostname.clone(), local_addr.port())
    .with_hub_identity(
        hub_identity.hub_instance_id.clone(),
        hub_identity.server_pubkey_fp.clone(),
    );
    let _guard = DiscoveryGuard::write_atomic(&paths.runtime_json, &discovery)?;

    let downloads = DownloadManager::new(supervisor.clone());
    let model_updates = ModelUpdateManager::new(supervisor.clone());
    let model_updates_handle = model_updates.start_periodic_task();
    let state = AppState {
        token,
        profile: profile.clone(),
        supervisor: supervisor.clone(),
        voices,
        batches: batches.clone(),
        downloads: downloads.clone(),
        model_updates: model_updates.clone(),
        http_base_url: http_base_url.clone(),
        mdns_hostname,
        mdns_base_url: mdns_base_url.clone(),
        active_lan_ip,
        hub_identity,
        sync_store,
        pairing_sessions: pairing_sessions.clone(),
        nonce_cache: nonce_cache.clone(),
        sync_enabled,
    };

    let sync_cleanup_handle = {
        let ps = pairing_sessions;
        let nc = nonce_cache;
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(30));
            interval.tick().await;
            loop {
                interval.tick().await;
                let now_ms = sync_http::current_time_ms();
                ps.purge_expired(now_ms);
                nc.purge_expired(now_ms);
            }
        })
    };

    let app = build_app(state);

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    #[cfg(unix)]
    let uds_task = {
        let ipc_path = paths.native_ipc_path.clone();
        if ipc_path.as_os_str().len() >= 104 {
            warn!(
                path = %ipc_path.display(),
                "native IPC socket path exceeds 104-byte Unix sockaddr_un limit; skipping UDS listener"
            );
            None
        } else {
            if ipc_path.exists() {
                let _ = std::fs::remove_file(&ipc_path);
            }
            if let Some(parent) = ipc_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let uds_listener = tokio::net::UnixListener::bind(&ipc_path)?;
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&ipc_path, std::fs::Permissions::from_mode(0o600));
            }
            let uds_app = app.clone();
            let mut uds_shutdown = shutdown_tx.subscribe();
            Some(tokio::spawn(async move {
                loop {
                    tokio::select! {
                        changed = uds_shutdown.changed() => {
                            if changed.is_err() || *uds_shutdown.borrow() {
                                break;
                            }
                        }
                        accept_res = uds_listener.accept() => {
                            match accept_res {
                                Ok((stream, _)) => {
                                    let svc = hyper_util::service::TowerToHyperService::new(uds_app.clone());
                                    let io = hyper_util::rt::TokioIo::new(stream);
                                    tokio::spawn(async move {
                                        let _ = hyper::server::conn::http1::Builder::new()
                                            .serve_connection(io, svc)
                                            .await;
                                    });
                                }
                                Err(err) => {
                                    warn!(error = %err, "UDS accept failed");
                                    break;
                                }
                            }
                        }
                    }
                }
            }))
        }
    };

    info!(
        platform = %profile.platform,
        http = %http_base_url,
        uds = %paths.native_ipc_path.display(),
        mdns_url = mdns_base_url.as_deref().unwrap_or("disabled"),
        headless = args.headless,
        "acpmd control plane started (Phase 1)"
    );

    let signal_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        shutdown_signal().await;
        let _ = signal_tx.send(true);
    });

    axum::serve(tcp_listener, app)
        .with_graceful_shutdown(async move {
            while !*shutdown_rx.borrow() {
                if shutdown_rx.changed().await.is_err() {
                    break;
                }
            }
        })
        .await?;

    #[cfg(unix)]
    if let Some(handle) = uds_task {
        let _ = handle.await;
        let _ = std::fs::remove_file(&paths.native_ipc_path);
    }

    reaper_handle.abort();
    model_updates_handle.abort();
    sync_cleanup_handle.abort();
    batches.cancel_all_active();
    downloads.cancel_all_active();
    supervisor.shutdown_all().await;
    if let Some(adv) = mdns_advertiser.as_mut() {
        adv.stop();
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_allowlist_accepts_loopback_mdns_and_lan_ip_only() {
        let lan = Some(Ipv4Addr::new(192, 168, 1, 50));
        assert!(is_allowed_local_host("127.0.0.1:18790", Some("acpm.local"), lan));
        assert!(is_allowed_local_host("localhost:18790", Some("acpm.local"), lan));
        assert!(is_allowed_local_host("[::1]:18790", Some("acpm.local"), lan));
        assert!(is_allowed_local_host("acpm.local:18790", Some("acpm.local"), lan));
        assert!(is_allowed_local_host("ACPM.LOCAL.:18790", Some("acpm.local"), lan));
        assert!(is_allowed_local_host("192.168.1.50:18790", Some("acpm.local"), lan));

        assert!(!is_allowed_local_host("evil.com:18790", Some("acpm.local"), lan));
        assert!(!is_allowed_local_host("acpm.local.evil.com:18790", Some("acpm.local"), lan));
        assert!(!is_allowed_local_host("192.168.1.51:18790", Some("acpm.local"), lan));
    }

    #[test]
    fn persists_and_reuses_auth_token_across_restarts() {
        let temp_dir = std::env::temp_dir().join(format!("acpmd-token-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let first = load_or_create_token(&temp_dir, None).unwrap();
        let second = load_or_create_token(&temp_dir, None).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 64);

        let override_tok = load_or_create_token(&temp_dir, Some("custom-token".to_string())).unwrap();
        assert_eq!(override_tok, "custom-token");
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[tokio::test]
    async fn multi_clip_voice_http_routes_end_to_end() {
        use axum::body::Body;
        use axum::http::{Method, Request};
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let temp_dir = std::env::temp_dir().join(format!("acpmd-voices-http-{}", Uuid::new_v4()));
        let paths = RuntimePaths::from_data_dir(&temp_dir);
        std::fs::create_dir_all(&paths.models_dir).unwrap();
        std::fs::create_dir_all(&paths.voices_dir).unwrap();

        let token = "test-http-voice-token-0123456789".to_string();
        let hub_identity = HubIdentity::load_or_create(&paths.hub_identity_json).unwrap();
        let sync_store = SyncStore::open(&paths.sync_db).unwrap();
        let telemetry: Arc<dyn SystemTelemetry> = Arc::new(acpm_pal::mock::MockTelemetry::mac_16gb());
        let profile = telemetry.host_profile().unwrap();
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        let supervisor = RuntimeSupervisor::new(
            ModelRegistry::embedded_default().unwrap(),
            profile.clone(),
            paths.clone(),
            telemetry,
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
        let voices = VoiceStore::open(&paths.voices_dir).unwrap();
        let batches = BatchManager::new(supervisor.clone(), voices.clone());
        let downloads = DownloadManager::new(supervisor.clone());
        let model_updates = ModelUpdateManager::new(supervisor.clone());

        let app = build_app(AppState {
            token: token.clone(),
            profile,
            supervisor,
            voices,
            batches,
            downloads,
            model_updates,
            http_base_url: "http://127.0.0.1:18790".to_string(),
            mdns_hostname: Some("acpm.local".to_string()),
            mdns_base_url: Some("http://acpm.local:18790".to_string()),
            active_lan_ip: Arc::new(RwLock::new(None)),
            hub_identity,
            sync_store,
            pairing_sessions: PairingSessionStore::new(),
            nonce_cache: NonceCache::new(),
            sync_enabled: true,
        });

        let send_json = |method: Method, uri: &str, body_val: Option<serde_json::Value>| {
            let app = app.clone();
            let tok = token.clone();
            let uri = uri.to_string();
            async move {
                let mut builder = Request::builder()
                    .method(method)
                    .uri(uri)
                    .header("host", "127.0.0.1:18790")
                    .header("authorization", format!("Bearer {tok}"));
                let body = if let Some(val) = body_val {
                    builder = builder.header("content-type", "application/json");
                    Body::from(serde_json::to_vec(&val).unwrap())
                } else {
                    Body::empty()
                };
                let resp = app.oneshot(builder.body(body).unwrap()).await.unwrap();
                let status = resp.status();
                let bytes = resp.into_body().collect().await.unwrap().to_bytes();
                let json = serde_json::from_slice::<serde_json::Value>(&bytes).ok();
                (status, bytes, json)
            }
        };

        // 1. Create empty voice
        let (st, _, js) = send_json(
            Method::POST,
            "/v1/audio/voices",
            Some(serde_json::json!({"name": "测试主播", "language": "zh"})),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED);
        let voice_id = js.as_ref().unwrap()["voice_id"].as_str().unwrap().to_string();
        assert_eq!(js.as_ref().unwrap()["clip_count"].as_u64(), Some(0));

        // 2. Patch voice name
        let (st, _, js) = send_json(
            Method::PATCH,
            &format!("/v1/audio/voices/{voice_id}"),
            Some(serde_json::json!({"name": "新主播名", "notes": "v2"})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(js.as_ref().unwrap()["name"].as_str(), Some("新主播名"));

        // 3. Import two WAV clips from a folder
        let import_dir = temp_dir.join("import_src");
        std::fs::create_dir_all(&import_dir).unwrap();
        let make_wav = |amp: i16| -> Vec<u8> {
            let n = 24_000usize;
            let db = (n * 2) as u32;
            let mut out = Vec::with_capacity(44 + n * 2);
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&(36 + db).to_le_bytes());
            out.extend_from_slice(b"WAVEfmt ");
            out.extend_from_slice(&16u32.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&24_000u32.to_le_bytes());
            out.extend_from_slice(&48_000u32.to_le_bytes());
            out.extend_from_slice(&2u16.to_le_bytes());
            out.extend_from_slice(&16u16.to_le_bytes());
            out.extend_from_slice(b"data");
            out.extend_from_slice(&db.to_le_bytes());
            for i in 0..n {
                let s = if (i / 100) % 2 == 0 { amp } else { -amp };
                out.extend_from_slice(&s.to_le_bytes());
            }
            out
        };
        std::fs::write(import_dir.join("01.wav"), make_wav(1000)).unwrap();
        std::fs::write(import_dir.join("01.txt"), "法医检验骨骼与血迹。").unwrap();
        std::fs::write(import_dir.join("02.wav"), make_wav(2000)).unwrap();
        std::fs::write(import_dir.join("02.txt"), "幕后真凶究竟是谁？").unwrap();

        let (st, _, js) = send_json(
            Method::POST,
            &format!("/v1/audio/voices/{voice_id}/import"),
            Some(serde_json::json!({
                "dir_path": import_dir.to_string_lossy(),
                "default_tags": ["narration"]
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(js.as_ref().unwrap()["imported_count"].as_u64(), Some(2));

        // 4. List clips & patch one clip
        let (st, _, js) = send_json(Method::GET, &format!("/v1/audio/voices/{voice_id}/clips"), None).await;
        assert_eq!(st, StatusCode::OK);
        let clips = js.as_ref().unwrap()["clips"].as_array().unwrap();
        assert_eq!(clips.len(), 2);
        let first_clip_id = clips[0]["clip_id"].as_str().unwrap().to_string();

        let (st, _, js) = send_json(
            Method::PATCH,
            &format!("/v1/audio/voices/{voice_id}/clips/{first_clip_id}"),
            Some(serde_json::json!({"tags": ["forensic"], "set_default": true})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(js.as_ref().unwrap()["is_default"].as_bool(), Some(true));

        // 5. Match preview
        let (st, _, js) = send_json(
            Method::POST,
            &format!("/v1/audio/voices/{voice_id}/match"),
            Some(serde_json::json!({"text": "骨骼血迹法医比对", "top_k": 2})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let candidates = js.as_ref().unwrap()["candidates"].as_array().unwrap();
        assert_eq!(candidates[0]["clip_id"].as_str(), Some(first_clip_id.as_str()));

        // 6. Download clip sample & delete clip
        let (st, wav_bytes, _) = send_json(
            Method::GET,
            &format!("/v1/audio/voices/{voice_id}/clips/{first_clip_id}/sample"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(wav_bytes.starts_with(b"RIFF"));

        let (st, _, js) = send_json(
            Method::DELETE,
            &format!("/v1/audio/voices/{voice_id}/clips/{first_clip_id}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(js.as_ref().unwrap()["clip_count"].as_u64(), Some(1));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
