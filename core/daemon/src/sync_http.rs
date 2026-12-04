use crate::identity::{decode_b64u_32, sha256_hex_lower, verify_ed25519_b64u};
use crate::sync_state::{PairingError, PairingMode, PairingSessionSnapshot};
use crate::sync_store::{
    DeviceInfo, IncomingSyncChange, PairedDevice, SignedMembershipCert, SyncChangeRecord,
    SyncPushResult, SyncStoreError,
};
use crate::{api_error_response, extract_request_id, AppState};
use acpm_protocol::{ErrorCode, FailureStage};
use axum::body::{Body, Bytes};
use axum::extract::{Extension, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use chrono::Utc;
use http_body_util::BodyExt;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;

const POP_TIMESTAMP_SKEW_MS: i64 = 120_000;
const MAX_POP_BODY_BYTES: usize = 128 * 1024 * 1024;
const MAX_SYNC_PUSH_ITEMS: usize = 200;

#[derive(Debug, Clone)]
pub enum AuthContext {
    LocalBearer,
    PopDevice(PairedDevice),
    Anonymous,
}

pub fn current_time_ms() -> i64 {
    Utc::now().timestamp_millis()
}

fn ct_eq_str(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn extract_query_param(query: Option<&str>, key: &str) -> Option<String> {
    let q = query?;
    for pair in q.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k == key {
            let decoded = percent_decode(v);
            if !decoded.is_empty() {
                return Some(decoded);
            }
        }
    }
    None
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn is_pairing_session_item_path(path: &str) -> bool {
    path.strip_prefix("/v1/pairing/sessions/")
        .map(|rest| !rest.is_empty() && !rest.contains('/'))
        .unwrap_or(false)
}

fn is_device_item_path(path: &str) -> bool {
    path.strip_prefix("/v1/devices/")
        .map(|rest| !rest.is_empty() && !rest.contains('/'))
        .unwrap_or(false)
}

fn extract_vault_subpath(path: &str) -> Option<(&str, &str)> {
    let rest = path.strip_prefix("/v1/sync/vaults/")?;
    let (vault_id, sub) = rest.split_once('/')?;
    if vault_id.is_empty() || sub.is_empty() {
        return None;
    }
    Some((vault_id, sub))
}

pub(crate) fn is_inference_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/models"
            | "/v1/models/prewarm"
            | "/v1/audio/vad"
            | "/v1/video/shots"
            | "/v1/video/segments"
            | "/v1/audio/transcriptions"
            | "/v1/audio/transcriptions/stream/start"
            | "/v1/audio/transcriptions/stream/chunk"
            | "/v1/audio/transcriptions/stream/reset"
            | "/v1/audio/transcriptions/stream/finish"
            | "/v1/audio/transcriptions/stream/close"
            | "/v1/chat/completions"
            | "/v1/chat/prefill"
            | "/v1/audio/speech"
    )
}

fn is_valid_platform(platform: &str) -> bool {
    matches!(platform, "macos" | "windows" | "android")
}

fn is_valid_scope(scope: &str) -> bool {
    matches!(scope, "inference" | "yanmo.sync")
}

fn is_valid_blob_id(blob_id: &str) -> bool {
    !blob_id.is_empty()
        && blob_id.len() <= 256
        && !blob_id.contains("..")
        && blob_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':'))
}

pub async fn security_middleware(
    State(state): State<AppState>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    let request_id = extract_request_id(req.headers());
    let path = req.uri().path().to_string();
    let client_ref = if path == "/v1/hub/identity" {
        extract_query_param(req.uri().query(), "nonce").unwrap_or_else(|| request_id.clone())
    } else if let Some(pop_nonce) = header_str(req.headers(), "X-Acpm-Nonce") {
        pop_nonce.to_string()
    } else {
        request_id.clone()
    };

    if path == "/healthz" {
        req.extensions_mut().insert(AuthContext::Anonymous);
        let resp = next.run(req).await;
        return finalize_response(&state, resp, &request_id, &client_ref).await;
    }

    let active_ip = state.active_lan_ip.read().ok().and_then(|g| *g);
    if let Some(host_val) = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
    {
        if !crate::is_allowed_local_host(host_val, state.mdns_hostname.as_deref(), active_ip) {
            return api_error_response(
                ErrorCode::Forbidden,
                FailureStage::HttpAdmission,
                "INVALID_HOST_HEADER",
                "Rejected non-loopback or non-LAN Host header.",
                request_id,
            );
        }
    }

    if let Some(origin) = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
    {
        if !origin.is_empty() {
            return api_error_response(
                ErrorCode::Forbidden,
                FailureStage::HttpAdmission,
                "ORIGIN_HEADER_REJECTED",
                "Browser cross-origin requests are blocked.",
                request_id,
            );
        }
    }

    let method = req.method().clone();
    let is_exempt = (method == Method::GET && path == "/v1/hub/identity")
        || (method == Method::POST && path == "/v1/pairing/redeem")
        || (method == Method::GET
            && is_pairing_session_item_path(&path)
            && req.headers().get("x-acpm-pair-code").is_some());

    if is_exempt {
        req.extensions_mut().insert(AuthContext::Anonymous);
        let resp = next.run(req).await;
        return finalize_response(&state, resp, &request_id, &client_ref).await;
    }

    let auth_header = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let expected_bearer = format!("Bearer {}", state.token);
    if ct_eq_str(auth_header, &expected_bearer) {
        req.extensions_mut().insert(AuthContext::LocalBearer);
        let resp = next.run(req).await;
        return finalize_response(&state, resp, &request_id, &client_ref).await;
    }

    let has_any_pop_header = req.headers().contains_key("x-acpm-device")
        || req.headers().contains_key("x-acpm-timestamp")
        || req.headers().contains_key("x-acpm-nonce")
        || req.headers().contains_key("x-acpm-signature");

    if !has_any_pop_header {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::HttpAdmission,
            "INVALID_OR_MISSING_TOKEN",
            "Missing or invalid Bearer token.",
            request_id,
        );
    }

    let Some(device_id) = header_str(req.headers(), "X-Acpm-Device").map(ToString::to_string) else {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "MISSING_POP_HEADERS",
            "Missing X-Acpm-Device header.",
            request_id,
        );
    };
    let Some(ts_str) = header_str(req.headers(), "X-Acpm-Timestamp").map(ToString::to_string) else {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "MISSING_POP_HEADERS",
            "Missing X-Acpm-Timestamp header.",
            request_id,
        );
    };
    let Some(nonce) = header_str(req.headers(), "X-Acpm-Nonce").map(ToString::to_string) else {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "MISSING_POP_HEADERS",
            "Missing X-Acpm-Nonce header.",
            request_id,
        );
    };
    let Some(sig_b64u) = header_str(req.headers(), "X-Acpm-Signature").map(ToString::to_string)
    else {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "MISSING_POP_HEADERS",
            "Missing X-Acpm-Signature header.",
            request_id,
        );
    };

    if !(10..=16).contains(&ts_str.len()) || !ts_str.chars().all(|c| c.is_ascii_digit()) {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "INVALID_TIMESTAMP",
            "X-Acpm-Timestamp must be a 10-16 digit Unix millisecond timestamp.",
            request_id,
        );
    }
    let Ok(ts_ms) = ts_str.parse::<i64>() else {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "INVALID_TIMESTAMP",
            "Invalid X-Acpm-Timestamp integer.",
            request_id,
        );
    };

    let (parts, body) = req.into_parts();
    let body_bytes = match axum::body::to_bytes(body, MAX_POP_BODY_BYTES).await {
        Ok(b) => b,
        Err(err) => {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::SyncAdmission,
                "BODY_READ_FAILED",
                format!("Failed reading request body: {err}"),
                request_id,
            );
        }
    };

    let now_ms = current_time_ms();
    let mut device = match state.sync_store.get_device(&device_id) {
        Ok(Some(dev)) => dev,
        Ok(None) => {
            return api_error_response(
                ErrorCode::Unauthorized,
                FailureStage::SyncAdmission,
                "UNKNOWN_DEVICE",
                "Unknown paired device.",
                request_id,
            );
        }
        Err(err) => {
            return api_error_response(
                ErrorCode::InferenceFailed,
                FailureStage::SyncAdmission,
                "SYNC_STORE_ERROR",
                err,
                request_id,
            );
        }
    };

    if device.revoked_at_ms.is_some() {
        return api_error_response(
            ErrorCode::Forbidden,
            FailureStage::SyncAdmission,
            "DEVICE_REVOKED",
            "Paired device has been revoked.",
            request_id,
        );
    }

    if (now_ms - ts_ms).abs() > POP_TIMESTAMP_SKEW_MS {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "TIMESTAMP_SKEW_EXCEEDED",
            "Request timestamp outside ±120s window.",
            request_id,
        );
    }

    if state.nonce_cache.is_seen(&device_id, &nonce, now_ms) {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "REPLAY_NONCE",
            "Duplicate PoP nonce rejected.",
            request_id,
        );
    }

    let path_and_query = parts
        .uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or_else(|| parts.uri.path());
    let method_upper = parts.method.as_str().to_ascii_uppercase();
    let body_sha256 = sha256_hex_lower(&body_bytes);
    let signing_string = format!("{method_upper}\n{path_and_query}\n{body_sha256}\n{ts_str}\n{nonce}");

    if let Err(err) = verify_ed25519_b64u(&device.device_pubkey, signing_string.as_bytes(), &sig_b64u)
    {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "INVALID_SIGNATURE",
            format!("PoP signature verification failed: {err}"),
            request_id,
        );
    }

    if !state.nonce_cache.record(&device_id, &nonce, now_ms) {
        return api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "REPLAY_NONCE",
            "Duplicate PoP nonce rejected.",
            request_id,
        );
    }

    let _ = state.sync_store.update_last_seen(&device.device_id, now_ms);
    device.last_seen_at_ms = Some(now_ms);

    let req_path = parts.uri.path();
    if let Some((vault_id, _)) = extract_vault_subpath(req_path) {
        if !device.has_scope("yanmo.sync") {
            return api_error_response(
                ErrorCode::Forbidden,
                FailureStage::SyncAdmission,
                "INSUFFICIENT_SCOPE",
                "Device lacks yanmo.sync scope.",
                request_id,
            );
        }
        if device.vault_id.as_deref() != Some(vault_id) {
            return api_error_response(
                ErrorCode::Forbidden,
                FailureStage::SyncAdmission,
                "VAULT_ACCESS_DENIED",
                "Device is not authorized for this vault.",
                request_id,
            );
        }
    } else if is_inference_path(req_path) {
        if !device.has_scope("inference") {
            return api_error_response(
                ErrorCode::Forbidden,
                FailureStage::SyncAdmission,
                "INSUFFICIENT_SCOPE",
                "Device lacks inference scope.",
                request_id,
            );
        }
    } else if req_path == "/v1/sync/vaults/register"
        || req_path == "/v1/pairing/sessions"
        || is_pairing_session_item_path(req_path)
        || req_path == "/v1/devices"
        || is_device_item_path(req_path)
    {
        // Endpoint handler performs fine-grained authorization checks.
    } else {
        return api_error_response(
            ErrorCode::Forbidden,
            FailureStage::SyncAdmission,
            "LOCAL_ONLY_ENDPOINT",
            "This endpoint requires local Bearer authentication.",
            request_id,
        );
    }

    let mut rebuilt = Request::from_parts(parts, Body::from(body_bytes));
    rebuilt.extensions_mut().insert(AuthContext::PopDevice(device));

    let resp = next.run(rebuilt).await;
    finalize_response(&state, resp, &request_id, &client_ref).await
}

async fn finalize_response(
    state: &AppState,
    mut resp: Response,
    request_id: &str,
    client_ref: &str,
) -> Response {
    if !resp.headers().contains_key("x-ai-request-id") {
        if let Ok(hv) = HeaderValue::from_str(request_id) {
            resp.headers_mut()
                .insert(HeaderName::from_static("x-ai-request-id"), hv);
        }
    }

    let is_json = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().contains("application/json"))
        .unwrap_or(false);

    if !resp.status().is_success() || !is_json {
        return resp;
    }

    let (mut parts, body) = resp.into_parts();
    let body_bytes = match body.collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(_) => Bytes::new(),
    };

    let server_ts = current_time_ms().to_string();
    let body_sha256 = sha256_hex_lower(&body_bytes);
    let resp_signing_str = format!("{client_ref}\n{server_ts}\n{body_sha256}");
    let sig = state.hub_identity.sign_b64u(resp_signing_str.as_bytes());

    if let Ok(ts_hv) = HeaderValue::from_str(&server_ts) {
        parts
            .headers
            .insert(HeaderName::from_static("x-acpm-server-timestamp"), ts_hv);
    }
    if let Ok(sig_hv) = HeaderValue::from_str(&sig) {
        parts
            .headers
            .insert(HeaderName::from_static("x-acpm-server-signature"), sig_hv);
    }

    Response::from_parts(parts, Body::from(body_bytes))
}

#[derive(Serialize)]
struct HubIdentityResponse {
    hub_instance_id: String,
    server_pubkey: String,
    server_pubkey_fp: String,
    capabilities: Vec<&'static str>,
    sync_protocol_version: u32,
}

pub async fn hub_identity_handler(State(state): State<AppState>) -> impl IntoResponse {
    let mut capabilities = vec!["inference"];
    if state.sync_enabled {
        capabilities.push("yanmo.sync");
    }
    Json(HubIdentityResponse {
        hub_instance_id: state.hub_identity.hub_instance_id.clone(),
        server_pubkey: state.hub_identity.server_pubkey.clone(),
        server_pubkey_fp: state.hub_identity.server_pubkey_fp.clone(),
        capabilities,
        sync_protocol_version: 1,
    })
}

#[derive(Deserialize)]
pub struct RegisterVaultRequest {
    pub vault_id: String,
    pub owner_pubkey: String,
    pub device_id: String,
    pub device_pubkey: String,
    pub device_name: String,
    pub platform: String,
    pub membership_cert: SignedMembershipCert,
}

#[derive(Serialize)]
struct RegisterVaultResponse {
    vault_id: String,
    device_id: String,
    scopes: Vec<String>,
}

/// Canonical 6-field struct sorted strictly in ASCII/UTF-8 key order:
/// `device_id`, `device_pubkey`, `issued_at_ms`, `platform`, `vault_id`, `version`.
#[derive(Serialize)]
struct CanonicalMembershipCert<'a> {
    device_id: &'a str,
    device_pubkey: &'a str,
    issued_at_ms: i64,
    platform: &'a str,
    vault_id: &'a str,
    version: u32,
}

pub fn serialize_canonical_membership_cert(cert: &SignedMembershipCert) -> Result<String, String> {
    let canonical = CanonicalMembershipCert {
        device_id: &cert.device_id,
        device_pubkey: &cert.device_pubkey,
        issued_at_ms: cert.issued_at_ms,
        platform: &cert.platform,
        vault_id: &cert.vault_id,
        version: cert.version,
    };
    serde_json::to_string(&canonical).map_err(|e| format!("failed serializing canonical cert: {e}"))
}

pub async fn register_vault_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Extension(auth): Extension<AuthContext>,
    Json(req): Json<RegisterVaultRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);

    if req.vault_id.trim().is_empty()
        || req.device_id.trim().is_empty()
        || req.device_name.trim().is_empty()
        || !is_valid_platform(&req.platform)
    {
        return api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::SyncAdmission,
            "INVALID_VAULT_REGISTER_REQUEST",
            "Missing or invalid vault registration fields.",
            request_id,
        );
    }

    if decode_b64u_32(&req.owner_pubkey).is_err() || decode_b64u_32(&req.device_pubkey).is_err() {
        return api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::SyncAdmission,
            "INVALID_PUBLIC_KEY",
            "owner_pubkey and device_pubkey must be unpadded Base64URL 32-byte Ed25519 keys.",
            request_id,
        );
    }

    if let AuthContext::PopDevice(ref dev) = auth {
        if dev.device_id != req.device_id || dev.device_pubkey != req.device_pubkey {
            return api_error_response(
                ErrorCode::Forbidden,
                FailureStage::SyncAdmission,
                "DEVICE_IDENTITY_MISMATCH",
                "PoP device identity does not match registration request.",
                request_id,
            );
        }
    }

    let cert = &req.membership_cert;
    if cert.version != 1
        || cert.vault_id != req.vault_id
        || cert.device_id != req.device_id
        || cert.device_pubkey != req.device_pubkey
        || cert.platform != req.platform
    {
        return api_error_response(
            ErrorCode::Forbidden,
            FailureStage::SyncAdmission,
            "INVALID_MEMBERSHIP_CERT",
            "membership_cert fields do not match registration payload or version != 1.",
            request_id,
        );
    }

    let canonical = match serialize_canonical_membership_cert(cert) {
        Ok(s) => s,
        Err(err) => {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::SyncAdmission,
                "INVALID_MEMBERSHIP_CERT",
                err,
                request_id,
            );
        }
    };

    if let Err(err) =
        verify_ed25519_b64u(&req.owner_pubkey, canonical.as_bytes(), &cert.owner_signature)
    {
        return api_error_response(
            ErrorCode::Forbidden,
            FailureStage::SyncAdmission,
            "INVALID_MEMBERSHIP_SIGNATURE",
            format!("membership_cert signature verification failed: {err}"),
            request_id,
        );
    }

    let cert_json = match serde_json::to_string(cert) {
        Ok(s) => s,
        Err(err) => {
            return api_error_response(
                ErrorCode::InferenceFailed,
                FailureStage::SyncAdmission,
                "CERT_SERIALIZATION_FAILED",
                format!("Failed serializing membership_cert: {err}"),
                request_id,
            );
        }
    };

    let now_ms = current_time_ms();
    match state.sync_store.register_vault_and_device(
        &req.vault_id,
        &req.owner_pubkey,
        &req.device_id,
        &req.device_pubkey,
        req.device_name.trim(),
        &req.platform,
        &cert_json,
        now_ms,
    ) {
        Ok(scopes) => (
            StatusCode::OK,
            Json(RegisterVaultResponse {
                vault_id: req.vault_id,
                device_id: req.device_id,
                scopes,
            }),
        )
            .into_response(),
        Err(SyncStoreError::VaultOwnerMismatch) => api_error_response(
            ErrorCode::Forbidden,
            FailureStage::SyncAdmission,
            "VAULT_OWNER_MISMATCH",
            "Vault is already registered to a different owner_pubkey.",
            request_id,
        ),
        Err(SyncStoreError::Internal(err)) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}

#[derive(Deserialize)]
pub struct CreatePairingSessionRequest {
    pub mode: String,
    #[serde(default)]
    pub scopes: Option<Vec<String>>,
    #[serde(default)]
    pub vault_id: Option<String>,
    #[serde(default)]
    pub encrypted_seed_box: Option<String>,
    #[serde(default)]
    pub joiner_eph_pubkey: Option<String>,
}

pub async fn create_pairing_session_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Extension(auth): Extension<AuthContext>,
    Json(req): Json<CreatePairingSessionRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);
    let now_ms = current_time_ms();

    match req.mode.as_str() {
        "inviter" => {
            let scopes = req.scopes.unwrap_or_else(|| vec!["inference".to_string()]);
            if scopes.is_empty() || !scopes.iter().all(|s| is_valid_scope(s)) {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::SyncAdmission,
                    "INVALID_PAIRING_SCOPES",
                    "scopes must contain only 'inference' or 'yanmo.sync'.",
                    request_id,
                );
            }
            if let AuthContext::PopDevice(ref dev) = auth {
                if let Some(ref vid) = req.vault_id {
                    if dev.vault_id.as_deref() != Some(vid.as_str()) {
                        return api_error_response(
                            ErrorCode::Forbidden,
                            FailureStage::SyncAdmission,
                            "VAULT_ACCESS_DENIED",
                            "PoP device cannot create pairing session for another vault.",
                            request_id,
                        );
                    }
                }
                if scopes.iter().any(|s| s == "yanmo.sync") && !dev.has_scope("yanmo.sync") {
                    return api_error_response(
                        ErrorCode::Forbidden,
                        FailureStage::SyncAdmission,
                        "INSUFFICIENT_SCOPE",
                        "Device lacks yanmo.sync scope.",
                        request_id,
                    );
                }
            }

            match state.pairing_sessions.create_inviter(
                scopes,
                req.vault_id,
                req.encrypted_seed_box,
                now_ms,
            ) {
                Ok(created) => (StatusCode::OK, Json(created)).into_response(),
                Err(err) => api_error_response(
                    ErrorCode::InferenceFailed,
                    FailureStage::SyncAdmission,
                    "PAIRING_CREATE_FAILED",
                    err,
                    request_id,
                ),
            }
        }
        "join_wait" => {
            let Some(joiner_eph) = req.joiner_eph_pubkey.filter(|s| !s.trim().is_empty()) else {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::SyncAdmission,
                    "MISSING_JOINER_EPH_PUBKEY",
                    "joiner_eph_pubkey is required for join_wait mode.",
                    request_id,
                );
            };
            if decode_b64u_32(&joiner_eph).is_err() {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::SyncAdmission,
                    "INVALID_JOINER_EPH_PUBKEY",
                    "joiner_eph_pubkey must be unpadded Base64URL 32-byte X25519 pubkey.",
                    request_id,
                );
            }
            match state.pairing_sessions.create_join_wait(joiner_eph, now_ms) {
                Ok(created) => (StatusCode::OK, Json(created)).into_response(),
                Err(err) => api_error_response(
                    ErrorCode::InferenceFailed,
                    FailureStage::SyncAdmission,
                    "PAIRING_CREATE_FAILED",
                    err,
                    request_id,
                ),
            }
        }
        _ => api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::SyncAdmission,
            "INVALID_PAIRING_MODE",
            "mode must be 'inviter' or 'join_wait'.",
            request_id,
        ),
    }
}

pub async fn get_pairing_session_handler(
    State(state): State<AppState>,
    AxumPath(session_id): AxumPath<String>,
    headers: HeaderMap,
    Extension(auth): Extension<AuthContext>,
) -> Response {
    let request_id = extract_request_id(&headers);
    let now_ms = current_time_ms();

    let pair_code_header = headers
        .get("x-acpm-pair-code")
        .and_then(|v| v.to_str().ok())
        .map(str::trim);

    let result: Result<PairingSessionSnapshot, PairingError> = if let Some(code) = pair_code_header {
        state
            .pairing_sessions
            .read_with_pair_code(&session_id, code, now_ms)
    } else {
        match auth {
            AuthContext::LocalBearer | AuthContext::PopDevice(_) => {
                state.pairing_sessions.poll_authenticated(&session_id, now_ms)
            }
            AuthContext::Anonymous => {
                return api_error_response(
                    ErrorCode::Unauthorized,
                    FailureStage::SyncAdmission,
                    "UNAUTHORIZED_PAIRING_READ",
                    "Authentication or X-Acpm-Pair-Code is required.",
                    request_id,
                );
            }
        }
    };

    match result {
        Ok(snapshot) => (StatusCode::OK, Json(snapshot)).into_response(),
        Err(err) => pairing_error_response(err, request_id),
    }
}

#[derive(Deserialize)]
pub struct RedeemPairingRequest {
    pub session_id: String,
    pub acpm_pair_code: String,
    pub device_id: String,
    pub device_pubkey: String,
    pub device_name: String,
    pub platform: String,
    #[serde(default)]
    pub sender_eph_pubkey: Option<String>,
    #[serde(default)]
    pub encrypted_seed_box: Option<String>,
}

#[derive(Serialize)]
struct RedeemPairingResponse {
    session_id: String,
    mode: PairingMode,
    device_id: String,
    scopes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    encrypted_seed_box: Option<String>,
}

pub async fn redeem_pairing_session_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<RedeemPairingRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);
    let now_ms = current_time_ms();

    let mut registered_scopes: Vec<String> = Vec::new();
    let redeem_res = state.pairing_sessions.redeem(
        &req.session_id,
        req.acpm_pair_code.trim(),
        req.sender_eph_pubkey.clone(),
        req.encrypted_seed_box.clone(),
        now_ms,
        || {
            if req.device_id.trim().is_empty()
                || req.device_name.trim().is_empty()
                || !is_valid_platform(&req.platform)
            {
                return Err(PairingError::InvalidPayload(
                    "Invalid device_id, device_name, or platform.".to_string(),
                ));
            }
            if decode_b64u_32(&req.device_pubkey).is_err() {
                return Err(PairingError::InvalidPayload(
                    "device_pubkey must be unpadded Base64URL 32-byte Ed25519 pubkey.".to_string(),
                ));
            }
            if let Some(ref sender_eph) = req.sender_eph_pubkey {
                if decode_b64u_32(sender_eph).is_err() {
                    return Err(PairingError::InvalidPayload(
                        "sender_eph_pubkey must be unpadded Base64URL 32-byte X25519 pubkey."
                            .to_string(),
                    ));
                }
            }
            let scopes = state
                .sync_store
                .upsert_redeemed_device(
                    req.device_id.trim(),
                    &req.device_pubkey,
                    req.device_name.trim(),
                    &req.platform,
                    now_ms,
                )
                .map_err(PairingError::Internal)?;
            registered_scopes = scopes;
            Ok(())
        },
    );

    match redeem_res {
        Ok(crate::sync_state::RedeemOutcome::Inviter { encrypted_seed_box }) => (
            StatusCode::OK,
            Json(RedeemPairingResponse {
                session_id: req.session_id,
                mode: PairingMode::Inviter,
                device_id: req.device_id,
                scopes: registered_scopes,
                encrypted_seed_box,
            }),
        )
            .into_response(),
        Ok(crate::sync_state::RedeemOutcome::JoinWait) => (
            StatusCode::OK,
            Json(RedeemPairingResponse {
                session_id: req.session_id,
                mode: PairingMode::JoinWait,
                device_id: req.device_id,
                scopes: registered_scopes,
                encrypted_seed_box: None,
            }),
        )
            .into_response(),
        Err(err) => pairing_error_response(err, request_id),
    }
}

fn pairing_error_response(err: PairingError, request_id: String) -> Response {
    match err {
        PairingError::NotFound => api_error_response(
            ErrorCode::NotFound,
            FailureStage::SyncAdmission,
            "PAIRING_SESSION_NOT_FOUND",
            "Pairing session not found or expired.",
            request_id,
        ),
        PairingError::InvalidCode => api_error_response(
            ErrorCode::Unauthorized,
            FailureStage::SyncAdmission,
            "INVALID_PAIR_CODE",
            "Invalid pairing code.",
            request_id,
        ),
        PairingError::AttemptsExceeded => api_error_response(
            ErrorCode::Forbidden,
            FailureStage::SyncAdmission,
            "PAIRING_ATTEMPTS_EXCEEDED",
            "Too many invalid pairing code attempts; session invalidated.",
            request_id,
        ),
        PairingError::InvalidPayload(msg) => api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::SyncAdmission,
            "INVALID_PAIRING_PAYLOAD",
            msg,
            request_id,
        ),
        PairingError::Internal(msg) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "PAIRING_INTERNAL_ERROR",
            msg,
            request_id,
        ),
    }
}

#[derive(Serialize)]
struct DevicesListResponse {
    devices: Vec<DeviceInfo>,
}

pub async fn list_devices_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Extension(auth): Extension<AuthContext>,
) -> Response {
    let request_id = extract_request_id(&headers);
    let list_res = match auth {
        AuthContext::LocalBearer => state.sync_store.list_devices(None, None),
        AuthContext::PopDevice(ref dev) => {
            if let Some(ref vid) = dev.vault_id {
                state.sync_store.list_devices(Some(vid), None)
            } else {
                state.sync_store.list_devices(None, Some(&dev.device_id))
            }
        }
        AuthContext::Anonymous => {
            return api_error_response(
                ErrorCode::Unauthorized,
                FailureStage::SyncAdmission,
                "UNAUTHORIZED",
                "Authentication required.",
                request_id,
            );
        }
    };

    match list_res {
        Ok(devices) => (
            StatusCode::OK,
            Json(DevicesListResponse {
                devices: devices.into_iter().map(|d| d.to_device_info()).collect(),
            }),
        )
            .into_response(),
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}

#[derive(Deserialize)]
pub struct PatchDeviceRequest {
    #[serde(default)]
    pub device_name: Option<String>,
    #[serde(default)]
    pub scopes: Option<Vec<String>>,
}

pub async fn patch_device_handler(
    State(state): State<AppState>,
    AxumPath(device_id): AxumPath<String>,
    headers: HeaderMap,
    Extension(auth): Extension<AuthContext>,
    Json(req): Json<PatchDeviceRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);

    let target = match state.sync_store.get_device(&device_id) {
        Ok(Some(d)) => d,
        Ok(None) => {
            return api_error_response(
                ErrorCode::NotFound,
                FailureStage::SyncAdmission,
                "DEVICE_NOT_FOUND",
                format!("Device '{device_id}' not found."),
                request_id,
            );
        }
        Err(err) => {
            return api_error_response(
                ErrorCode::InferenceFailed,
                FailureStage::SyncAdmission,
                "SYNC_STORE_ERROR",
                err,
                request_id,
            );
        }
    };

    if let AuthContext::PopDevice(ref caller) = auth {
        if caller.vault_id.is_none() || caller.vault_id != target.vault_id {
            return api_error_response(
                ErrorCode::Forbidden,
                FailureStage::SyncAdmission,
                "VAULT_ACCESS_DENIED",
                "Caller cannot modify a device outside its vault.",
                request_id,
            );
        }
    }

    let cleaned_name = match req.device_name {
        Some(ref name) => {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::SyncAdmission,
                    "INVALID_DEVICE_NAME",
                    "device_name must not be empty.",
                    request_id,
                );
            }
            Some(trimmed.to_string())
        }
        None => None,
    };

    let cleaned_scopes = match req.scopes {
        Some(scopes) => {
            if scopes.is_empty() || !scopes.iter().all(|s| is_valid_scope(s)) {
                return api_error_response(
                    ErrorCode::InvalidRequest,
                    FailureStage::SyncAdmission,
                    "INVALID_SCOPES",
                    "scopes must contain only 'inference' or 'yanmo.sync'.",
                    request_id,
                );
            }
            let mut deduped = Vec::new();
            for s in scopes {
                if !deduped.contains(&s) {
                    deduped.push(s);
                }
            }
            Some(deduped)
        }
        None => None,
    };

    match state.sync_store.patch_device(
        &device_id,
        cleaned_name.as_deref(),
        cleaned_scopes.as_deref(),
    ) {
        Ok(Some(updated)) => (StatusCode::OK, Json(updated.to_device_info())).into_response(),
        Ok(None) => api_error_response(
            ErrorCode::NotFound,
            FailureStage::SyncAdmission,
            "DEVICE_NOT_FOUND",
            format!("Device '{device_id}' not found."),
            request_id,
        ),
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}

#[derive(Serialize)]
struct RevokeDeviceResponse {
    device_id: String,
    revoked_at_ms: i64,
}

pub async fn delete_device_handler(
    State(state): State<AppState>,
    AxumPath(device_id): AxumPath<String>,
    headers: HeaderMap,
    Extension(auth): Extension<AuthContext>,
) -> Response {
    let request_id = extract_request_id(&headers);

    let target = match state.sync_store.get_device(&device_id) {
        Ok(Some(d)) => d,
        Ok(None) => {
            return api_error_response(
                ErrorCode::NotFound,
                FailureStage::SyncAdmission,
                "DEVICE_NOT_FOUND",
                format!("Device '{device_id}' not found."),
                request_id,
            );
        }
        Err(err) => {
            return api_error_response(
                ErrorCode::InferenceFailed,
                FailureStage::SyncAdmission,
                "SYNC_STORE_ERROR",
                err,
                request_id,
            );
        }
    };

    if let AuthContext::PopDevice(ref caller) = auth {
        if caller.vault_id.is_none() || caller.vault_id != target.vault_id {
            return api_error_response(
                ErrorCode::Forbidden,
                FailureStage::SyncAdmission,
                "VAULT_ACCESS_DENIED",
                "Caller cannot revoke a device outside its vault.",
                request_id,
            );
        }
    }

    let now_ms = current_time_ms();
    match state.sync_store.revoke_device(&device_id, now_ms) {
        Ok(Some(revoked_at_ms)) => (
            StatusCode::OK,
            Json(RevokeDeviceResponse {
                device_id,
                revoked_at_ms,
            }),
        )
            .into_response(),
        Ok(None) => api_error_response(
            ErrorCode::NotFound,
            FailureStage::SyncAdmission,
            "DEVICE_NOT_FOUND",
            format!("Device '{device_id}' not found."),
            request_id,
        ),
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}

#[derive(Default, Deserialize)]
pub struct GetSyncChangesQuery {
    #[serde(default)]
    pub since_seq: Option<i64>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Serialize)]
struct GetSyncChangesResponse {
    vault_id: String,
    changes: Vec<SyncChangeRecord>,
    latest_seq: i64,
    has_more: bool,
}

pub async fn get_sync_changes_handler(
    State(state): State<AppState>,
    AxumPath(vault_id): AxumPath<String>,
    Query(query): Query<GetSyncChangesQuery>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    let since_seq = query.since_seq.unwrap_or(0).max(0);
    let limit = query.limit.unwrap_or(200).clamp(1, 500);

    match state.sync_store.get_changes(&vault_id, since_seq, limit) {
        Ok((changes, latest_seq, has_more)) => (
            StatusCode::OK,
            Json(GetSyncChangesResponse {
                vault_id,
                changes,
                latest_seq,
                has_more,
            }),
        )
            .into_response(),
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}

#[derive(Deserialize)]
pub struct PushSyncChangeItem {
    pub collection: String,
    pub record_key: String,
    pub version_hlc: String,
    #[serde(default)]
    pub origin_device_id: Option<String>,
    #[serde(default)]
    pub deleted: bool,
    pub ciphertext: String,
}

#[derive(Deserialize)]
pub struct PushSyncChangesRequest {
    #[serde(alias = "changes")]
    pub items: Vec<PushSyncChangeItem>,
}

#[derive(Serialize)]
struct PushSyncChangesResponse {
    vault_id: String,
    results: Vec<SyncPushResult>,
    latest_seq: i64,
}

pub async fn push_sync_changes_handler(
    State(state): State<AppState>,
    AxumPath(vault_id): AxumPath<String>,
    headers: HeaderMap,
    Extension(auth): Extension<AuthContext>,
    Json(req): Json<PushSyncChangesRequest>,
) -> Response {
    let request_id = extract_request_id(&headers);
    if req.items.len() > MAX_SYNC_PUSH_ITEMS {
        return api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::SyncAdmission,
            "SYNC_BATCH_TOO_LARGE",
            format!("Maximum {MAX_SYNC_PUSH_ITEMS} change items allowed per request."),
            request_id,
        );
    }

    let caller_device_id = match auth {
        AuthContext::PopDevice(ref dev) => Some(dev.device_id.clone()),
        _ => None,
    };

    let mut incoming = Vec::with_capacity(req.items.len());
    for item in req.items {
        if !matches!(item.collection.as_str(), "lexicon" | "manuscript") {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::SyncAdmission,
                "INVALID_SYNC_COLLECTION",
                "collection must be 'lexicon' or 'manuscript'.",
                request_id,
            );
        }
        if item.record_key.trim().is_empty() || item.version_hlc.trim().is_empty() {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::SyncAdmission,
                "INVALID_SYNC_RECORD",
                "record_key and version_hlc must not be empty.",
                request_id,
            );
        }
        if item.ciphertext.contains('=') {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::SyncAdmission,
                "INVALID_CIPHERTEXT_ENCODING",
                "ciphertext must be unpadded Base64URL.",
                request_id,
            );
        }
        let Ok(ciphertext) = URL_SAFE_NO_PAD.decode(&item.ciphertext) else {
            return api_error_response(
                ErrorCode::InvalidRequest,
                FailureStage::SyncAdmission,
                "INVALID_CIPHERTEXT_ENCODING",
                "ciphertext is not valid Base64URL.",
                request_id,
            );
        };
        let origin_device_id = item
            .origin_device_id
            .filter(|s| !s.trim().is_empty())
            .or_else(|| caller_device_id.clone())
            .unwrap_or_else(|| "local".to_string());

        incoming.push(IncomingSyncChange {
            collection: item.collection,
            record_key: item.record_key,
            version_hlc: item.version_hlc,
            origin_device_id,
            deleted: item.deleted,
            ciphertext,
        });
    }

    let now_ms = current_time_ms();
    match state.sync_store.push_changes(&vault_id, &incoming, now_ms) {
        Ok((results, latest_seq)) => (
            StatusCode::OK,
            Json(PushSyncChangesResponse {
                vault_id,
                results,
                latest_seq,
            }),
        )
            .into_response(),
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}

#[derive(Serialize)]
struct PutBlobResponse {
    vault_id: String,
    blob_id: String,
    size_bytes: i64,
}

pub async fn head_sync_blob_handler(
    State(state): State<AppState>,
    AxumPath((vault_id, blob_id)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    if !is_valid_blob_id(&blob_id) {
        return api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::SyncAdmission,
            "INVALID_BLOB_ID",
            "Invalid blob_id.",
            request_id,
        );
    }

    match state.sync_store.head_blob(&vault_id, &blob_id) {
        Ok(Some(size_bytes)) => {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            if let Ok(len_hv) = HeaderValue::from_str(&size_bytes.to_string()) {
                resp.headers_mut().insert(header::CONTENT_LENGTH, len_hv);
            }
            resp
        }
        Ok(None) => api_error_response(
            ErrorCode::NotFound,
            FailureStage::SyncAdmission,
            "BLOB_NOT_FOUND",
            format!("Blob '{blob_id}' not found."),
            request_id,
        ),
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}

pub async fn put_sync_blob_handler(
    State(state): State<AppState>,
    AxumPath((vault_id, blob_id)): AxumPath<(String, String)>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let request_id = extract_request_id(&headers);
    if !is_valid_blob_id(&blob_id) {
        return api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::SyncAdmission,
            "INVALID_BLOB_ID",
            "Invalid blob_id.",
            request_id,
        );
    }

    let now_ms = current_time_ms();
    match state
        .sync_store
        .put_blob(&vault_id, &blob_id, &body, now_ms)
    {
        Ok(size_bytes) => (
            StatusCode::OK,
            Json(PutBlobResponse {
                vault_id,
                blob_id,
                size_bytes,
            }),
        )
            .into_response(),
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}

pub async fn get_sync_blob_handler(
    State(state): State<AppState>,
    AxumPath((vault_id, blob_id)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let request_id = extract_request_id(&headers);
    if !is_valid_blob_id(&blob_id) {
        return api_error_response(
            ErrorCode::InvalidRequest,
            FailureStage::SyncAdmission,
            "INVALID_BLOB_ID",
            "Invalid blob_id.",
            request_id,
        );
    }

    match state.sync_store.get_blob(&vault_id, &blob_id) {
        Ok(Some(bytes)) => {
            let mut resp = Response::new(Body::from(bytes));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            resp
        }
        Ok(None) => api_error_response(
            ErrorCode::NotFound,
            FailureStage::SyncAdmission,
            "BLOB_NOT_FOUND",
            format!("Blob '{blob_id}' not found."),
            request_id,
        ),
        Err(err) => api_error_response(
            ErrorCode::InferenceFailed,
            FailureStage::SyncAdmission,
            "SYNC_STORE_ERROR",
            err,
            request_id,
        ),
    }
}
