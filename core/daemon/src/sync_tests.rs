use crate::batches::BatchManager;
use crate::diagnostics::DiagnosticsStore;
use crate::discovery::{DiscoveryGuard, RuntimeDiscovery};
use crate::downloader::DownloadManager;
use crate::identity::{sha256_hex_lower, verify_ed25519_b64u, HubIdentity};
use crate::mdns::{build_mdns_instance_name, build_txt_records, MdnsConfig};
use crate::supervisor::{RuntimeSupervisor, SupervisorConfig};
use crate::sync_http::current_time_ms;
use crate::sync_state::{NonceCache, PairingSessionStore};
use crate::sync_store::SyncStore;
use crate::voices::VoiceStore;
use crate::{build_app, AppState};
use acpm_pal::mock::MockTelemetry;
use acpm_pal::{RuntimePaths, SystemTelemetry};
use acpm_protocol::BudgetTier;
use acpm_registry::ModelRegistry;
use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use ed25519_dalek::{Signer, SigningKey};
use http_body_util::BodyExt;
use rand::rngs::OsRng;
use rand::RngCore;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tower::ServiceExt;
use uuid::Uuid;

struct TestHarness {
    app: Router,
    token: String,
    hub_identity: HubIdentity,
    paths: RuntimePaths,
    temp_dir: PathBuf,
}

impl Drop for TestHarness {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.temp_dir);
    }
}

fn new_signing_key() -> (SigningKey, String) {
    let mut seed = [0u8; 32];
    OsRng.fill_bytes(&mut seed);
    let sk = SigningKey::from_bytes(&seed);
    let pk_b64u = URL_SAFE_NO_PAD.encode(sk.verifying_key().to_bytes());
    (sk, pk_b64u)
}

fn random_b64u_32() -> String {
    let mut bytes = [0u8; 32];
    OsRng.fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

fn sign_canonical_membership_cert(
    owner_sk: &SigningKey,
    vault_id: &str,
    device_id: &str,
    device_pubkey: &str,
    platform: &str,
    issued_at_ms: i64,
) -> Value {
    let canonical = format!(
        "{{\"device_id\":{},\"device_pubkey\":{},\"issued_at_ms\":{},\"platform\":{},\"vault_id\":{},\"version\":1}}",
        serde_json::to_string(device_id).unwrap(),
        serde_json::to_string(device_pubkey).unwrap(),
        issued_at_ms,
        serde_json::to_string(platform).unwrap(),
        serde_json::to_string(vault_id).unwrap(),
    );
    let sig = owner_sk.sign(canonical.as_bytes());
    let sig_b64u = URL_SAFE_NO_PAD.encode(sig.to_bytes());
    json!({
        "version": 1,
        "vault_id": vault_id,
        "device_id": device_id,
        "device_pubkey": device_pubkey,
        "platform": platform,
        "issued_at_ms": issued_at_ms,
        "owner_signature": sig_b64u
    })
}

fn setup_harness() -> TestHarness {
    let temp_dir = std::env::temp_dir().join(format!("acpm-sync-e2e-{}", Uuid::new_v4()));
    let paths = RuntimePaths::from_data_dir(&temp_dir);
    std::fs::create_dir_all(&paths.models_dir).unwrap();
    std::fs::create_dir_all(&paths.voices_dir).unwrap();

    let token = "test-local-bearer-token-0123456789abcdef".to_string();
    let hub_identity = HubIdentity::load_or_create(&paths.hub_identity_json).unwrap();
    let sync_store = SyncStore::open(&paths.sync_db).unwrap();
    let pairing_sessions = PairingSessionStore::new();
    let nonce_cache = NonceCache::new();

    let registry = ModelRegistry::embedded_default().unwrap();
    let telemetry: Arc<dyn SystemTelemetry> = Arc::new(MockTelemetry::mac_16gb());
    let profile = telemetry.host_profile().unwrap();
    let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
    let supervisor = RuntimeSupervisor::new(
        registry,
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
    let model_updates = crate::model_updates::ModelUpdateManager::new(supervisor.clone());

    let state = AppState {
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
        hub_identity: hub_identity.clone(),
        sync_store,
        pairing_sessions,
        nonce_cache,
        sync_enabled: true,
    };

    let app = build_app(state);
    TestHarness {
        app,
        token,
        hub_identity,
        paths,
        temp_dir,
    }
}

async fn send_req(app: &Router, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    (status, headers, bytes)
}

fn verify_server_signature(
    server_pubkey: &str,
    headers: &axum::http::HeaderMap,
    expected_client_ref: &str,
    body: &[u8],
) {
    let ts = headers
        .get("x-acpm-server-timestamp")
        .expect("missing x-acpm-server-timestamp")
        .to_str()
        .unwrap();
    let sig = headers
        .get("x-acpm-server-signature")
        .expect("missing x-acpm-server-signature")
        .to_str()
        .unwrap();
    let body_hash = sha256_hex_lower(body);
    let signing_str = format!("{expected_client_ref}\n{ts}\n{body_hash}");
    verify_ed25519_b64u(server_pubkey, signing_str.as_bytes(), sig)
        .expect("server response signature must verify");
}

fn build_pop_request(
    method: Method,
    uri: &str,
    host: &str,
    device_id: &str,
    device_sk: &SigningKey,
    ts_ms: i64,
    nonce: &str,
    content_type: Option<&str>,
    body: Vec<u8>,
) -> Request<Body> {
    let body_hash = sha256_hex_lower(&body);
    let ts_str = ts_ms.to_string();
    let signing_str = format!(
        "{}\n{}\n{}\n{}\n{}",
        method.as_str().to_ascii_uppercase(),
        uri,
        body_hash,
        ts_str,
        nonce
    );
    let sig = device_sk.sign(signing_str.as_bytes());
    let sig_b64u = URL_SAFE_NO_PAD.encode(sig.to_bytes());

    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header(header::HOST, host)
        .header("X-Acpm-Device", device_id)
        .header("X-Acpm-Timestamp", ts_str)
        .header("X-Acpm-Nonce", nonce)
        .header("X-Acpm-Signature", sig_b64u);
    if let Some(ct) = content_type {
        builder = builder.header(header::CONTENT_TYPE, ct);
    }
    builder.body(Body::from(body)).unwrap()
}

#[tokio::test]
async fn task1_and_task2_runtime_json_and_mdns_match_protocol() {
    let h = setup_harness();
    let discovery = RuntimeDiscovery::new(
        "http://127.0.0.1:18790".to_string(),
        h.paths.native_ipc_path.display().to_string(),
        h.token.clone(),
        "darwin-arm64".to_string(),
    )
    .with_mdns(Some("acpm-mac.local".to_string()), 18790)
    .with_hub_identity(
        h.hub_identity.hub_instance_id.clone(),
        h.hub_identity.server_pubkey_fp.clone(),
    );

    let _guard = DiscoveryGuard::write_atomic(&h.paths.runtime_json, &discovery).unwrap();
    let raw: Value =
        serde_json::from_str(&std::fs::read_to_string(&h.paths.runtime_json).unwrap()).unwrap();
    assert_eq!(
        raw["hub_instance_id"].as_str(),
        Some(h.hub_identity.hub_instance_id.as_str())
    );
    assert_eq!(
        raw["server_pubkey_fp"].as_str(),
        Some(h.hub_identity.server_pubkey_fp.as_str())
    );
    assert_eq!(raw["server_pubkey_fp"].as_str().unwrap().len(), 16);

    let instance_name = build_mdns_instance_name(
        None,
        "acpm-mac.local",
        &h.hub_identity.hub_instance_id,
    );
    let txt = build_txt_records(&MdnsConfig {
        service_name: instance_name,
        hostname: "acpm-mac.local".to_string(),
        port: 18790,
        hub_instance_id: h.hub_identity.hub_instance_id.clone(),
        server_pubkey_fp: h.hub_identity.server_pubkey_fp.clone(),
        sync_enabled: true,
    });
    assert_eq!(txt[0], "v=1");
    assert_eq!(txt[1], format!("id={}", h.hub_identity.hub_instance_id));
    assert_eq!(txt[2], format!("fp={}", h.hub_identity.server_pubkey_fp));
    assert_eq!(txt[3], "sync=1");
    assert_eq!(txt[4], "api=/v1");
}

#[tokio::test]
async fn task4_and_task5_bearer_regression_and_hub_identity_nonce_signing() {
    let h = setup_harness();

    // 1. /healthz and /v1/models with Bearer keep working + sign response with X-AI-Request-Id
    let req_health = Request::builder()
        .method(Method::GET)
        .uri("/healthz")
        .header("X-AI-Request-Id", "req-health-1")
        .body(Body::empty())
        .unwrap();
    let (st, hdrs, body) = send_req(&h.app, req_health).await;
    assert_eq!(st, StatusCode::OK);
    verify_server_signature(&h.hub_identity.server_pubkey, &hdrs, "req-health-1", &body);

    let req_models = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header("X-AI-Request-Id", "req-models-1")
        .body(Body::empty())
        .unwrap();
    let (st, hdrs, body) = send_req(&h.app, req_models).await;
    assert_eq!(st, StatusCode::OK);
    verify_server_signature(&h.hub_identity.server_pubkey, &hdrs, "req-models-1", &body);

    // 2. GET /v1/hub/identity?nonce=... is unauthenticated and signs using query.nonce (not X-AI-Request-Id)
    let client_nonce = "abcDEF_123-xyz";
    let req_id = Request::builder()
        .method(Method::GET)
        .uri(format!("/v1/hub/identity?nonce={client_nonce}"))
        .header(header::HOST, "acpm.local:18790")
        .header("X-AI-Request-Id", "should-not-be-used-for-sig")
        .body(Body::empty())
        .unwrap();
    let (st, hdrs, body) = send_req(&h.app, req_id).await;
    assert_eq!(st, StatusCode::OK);
    verify_server_signature(&h.hub_identity.server_pubkey, &hdrs, client_nonce, &body);

    let parsed: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        parsed["hub_instance_id"].as_str(),
        Some(h.hub_identity.hub_instance_id.as_str())
    );
    assert_eq!(
        parsed["server_pubkey"].as_str(),
        Some(h.hub_identity.server_pubkey.as_str())
    );
    assert_eq!(
        parsed["server_pubkey_fp"].as_str(),
        Some(h.hub_identity.server_pubkey_fp.as_str())
    );
    assert_eq!(parsed["sync_protocol_version"].as_u64(), Some(1));
    assert_eq!(parsed["capabilities"], json!(["inference", "yanmo.sync"]));
}

#[tokio::test]
async fn task5_full_inviter_pairing_vault_register_pop_security_and_device_revocation() {
    let h = setup_harness();
    let (owner_sk, owner_pub) = new_signing_key();
    let (_mac_sk, mac_pub) = new_signing_key();
    let (pixel_sk, pixel_pub) = new_signing_key();

    let vault_id = "m5x3k9q2r7t4v8w6y1z2a3b4c5";
    let mac_id = "mac-device-1";
    let pixel_id = "pixel-device-2";
    let now_ms = current_time_ms();

    // 1. Local Mac enables vault via Bearer
    let mac_cert = sign_canonical_membership_cert(&owner_sk, vault_id, mac_id, &mac_pub, "macos", now_ms);
    let reg_body = serde_json::to_vec(&json!({
        "vault_id": vault_id,
        "owner_pubkey": owner_pub,
        "device_id": mac_id,
        "device_pubkey": mac_pub,
        "device_name": "Gu MacBook",
        "platform": "macos",
        "membership_cert": mac_cert
    }))
    .unwrap();

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/sync/vaults/register")
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(reg_body))
        .unwrap();
    let (st, _, body) = send_req(&h.app, req).await;
    assert_eq!(st, StatusCode::OK);
    let reg_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(reg_json["scopes"], json!(["inference", "yanmo.sync"]));

    // Mismatched owner_pubkey for existing vault_id must be rejected with 403
    let (evil_owner_sk, evil_owner_pub) = new_signing_key();
    let evil_cert =
        sign_canonical_membership_cert(&evil_owner_sk, vault_id, pixel_id, &pixel_pub, "android", now_ms);
    let req_hijack = Request::builder()
        .method(Method::POST)
        .uri("/v1/sync/vaults/register")
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "vault_id": vault_id,
                "owner_pubkey": evil_owner_pub,
                "device_id": pixel_id,
                "device_pubkey": pixel_pub,
                "device_name": "Evil",
                "platform": "android",
                "membership_cert": evil_cert
            }))
            .unwrap(),
        ))
        .unwrap();
    let (st, _, _) = send_req(&h.app, req_hijack).await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // 2. Inviter pairing session + 5 wrong code attempts lockout
    let create_sess_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/pairing/sessions")
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "mode": "inviter",
                "scopes": ["inference", "yanmo.sync"],
                "vault_id": vault_id,
                "encrypted_seed_box": "enc-box-payload"
            }))
            .unwrap(),
        ))
        .unwrap();
    let (st, _, body) = send_req(&h.app, create_sess_req).await;
    assert_eq!(st, StatusCode::OK);
    let sess1: Value = serde_json::from_slice(&body).unwrap();
    let sid1 = sess1["session_id"].as_str().unwrap().to_string();

    for attempt in 1..=5 {
        let bad_redeem = Request::builder()
            .method(Method::POST)
            .uri("/v1/pairing/redeem")
            .header(header::HOST, "acpm.local:18790")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::to_vec(&json!({
                    "session_id": sid1,
                    "acpm_pair_code": "00000000",
                    "device_id": pixel_id,
                    "device_pubkey": pixel_pub,
                    "device_name": "Gu Pixel",
                    "platform": "android"
                }))
                .unwrap(),
            ))
            .unwrap();
        let (st, _, _) = send_req(&h.app, bad_redeem).await;
        if attempt < 5 {
            assert_eq!(st, StatusCode::UNAUTHORIZED);
        } else {
            assert_eq!(st, StatusCode::FORBIDDEN);
        }
    }

    // Create fresh inviter session and redeem properly
    let create_sess2 = Request::builder()
        .method(Method::POST)
        .uri("/v1/pairing/sessions")
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "mode": "inviter",
                "scopes": ["inference", "yanmo.sync"],
                "vault_id": vault_id,
                "encrypted_seed_box": "enc-box-payload-2"
            }))
            .unwrap(),
        ))
        .unwrap();
    let (st, _, body) = send_req(&h.app, create_sess2).await;
    assert_eq!(st, StatusCode::OK);
    let sess2: Value = serde_json::from_slice(&body).unwrap();
    let sid2 = sess2["session_id"].as_str().unwrap().to_string();
    let code2 = sess2["acpm_pair_code"].as_str().unwrap().to_string();

    let redeem_body = serde_json::to_vec(&json!({
        "session_id": sid2,
        "acpm_pair_code": code2,
        "device_id": pixel_id,
        "device_pubkey": pixel_pub,
        "device_name": "Gu Pixel",
        "platform": "android"
    }))
    .unwrap();
    let req_redeem = Request::builder()
        .method(Method::POST)
        .uri("/v1/pairing/redeem")
        .header(header::HOST, "acpm.local:18790")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(redeem_body.clone()))
        .unwrap();
    let (st, _, body) = send_req(&h.app, req_redeem).await;
    assert_eq!(st, StatusCode::OK);
    let redeemed: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(redeemed["scopes"], json!(["inference"]));
    assert_eq!(redeemed["encrypted_seed_box"], json!("enc-box-payload-2"));

    // Second redeem of same QR code returns 404
    let req_redeem_again = Request::builder()
        .method(Method::POST)
        .uri("/v1/pairing/redeem")
        .header(header::HOST, "acpm.local:18790")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(redeem_body))
        .unwrap();
    let (st, _, _) = send_req(&h.app, req_redeem_again).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 3. Pixel with only 'inference' scope: /v1/models -> 200, /v1/sync/vaults/{id}/changes -> 403
    let ts = current_time_ms();
    let n1 = "nonce-pixel-models-1";
    let req_inf = build_pop_request(
        Method::GET,
        "/v1/models",
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        n1,
        None,
        Vec::new(),
    );
    let (st, hdrs, body) = send_req(&h.app, req_inf).await;
    assert_eq!(st, StatusCode::OK);
    verify_server_signature(&h.hub_identity.server_pubkey, &hdrs, n1, &body);

    // Replay same nonce -> 401 REPLAY_NONCE
    let req_replay = build_pop_request(
        Method::GET,
        "/v1/models",
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        n1,
        None,
        Vec::new(),
    );
    let (st, _, body) = send_req(&h.app, req_replay).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(err_json["error"]["detail"], json!("REPLAY_NONCE"));

    // Skew > 120s -> 401 TIMESTAMP_SKEW_EXCEEDED
    let req_skew = build_pop_request(
        Method::GET,
        "/v1/models",
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts - 125_000,
        "nonce-skew",
        None,
        Vec::new(),
    );
    let (st, _, body) = send_req(&h.app, req_skew).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(err_json["error"]["detail"], json!("TIMESTAMP_SKEW_EXCEEDED"));

    // Sync endpoint without yanmo.sync scope -> 403
    let req_sync_denied = build_pop_request(
        Method::GET,
        &format!("/v1/sync/vaults/{vault_id}/changes?since_seq=0&limit=50"),
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        "nonce-sync-denied",
        None,
        Vec::new(),
    );
    let (st, _, _) = send_req(&h.app, req_sync_denied).await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // Multipart raw body SHA-256 verification on /v1/audio/transcriptions (no file -> 400 after passing PoP!)
    let boundary = "----AcpmBoundaryTest";
    let multipart_body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen3-asr-1.7b\r\n--{boundary}--\r\n"
    )
    .into_bytes();
    let ct = format!("multipart/form-data; boundary={boundary}");
    let req_mp_ok = build_pop_request(
        Method::POST,
        "/v1/audio/transcriptions",
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        "nonce-mp-ok",
        Some(&ct),
        multipart_body.clone(),
    );
    let (st, _, body) = send_req(&h.app, req_mp_ok).await;
    // Middleware accepted PoP and reached handler (which rejects missing 'file' part with 400)
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(err_json["error"]["detail"], json!("MISSING_UPLOAD_FILE"));

    // Tampered multipart body with original signature -> 401 INVALID_SIGNATURE
    let mut tampered_mp = multipart_body.clone();
    tampered_mp[10] ^= 0xff;
    let body_hash_orig = sha256_hex_lower(&multipart_body);
    let ts_str = ts.to_string();
    let orig_sig = URL_SAFE_NO_PAD.encode(
        pixel_sk
            .sign(
                format!("POST\n/v1/audio/transcriptions\n{body_hash_orig}\n{ts_str}\nnonce-mp-bad")
                    .as_bytes(),
            )
            .to_bytes(),
    );
    let req_mp_bad = Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/transcriptions")
        .header(header::HOST, "acpm.local:18790")
        .header(header::CONTENT_TYPE, &ct)
        .header("X-Acpm-Device", pixel_id)
        .header("X-Acpm-Timestamp", &ts_str)
        .header("X-Acpm-Nonce", "nonce-mp-bad")
        .header("X-Acpm-Signature", orig_sig)
        .body(Body::from(tampered_mp))
        .unwrap();
    let (st, _, body) = send_req(&h.app, req_mp_bad).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(err_json["error"]["detail"], json!("INVALID_SIGNATURE"));

    // 4. Pixel activates yanmo.sync via PoP POST /v1/sync/vaults/register
    let pixel_cert =
        sign_canonical_membership_cert(&owner_sk, vault_id, pixel_id, &pixel_pub, "android", ts);
    let pixel_reg_body = serde_json::to_vec(&json!({
        "vault_id": vault_id,
        "owner_pubkey": owner_pub,
        "device_id": pixel_id,
        "device_pubkey": pixel_pub,
        "device_name": "Gu Pixel",
        "platform": "android",
        "membership_cert": pixel_cert
    }))
    .unwrap();
    let req_pixel_reg = build_pop_request(
        Method::POST,
        "/v1/sync/vaults/register",
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        "nonce-pixel-reg",
        Some("application/json"),
        pixel_reg_body,
    );
    let (st, _, body) = send_req(&h.app, req_pixel_reg).await;
    assert_eq!(st, StatusCode::OK);
    let reg_res: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(reg_res["scopes"], json!(["inference", "yanmo.sync"]));

    // Now Pixel can access its vault, but NOT another vault
    let req_sync_ok = build_pop_request(
        Method::GET,
        &format!("/v1/sync/vaults/{vault_id}/changes?since_seq=0&limit=50"),
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        "nonce-sync-ok",
        None,
        Vec::new(),
    );
    let (st, _, _) = send_req(&h.app, req_sync_ok).await;
    assert_eq!(st, StatusCode::OK);

    let req_other_vault = build_pop_request(
        Method::GET,
        "/v1/sync/vaults/other-vault-xyz/changes?since_seq=0&limit=50",
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        "nonce-other-vault",
        None,
        Vec::new(),
    );
    let (st, _, _) = send_req(&h.app, req_other_vault).await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // 5. Device management: GET /v1/devices, PATCH /v1/devices/{id}, DELETE /v1/devices/{id}
    let req_list = build_pop_request(
        Method::GET,
        "/v1/devices",
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        "nonce-list-dev",
        None,
        Vec::new(),
    );
    let (st, _, body) = send_req(&h.app, req_list).await;
    assert_eq!(st, StatusCode::OK);
    let devs: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(devs["devices"].as_array().unwrap().len(), 2);

    let req_patch = Request::builder()
        .method(Method::PATCH)
        .uri(format!("/v1/devices/{pixel_id}"))
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({ "device_name": "Gu Pixel 9 Pro" })).unwrap(),
        ))
        .unwrap();
    let (st, _, body) = send_req(&h.app, req_patch).await;
    assert_eq!(st, StatusCode::OK);
    let patched: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(patched["device_name"], json!("Gu Pixel 9 Pro"));

    let req_del = Request::builder()
        .method(Method::DELETE)
        .uri(format!("/v1/devices/{pixel_id}"))
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .body(Body::empty())
        .unwrap();
    let (st, _, body) = send_req(&h.app, req_del).await;
    assert_eq!(st, StatusCode::OK);
    let del_json: Value = serde_json::from_slice(&body).unwrap();
    assert!(del_json["revoked_at_ms"].as_i64().is_some());

    // Revoked device is immediately blocked with 403
    let req_after_revoke = build_pop_request(
        Method::GET,
        "/v1/models",
        "acpm.local:18790",
        pixel_id,
        &pixel_sk,
        ts,
        "nonce-after-revoke",
        None,
        Vec::new(),
    );
    let (st, _, _) = send_req(&h.app, req_after_revoke).await;
    assert_eq!(st, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn task5_reverse_join_wait_flow_and_phase2_phase3_endpoints() {
    let h = setup_harness();
    let (owner_sk, owner_pub) = new_signing_key();
    let (phone_sk, phone_pub) = new_signing_key();
    let (laptop_sk, laptop_pub) = new_signing_key();

    let vault_id = "vault-join-wait-1";
    let phone_id = "phone-1";
    let laptop_id = "laptop-2";
    let joiner_eph = random_b64u_32();
    let sender_eph = random_b64u_32();
    let now_ms = current_time_ms();

    // Register phone first
    let phone_cert =
        sign_canonical_membership_cert(&owner_sk, vault_id, phone_id, &phone_pub, "android", now_ms);
    let req_reg_phone = Request::builder()
        .method(Method::POST)
        .uri("/v1/sync/vaults/register")
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "vault_id": vault_id,
                "owner_pubkey": owner_pub,
                "device_id": phone_id,
                "device_pubkey": phone_pub,
                "device_name": "Phone",
                "platform": "android",
                "membership_cert": phone_cert
            }))
            .unwrap(),
        ))
        .unwrap();
    let (st, _, _) = send_req(&h.app, req_reg_phone).await;
    assert_eq!(st, StatusCode::OK);

    // 1. New laptop creates join_wait session via local Bearer
    let req_jw = Request::builder()
        .method(Method::POST)
        .uri("/v1/pairing/sessions")
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "mode": "join_wait",
                "joiner_eph_pubkey": joiner_eph
            }))
            .unwrap(),
        ))
        .unwrap();
    let (st, _, body) = send_req(&h.app, req_jw).await;
    assert_eq!(st, StatusCode::OK);
    let jw: Value = serde_json::from_slice(&body).unwrap();
    let sid = jw["session_id"].as_str().unwrap().to_string();
    let code = jw["acpm_pair_code"].as_str().unwrap().to_string();

    // 2. Phone reads joiner_eph_pubkey with X-Acpm-Pair-Code (must NOT destroy session)
    let req_phone_read = Request::builder()
        .method(Method::GET)
        .uri(format!("/v1/pairing/sessions/{sid}"))
        .header(header::HOST, "acpm.local:18790")
        .header("X-Acpm-Pair-Code", &code)
        .body(Body::empty())
        .unwrap();
    let (st, _, body) = send_req(&h.app, req_phone_read).await;
    assert_eq!(st, StatusCode::OK);
    let snap1: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(snap1["status"], json!("waiting"));
    assert_eq!(snap1["joiner_eph_pubkey"], json!(joiner_eph));

    // 3. Phone redeems join_wait delivering encrypted_seed_box
    let req_phone_redeem = Request::builder()
        .method(Method::POST)
        .uri("/v1/pairing/redeem")
        .header(header::HOST, "acpm.local:18790")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "session_id": sid,
                "acpm_pair_code": code,
                "device_id": phone_id,
                "device_pubkey": phone_pub,
                "device_name": "Phone",
                "platform": "android",
                "sender_eph_pubkey": sender_eph,
                "encrypted_seed_box": "sealed-root-seed-for-laptop"
            }))
            .unwrap(),
        ))
        .unwrap();
    let (st, _, body) = send_req(&h.app, req_phone_redeem).await;
    assert_eq!(st, StatusCode::OK);
    let redeem_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(redeem_json["mode"], json!("join_wait"));
    // Existing phone kept its yanmo.sync scope
    assert_eq!(redeem_json["scopes"], json!(["inference", "yanmo.sync"]));

    // 4. Laptop polls via authenticated local Bearer and retrieves sealed box; session is burned
    let req_laptop_poll = Request::builder()
        .method(Method::GET)
        .uri(format!("/v1/pairing/sessions/{sid}"))
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .body(Body::empty())
        .unwrap();
    let (st, _, body) = send_req(&h.app, req_laptop_poll).await;
    assert_eq!(st, StatusCode::OK);
    let fulfilled: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(fulfilled["status"], json!("fulfilled"));
    assert_eq!(fulfilled["sender_eph_pubkey"], json!(sender_eph));
    assert_eq!(
        fulfilled["encrypted_seed_box"],
        json!("sealed-root-seed-for-laptop")
    );

    // Second poll returns 404
    let req_laptop_poll2 = Request::builder()
        .method(Method::GET)
        .uri(format!("/v1/pairing/sessions/{sid}"))
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .body(Body::empty())
        .unwrap();
    let (st, _, _) = send_req(&h.app, req_laptop_poll2).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 5. Laptop activates same vault_id and exercises Phase 2 changes + Phase 3 blobs
    let laptop_cert =
        sign_canonical_membership_cert(&owner_sk, vault_id, laptop_id, &laptop_pub, "macos", now_ms);
    let req_laptop_reg = Request::builder()
        .method(Method::POST)
        .uri("/v1/sync/vaults/register")
        .header(header::HOST, "127.0.0.1:18790")
        .header(header::AUTHORIZATION, format!("Bearer {}", h.token))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "vault_id": vault_id,
                "owner_pubkey": owner_pub,
                "device_id": laptop_id,
                "device_pubkey": laptop_pub,
                "device_name": "Laptop",
                "platform": "macos",
                "membership_cert": laptop_cert
            }))
            .unwrap(),
        ))
        .unwrap();
    let (st, _, _) = send_req(&h.app, req_laptop_reg).await;
    assert_eq!(st, StatusCode::OK);

    let ts = current_time_ms();
    let cipher1 = URL_SAFE_NO_PAD.encode(b"encrypted-manuscript-v1");
    let push_body = serde_json::to_vec(&json!({
        "items": [{
            "collection": "manuscript",
            "record_key": "doc-1",
            "version_hlc": "000100-00-laptop",
            "deleted": false,
            "ciphertext": cipher1
        }]
    }))
    .unwrap();
    let req_push = build_pop_request(
        Method::POST,
        &format!("/v1/sync/vaults/{vault_id}/changes"),
        "acpm.local:18790",
        laptop_id,
        &laptop_sk,
        ts,
        "nonce-push-1",
        Some("application/json"),
        push_body,
    );
    let (st, _, body) = send_req(&h.app, req_push).await;
    assert_eq!(st, StatusCode::OK);
    let push_res: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(push_res["results"][0]["status"], json!("applied"));
    assert_eq!(push_res["latest_seq"], json!(1));

    // Phone pulls changes via PoP
    let req_pull = build_pop_request(
        Method::GET,
        &format!("/v1/sync/vaults/{vault_id}/changes?since_seq=0&limit=100"),
        "acpm.local:18790",
        phone_id,
        &phone_sk,
        ts,
        "nonce-pull-1",
        None,
        Vec::new(),
    );
    let (st, _, body) = send_req(&h.app, req_pull).await;
    assert_eq!(st, StatusCode::OK);
    let pull_res: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pull_res["changes"].as_array().unwrap().len(), 1);
    assert_eq!(pull_res["changes"][0]["ciphertext"], json!(cipher1));
    assert_eq!(pull_res["has_more"], json!(false));

    // Phase 3 blobs: PUT, HEAD, GET
    let blob_bytes = b"\x00\x01\x02encrypted-attachment-bytes\xff".to_vec();
    let req_put_blob = build_pop_request(
        Method::PUT,
        &format!("/v1/sync/vaults/{vault_id}/blobs/blob-abc-123"),
        "acpm.local:18790",
        laptop_id,
        &laptop_sk,
        ts,
        "nonce-blob-put",
        Some("application/octet-stream"),
        blob_bytes.clone(),
    );
    let (st, _, body) = send_req(&h.app, req_put_blob).await;
    assert_eq!(st, StatusCode::OK);
    let put_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(put_json["size_bytes"], json!(blob_bytes.len()));

    let req_head_blob = build_pop_request(
        Method::HEAD,
        &format!("/v1/sync/vaults/{vault_id}/blobs/blob-abc-123"),
        "acpm.local:18790",
        phone_id,
        &phone_sk,
        ts,
        "nonce-blob-head",
        None,
        Vec::new(),
    );
    let (st, hdrs, _) = send_req(&h.app, req_head_blob).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(header::CONTENT_LENGTH).unwrap().to_str().unwrap(),
        blob_bytes.len().to_string()
    );

    let req_get_blob = build_pop_request(
        Method::GET,
        &format!("/v1/sync/vaults/{vault_id}/blobs/blob-abc-123"),
        "acpm.local:18790",
        phone_id,
        &phone_sk,
        ts,
        "nonce-blob-get",
        None,
        Vec::new(),
    );
    let (st, _, body) = send_req(&h.app, req_get_blob).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body, blob_bytes);
}

#[test]
fn sync_http_recognizes_asr_stream_inference_paths() {
    assert!(crate::sync_http::is_inference_path("/v1/audio/transcriptions/stream/start"));
    assert!(crate::sync_http::is_inference_path("/v1/audio/transcriptions/stream/chunk"));
    assert!(crate::sync_http::is_inference_path("/v1/audio/transcriptions/stream/reset"));
    assert!(crate::sync_http::is_inference_path("/v1/audio/transcriptions/stream/finish"));
    assert!(crate::sync_http::is_inference_path("/v1/audio/transcriptions/stream/close"));
    assert!(crate::sync_http::is_inference_path("/v1/chat/prefill"));
    assert!(!crate::sync_http::is_inference_path("/v1/devices"));
}
