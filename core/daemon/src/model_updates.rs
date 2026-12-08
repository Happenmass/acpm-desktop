use crate::config::ModelOverrideConfig;
use crate::supervisor::RuntimeSupervisor;
use crate::weight_store::{
    compute_file_sha256, inspect_model_installation, read_installed_ledger,
    write_installed_ledger, InstalledFileRecord, InstalledLedger, ResolvedModel,
};
use acpm_protocol::{
    Capability, CheckModelUpdatesResponse, ModelEntry, ModelInstallSource, ModelUpdateSummary,
    ModelVariant,
};
use acpm_registry::{semver_satisfies, ModelRegistry, RegistryError};
use chrono::Utc;
use reqwest::{Client, Url};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tracing::{info, warn};
use uuid::Uuid;

pub const DEFAULT_REMOTE_REGISTRY_URL: &str =
    "https://raw.githubusercontent.com/Happenmass/acpm-desktop/main/manifests/registry.example.json";
pub const MAX_REMOTE_REGISTRY_BYTES: usize = 4 * 1024 * 1024;
pub const AUTO_CHECK_MODEL_UPDATES_INTERVAL: Duration = Duration::from_secs(6 * 60 * 60);

pub fn resolve_effective_registry_url(configured: Option<&str>) -> Option<String> {
    match configured.map(str::trim) {
        None | Some("") => Some(DEFAULT_REMOTE_REGISTRY_URL.to_string()),
        Some(v)
            if v.eq_ignore_ascii_case("disabled")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("none") =>
        {
            None
        }
        Some(v) => Some(v.to_string()),
    }
}

pub fn validate_registry_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Registry URL must not be empty.".to_string());
    }
    if trimmed.eq_ignore_ascii_case("disabled")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return Ok("disabled".to_string());
    }
    let parsed =
        Url::parse(trimmed).map_err(|e| format!("Invalid registry URL '{trimmed}': {e}"))?;
    let host = parsed.host_str().unwrap_or("");
    let is_loopback_http =
        parsed.scheme() == "http" && (host == "127.0.0.1" || host == "localhost");
    if parsed.scheme() != "https" && !is_loopback_http {
        return Err(format!(
            "Invalid registry URL '{trimmed}': expected https:// or loopback http:// URL."
        ));
    }
    Ok(trimmed.to_string())
}

pub fn load_initial_registry(
    cli_registry: Option<&Path>,
    cache_path: &Path,
    allow_remote_cache: bool,
) -> Result<(ModelRegistry, &'static str), RegistryError> {
    let (base, base_source) = match cli_registry {
        Some(path) => (ModelRegistry::from_file(path)?, "file"),
        None => (ModelRegistry::embedded_default()?, "embedded"),
    };

    if allow_remote_cache && cache_path.is_file() {
        if let Ok(cached) = ModelRegistry::from_file(cache_path) {
            if cached.validate().is_ok() {
                let cached_ts = cached.published_at().unwrap_or("");
                let base_ts = base.published_at().unwrap_or("");
                if !cached_ts.is_empty() && cached_ts > base_ts {
                    return Ok((cached, "remote_cached"));
                }
            }
        }
    }
    Ok((base, base_source))
}

pub fn evaluate_variant_update(
    entry: &ModelEntry,
    variant: &ModelVariant,
    resolved: &ResolvedModel,
    installed: bool,
    ledger: Option<&InstalledLedger>,
    current_runtime_version: &str,
) -> ModelUpdateSummary {
    let available_revision = variant.effective_revision();
    let all_files = variant.all_files();
    let total_bytes: u64 = all_files.iter().map(|f| f.size).sum();

    let blocked_reason = variant.min_runtime_version.as_deref().and_then(|min_ver| {
        if semver_satisfies(current_runtime_version, min_ver) {
            None
        } else {
            Some(format!(
                "需要 AcpmRuntime >= {min_ver}（当前 {current_runtime_version}）"
            ))
        }
    });

    if !installed || resolved.install_source == ModelInstallSource::NotInstalled {
        return ModelUpdateSummary {
            model_id: entry.id.clone(),
            variant_id: variant.variant_id.clone(),
            install_source: ModelInstallSource::NotInstalled,
            installed_revision: None,
            available_revision,
            update_available: false,
            download_bytes: total_bytes,
            total_bytes,
            changed_files: all_files.len(),
            reused_files: 0,
            release_notes: variant.release_notes.clone(),
            min_runtime_version: variant.min_runtime_version.clone(),
            blocked_reason,
        };
    }

    if resolved.install_source != ModelInstallSource::Managed {
        return ModelUpdateSummary {
            model_id: entry.id.clone(),
            variant_id: variant.variant_id.clone(),
            install_source: resolved.install_source,
            installed_revision: resolved.installed_revision.clone(),
            available_revision,
            update_available: false,
            download_bytes: 0,
            total_bytes,
            changed_files: 0,
            reused_files: 0,
            release_notes: variant.release_notes.clone(),
            min_runtime_version: variant.min_runtime_version.clone(),
            blocked_reason: None,
        };
    }

    let matching_ledger = ledger.filter(|l| l.variant_id == variant.variant_id);
    let installed_revision = matching_ledger
        .and_then(|l| l.revision.clone())
        .or_else(|| resolved.installed_revision.clone());

    let mut reused_files = 0usize;
    let mut changed_files = 0usize;
    let mut download_bytes = 0u64;
    let mut has_obsolete_files = false;

    if let Some(l) = matching_ledger.filter(|l| !l.file_records.is_empty()) {
        let mut by_path: HashMap<&str, &InstalledFileRecord> = HashMap::new();
        for rec in &l.file_records {
            by_path.insert(rec.path.as_str(), rec);
        }
        let expected_paths: HashSet<&str> = all_files.iter().map(|f| f.path.as_str()).collect();
        has_obsolete_files = l
            .file_records
            .iter()
            .any(|rec| !expected_paths.contains(rec.path.as_str()));

        for file in &all_files {
            let disk_size_ok = std::fs::metadata(resolved.model_dir.join(&file.path))
                .map(|m| m.is_file() && m.len() == file.size)
                .unwrap_or(false);
            let hash_matches = by_path.get(file.path.as_str()).is_some_and(|rec| {
                rec.size == file.size && rec.sha256.eq_ignore_ascii_case(&file.sha256)
            });
            if disk_size_ok && hash_matches {
                reused_files += 1;
            } else {
                changed_files += 1;
                download_bytes = download_bytes.saturating_add(file.size);
            }
        }
    } else {
        // Legacy v1 ledger (no SHA-256 records yet) or untracked managed directory:
        // check size presence conservatively until background backfill hashes files.
        for file in &all_files {
            let disk_size_ok = std::fs::metadata(resolved.model_dir.join(&file.path))
                .map(|m| m.is_file() && m.len() == file.size)
                .unwrap_or(false);
            if disk_size_ok {
                reused_files += 1;
            } else {
                changed_files += 1;
                download_bytes = download_bytes.saturating_add(file.size);
            }
        }
    }

    let raw_update_needed = if all_files.is_empty() {
        false
    } else {
        changed_files > 0 || has_obsolete_files
    };

    let update_available = raw_update_needed && blocked_reason.is_none();

    ModelUpdateSummary {
        model_id: entry.id.clone(),
        variant_id: variant.variant_id.clone(),
        install_source: ModelInstallSource::Managed,
        installed_revision,
        available_revision,
        update_available,
        download_bytes,
        total_bytes,
        changed_files,
        reused_files,
        release_notes: variant.release_notes.clone(),
        min_runtime_version: variant.min_runtime_version.clone(),
        blocked_reason: if raw_update_needed { blocked_reason } else { None },
    }
}

pub async fn backfill_legacy_ledgers_if_needed(
    registry: &ModelRegistry,
    platform: &str,
    models_dir: &Path,
    overrides: &BTreeMap<String, ModelOverrideConfig>,
) {
    let mut targets: Vec<(String, ModelVariant, std::path::PathBuf)> = Vec::new();
    for entry in registry.models() {
        if entry.capability == Capability::Diarization {
            continue;
        }
        let Ok((resolved, installed)) = inspect_model_installation(
            registry,
            platform,
            models_dir,
            overrides,
            &entry.id,
            None,
            None,
        ) else {
            continue;
        };
        if !installed || resolved.install_source != ModelInstallSource::Managed {
            continue;
        }
        let needs_backfill = read_installed_ledger(&resolved.model_dir)
            .filter(|l| l.variant_id == resolved.variant.variant_id)
            .map(|l| l.file_records.is_empty())
            .unwrap_or(true);
        if needs_backfill && !resolved.variant.all_files().is_empty() {
            targets.push((entry.id.clone(), resolved.variant, resolved.model_dir));
        }
    }

    if targets.is_empty() {
        return;
    }

    let _ = tokio::task::spawn_blocking(move || {
        for (model_id, variant, dir) in targets {
            let mut records = Vec::new();
            let mut file_names = Vec::new();
            let mut all_match = true;
            for file in variant.all_files() {
                let p = dir.join(&file.path);
                let Ok(meta) = std::fs::metadata(&p) else {
                    all_match = false;
                    continue;
                };
                if !meta.is_file() {
                    all_match = false;
                    continue;
                }
                let Ok(sha) = compute_file_sha256(&p) else {
                    all_match = false;
                    continue;
                };
                if meta.len() != file.size || !sha.eq_ignore_ascii_case(&file.sha256) {
                    all_match = false;
                }
                file_names.push(file.path.clone());
                records.push(InstalledFileRecord {
                    path: file.path.clone(),
                    size: meta.len(),
                    sha256: sha,
                });
            }
            let ledger = InstalledLedger {
                model_id,
                variant_id: variant.variant_id.clone(),
                revision: if all_match {
                    Some(variant.effective_revision())
                } else {
                    None
                },
                completed_at: Utc::now().to_rfc3339(),
                files: file_names,
                file_records: records,
            };
            let _ = write_installed_ledger(&dir, &ledger);
        }
    })
    .await;
}

#[derive(Clone)]
pub struct ModelUpdateManager {
    supervisor: RuntimeSupervisor,
    check_lock: Arc<Mutex<()>>,
}

impl ModelUpdateManager {
    pub fn new(supervisor: RuntimeSupervisor) -> Self {
        Self {
            supervisor,
            check_lock: Arc::new(Mutex::new(())),
        }
    }

    fn build_http_client(&self) -> Result<Client, String> {
        let mut builder = Client::builder()
            .user_agent(concat!("acpmd/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(25));

        let configured_proxy = self.supervisor.download_proxy().or_else(|| {
            std::env::var("ACPM_DOWNLOAD_PROXY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });

        if let Some(proxy_url) = configured_proxy {
            let proxy = reqwest::Proxy::all(&proxy_url)
                .map_err(|e| format!("Invalid download proxy '{proxy_url}': {e}"))?
                .no_proxy(reqwest::NoProxy::from_string("127.0.0.1,localhost,::1"));
            builder = builder.proxy(proxy);
        }

        builder
            .build()
            .map_err(|e| format!("Failed creating HTTP client: {e}"))
    }

    pub fn cached_report(&self) -> CheckModelUpdatesResponse {
        self.supervisor.current_model_updates_report()
    }

    pub async fn check_updates(&self, refresh_remote: bool) -> CheckModelUpdatesResponse {
        let _guard = self.check_lock.lock().await;
        let mut remote_refreshed = false;
        let mut remote_error: Option<String> = None;

        if refresh_remote {
            if let Some(url) = resolve_effective_registry_url(self.supervisor.registry_url().as_deref()) {
                match self.fetch_and_apply_remote_registry(&url).await {
                    Ok(applied) => {
                        remote_refreshed = applied;
                        if applied {
                            info!(registry_url = %url, "refreshed remote model registry manifest");
                        }
                    }
                    Err(err) => {
                        warn!(registry_url = %url, error = %err, "failed refreshing remote model registry");
                        remote_error = Some(err);
                    }
                }
            }
        }

        let registry = self.supervisor.registry();
        let platform = self.supervisor.profile().platform.clone();
        let models_dir = self.supervisor.paths().models_dir.clone();
        let overrides = self.supervisor.model_overrides_snapshot();
        backfill_legacy_ledgers_if_needed(&registry, &platform, &models_dir, &overrides).await;

        let report = self
            .supervisor
            .record_model_updates_check(remote_refreshed, remote_error);
        report
    }

    async fn fetch_and_apply_remote_registry(&self, url: &str) -> Result<bool, String> {
        let validated_url = validate_registry_url(url)?;
        let client = self.build_http_client()?;
        let resp = client
            .get(&validated_url)
            .send()
            .await
            .map_err(|e| format!("Request to '{validated_url}' failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Remote manifest returned HTTP {}",
                resp.status().as_u16()
            ));
        }
        if let Some(len) = resp.content_length() {
            if len as usize > MAX_REMOTE_REGISTRY_BYTES {
                return Err(format!(
                    "Remote manifest exceeds max size ({len} bytes > {MAX_REMOTE_REGISTRY_BYTES})"
                ));
            }
        }
        let body = resp
            .bytes()
            .await
            .map_err(|e| format!("Failed reading remote manifest body: {e}"))?;
        if body.len() > MAX_REMOTE_REGISTRY_BYTES {
            return Err(format!(
                "Remote manifest exceeds max size ({} bytes > {MAX_REMOTE_REGISTRY_BYTES})",
                body.len()
            ));
        }
        let text = std::str::from_utf8(&body)
            .map_err(|e| format!("Remote manifest is not valid UTF-8: {e}"))?;
        let next_reg = ModelRegistry::from_json_str(text)
            .map_err(|e| format!("Failed parsing remote manifest: {e}"))?;
        next_reg.validate()?;

        let active_reg = self.supervisor.registry();
        let current_ts = active_reg.published_at().unwrap_or("");
        let next_ts = next_reg.published_at().unwrap_or("");
        if !current_ts.is_empty() && (next_ts.is_empty() || next_ts < current_ts) {
            info!(
                current_published_at = %current_ts,
                remote_published_at = %next_ts,
                "remote registry manifest is older than active manifest; keeping active manifest"
            );
            return Ok(false);
        }

        let cache_path = self.supervisor.paths().registry_cache_json.clone();
        if let Some(parent) = cache_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating cache dir {}: {e}", parent.display()))?;
        }
        let tmp = cache_path.with_extension(format!("tmp.{}", Uuid::new_v4()));
        std::fs::write(&tmp, &body)
            .map_err(|e| format!("Failed writing temp registry cache: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, &cache_path)
            .map_err(|e| format!("Failed promoting registry cache {}: {e}", cache_path.display()))?;

        self.supervisor.replace_registry(next_reg, "remote_cached");
        Ok(true)
    }

    pub fn start_periodic_task(&self) -> tokio::task::JoinHandle<()> {
        let mgr = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(20)).await;
            let mut interval = tokio::time::interval(AUTO_CHECK_MODEL_UPDATES_INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            interval.tick().await;
            loop {
                if mgr.supervisor.auto_check_model_updates() {
                    let _ = mgr.check_updates(true).await;
                }
                interval.tick().await;
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::DiagnosticsStore;
    use crate::supervisor::SupervisorConfig;
    use acpm_pal::mock::MockTelemetry;
    use acpm_pal::{RuntimePaths, SystemTelemetry};
    use acpm_protocol::BudgetTier;
    use axum::routing::get;
    use axum::Router;
    use sha2::{Digest, Sha256};
    use tokio::net::TcpListener;

    fn sha256_hex(data: &[u8]) -> String {
        let digest = Sha256::digest(data);
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    fn build_manifest(
        published_at: &str,
        revision: &str,
        sha: &str,
        size: usize,
        min_runtime: Option<&str>,
    ) -> String {
        let min_rt_line = min_runtime
            .map(|v| format!(r#""min_runtime_version": "{v}","#))
            .unwrap_or_default();
        format!(
            r#"{{
  "schema_version": 1,
  "manifest_revision": "{revision}",
  "published_at": "{published_at}",
  "models": [
    {{
      "id": "speech-vad-pyannote",
      "capability": "vad",
      "display_name": "Test VAD",
      "description": "Test",
      "features": {{"supports_cot": false, "supports_prompt_cache": false, "supports_voice_clone": false}},
      "lifecycle": {{"default_priority": "normal", "idle_timeout_sec": 300, "pin_policy": "auto"}},
      "variants": [
        {{
          "variant_id": "any-cpu-onnx",
          "platform": "any",
          "accelerator": "cpu",
          "engine": "onnx",
          "revision": "{revision}",
          "release_notes": "Upgrade to {revision}",
          {min_rt_line}
          "compute_slot": {{"type": "cpu"}},
          "footprint": {{"unified_mb": 140, "system_ram_mb": 140}},
          "disk_mb": 1,
          "files": [
            {{
              "path": "segmentation.onnx",
              "size": {size},
              "sha256": "{sha}",
              "url": "https://example.invalid/segmentation.onnx"
            }}
          ]
        }}
      ]
    }}
  ]
}}"#
        )
    }

    fn make_supervisor(tmp: &Path, manifest_json: &str) -> RuntimeSupervisor {
        let reg = ModelRegistry::from_json_str(manifest_json).unwrap();
        let paths = RuntimePaths::from_data_dir(tmp);
        let diag = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        RuntimeSupervisor::new(
            reg,
            MockTelemetry::mac_16gb().host_profile().unwrap(),
            paths,
            Arc::new(MockTelemetry::mac_16gb()),
            diag,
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
        )
    }

    #[tokio::test]
    async fn detects_updates_across_v2_ledger_legacy_backfill_local_override_and_remote_refresh() {
        let tmp = std::env::temp_dir().join(format!("acpm-mu-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let v1_bytes = b"vad-weights-v1".to_vec();
        let v1_sha = sha256_hex(&v1_bytes);
        let v2_bytes = b"vad-weights-v2-updated".to_vec();
        let v2_sha = sha256_hex(&v2_bytes);

        // Serve a v2 remote manifest over loopback HTTP.
        let remote_manifest = build_manifest("2099-01-03T00:00:00Z", "v2", &v2_sha, v2_bytes.len(), None);
        let remote_body = remote_manifest.clone();
        let app = Router::new().route(
            "/registry.json",
            get(move || {
                let body = remote_body.clone();
                async move { body }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let initial_manifest = build_manifest("2099-01-02T00:00:00Z", "v1", &v1_sha, v1_bytes.len(), None);
        let sup = make_supervisor(&tmp, &initial_manifest);
        sup.configure_registry_updates(
            Some(format!("http://{addr}/registry.json")),
            "embedded",
            true,
        );

        // Seed a legacy v1 .complete.json WITHOUT file_records inside managed dir.
        let managed_dir = tmp.join("models/speech-vad-pyannote/any-cpu-onnx");
        std::fs::create_dir_all(&managed_dir).unwrap();
        std::fs::write(managed_dir.join("segmentation.onnx"), &v1_bytes).unwrap();
        std::fs::write(
            managed_dir.join(".complete.json"),
            serde_json::json!({
                "model_id": "speech-vad-pyannote",
                "variant_id": "any-cpu-onnx",
                "completed_at": "2099-01-02T00:00:00Z",
                "files": ["segmentation.onnx"]
            })
            .to_string(),
        )
        .unwrap();

        let mgr = ModelUpdateManager::new(sup.clone());

        // 1. Local check without remote refresh backfills legacy ledger as v1 and reports up-to-date.
        let r1 = mgr.check_updates(false).await;
        assert_eq!(r1.updates_available, 0);
        assert_eq!(r1.models[0].installed_revision.as_deref(), Some("v1"));
        assert_eq!(r1.models[0].install_source, ModelInstallSource::Managed);

        // 2. Refresh remote manifest -> writes registry.cached.json, swaps RwLock, detects update!
        let r2 = mgr.check_updates(true).await;
        assert!(r2.remote_refreshed);
        assert_eq!(r2.registry_source, "remote_cached");
        assert!(sup.paths().registry_cache_json.is_file());
        assert_eq!(r2.updates_available, 1);
        assert!(r2.models[0].update_available);
        assert_eq!(r2.models[0].available_revision, "v2");
        assert_eq!(r2.models[0].download_bytes, v2_bytes.len() as u64);

        // 3. Reload initial registry from disk cache confirms newer published_at is selected
        //    both when no --registry path is passed and when an older --registry file is passed.
        let (reloaded_reg, reloaded_src) =
            load_initial_registry(None, &sup.paths().registry_cache_json, true).unwrap();
        assert_eq!(reloaded_src, "remote_cached");
        assert_eq!(reloaded_reg.published_at(), Some("2099-01-03T00:00:00Z"));

        let older_cli_path = tmp.join("cli-registry.json");
        std::fs::write(&older_cli_path, &initial_manifest).unwrap();
        let (reloaded_cli, reloaded_cli_src) = load_initial_registry(
            Some(&older_cli_path),
            &sup.paths().registry_cache_json,
            true,
        )
        .unwrap();
        assert_eq!(reloaded_cli_src, "remote_cached");
        assert_eq!(reloaded_cli.published_at(), Some("2099-01-03T00:00:00Z"));

        let (disabled_cli, disabled_cli_src) = load_initial_registry(
            Some(&older_cli_path),
            &sup.paths().registry_cache_json,
            false,
        )
        .unwrap();
        assert_eq!(disabled_cli_src, "file");
        assert_eq!(disabled_cli.published_at(), Some("2099-01-02T00:00:00Z"));

        // 3b. Stale remote manifest (older or missing published_at) does not downgrade active registry.
        let stale_manifest =
            build_manifest("2099-01-01T00:00:00Z", "v0", &v1_sha, v1_bytes.len(), None);
        let stale_app = Router::new().route(
            "/stale.json",
            get(move || {
                let body = stale_manifest.clone();
                async move { body }
            }),
        );
        let stale_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stale_addr = stale_listener.local_addr().unwrap();
        let stale_srv = tokio::spawn(async move {
            let _ = axum::serve(stale_listener, stale_app).await;
        });
        sup.configure_registry_updates(
            Some(format!("http://{stale_addr}/stale.json")),
            "remote_cached",
            true,
        );
        let r_stale = mgr.check_updates(true).await;
        assert!(!r_stale.remote_refreshed);
        assert!(r_stale.remote_error.is_none());
        assert_eq!(
            sup.registry().published_at(),
            Some("2099-01-03T00:00:00Z")
        );
        assert_eq!(r_stale.models[0].available_revision, "v2");
        stale_srv.abort();

        // 4. Local override protects external weights (update_available = false).
        let ext_dir = tmp.join("external-vad");
        std::fs::create_dir_all(&ext_dir).unwrap();
        std::fs::write(ext_dir.join("segmentation.onnx"), &v1_bytes).unwrap();
        let reg_ref = sup.registry();
        let (_, variant) = reg_ref
            .resolve_variant("speech-vad-pyannote", "darwin-arm64", None)
            .unwrap();
        let resolved_ext = ResolvedModel {
            entry: reg_ref.find_model("speech-vad-pyannote").unwrap().clone(),
            variant: variant.clone(),
            model_dir: ext_dir,
            mtp_dir: None,
            install_source: ModelInstallSource::LocalOverride,
            installed_revision: None,
            idle_timeout_sec: 300,
            pin_policy: acpm_protocol::PinPolicy::Auto,
        };
        let ext_summary = evaluate_variant_update(
            &resolved_ext.entry,
            &variant,
            &resolved_ext,
            true,
            None,
            "0.2.6",
        );
        assert!(!ext_summary.update_available);
        assert_eq!(ext_summary.install_source, ModelInstallSource::LocalOverride);

        // 5. min_runtime_version newer than current version blocks update cleanly.
        let blocked_manifest =
            build_manifest("2099-01-04T00:00:00Z", "v3", &v2_sha, v2_bytes.len(), Some("9.9.9"));
        let blocked_reg = ModelRegistry::from_json_str(&blocked_manifest).unwrap();
        let (b_entry, b_var) = blocked_reg
            .resolve_variant("speech-vad-pyannote", "darwin-arm64", None)
            .unwrap();
        let b_resolved = ResolvedModel {
            entry: b_entry.clone(),
            variant: b_var.clone(),
            model_dir: managed_dir.clone(),
            mtp_dir: None,
            install_source: ModelInstallSource::Managed,
            installed_revision: Some("v1".to_string()),
            idle_timeout_sec: 300,
            pin_policy: acpm_protocol::PinPolicy::Auto,
        };
        let ledger = read_installed_ledger(&managed_dir);
        let blocked_summary = evaluate_variant_update(
            b_entry,
            b_var,
            &b_resolved,
            true,
            ledger.as_ref(),
            "0.2.6",
        );
        assert!(!blocked_summary.update_available);
        assert!(blocked_summary
            .blocked_reason
            .as_deref()
            .unwrap_or("")
            .contains("9.9.9"));

        srv.abort();
        sup.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
