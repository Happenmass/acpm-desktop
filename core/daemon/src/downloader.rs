use crate::supervisor::{RequestContext, RuntimeSupervisor};
use crate::weight_store::{
    compute_file_sha256, inspect_model_installation, read_installed_ledger, write_installed_ledger,
    InstalledFileRecord, InstalledLedger,
};
use acpm_protocol::{
    ApiError, Capability, ErrorCode, FailureStage, ModelDownloadState, ModelDownloadStatus,
    ModelFile,
};
use acpm_registry::{semver_satisfies, ModelRegistry, RegistryError};
use chrono::Utc;
use futures_util::StreamExt;
use reqwest::{header, Client, StatusCode};
#[cfg(test)]
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::sync::watch;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub enum DownloadError {
    InvalidRequest { code: &'static str, message: String },
    NotFound { code: &'static str, message: String },
    NotImplemented { code: &'static str, message: String },
    UnsupportedPlatform { message: String },
    Internal { code: &'static str, message: String },
}

impl DownloadError {
    pub fn into_api_error(self, request_id: &str) -> ApiError {
        match self {
            Self::InvalidRequest { code, message } => ApiError::new(
                ErrorCode::InvalidRequest,
                FailureStage::ModelPrepare,
                code,
                message,
                request_id,
            ),
            Self::NotFound { code, message } => ApiError::new(
                ErrorCode::NotFound,
                FailureStage::ModelPrepare,
                code,
                message,
                request_id,
            ),
            Self::NotImplemented { code, message } => ApiError::new(
                ErrorCode::NotImplemented,
                FailureStage::HttpAdmission,
                code,
                message,
                request_id,
            ),
            Self::UnsupportedPlatform { message } => ApiError::new(
                ErrorCode::UnsupportedPlatform,
                FailureStage::ModelPrepare,
                "UNSUPPORTED_PLATFORM",
                message,
                request_id,
            ),
            Self::Internal { code, message } => ApiError::new(
                ErrorCode::InferenceFailed,
                FailureStage::ModelPrepare,
                code,
                message,
                request_id,
            ),
        }
    }
}

struct DownloadEntry {
    state: Mutex<ModelDownloadState>,
    cancel_tx: watch::Sender<bool>,
}

impl DownloadEntry {
    fn snapshot(&self) -> ModelDownloadState {
        self.state.lock().unwrap().clone()
    }

    fn update_and_emit<F>(&self, supervisor: &RuntimeSupervisor, f: F) -> ModelDownloadState
    where
        F: FnOnce(&mut ModelDownloadState),
    {
        let snap = {
            let mut st = self.state.lock().unwrap();
            f(&mut st);
            st.updated_at = Utc::now().to_rfc3339();
            st.clone()
        };
        supervisor.emit_download_progress(&snap);
        snap
    }
}

#[derive(Clone)]
pub struct DownloadManager {
    supervisor: RuntimeSupervisor,
    tasks: Arc<Mutex<BTreeMap<String, Arc<DownloadEntry>>>>,
}

fn format_reqwest_error(err: &reqwest::Error) -> String {
    let mut parts = vec![err.to_string()];
    let mut current: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(err);
    while let Some(source) = current {
        let text = source.to_string();
        if !text.is_empty() && !parts.iter().any(|existing| existing.contains(&text)) {
            parts.push(text);
        }
        current = source.source();
    }
    parts.join(": ")
}

impl DownloadManager {
    pub fn new(supervisor: RuntimeSupervisor) -> Self {
        Self {
            supervisor,
            tasks: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    fn build_http_client(&self) -> Result<Client, String> {
        let mut builder = Client::builder()
            .user_agent(concat!("acpmd/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(20));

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
            .map_err(|e| format!("Failed creating HTTP client: {}", format_reqwest_error(&e)))
    }

    pub fn list_downloads(&self) -> Vec<ModelDownloadState> {
        self.tasks
            .lock()
            .unwrap()
            .values()
            .map(|e| e.snapshot())
            .collect()
    }

    pub fn get_download(&self, model_id: &str) -> Option<ModelDownloadState> {
        self.tasks
            .lock()
            .unwrap()
            .get(model_id)
            .map(|e| e.snapshot())
    }

    pub fn start_download(
        &self,
        model_id: &str,
        quant: Option<String>,
        request_id: String,
        caller: String,
    ) -> Result<ModelDownloadState, DownloadError> {
        self.start_task(model_id, quant, false, false, request_id, caller)
    }

    pub fn start_update(
        &self,
        model_id: &str,
        quant: Option<String>,
        switch_to_managed: bool,
        request_id: String,
        caller: String,
    ) -> Result<ModelDownloadState, DownloadError> {
        self.start_task(
            model_id,
            quant,
            switch_to_managed,
            true,
            request_id,
            caller,
        )
    }

    fn start_task(
        &self,
        model_id: &str,
        quant: Option<String>,
        switch_to_managed: bool,
        reject_local_override: bool,
        request_id: String,
        caller: String,
    ) -> Result<ModelDownloadState, DownloadError> {
        let platform = self.supervisor.profile().platform.clone();
        let reg = self.supervisor.registry();
        let effective_quant: Option<String> = quant.or_else(|| {
            let overrides = self.supervisor.model_overrides_snapshot();
            inspect_model_installation(
                &reg,
                &platform,
                &self.supervisor.paths().models_dir,
                &overrides,
                model_id,
                None,
                None,
            )
            .ok()
            .and_then(|(resolved, _)| resolved.variant.quant)
            .or_else(|| overrides.get(model_id).and_then(|ov| ov.quant.clone()))
        });
        let (entry, variant) = reg
            .resolve_variant(model_id, &platform, effective_quant.as_deref())
            .map_err(|e| match e {
                RegistryError::ModelNotFound(id) => DownloadError::NotFound {
                    code: "UNKNOWN_MODEL_ID",
                    message: format!("Model '{id}' is not registered."),
                },
                RegistryError::UnsupportedPlatform {
                    model_id,
                    platform,
                } => DownloadError::UnsupportedPlatform {
                    message: format!("No compatible variant of '{model_id}' for '{platform}'."),
                },
                other => DownloadError::Internal {
                    code: "REGISTRY_ERROR",
                    message: other.to_string(),
                },
            })?;

        if entry.capability == Capability::Diarization {
            return Err(DownloadError::NotImplemented {
                code: "DIARIZATION_DEFERRED",
                message: "Speaker diarization is deferred in the current phase; only VAD is enabled."
                    .to_string(),
            });
        }
        let all_files: Vec<ModelFile> = variant.all_files().into_iter().cloned().collect();
        if all_files.is_empty() {
            return Err(DownloadError::InvalidRequest {
                code: "NO_VARIANT_FILES",
                message: format!(
                    "Variant '{}' has no downloadable files declared.",
                    variant.variant_id
                ),
            });
        }
        if let Some(min_ver) = variant.min_runtime_version.as_deref() {
            let cur_ver = env!("CARGO_PKG_VERSION");
            if !semver_satisfies(cur_ver, min_ver) {
                return Err(DownloadError::InvalidRequest {
                    code: "RUNTIME_UPGRADE_REQUIRED",
                    message: format!(
                        "Model '{}' requires AcpmRuntime >= {min_ver} (current {cur_ver}).",
                        entry.id
                    ),
                });
            }
        }
        if reject_local_override
            && self.supervisor.is_external_model_path(&entry.id)
            && !switch_to_managed
        {
            return Err(DownloadError::InvalidRequest {
                code: "LOCAL_OVERRIDE_PROTECTED",
                message: format!(
                    "Model '{}' uses an external local path; set switch_to_managed=true to replace it with a daemon-managed copy.",
                    entry.id
                ),
            });
        }

        if let Some(existing) = self.tasks.lock().unwrap().get(model_id).cloned() {
            let cur = existing.snapshot();
            if matches!(
                cur.status,
                ModelDownloadStatus::Queued
                    | ModelDownloadStatus::Downloading
                    | ModelDownloadStatus::Verifying
            ) {
                return Ok(cur);
            }
        }

        let variant_id = variant.variant_id.clone();
        let revision = variant.effective_revision();
        let variant_dir =
            ModelRegistry::variant_dir(&self.supervisor.paths().models_dir, &entry.id, variant);
        let staging_dir = self
            .supervisor
            .paths()
            .models_dir
            .join(&entry.id)
            .join(format!(".staging-{variant_id}"));
        let total_bytes: u64 = all_files.iter().map(|f| f.size).sum();
        let files_total = all_files.len();

        let initial = ModelDownloadState {
            model_id: entry.id.clone(),
            variant_id: variant_id.clone(),
            status: ModelDownloadStatus::Queued,
            downloaded_bytes: 0,
            total_bytes,
            current_file: all_files.first().map(|f| f.path.clone()),
            files_completed: 0,
            files_total,
            sha256_verified: false,
            error: None,
            updated_at: Utc::now().to_rfc3339(),
        };

        let (cancel_tx, cancel_rx) = watch::channel(false);
        let dl_entry = Arc::new(DownloadEntry {
            state: Mutex::new(initial.clone()),
            cancel_tx,
        });
        self.tasks
            .lock()
            .unwrap()
            .insert(entry.id.clone(), Arc::clone(&dl_entry));
        self.supervisor.emit_download_progress(&initial);

        let mgr = self.clone();
        let model_id_owned = entry.id.clone();
        tokio::spawn(async move {
            mgr.run_download_task(
                model_id_owned,
                variant_id,
                revision,
                all_files,
                variant_dir,
                staging_dir,
                switch_to_managed,
                request_id,
                caller,
                dl_entry,
                cancel_rx,
            )
            .await;
        });

        Ok(initial)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_download_task(
        self,
        model_id: String,
        variant_id: String,
        revision: String,
        files: Vec<ModelFile>,
        variant_dir: PathBuf,
        staging_dir: PathBuf,
        switch_to_managed: bool,
        request_id: String,
        caller: String,
        entry: Arc<DownloadEntry>,
        mut cancel_rx: watch::Receiver<bool>,
    ) {
        if let Err(err) = std::fs::create_dir_all(&staging_dir) {
            entry.update_and_emit(&self.supervisor, |st| {
                st.status = ModelDownloadStatus::Failed;
                st.error = Some(format!(
                    "Failed creating staging directory {}: {err}",
                    staging_dir.display()
                ));
            });
            return;
        }

        let client = match self.build_http_client() {
            Ok(c) => c,
            Err(err_msg) => {
                entry.update_and_emit(&self.supervisor, |st| {
                    st.status = ModelDownloadStatus::Failed;
                    st.error = Some(err_msg);
                });
                return;
            }
        };

        let existing_ledger = read_installed_ledger(&variant_dir)
            .filter(|l| l.variant_id == variant_id);
        let ledger_by_path: HashMap<String, InstalledFileRecord> = existing_ledger
            .as_ref()
            .map(|l| {
                l.file_records
                    .iter()
                    .map(|r| (r.path.clone(), r.clone()))
                    .collect()
            })
            .unwrap_or_default();

        let mut completed_prefix_bytes = 0u64;
        for (idx, file_spec) in files.iter().enumerate() {
            if *cancel_rx.borrow() {
                entry.update_and_emit(&self.supervisor, |st| {
                    st.status = ModelDownloadStatus::Cancelled;
                });
                return;
            }

            let rel_path = match validate_safe_rel_path(&file_spec.path) {
                Ok(p) => p,
                Err(msg) => {
                    entry.update_and_emit(&self.supervisor, |st| {
                        st.status = ModelDownloadStatus::Failed;
                        st.error = Some(msg);
                    });
                    return;
                }
            };
            let dest_path = staging_dir.join(&rel_path);
            let part_path = partial_file_path(&dest_path);

            if let Some(parent) = dest_path.parent() {
                if let Err(err) = std::fs::create_dir_all(parent) {
                    entry.update_and_emit(&self.supervisor, |st| {
                        st.status = ModelDownloadStatus::Failed;
                        st.error = Some(format!("Failed creating file parent dir: {err}"));
                    });
                    return;
                }
            }

            // 1. Skip files already staged cleanly with verified size & SHA-256.
            if let Ok(meta) = std::fs::metadata(&dest_path) {
                if meta.is_file() && meta.len() == file_spec.size {
                    let check_path = dest_path.clone();
                    let expected_sha = file_spec.sha256.clone();
                    let matches = tokio::task::spawn_blocking(move || {
                        compute_file_sha256(&check_path)
                            .map(|h| h.eq_ignore_ascii_case(&expected_sha))
                            .unwrap_or(false)
                    })
                    .await
                    .unwrap_or(false);
                    if matches {
                        completed_prefix_bytes += file_spec.size;
                        entry.update_and_emit(&self.supervisor, |st| {
                            st.status = ModelDownloadStatus::Downloading;
                            st.downloaded_bytes = completed_prefix_bytes;
                            st.current_file = Some(file_spec.path.clone());
                            st.files_completed = idx + 1;
                        });
                        continue;
                    }
                    let _ = std::fs::remove_file(&dest_path);
                }
            }

            // 2. Reuse unchanged file from current installed variant_dir via hard link (fallback copy).
            let existing_live = variant_dir.join(&rel_path);
            if let Ok(live_meta) = std::fs::metadata(&existing_live) {
                if live_meta.is_file() && live_meta.len() == file_spec.size {
                    let ledger_ok = ledger_by_path.get(&file_spec.path).is_some_and(|rec| {
                        rec.size == file_spec.size
                            && rec.sha256.eq_ignore_ascii_case(&file_spec.sha256)
                    });
                    let check_live = existing_live.clone();
                    let expected_sha = file_spec.sha256.clone();
                    let live_matches = if ledger_ok {
                        true
                    } else {
                        tokio::task::spawn_blocking(move || {
                            compute_file_sha256(&check_live)
                                .map(|h| h.eq_ignore_ascii_case(&expected_sha))
                                .unwrap_or(false)
                        })
                        .await
                        .unwrap_or(false)
                    };
                    if live_matches {
                        let linked = std::fs::hard_link(&existing_live, &dest_path).is_ok()
                            || std::fs::copy(&existing_live, &dest_path).is_ok();
                        if linked {
                            completed_prefix_bytes += file_spec.size;
                            entry.update_and_emit(&self.supervisor, |st| {
                                st.status = ModelDownloadStatus::Downloading;
                                st.downloaded_bytes = completed_prefix_bytes;
                                st.current_file = Some(file_spec.path.clone());
                                st.files_completed = idx + 1;
                            });
                            continue;
                        }
                    }
                }
            }

            // Migrate any pre-existing legacy .part file from variant_dir to staging_dir for Range resume.
            let legacy_part = partial_file_path(&existing_live);
            if !part_path.exists() && legacy_part.is_file() {
                if std::fs::rename(&legacy_part, &part_path).is_err() {
                    if std::fs::copy(&legacy_part, &part_path).is_ok() {
                        let _ = std::fs::remove_file(&legacy_part);
                    }
                }
            }

            let outcome = self
                .download_single_file(
                    &client,
                    &model_id,
                    file_spec,
                    &dest_path,
                    &part_path,
                    completed_prefix_bytes,
                    idx,
                    &request_id,
                    &caller,
                    &entry,
                    &mut cancel_rx,
                )
                .await;

            match outcome {
                FileOutcome::Completed => {
                    completed_prefix_bytes += file_spec.size;
                    entry.update_and_emit(&self.supervisor, |st| {
                        st.downloaded_bytes = completed_prefix_bytes;
                        st.files_completed = idx + 1;
                    });
                }
                FileOutcome::Cancelled => {
                    entry.update_and_emit(&self.supervisor, |st| {
                        st.status = ModelDownloadStatus::Cancelled;
                    });
                    return;
                }
                FileOutcome::Failed(err_msg) => {
                    entry.update_and_emit(&self.supervisor, |st| {
                        st.status = ModelDownloadStatus::Failed;
                        st.error = Some(err_msg);
                    });
                    return;
                }
            }
        }

        let expected_rel_paths: std::collections::HashSet<PathBuf> = files
            .iter()
            .filter_map(|f| validate_safe_rel_path(&f.path).ok())
            .collect();
        prune_unexpected_staging_entries(&staging_dir, &expected_rel_paths);

        let ledger = InstalledLedger {
            model_id: model_id.clone(),
            variant_id: variant_id.clone(),
            revision: Some(revision),
            completed_at: Utc::now().to_rfc3339(),
            files: files.iter().map(|f| f.path.clone()).collect(),
            file_records: files
                .iter()
                .map(|f| InstalledFileRecord {
                    path: f.path.clone(),
                    size: f.size,
                    sha256: f.sha256.to_ascii_lowercase(),
                })
                .collect(),
        };
        if let Err(err) = write_installed_ledger(&staging_dir, &ledger) {
            entry.update_and_emit(&self.supervisor, |st| {
                st.status = ModelDownloadStatus::Failed;
                st.error = Some(format!("Failed writing .complete.json: {err}"));
            });
            return;
        }

        entry.update_and_emit(&self.supervisor, |st| {
            st.status = ModelDownloadStatus::Verifying;
            st.current_file = Some("switching weights".to_string());
        });

        if !self.supervisor.drain_and_unload_for_update(&model_id).await {
            entry.update_and_emit(&self.supervisor, |st| {
                st.status = ModelDownloadStatus::Failed;
                st.error = Some(format!(
                    "MODEL_BUSY_FOR_UPDATE: Model '{model_id}' is busy with active requests; retry once idle."
                ));
            });
            return;
        }

        if let Some(parent) = variant_dir.parent() {
            if let Err(err) = std::fs::create_dir_all(parent) {
                entry.update_and_emit(&self.supervisor, |st| {
                    st.status = ModelDownloadStatus::Failed;
                    st.error = Some(format!(
                        "Failed creating model parent dir {}: {err}",
                        parent.display()
                    ));
                });
                return;
            }
        }

        let backup_dir = variant_dir.with_file_name(format!(
            ".backup-{variant_id}-{}",
            Uuid::new_v4()
        ));
        let had_existing = variant_dir.exists();
        if had_existing {
            if let Err(err) = std::fs::rename(&variant_dir, &backup_dir) {
                entry.update_and_emit(&self.supervisor, |st| {
                    st.status = ModelDownloadStatus::Failed;
                    st.error = Some(format!(
                        "Failed preparing backup dir {}: {err}",
                        backup_dir.display()
                    ));
                });
                return;
            }
        }

        if let Err(err) = std::fs::rename(&staging_dir, &variant_dir) {
            if had_existing {
                let _ = std::fs::rename(&backup_dir, &variant_dir);
            }
            entry.update_and_emit(&self.supervisor, |st| {
                st.status = ModelDownloadStatus::Failed;
                st.error = Some(format!(
                    "Failed promoting staged directory into {}: {err}",
                    variant_dir.display()
                ));
            });
            return;
        }

        if had_existing && backup_dir.exists() {
            let _ = std::fs::remove_dir_all(&backup_dir);
        }

        if switch_to_managed {
            if let Err(err) = self.supervisor.clear_model_path_override(&model_id) {
                entry.update_and_emit(&self.supervisor, |st| {
                    st.status = ModelDownloadStatus::Failed;
                    st.error = Some(format!(
                        "Weights updated, but failed clearing local path override: {err}"
                    ));
                });
                return;
            }
        }

        let _ = self.supervisor.record_model_updates_check(false, None);

        entry.update_and_emit(&self.supervisor, |st| {
            st.status = ModelDownloadStatus::Completed;
            st.downloaded_bytes = st.total_bytes.max(completed_prefix_bytes);
            st.files_completed = st.files_total;
            st.sha256_verified = true;
            st.current_file = None;
            st.error = None;
        });
    }

    #[allow(clippy::too_many_arguments)]
    async fn download_single_file(
        &self,
        client: &Client,
        model_id: &str,
        file_spec: &ModelFile,
        dest_path: &Path,
        part_path: &Path,
        base_bytes: u64,
        file_idx: usize,
        request_id: &str,
        caller: &str,
        entry: &Arc<DownloadEntry>,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> FileOutcome {
        let mut existing_len = std::fs::metadata(part_path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len())
            .unwrap_or(0);
        if existing_len > file_spec.size {
            let _ = std::fs::remove_file(part_path);
            existing_len = 0;
        }

        if existing_len < file_spec.size {
            let mut req_builder = client.get(&file_spec.url);
            if existing_len > 0 {
                req_builder = req_builder.header(header::RANGE, format!("bytes={existing_len}-"));
            }

            let resp = match tokio::select! {
                r = req_builder.send() => Some(r),
                _ = cancel_rx.changed() => None,
            } {
                Some(Ok(r)) => r,
                Some(Err(e)) => {
                    return FileOutcome::Failed(format!(
                        "HTTP request failed for '{}': {}",
                        file_spec.path,
                        format_reqwest_error(&e)
                    ));
                }
                None => return FileOutcome::Cancelled,
            };

            let status = resp.status();
            let (mut file, mut written) = if status == StatusCode::PARTIAL_CONTENT && existing_len > 0
            {
                let f = match tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(part_path)
                    .await
                {
                    Ok(f) => f,
                    Err(e) => return FileOutcome::Failed(format!("Failed opening part file: {e}")),
                };
                (f, existing_len)
            } else if status.is_success() {
                let f = match tokio::fs::File::create(part_path).await {
                    Ok(f) => f,
                    Err(e) => return FileOutcome::Failed(format!("Failed creating part file: {e}")),
                };
                (f, 0u64)
            } else {
                return FileOutcome::Failed(format!(
                    "Download failed for '{}' with HTTP status {}",
                    file_spec.path, status
                ));
            };

            entry.update_and_emit(&self.supervisor, |st| {
                st.status = ModelDownloadStatus::Downloading;
                st.downloaded_bytes = base_bytes + written;
                st.current_file = Some(file_spec.path.clone());
                st.files_completed = file_idx;
            });

            let mut stream = resp.bytes_stream();
            let mut last_emit_at = Instant::now();
            let mut last_emit_bytes = written;

            loop {
                tokio::select! {
                    changed = cancel_rx.changed() => {
                        if changed.is_ok() && *cancel_rx.borrow() {
                            let _ = file.flush().await;
                            return FileOutcome::Cancelled;
                        }
                    }
                    chunk_opt = stream.next() => {
                        match chunk_opt {
                            Some(Ok(chunk)) => {
                                if let Err(e) = file.write_all(&chunk).await {
                                    return FileOutcome::Failed(format!("Disk write failed for '{}': {e}", file_spec.path));
                                }
                                written += chunk.len() as u64;
                                if written.saturating_sub(last_emit_bytes) >= 256 * 1024 || last_emit_at.elapsed() >= Duration::from_millis(250) {
                                    last_emit_bytes = written;
                                    last_emit_at = Instant::now();
                                    entry.update_and_emit(&self.supervisor, |st| {
                                        st.status = ModelDownloadStatus::Downloading;
                                        st.downloaded_bytes = base_bytes + written;
                                    });
                                }
                            }
                            Some(Err(e)) => {
                                let _ = file.flush().await;
                                return FileOutcome::Failed(format!(
                                    "Download stream error for '{}': {}",
                                    file_spec.path,
                                    format_reqwest_error(&e)
                                ));
                            }
                            None => break,
                        }
                    }
                }
            }

            if let Err(e) = file.flush().await {
                return FileOutcome::Failed(format!("Failed flushing '{}': {e}", file_spec.path));
            }
            drop(file);
        }

        if *cancel_rx.borrow() {
            return FileOutcome::Cancelled;
        }

        entry.update_and_emit(&self.supervisor, |st| {
            st.status = ModelDownloadStatus::Verifying;
            st.downloaded_bytes = base_bytes + file_spec.size;
            st.current_file = Some(file_spec.path.clone());
        });

        let actual_len = std::fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
        if actual_len != file_spec.size {
            let _ = std::fs::remove_file(part_path);
            let msg = format!(
                "SIZE_MISMATCH for '{}': expected {} bytes, got {} bytes.",
                file_spec.path, file_spec.size, actual_len
            );
            self.supervisor.record_external_failure(
                request_id,
                caller,
                Some(model_id),
                "model_download",
                FailureStage::ModelPrepare,
                ErrorCode::InvalidRequest,
                "SIZE_MISMATCH",
                &msg,
            );
            return FileOutcome::Failed(msg);
        }

        let check_part = part_path.to_path_buf();
        let actual_sha = match tokio::task::spawn_blocking(move || compute_file_sha256(&check_part))
            .await
        {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => {
                let _ = std::fs::remove_file(part_path);
                return FileOutcome::Failed(format!("Failed hashing '{}': {e}", file_spec.path));
            }
            Err(e) => {
                let _ = std::fs::remove_file(part_path);
                return FileOutcome::Failed(format!("Hash task panicked: {e}"));
            }
        };

        if !actual_sha.eq_ignore_ascii_case(&file_spec.sha256) {
            let _ = std::fs::remove_file(part_path);
            let msg = format!(
                "SHA256_MISMATCH for '{}': expected {}, got {}.",
                file_spec.path, file_spec.sha256, actual_sha
            );
            self.supervisor.record_external_failure(
                request_id,
                caller,
                Some(model_id),
                "model_download",
                FailureStage::ModelPrepare,
                ErrorCode::InvalidRequest,
                "SHA256_MISMATCH",
                &msg,
            );
            return FileOutcome::Failed(msg);
        }

        if let Err(e) = std::fs::rename(part_path, dest_path) {
            return FileOutcome::Failed(format!(
                "Failed promoting '{}' into place: {e}",
                file_spec.path
            ));
        }

        FileOutcome::Completed
    }

    pub fn cancel_download(&self, model_id: &str) -> Result<ModelDownloadState, DownloadError> {
        let entry = self
            .tasks
            .lock()
            .unwrap()
            .get(model_id)
            .cloned()
            .ok_or_else(|| DownloadError::NotFound {
                code: "DOWNLOAD_NOT_FOUND",
                message: format!("No download task found for '{model_id}'."),
            })?;
        let current = entry.snapshot();
        if matches!(
            current.status,
            ModelDownloadStatus::Completed
                | ModelDownloadStatus::Failed
                | ModelDownloadStatus::Cancelled
        ) {
            return Ok(current);
        }
        let _ = entry.cancel_tx.send(true);
        Ok(entry.update_and_emit(&self.supervisor, |st| {
            st.status = ModelDownloadStatus::Cancelled;
        }))
    }

    pub fn cancel_all_active(&self) {
        let entries: Vec<Arc<DownloadEntry>> =
            self.tasks.lock().unwrap().values().cloned().collect();
        for entry in entries {
            let _ = entry.cancel_tx.send(true);
        }
    }

    pub async fn delete_model(
        &self,
        model_id: &str,
        quant: Option<&str>,
        ctx: &RequestContext,
    ) -> Result<(), DownloadError> {
        let Some(_entry) = self.supervisor.registry().find_model(model_id) else {
            return Err(DownloadError::NotFound {
                code: "UNKNOWN_MODEL_ID",
                message: format!("Model '{model_id}' is not registered."),
            });
        };

        let _ = self.cancel_download(model_id);
        let managed_root = self.supervisor.paths().models_dir.join(model_id);

        if self.supervisor.is_external_model_path(model_id) && !managed_root.exists() {
            return Err(DownloadError::InvalidRequest {
                code: "EXTERNAL_MODEL_PATH_PROTECTED",
                message: format!(
                    "Model '{model_id}' points to an external local path; only daemon-managed downloads under '{}' can be deleted.",
                    self.supervisor.paths().models_dir.display()
                ),
            });
        }

        let _ = self.supervisor.unload_model(model_id, ctx).await;

        if let Some(q) = quant {
            if let Ok((_, variant)) = self.supervisor.registry().resolve_variant(
                model_id,
                &self.supervisor.profile().platform,
                Some(q),
            ) {
                let vdir = ModelRegistry::variant_dir(
                    &self.supervisor.paths().models_dir,
                    model_id,
                    variant,
                );
                if vdir.exists() {
                    std::fs::remove_dir_all(&vdir).map_err(|e| DownloadError::Internal {
                        code: "MODEL_DELETE_FAILED",
                        message: format!("Failed deleting '{}': {e}", vdir.display()),
                    })?;
                }
                let sdir = managed_root.join(format!(".staging-{}", variant.variant_id));
                if sdir.exists() {
                    let _ = std::fs::remove_dir_all(&sdir);
                }
            }
            if managed_root.is_dir() {
                let is_empty = std::fs::read_dir(&managed_root)
                    .map(|mut it| it.next().is_none())
                    .unwrap_or(false);
                if is_empty {
                    let _ = std::fs::remove_dir(&managed_root);
                }
            }
        } else if managed_root.exists() {
            std::fs::remove_dir_all(&managed_root).map_err(|e| DownloadError::Internal {
                code: "MODEL_DELETE_FAILED",
                message: format!("Failed deleting '{}': {e}", managed_root.display()),
            })?;
        }

        self.tasks.lock().unwrap().remove(model_id);
        Ok(())
    }
}

enum FileOutcome {
    Completed,
    Cancelled,
    Failed(String),
}

fn prune_unexpected_staging_entries(
    staging_dir: &Path,
    expected_rel_paths: &std::collections::HashSet<PathBuf>,
) {
    fn walk(
        root: &Path,
        dir: &Path,
        expected: &std::collections::HashSet<PathBuf>,
    ) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(rel) = path.strip_prefix(root) else {
                continue;
            };
            if path.is_dir() {
                walk(root, &path, expected);
                let empty = std::fs::read_dir(&path)
                    .map(|mut it| it.next().is_none())
                    .unwrap_or(false);
                if empty {
                    let _ = std::fs::remove_dir(&path);
                }
            } else if rel != Path::new(".complete.json") && !expected.contains(rel) {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    walk(staging_dir, staging_dir, expected_rel_paths);
}

fn partial_file_path(dest: &Path) -> PathBuf {
    let fname = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.bin");
    dest.with_file_name(format!("{fname}.part"))
}

fn validate_safe_rel_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Empty model file path in manifest.".to_string());
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        return Err(format!("Absolute path forbidden in model manifest: '{trimmed}'"));
    }
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(p) => clean.push(p),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Path traversal forbidden in manifest: '{trimmed}'"));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("Invalid relative file path: '{trimmed}'"));
    }
    Ok(clean)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelOverrideConfig;
    use crate::diagnostics::DiagnosticsStore;
    use crate::supervisor::SupervisorConfig;
    use acpm_pal::mock::MockTelemetry;
    use acpm_pal::{RuntimePaths, SystemTelemetry};
    use acpm_protocol::{BudgetTier, Priority};
    use axum::body::Body;
    use axum::extract::State as AxumState;
    use axum::http::{HeaderMap as AxumHeaders, Response};
    use axum::routing::get;
    use axum::Router;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::net::TcpListener;

    #[derive(Clone)]
    struct RangeServerState {
        payload: Arc<Vec<u8>>,
        saw_range_resume: Arc<AtomicBool>,
    }

    async fn serve_weights(
        AxumState(state): AxumState<RangeServerState>,
        headers: AxumHeaders,
    ) -> Response<Body> {
        if let Some(range_val) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
            if let Some(rest) = range_val.strip_prefix("bytes=") {
                if let Some(start_str) = rest.strip_suffix('-') {
                    if let Ok(start) = start_str.parse::<usize>() {
                        if start < state.payload.len() {
                            state.saw_range_resume.store(true, Ordering::SeqCst);
                            let slice = state.payload[start..].to_vec();
                            let total = state.payload.len();
                            return Response::builder()
                                .status(StatusCode::PARTIAL_CONTENT)
                                .header(
                                    header::CONTENT_RANGE,
                                    format!("bytes {start}-{}/{total}", total - 1),
                                )
                                .body(Body::from(slice))
                                .unwrap();
                        }
                    }
                }
            }
        }
        Response::builder()
            .status(StatusCode::OK)
            .body(Body::from(state.payload.as_ref().clone()))
            .unwrap()
    }

    fn sha256_hex(data: &[u8]) -> String {
        let digest = Sha256::digest(data);
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    fn test_manifest_json(url: &str, size: usize, sha256: &str) -> String {
        format!(
            r#"{{
  "schema_version": 1,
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
          "compute_slot": {{"type": "cpu"}},
          "footprint": {{"unified_mb": 140, "system_ram_mb": 140}},
          "disk_mb": 1,
          "files": [
            {{
              "path": "segmentation.onnx",
              "size": {size},
              "sha256": "{sha256}",
              "url": "{url}"
            }}
          ]
        }}
      ]
    }}
  ]
}}"#
        )
    }

    async fn spawn_range_server(payload: Vec<u8>) -> (String, Arc<AtomicBool>, tokio::task::JoinHandle<()>) {
        let saw_range = Arc::new(AtomicBool::new(false));
        let st = RangeServerState {
            payload: Arc::new(payload),
            saw_range_resume: Arc::clone(&saw_range),
        };
        let app = Router::new()
            .route("/segmentation.onnx", get(serve_weights))
            .with_state(st);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}/segmentation.onnx"), saw_range, handle)
    }

    fn make_supervisor(tmp: &Path, manifest_json: &str) -> RuntimeSupervisor {
        let registry = ModelRegistry::from_json_str(manifest_json).unwrap();
        let paths = RuntimePaths::from_data_dir(tmp);
        let diagnostics = Arc::new(DiagnosticsStore::open(&paths.diagnostics_db));
        RuntimeSupervisor::new(
            registry,
            MockTelemetry::mac_16gb().host_profile().unwrap(),
            paths,
            Arc::new(MockTelemetry::mac_16gb()),
            diagnostics,
            SupervisorConfig {
                runtime_cli_overrides: BTreeMap::new(),
                runtime_file_overrides: BTreeMap::new(),
                worker_sam2_script: None,
                model_overrides: BTreeMap::<String, ModelOverrideConfig>::new(),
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
    async fn resumes_partial_download_and_verifies_sha256_then_deletes() {
        let tmp = std::env::temp_dir().join(format!("acpm-dl-ok-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let payload: Vec<u8> = (0..128 * 1024).map(|i| (i % 251) as u8).collect();
        let expected_sha = sha256_hex(&payload);
        let (url, saw_range, srv_handle) = spawn_range_server(payload.clone()).await;

        let manifest = test_manifest_json(&url, payload.len(), &expected_sha);
        let supervisor = make_supervisor(&tmp, &manifest);
        let downloader = DownloadManager::new(supervisor.clone());

        // Seed first half as an interrupted .part file to exercise HTTP Range resume.
        let vdir = tmp.join("models/speech-vad-pyannote/any-cpu-onnx");
        std::fs::create_dir_all(&vdir).unwrap();
        let half = payload.len() / 2;
        std::fs::write(vdir.join("segmentation.onnx.part"), &payload[..half]).unwrap();

        let started = downloader
            .start_download(
                "speech-vad-pyannote",
                None,
                "dl-1".to_string(),
                "test".to_string(),
            )
            .unwrap();
        assert_eq!(started.model_id, "speech-vad-pyannote");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let final_st = loop {
            let st = downloader.get_download("speech-vad-pyannote").unwrap();
            if matches!(
                st.status,
                ModelDownloadStatus::Completed
                    | ModelDownloadStatus::Failed
                    | ModelDownloadStatus::Cancelled
            ) {
                break st;
            }
            assert!(tokio::time::Instant::now() < deadline, "download timed out");
            tokio::time::sleep(Duration::from_millis(20)).await;
        };

        assert_eq!(final_st.status, ModelDownloadStatus::Completed);
        assert!(final_st.sha256_verified);
        assert!(saw_range.load(Ordering::SeqCst));
        assert_eq!(std::fs::read(vdir.join("segmentation.onnx")).unwrap(), payload);
        assert!(vdir.join(".complete.json").is_file());
        assert!(!vdir.join("segmentation.onnx.part").exists());

        let models = supervisor.list_models_status();
        assert!(models.iter().find(|m| m.id == "speech-vad-pyannote").unwrap().installed);

        let ctx = RequestContext {
            request_id: "del-1".to_string(),
            caller: "test".to_string(),
            priority: Priority::Normal,
        };
        downloader
            .delete_model("speech-vad-pyannote", None, &ctx)
            .await
            .unwrap();
        assert!(!tmp.join("models/speech-vad-pyannote").exists());

        srv_handle.abort();
        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn rejects_sha256_mismatch_and_cleans_corrupt_part_file() {
        let tmp = std::env::temp_dir().join(format!("acpm-dl-bad-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let payload = vec![7u8; 4096];
        let (url, _, srv_handle) = spawn_range_server(payload.clone()).await;
        let bad_sha = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        let manifest = test_manifest_json(&url, payload.len(), bad_sha);
        let supervisor = make_supervisor(&tmp, &manifest);
        let downloader = DownloadManager::new(supervisor.clone());

        downloader
            .start_download(
                "speech-vad-pyannote",
                None,
                "dl-bad".to_string(),
                "test".to_string(),
            )
            .unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let final_st = loop {
            let st = downloader.get_download("speech-vad-pyannote").unwrap();
            if matches!(
                st.status,
                ModelDownloadStatus::Completed
                    | ModelDownloadStatus::Failed
                    | ModelDownloadStatus::Cancelled
            ) {
                break st;
            }
            assert!(tokio::time::Instant::now() < deadline, "download timed out");
            tokio::time::sleep(Duration::from_millis(20)).await;
        };

        assert_eq!(final_st.status, ModelDownloadStatus::Failed);
        assert!(final_st
            .error
            .as_deref()
            .unwrap_or("")
            .contains("SHA256_MISMATCH"));
        let vdir = tmp.join("models/speech-vad-pyannote/any-cpu-onnx");
        assert!(!vdir.join("segmentation.onnx.part").exists());
        assert!(!vdir.join("segmentation.onnx").exists());
        assert!(!vdir.join(".complete.json").exists());
        assert_eq!(supervisor.recent_failures(5)[0].detail, "SHA256_MISMATCH");

        srv_handle.abort();
        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn format_reqwest_error_includes_underlying_connect_cause() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let err = Client::new()
            .get(format!("http://{addr}/model.int8.onnx"))
            .send()
            .await
            .unwrap_err();
        let formatted = format_reqwest_error(&err);
        let lower = formatted.to_ascii_lowercase();
        assert!(
            lower.contains("error sending request for url"),
            "unexpected formatted error: {formatted}"
        );
        assert!(
            lower.contains("connect") || lower.contains("refused") || lower.contains("os error"),
            "expected underlying cause in formatted error, got: {formatted}"
        );
    }

    #[tokio::test]
    async fn incremental_update_reuses_unchanged_downloads_mtp_prunes_obsolete_and_preserves_rollback() {
        use std::sync::atomic::AtomicUsize;

        let tmp = std::env::temp_dir().join(format!("acpm-dl-inc-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let shared_cfg = b"{\"shared\":true}".to_vec();
        let shared_sha = sha256_hex(&shared_cfg);
        let weight_v2 = b"llm-weights-v2-bytes".to_vec();
        let weight_v2_sha = sha256_hex(&weight_v2);
        let mtp_v2 = b"mtp-drafter-v2-bytes".to_vec();
        let mtp_v2_sha = sha256_hex(&mtp_v2);

        let cfg_hits = Arc::new(AtomicUsize::new(0));
        let cfg_hits_srv = Arc::clone(&cfg_hits);
        let shared_srv = shared_cfg.clone();
        let weight_srv = weight_v2.clone();
        let mtp_srv = mtp_v2.clone();

        let app = Router::new()
            .route(
                "/config.json",
                get(move || {
                    let hits = Arc::clone(&cfg_hits_srv);
                    let data = shared_srv.clone();
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        data
                    }
                }),
            )
            .route("/model.safetensors", get(move || async move { weight_srv.clone() }))
            .route("/mtp/model.safetensors", get(move || async move { mtp_srv.clone() }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let vdir = tmp.join("models/yanmo-correct-4b-cot/darwin-arm64-mlx-8bit");
        std::fs::create_dir_all(&vdir).unwrap();
        std::fs::write(vdir.join("config.json"), &shared_cfg).unwrap();
        std::fs::write(vdir.join("model.safetensors"), b"old-v1-weight").unwrap();
        std::fs::write(vdir.join("obsolete-shard.safetensors"), b"remove-me").unwrap();
        crate::weight_store::write_installed_ledger(
            &vdir,
            &crate::weight_store::InstalledLedger {
                model_id: "yanmo-correct-4b-cot".to_string(),
                variant_id: "darwin-arm64-mlx-8bit".to_string(),
                revision: Some("v1".to_string()),
                completed_at: "2026-12-07T00:00:00Z".to_string(),
                files: vec![
                    "config.json".to_string(),
                    "model.safetensors".to_string(),
                    "obsolete-shard.safetensors".to_string(),
                ],
                file_records: vec![crate::weight_store::InstalledFileRecord {
                    path: "config.json".to_string(),
                    size: shared_cfg.len() as u64,
                    sha256: shared_sha.clone(),
                }],
            },
        )
        .unwrap();

        let manifest = format!(
            r#"{{
  "schema_version": 1,
  "manifest_revision": "2026-12-08",
  "published_at": "2026-12-08T00:00:00Z",
  "models": [
    {{
      "id": "yanmo-correct-4b-cot",
      "capability": "llm",
      "display_name": "Yanmo 4B",
      "description": "Test",
      "features": {{"supports_cot": true, "supports_prompt_cache": true}},
      "lifecycle": {{"default_priority": "interactive", "idle_timeout_sec": 300, "pin_policy": "auto"}},
      "variants": [
        {{
          "variant_id": "darwin-arm64-mlx-4bit",
          "platform": "darwin-arm64",
          "accelerator": "mlx",
          "quant": "4bit",
          "engine": "mlx-swift",
          "compute_slot": {{"type": "gpu", "device_id": 0}},
          "footprint": {{"unified_mb": 2950}},
          "disk_mb": 100,
          "files": [
            {{"path": "config.json", "size": 1024, "sha256": "0000000000000000000000000000000000000000000000000000000000000000", "url": "https://models.example.invalid/4bit/config.json"}}
          ]
        }},
        {{
          "variant_id": "darwin-arm64-mlx-8bit",
          "platform": "darwin-arm64",
          "accelerator": "mlx",
          "quant": "8bit",
          "engine": "mlx-swift",
          "revision": "v2",
          "compute_slot": {{"type": "gpu", "device_id": 0}},
          "footprint": {{"unified_mb": 4000}},
          "disk_mb": 100,
          "files": [
            {{"path": "config.json", "size": {}, "sha256": "{shared_sha}", "url": "http://{addr}/config.json"}},
            {{"path": "model.safetensors", "size": {}, "sha256": "{weight_v2_sha}", "url": "http://{addr}/model.safetensors"}}
          ],
          "mtp_files": [
            {{"path": "mtp/model.safetensors", "size": {}, "sha256": "{mtp_v2_sha}", "url": "http://{addr}/mtp/model.safetensors"}}
          ]
        }}
      ]
    }}
  ]
}}"#,
            shared_cfg.len(),
            weight_v2.len(),
            mtp_v2.len(),
        );

        let supervisor = make_supervisor(&tmp, &manifest);
        let downloader = DownloadManager::new(supervisor.clone());

        let started = downloader
            .start_update(
                "yanmo-correct-4b-cot",
                None,
                false,
                "upd-1".to_string(),
                "test".to_string(),
            )
            .unwrap();
        assert_eq!(started.variant_id, "darwin-arm64-mlx-8bit");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let final_st = loop {
            let st = downloader.get_download("yanmo-correct-4b-cot").unwrap();
            if matches!(
                st.status,
                ModelDownloadStatus::Completed
                    | ModelDownloadStatus::Failed
                    | ModelDownloadStatus::Cancelled
            ) {
                break st;
            }
            assert!(tokio::time::Instant::now() < deadline, "update timed out");
            tokio::time::sleep(Duration::from_millis(20)).await;
        };

        assert_eq!(final_st.status, ModelDownloadStatus::Completed);
        assert_eq!(cfg_hits.load(Ordering::SeqCst), 0, "unchanged config.json must be reused via link without HTTP");
        assert_eq!(std::fs::read(vdir.join("model.safetensors")).unwrap(), weight_v2);
        assert_eq!(std::fs::read(vdir.join("mtp/model.safetensors")).unwrap(), mtp_v2);
        assert!(!vdir.join("obsolete-shard.safetensors").exists());
        let ledger = crate::weight_store::read_installed_ledger(&vdir).unwrap();
        assert_eq!(ledger.revision.as_deref(), Some("v2"));
        assert_eq!(ledger.file_records.len(), 3);

        // Next, verify failed update does NOT overwrite live v2 files.
        let bad_manifest = manifest.replace(&weight_v2_sha, "0000000000000000000000000000000000000000000000000000000000000000").replace("\"v2\"", "\"v3\"");
        supervisor.replace_registry(ModelRegistry::from_json_str(&bad_manifest).unwrap(), "remote_cached");
        downloader
            .start_update(
                "yanmo-correct-4b-cot",
                Some("8bit".to_string()),
                false,
                "upd-bad".to_string(),
                "test".to_string(),
            )
            .unwrap();
        let deadline2 = tokio::time::Instant::now() + Duration::from_secs(10);
        let bad_st = loop {
            let st = downloader.get_download("yanmo-correct-4b-cot").unwrap();
            if matches!(st.status, ModelDownloadStatus::Completed | ModelDownloadStatus::Failed | ModelDownloadStatus::Cancelled) {
                break st;
            }
            assert!(tokio::time::Instant::now() < deadline2);
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        assert_eq!(bad_st.status, ModelDownloadStatus::Failed);
        assert_eq!(std::fs::read(vdir.join("model.safetensors")).unwrap(), weight_v2, "live v2 directory must stay intact on failed staged update");

        srv.abort();
        supervisor.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
