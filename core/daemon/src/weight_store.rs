use crate::config::ModelOverrideConfig;
use acpm_protocol::{
    Capability, ModelEntry, ModelInstallSource, ModelScanCandidate, ModelVariant, PinPolicy,
    ResourceVector, WeightSpec,
};
use acpm_registry::{ModelRegistry, RegistryError};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct InstalledFileRecord {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct InstalledLedger {
    pub model_id: String,
    pub variant_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    pub completed_at: String,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_records: Vec<InstalledFileRecord>,
}

pub fn compute_file_sha256(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

pub fn read_installed_ledger(variant_dir: &Path) -> Option<InstalledLedger> {
    let raw = std::fs::read_to_string(variant_dir.join(".complete.json")).ok()?;
    serde_json::from_str::<InstalledLedger>(&raw).ok()
}

pub fn write_installed_ledger(variant_dir: &Path, ledger: &InstalledLedger) -> std::io::Result<()> {
    let target = variant_dir.join(".complete.json");
    let tmp = variant_dir.join(format!(".complete.json.tmp.{}", Uuid::new_v4()));
    let bytes = serde_json::to_vec_pretty(ledger)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, &target)?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub entry: ModelEntry,
    pub variant: ModelVariant,
    pub model_dir: PathBuf,
    pub mtp_dir: Option<PathBuf>,
    pub install_source: ModelInstallSource,
    pub installed_revision: Option<String>,
    pub idle_timeout_sec: u64,
    pub pin_policy: PinPolicy,
}

impl ResolvedModel {
    pub fn effective_footprint(&self) -> ResourceVector {
        let mut fp = self.variant.footprint.clone();
        if self.mtp_dir.is_some() {
            let extra = self.variant.mtp_footprint_mb.unwrap_or(650);
            if fp.unified_mb > 0 {
                fp.unified_mb = fp.unified_mb.saturating_add(extra);
            } else if let Some(vram) = fp.gpu_vram_mb.get_mut(&0) {
                *vram = vram.saturating_add(extra);
            }
        }
        fp
    }

    pub fn launch_fingerprint(&self) -> crate::worker_pool::WorkerLaunchFingerprint {
        crate::worker_pool::WorkerLaunchFingerprint {
            variant_id: self.variant.variant_id.clone(),
            model_dir: self.model_dir.clone(),
            mtp_dir: self.mtp_dir.clone(),
            installed_revision: self.installed_revision.clone(),
        }
    }
}

fn is_valid_mtp_dir(dir: &Path) -> bool {
    dir.is_dir() && dir.join("config.json").is_file() && dir_has_safetensors(dir)
}

fn resolve_mtp_dir(
    capability: Capability,
    model_dir: &Path,
    override_cfg: Option<&ModelOverrideConfig>,
) -> Option<PathBuf> {
    if capability != Capability::Llm {
        return None;
    }
    if override_cfg.and_then(|ov| ov.mtp_enabled) == Some(false) {
        return None;
    }
    if let Some(explicit) = override_cfg.and_then(|ov| ov.mtp_path.as_ref()) {
        if !explicit.as_os_str().is_empty() && is_valid_mtp_dir(explicit) {
            return Some(explicit.clone());
        }
    }
    let nested = model_dir.join("mtp");
    if is_valid_mtp_dir(&nested) {
        return Some(nested);
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveModelError {
    NotFound(String),
    UnsupportedPlatform { model_id: String, platform: String },
    NotInstalled { model_id: String, variant_id: String, expected_path: PathBuf },
}

/// Infers quantization label (`4bit`, `8bit`, `bf16`, `fp16`) from a local model directory.
pub fn detect_quant_from_dir(dir: &Path) -> Option<String> {
    let cfg_path = dir.join("config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            let bits = val
                .get("quantization")
                .and_then(|q| q.get("bits"))
                .and_then(|b| b.as_u64())
                .or_else(|| {
                    val.get("quantization_config")
                        .and_then(|q| q.get("bits"))
                        .and_then(|b| b.as_u64())
                });
            if let Some(b) = bits {
                return Some(format!("{b}bit"));
            }
            let dtype = val
                .get("torch_dtype")
                .or_else(|| val.get("dtype"))
                .and_then(|d| d.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if dtype.contains("bfloat16") || dtype.contains("bf16") {
                return Some("bf16".to_string());
            }
            if dtype.contains("float16") || dtype.contains("fp16") {
                return Some("fp16".to_string());
            }
        }
    }

    let name_lower = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name_lower.contains("bf16") {
        Some("bf16".to_string())
    } else if name_lower.contains("8bit") || name_lower.contains("mlx8") {
        Some("8bit".to_string())
    } else if name_lower.contains("4bit") || name_lower.contains("mlx4") {
        Some("4bit".to_string())
    } else if dir.join("model.int8.onnx").is_file() || name_lower.contains("int8") {
        Some("int8".to_string())
    } else {
        None
    }
}

fn dir_has_safetensors(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        p.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false)
    })
}

fn is_mlx_directory(dir: &Path) -> bool {
    let lower = dir.to_string_lossy().to_ascii_lowercase();
    if lower.contains("mlx") {
        return true;
    }
    let cfg_path = dir.join("config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if val.get("quantization").is_some() {
                return true;
            }
        }
    }
    false
}

/// Validates local weight directory solely from the variant's declarative `weight_spec`
/// (with generic file/safetensors fallback when `weight_spec` is omitted).
pub fn is_dir_ready_for_variant(variant: &ModelVariant, dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if let Some(spec) = &variant.weight_spec {
        if !spec.required_files.iter().all(|f| dir.join(f).is_file()) {
            return false;
        }
        if !spec.any_of_files.is_empty() && !spec.any_of_files.iter().any(|f| dir.join(f).is_file())
        {
            return false;
        }
        if spec.require_safetensors && !dir_has_safetensors(dir) {
            return false;
        }
        return !spec.required_files.is_empty()
            || !spec.any_of_files.is_empty()
            || spec.require_safetensors;
    }

    // Fallback when a custom manifest omits weight_spec:
    if dir.join("config.json").is_file() && dir_has_safetensors(dir) {
        return true;
    }
    !variant.files.is_empty() && variant.files.iter().all(|f| dir.join(&f.path).is_file())
}

pub fn find_bundled_model_dir_relative_to(exe_path: &Path, model_id: &str) -> Option<PathBuf> {
    let dir = exe_path
        .parent()?
        .parent()?
        .join("Resources")
        .join("models")
        .join(model_id);
    if dir.is_dir() {
        Some(dir)
    } else {
        None
    }
}

pub fn find_bundled_model_dir(model_id: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    find_bundled_model_dir_relative_to(&exe, model_id)
}

pub fn extract_hf_repo_id(url: &str) -> Option<String> {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("https://huggingface.co/")
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("https://hf-mirror.com/"))?;
    let mut parts = rest.split('/').filter(|p| !p.is_empty());
    let org = parts.next()?;
    let repo = parts.next()?;
    let action = parts.next()?;
    if action != "resolve" && action != "blob" && action != "tree" {
        return None;
    }
    Some(format!("{org}/{repo}"))
}

pub fn default_hf_hub_dir() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("HF_HUB_CACHE") {
        let p = PathBuf::from(raw);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Ok(raw) = std::env::var("HF_HOME") {
        let p = PathBuf::from(raw).join("hub");
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".cache/huggingface/hub");
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

fn latest_snapshot_in_repo(repo_dir: &Path) -> Option<PathBuf> {
    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    let ref_main = repo_dir.join("refs").join("main");
    if let Ok(raw_rev) = std::fs::read_to_string(&ref_main) {
        let rev = raw_rev.trim();
        if !rev.is_empty() && !rev.contains('/') && !rev.contains('\\') {
            let candidate = snapshots_dir.join(rev);
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }

    let mut snaps: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(&snapshots_dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let p = entry.path();
            if !p.is_dir() {
                return None;
            }
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            Some((modified, p))
        })
        .collect();
    snaps.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    snaps.into_iter().next().map(|(_, p)| p)
}

pub fn find_hf_hub_snapshot(hf_hub_dir: &Path, repo_id: &str) -> Option<PathBuf> {
    let (org, repo) = repo_id.split_once('/')?;
    let repo_dir = hf_hub_dir.join(format!("models--{org}--{repo}"));
    if !repo_dir.is_dir() {
        return None;
    }
    latest_snapshot_in_repo(&repo_dir)
}

fn find_hf_hub_snapshot_by_spec(
    hf_hub_dir: &Path,
    variant: &ModelVariant,
    spec: &WeightSpec,
) -> Option<PathBuf> {
    if spec.hf_keywords.is_empty() {
        return None;
    }
    let entries = std::fs::read_dir(hf_hub_dir).ok()?;
    let mut matching_repos: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .filter(|p| {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            name.starts_with("models--")
                && spec
                    .hf_keywords
                    .iter()
                    .all(|kw| name.contains(&kw.to_ascii_lowercase()))
                && !spec
                    .hf_exclude_keywords
                    .iter()
                    .any(|ex| name.contains(&ex.to_ascii_lowercase()))
        })
        .collect();

    matching_repos.sort_by(|lhs, rhs| {
        let l_name = lhs.to_string_lossy().to_ascii_lowercase();
        let r_name = rhs.to_string_lossy().to_ascii_lowercase();
        let l_own = l_name.contains("happenmasss--");
        let r_own = r_name.contains("happenmasss--");
        r_own.cmp(&l_own).then_with(|| r_name.cmp(&l_name))
    });

    for repo_dir in matching_repos {
        if let Some(snap) = latest_snapshot_in_repo(&repo_dir) {
            if is_dir_ready_for_variant(variant, &snap)
                && (!spec.require_mlx_hint || is_mlx_directory(&snap))
            {
                return Some(snap);
            }
        }
    }
    None
}

fn find_hf_hub_dir_for_variant(hf_hub_dir: &Path, variant: &ModelVariant) -> Option<PathBuf> {
    for file in &variant.files {
        if let Some(repo_id) = extract_hf_repo_id(&file.url) {
            if let Some(snap) = find_hf_hub_snapshot(hf_hub_dir, &repo_id) {
                if is_dir_ready_for_variant(variant, &snap) {
                    return Some(snap);
                }
            }
        }
    }
    if let Some(spec) = &variant.weight_spec {
        if let Some(snap) = find_hf_hub_snapshot_by_spec(hf_hub_dir, variant, spec) {
            return Some(snap);
        }
    }
    None
}

fn collect_valid_dirs(
    dir: &Path,
    remaining_depth: usize,
    variant: &ModelVariant,
    out: &mut Vec<PathBuf>,
) {
    if is_dir_ready_for_variant(variant, dir) {
        out.push(dir.to_path_buf());
        return;
    }
    if remaining_depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with('.'))
                    .unwrap_or(false)
        })
        .collect();
    children.sort_by(|a, b| b.cmp(a));
    for child in children {
        collect_valid_dirs(&child, remaining_depth - 1, variant, out);
    }
}

fn find_matching_local_dir(
    roots: &[PathBuf],
    keywords: &[String],
    exclude_keywords: &[String],
    variant: &ModelVariant,
    max_depth: usize,
) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    for root in roots {
        if root.is_dir() {
            collect_valid_dirs(root, max_depth, variant, &mut candidates);
        }
    }
    candidates.sort_by(|a, b| b.cmp(a));
    candidates.into_iter().find(|dir| {
        if keywords.is_empty() && exclude_keywords.is_empty() {
            return true;
        }
        let leaf = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        keywords
            .iter()
            .all(|kw| leaf.contains(&kw.to_ascii_lowercase()))
            && !exclude_keywords
                .iter()
                .any(|ex| leaf.contains(&ex.to_ascii_lowercase()))
    })
}

fn check_variant_without_override(
    registry: &ModelRegistry,
    models_dir: &Path,
    hf_hub_dir: Option<&Path>,
    entry: &ModelEntry,
    variant: &ModelVariant,
) -> (PathBuf, bool, ModelInstallSource) {
    let dir = ModelRegistry::variant_dir(models_dir, &entry.id, variant);
    if entry.capability == Capability::Diarization {
        return (dir, false, ModelInstallSource::NotInstalled);
    }

    let ready = registry.is_variant_installed(models_dir, &entry.id, variant)
        || is_dir_ready_for_variant(variant, &dir);
    if ready {
        return (dir, true, ModelInstallSource::Managed);
    }

    if let Some(bundled) = find_bundled_model_dir(&entry.id) {
        if is_dir_ready_for_variant(variant, &bundled) {
            return (bundled, true, ModelInstallSource::Bundled);
        }
    }

    if let Some(hf_dir) = hf_hub_dir {
        if let Some(hf_snap) = find_hf_hub_dir_for_variant(hf_dir, variant) {
            return (hf_snap, true, ModelInstallSource::HfCache);
        }
    }

    (dir, false, ModelInstallSource::NotInstalled)
}

pub fn inspect_model_installation(
    registry: &ModelRegistry,
    platform: &str,
    models_dir: &Path,
    overrides: &BTreeMap<String, ModelOverrideConfig>,
    model_id: &str,
    requested_quant: Option<&str>,
    default_idle_override: Option<u64>,
) -> Result<(ResolvedModel, bool), ResolveModelError> {
    let default_hf = default_hf_hub_dir();
    inspect_model_installation_with_hf_hub(
        registry,
        platform,
        models_dir,
        overrides,
        model_id,
        requested_quant,
        default_idle_override,
        default_hf.as_deref(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn inspect_model_installation_with_hf_hub(
    registry: &ModelRegistry,
    platform: &str,
    models_dir: &Path,
    overrides: &BTreeMap<String, ModelOverrideConfig>,
    model_id: &str,
    requested_quant: Option<&str>,
    default_idle_override: Option<u64>,
    hf_hub_dir: Option<&Path>,
) -> Result<(ResolvedModel, bool), ResolveModelError> {
    let override_cfg = overrides.get(model_id);
    let effective_quant_owned: Option<String> = requested_quant
        .map(ToString::to_string)
        .or_else(|| override_cfg.and_then(|c| c.quant.clone()))
        .or_else(|| {
            override_cfg
                .filter(|c| !c.path.as_os_str().is_empty())
                .and_then(|c| detect_quant_from_dir(&c.path))
        });

    let (entry, initial_variant) = match registry.resolve_variant(
        model_id,
        platform,
        effective_quant_owned.as_deref(),
    ) {
        Ok(pair) => pair,
        Err(RegistryError::ModelNotFound(id)) => return Err(ResolveModelError::NotFound(id)),
        Err(RegistryError::UnsupportedPlatform { model_id, platform }) => {
            return Err(ResolveModelError::UnsupportedPlatform { model_id, platform });
        }
        Err(_) => return Err(ResolveModelError::NotFound(model_id.to_string())),
    };

    let mut chosen_variant = initial_variant;
    let (model_dir, installed, install_source) =
        if let Some(ov) = override_cfg.filter(|c| !c.path.as_os_str().is_empty()) {
            let ready = is_dir_ready_for_variant(chosen_variant, &ov.path);
            let src = if !ready {
                ModelInstallSource::NotInstalled
            } else if ov.path.starts_with(models_dir) {
                ModelInstallSource::Managed
            } else {
                ModelInstallSource::LocalOverride
            };
            (ov.path.clone(), ready, src)
        } else {
            let (primary_dir, primary_ready, primary_src) =
                check_variant_without_override(registry, models_dir, hf_hub_dir, entry, chosen_variant);
            if !primary_ready
                && effective_quant_owned.is_none()
                && entry.capability != Capability::Diarization
            {
                let mut fallback_hit: Option<(&ModelVariant, PathBuf, ModelInstallSource)> = None;
                for alt in entry.variants.iter().filter(|v| {
                    (v.platform == platform || v.platform == "any")
                        && v.variant_id != chosen_variant.variant_id
                }) {
                    let (alt_dir, alt_ready, alt_src) =
                        check_variant_without_override(registry, models_dir, hf_hub_dir, entry, alt);
                    if alt_ready {
                        fallback_hit = Some((alt, alt_dir, alt_src));
                        break;
                    }
                }
                if let Some((alt_variant, alt_dir, alt_src)) = fallback_hit {
                    chosen_variant = alt_variant;
                    (alt_dir, true, alt_src)
                } else {
                    (primary_dir, false, ModelInstallSource::NotInstalled)
                }
            } else {
                (primary_dir, primary_ready, primary_src)
            }
        };

    let idle_timeout_sec = override_cfg
        .and_then(|ov| ov.idle_timeout_sec)
        .or(default_idle_override)
        .unwrap_or(entry.lifecycle.idle_timeout_sec);
    let pin_policy = override_cfg
        .and_then(|ov| ov.pin_policy)
        .unwrap_or(entry.lifecycle.pin_policy);
    let mtp_dir = if installed {
        resolve_mtp_dir(entry.capability, &model_dir, override_cfg)
    } else {
        None
    };
    let installed_revision = if installed && install_source == ModelInstallSource::Managed {
        read_installed_ledger(&model_dir)
            .filter(|l| l.variant_id == chosen_variant.variant_id)
            .and_then(|l| l.revision)
    } else {
        None
    };

    Ok((
        ResolvedModel {
            entry: entry.clone(),
            variant: chosen_variant.clone(),
            model_dir,
            mtp_dir,
            install_source,
            installed_revision,
            idle_timeout_sec,
            pin_policy,
        },
        installed,
    ))
}

pub fn resolve_installed_model(
    registry: &ModelRegistry,
    platform: &str,
    models_dir: &Path,
    overrides: &BTreeMap<String, ModelOverrideConfig>,
    model_id: &str,
    requested_quant: Option<&str>,
    default_idle_override: Option<u64>,
) -> Result<ResolvedModel, ResolveModelError> {
    let (resolved, installed) = inspect_model_installation(
        registry,
        platform,
        models_dir,
        overrides,
        model_id,
        requested_quant,
        default_idle_override,
    )?;
    if !installed {
        return Err(ResolveModelError::NotInstalled {
            model_id: resolved.entry.id,
            variant_id: resolved.variant.variant_id,
            expected_path: resolved.model_dir,
        });
    }
    Ok(resolved)
}

/// Unified single source of truth for scanning local model weight caches
/// across bundled resources, standard HuggingFace Hub, local-models, and Codex caches.
pub fn scan_local_models(
    registry: &ModelRegistry,
    platform: &str,
    models_dir: &Path,
    overrides: &BTreeMap<String, ModelOverrideConfig>,
    home_dir: Option<&Path>,
    bundled_models_root: Option<&Path>,
) -> Vec<ModelScanCandidate> {
    let hf_hub_dir = home_dir
        .map(|h| h.join(".cache/huggingface/hub"))
        .filter(|p| p.is_dir())
        .or_else(default_hf_hub_dir);
    let hf_local_dir = home_dir
        .map(|h| h.join(".cache/huggingface/local-models"))
        .filter(|p| p.is_dir());
    let codex_models_root = home_dir
        .map(|h| h.join(".cache/codex/models"))
        .filter(|p| p.is_dir());

    let mut found = Vec::new();
    for entry in registry.models() {
        if entry.capability == Capability::Diarization {
            continue;
        }
        let compatible_variants: Vec<&ModelVariant> = entry
            .variants
            .iter()
            .filter(|v| v.platform == platform || v.platform == "any")
            .collect();
        if compatible_variants.is_empty() {
            continue;
        }

        let already_installed = inspect_model_installation_with_hf_hub(
            registry,
            platform,
            models_dir,
            overrides,
            &entry.id,
            None,
            None,
            hf_hub_dir.as_deref(),
        )
        .map(|(_, ok)| ok)
        .unwrap_or(false);

        let mut hit: Option<(PathBuf, &ModelVariant, &'static str)> = None;

        // 1. Bundled app resource models
        if let Some(bundle_root) = bundled_models_root {
            let bundled_dir = bundle_root.join(&entry.id);
            for variant in &compatible_variants {
                if is_dir_ready_for_variant(variant, &bundled_dir) {
                    hit = Some((bundled_dir, *variant, "随应用内置"));
                    break;
                }
            }
        }

        // 2. Managed models directory
        if hit.is_none() {
            for variant in &compatible_variants {
                let managed = ModelRegistry::variant_dir(models_dir, &entry.id, variant);
                if is_dir_ready_for_variant(variant, &managed) {
                    hit = Some((managed, *variant, "托管模型目录"));
                    break;
                }
            }
        }

        // 3. Standard HuggingFace Hub cache (exact URL repo or declarative hf_keywords)
        if hit.is_none() {
            if let Some(ref hf_hub) = hf_hub_dir {
                for variant in &compatible_variants {
                    if let Some(snap) = find_hf_hub_dir_for_variant(hf_hub, variant) {
                        hit = Some((snap, *variant, "HuggingFace 标准缓存"));
                        break;
                    }
                }
            }
        }

        // 4. Local HuggingFace local-models or Codex cache (declarative local_keywords / codex_subpath)
        if hit.is_none() {
            for variant in &compatible_variants {
                let Some(spec) = &variant.weight_spec else {
                    continue;
                };
                if let Some(ref local_root) = hf_local_dir {
                    let kw = if spec.local_keywords.is_empty() {
                        &spec.hf_keywords
                    } else {
                        &spec.local_keywords
                    };
                    let ex = if spec.local_exclude_keywords.is_empty() {
                        &spec.hf_exclude_keywords
                    } else {
                        &spec.local_exclude_keywords
                    };
                    if let Some(dir) =
                        find_matching_local_dir(&[local_root.clone()], kw, ex, variant, 3)
                    {
                        hit = Some((dir, *variant, "本地磁盘缓存"));
                        break;
                    }
                }
                if let (Some(codex_root), Some(sub)) = (&codex_models_root, &spec.codex_subpath) {
                    let sub_dir = codex_root.join(sub);
                    if is_dir_ready_for_variant(variant, &sub_dir) {
                        hit = Some((sub_dir, *variant, "本地 Codex 缓存"));
                        break;
                    }
                    if let Some(dir) = find_matching_local_dir(
                        &[sub_dir],
                        &spec.local_keywords,
                        &spec.local_exclude_keywords,
                        variant,
                        3,
                    ) {
                        hit = Some((dir, *variant, "本地 Codex 缓存"));
                        break;
                    }
                }
            }
        }

        if let Some((dir, variant, source_label)) = hit {
            let canonical = std::fs::canonicalize(&dir).unwrap_or(dir);
            let detected_quant = detect_quant_from_dir(&canonical).or_else(|| variant.quant.clone());
            found.push(ModelScanCandidate {
                model_id: entry.id.clone(),
                display_name: entry.display_name.clone(),
                capability: entry.capability,
                path: canonical.display().to_string(),
                detected_quant,
                source_label: source_label.to_string(),
                already_installed,
            });
        }
    }

    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn detects_quant_and_readiness_from_local_directory() {
        let dir = std::env::temp_dir().join(format!("acpm-ws-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5","quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let registry = ModelRegistry::embedded_default().unwrap();
        let (_, variant) = registry
            .resolve_variant("yanmo-correct-4b-cot", "darwin-arm64", Some("8bit"))
            .unwrap();
        assert_eq!(detect_quant_from_dir(&dir).as_deref(), Some("8bit"));
        assert!(!is_dir_ready_for_variant(variant, &dir));

        std::fs::write(dir.join("model.safetensors"), b"stub").unwrap();
        assert!(is_dir_ready_for_variant(variant, &dir));

        let bf16_dir = dir.join("bf16-test");
        std::fs::create_dir_all(&bf16_dir).unwrap();
        std::fs::write(bf16_dir.join("config.json"), r#"{"torch_dtype":"bfloat16"}"#).unwrap();
        assert_eq!(detect_quant_from_dir(&bf16_dir).as_deref(), Some("bf16"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_bundled_vad_model_relative_to_app_helper_exe() {
        let root = std::env::temp_dir().join(format!("acpm-ws-vad-{}", Uuid::new_v4()));
        let helpers_exe = root.join("AcpmRuntime.app/Contents/Helpers/acpmd");
        let vad_dir = root.join("AcpmRuntime.app/Contents/Resources/models/speech-vad-pyannote");
        std::fs::create_dir_all(helpers_exe.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&vad_dir).unwrap();
        std::fs::write(&helpers_exe, b"exe").unwrap();
        std::fs::write(vad_dir.join("segmentation.onnx"), b"onnx").unwrap();

        let found = find_bundled_model_dir_relative_to(&helpers_exe, "speech-vad-pyannote")
            .expect("bundled VAD directory should be found");
        assert_eq!(found, vad_dir);
        let registry = ModelRegistry::embedded_default().unwrap();
        let (_, variant) = registry
            .resolve_variant("speech-vad-pyannote", "darwin-arm64", None)
            .unwrap();
        assert!(is_dir_ready_for_variant(variant, &found));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scans_all_model_formats_deterministically_via_manifest_specs() {
        let root = std::env::temp_dir().join(format!("acpm-ws-scan-{}", Uuid::new_v4()));
        let models_dir = root.join("managed_models");
        let home_dir = root.join("home");
        let hf_hub = home_dir.join(".cache/huggingface/hub");
        let bundle_models = root.join("Resources/models");

        // 1. Yanmo 4B in HF Hub
        let snap4b = hf_hub.join("models--Happenmasss--yanmo-correct-4b-cot-mlx-8bit/snapshots/rev4b");
        std::fs::create_dir_all(hf_hub.join("models--Happenmasss--yanmo-correct-4b-cot-mlx-8bit/refs")).unwrap();
        std::fs::create_dir_all(&snap4b).unwrap();
        std::fs::write(hf_hub.join("models--Happenmasss--yanmo-correct-4b-cot-mlx-8bit/refs/main"), "rev4b").unwrap();
        std::fs::write(snap4b.join("config.json"), r#"{"quantization":{"bits":8}}"#).unwrap();
        std::fs::write(snap4b.join("model.safetensors"), b"w").unwrap();

        // 2. Non-MLX ASR should be skipped while MLX ASR matches
        let non_mlx = hf_hub.join("models--Qwen--Qwen3-ASR-0.6B-hf/snapshots/s0");
        std::fs::create_dir_all(&non_mlx).unwrap();
        std::fs::write(non_mlx.join("config.json"), "{}").unwrap();
        std::fs::write(non_mlx.join("model.safetensors"), b"w").unwrap();

        let mlx_asr = hf_hub.join("models--mlx-community--Qwen3-ASR-0.6B-4bit/snapshots/s1");
        std::fs::create_dir_all(&mlx_asr).unwrap();
        std::fs::write(mlx_asr.join("config.json"), r#"{"quantization":{"bits":4}}"#).unwrap();
        std::fs::write(mlx_asr.join("model.safetensors"), b"w").unwrap();

        // 3. TransNetV2 in HF Hub
        let tn = hf_hub.join("models--elya5--transnetv2/snapshots/s2");
        std::fs::create_dir_all(&tn).unwrap();
        std::fs::write(tn.join("transnetv2.onnx"), b"onnx").unwrap();

        // 4. SAM 2.1 in HF Hub
        let sam2 = hf_hub.join("models--facebook--sam2.1-hiera-large/snapshots/s3");
        std::fs::create_dir_all(&sam2).unwrap();
        std::fs::write(sam2.join("config.json"), "{}").unwrap();
        std::fs::write(sam2.join("video_preprocessor_config.json"), "{}").unwrap();
        std::fs::write(sam2.join("model.safetensors"), b"sam").unwrap();

        // 5. Bundled VAD
        let vad = bundle_models.join("speech-vad-pyannote");
        std::fs::create_dir_all(&vad).unwrap();
        std::fs::write(vad.join("segmentation.onnx"), b"vad").unwrap();

        // 6. SenseVoice CPU ASR in Codex cache
        let sv = home_dir.join(
            ".cache/codex/models/sherpa-onnx/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        );
        std::fs::create_dir_all(&sv).unwrap();
        std::fs::write(sv.join("model.int8.onnx"), b"onnx").unwrap();
        std::fs::write(sv.join("tokens.txt"), b"<blk> 0\n").unwrap();

        let registry = ModelRegistry::embedded_default().unwrap();
        let found = scan_local_models(
            &registry,
            "darwin-arm64",
            &models_dir,
            &BTreeMap::new(),
            Some(&home_dir),
            Some(&bundle_models),
        );

        let find_id = |id: &str| found.iter().find(|c| c.model_id == id).cloned();
        assert_eq!(find_id("yanmo-correct-4b-cot").unwrap().detected_quant.as_deref(), Some("8bit"));
        assert_eq!(
            find_id("qwen3-asr-0.6b").unwrap().path,
            std::fs::canonicalize(&mlx_asr).unwrap().display().to_string()
        );
        assert!(find_id("video-shot-transnetv2").is_some());
        assert!(find_id("video-seg-sam2.1-large").is_some());
        assert_eq!(find_id("speech-vad-pyannote").unwrap().source_label, "随应用内置");
        let sv_cand = find_id("sensevoice-small").expect("sensevoice-small should be scanned");
        assert_eq!(sv_cand.detected_quant.as_deref(), Some("int8"));
        assert_eq!(sv_cand.source_label, "本地 Codex 缓存");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolves_explicit_and_sibling_mtp_dirs_for_llm_only() {
        let root = std::env::temp_dir().join(format!("acpm-ws-mtp-{}", Uuid::new_v4()));
        let models_dir = root.join("managed_models");
        let llm_dir = root.join("llm-v17");
        let explicit_mtp = root.join("mtp-explicit");
        let sibling_mtp = llm_dir.join("mtp");
        let incomplete_mtp = root.join("mtp-incomplete");
        for dir in [&models_dir, &llm_dir, &explicit_mtp, &sibling_mtp, &incomplete_mtp] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(llm_dir.join("config.json"), r#"{"quantization":{"bits":8}}"#).unwrap();
        std::fs::write(llm_dir.join("model.safetensors"), b"llm").unwrap();
        std::fs::write(explicit_mtp.join("config.json"), r#"{"model_type":"qwen3_5_mtp"}"#).unwrap();
        std::fs::write(explicit_mtp.join("model.safetensors"), b"mtp1").unwrap();
        std::fs::write(sibling_mtp.join("config.json"), r#"{"model_type":"qwen3_5_mtp"}"#).unwrap();
        std::fs::write(sibling_mtp.join("model.safetensors"), b"mtp2").unwrap();
        std::fs::write(incomplete_mtp.join("config.json"), r#"{"model_type":"qwen3_5_mtp"}"#).unwrap();

        let registry = ModelRegistry::embedded_default().unwrap();

        // 1. Explicit mtp_path override takes precedence over sibling <model_dir>/mtp.
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "yanmo-correct-4b-cot".to_string(),
            ModelOverrideConfig {
                quant: Some("8bit".to_string()),
                path: llm_dir.clone(),
                mtp_path: Some(explicit_mtp.clone()),
                ..Default::default()
            },
        );
        let res_explicit = resolve_installed_model(
            &registry,
            "darwin-arm64",
            &models_dir,
            &overrides,
            "yanmo-correct-4b-cot",
            None,
            None,
        )
        .unwrap();
        assert_eq!(res_explicit.mtp_dir.as_deref(), Some(explicit_mtp.as_path()));

        // 2. Falls back to <model_dir>/mtp when override.mtp_path is None.
        overrides.get_mut("yanmo-correct-4b-cot").unwrap().mtp_path = None;
        let res_sibling = resolve_installed_model(
            &registry,
            "darwin-arm64",
            &models_dir,
            &overrides,
            "yanmo-correct-4b-cot",
            None,
            None,
        )
        .unwrap();
        assert_eq!(res_sibling.mtp_dir.as_deref(), Some(sibling_mtp.as_path()));

        // 3. Ignores incomplete explicit mtp_path and falls back (or returns None if no sibling).
        let _ = std::fs::remove_dir_all(&sibling_mtp);
        overrides.get_mut("yanmo-correct-4b-cot").unwrap().mtp_path = Some(incomplete_mtp.clone());
        let res_incomplete = resolve_installed_model(
            &registry,
            "darwin-arm64",
            &models_dir,
            &overrides,
            "yanmo-correct-4b-cot",
            None,
            None,
        )
        .unwrap();
        assert_eq!(res_incomplete.mtp_dir, None);

        // 4. Non-LLM model ignores mtp_path even if valid.
        let asr_dir = root.join("asr-dir");
        std::fs::create_dir_all(&asr_dir).unwrap();
        std::fs::write(asr_dir.join("config.json"), r#"{}"#).unwrap();
        std::fs::write(asr_dir.join("model.safetensors"), b"asr").unwrap();
        overrides.insert(
            "qwen3-asr-0.6b".to_string(),
            ModelOverrideConfig {
                quant: None,
                path: asr_dir,
                mtp_path: Some(explicit_mtp),
                ..Default::default()
            },
        );
        let res_asr = resolve_installed_model(
            &registry,
            "darwin-arm64",
            &models_dir,
            &overrides,
            "qwen3-asr-0.6b",
            None,
            None,
        )
        .unwrap();
        assert_eq!(res_asr.mtp_dir, None);

        let _ = std::fs::remove_dir_all(&root);
    }
}
