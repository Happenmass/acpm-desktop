use acpm_pal::HostProfile;
use acpm_protocol::{
    BudgetTier, ModelEntry, ModelVariant, RegistryManifest, ResourceBudget, ResourceVector,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

const EMBEDDED_MANIFEST_JSON: &str = include_str!("../../../manifests/registry.example.json");

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("failed to parse registry manifest: {0}")]
    InvalidManifest(#[from] serde_json::Error),
    #[error("failed to read manifest file: {0}")]
    Io(#[from] std::io::Error),
    #[error("model '{0}' not found in registry")]
    ModelNotFound(String),
    #[error("no compatible variant of '{model_id}' for platform '{platform}'")]
    UnsupportedPlatform { model_id: String, platform: String },
}

#[derive(Debug, Clone)]
pub struct ModelRegistry {
    manifest: RegistryManifest,
}

impl ModelRegistry {
    pub fn from_json_str(raw: &str) -> Result<Self, RegistryError> {
        let manifest: RegistryManifest = serde_json::from_str(raw)?;
        Ok(Self { manifest })
    }

    pub fn from_file(path: &Path) -> Result<Self, RegistryError> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    pub fn embedded_default() -> Result<Self, RegistryError> {
        Self::from_json_str(EMBEDDED_MANIFEST_JSON)
    }

    pub fn manifest(&self) -> &RegistryManifest {
        &self.manifest
    }

    pub fn published_at(&self) -> Option<&str> {
        self.manifest
            .published_at
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    pub fn manifest_revision(&self) -> Option<&str> {
        self.manifest
            .manifest_revision
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.manifest.schema_version != 1 {
            return Err(format!(
                "Unsupported registry schema_version: {}",
                self.manifest.schema_version
            ));
        }
        if self.manifest.models.is_empty() {
            return Err("Registry manifest must declare at least one model.".to_string());
        }
        for entry in &self.manifest.models {
            if entry.id.trim().is_empty() {
                return Err("Registry model entry has empty id.".to_string());
            }
            for variant in &entry.variants {
                if variant.variant_id.trim().is_empty() {
                    return Err(format!("Model '{}' has empty variant_id.", entry.id));
                }
                for file in variant.all_files() {
                    let rel = file.path.trim();
                    if rel.is_empty() {
                        return Err(format!(
                            "Model '{}' variant '{}' has empty file path.",
                            entry.id, variant.variant_id
                        ));
                    }
                    let p = Path::new(rel);
                    if p.is_absolute()
                        || p.components().any(|c| {
                            matches!(
                                c,
                                std::path::Component::ParentDir
                                    | std::path::Component::RootDir
                                    | std::path::Component::Prefix(_)
                            )
                        })
                    {
                        return Err(format!(
                            "Unsafe relative path '{}' in '{}' ({})",
                            rel, entry.id, variant.variant_id
                        ));
                    }
                    let url_lc = file.url.trim().to_ascii_lowercase();
                    let allowed_url = url_lc.starts_with("https://")
                        || url_lc.starts_with("http://127.0.0.1")
                        || url_lc.starts_with("http://localhost");
                    if !allowed_url {
                        return Err(format!(
                            "Disallowed URL scheme '{}' in '{}' ({})",
                            file.url, entry.id, variant.variant_id
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn models(&self) -> &[ModelEntry] {
        &self.manifest.models
    }

    pub fn find_model(&self, model_id: &str) -> Option<&ModelEntry> {
        self.manifest.models.iter().find(|entry| entry.id == model_id)
    }

    pub fn resolve_variant(
        &self,
        model_id: &str,
        platform: &str,
        preferred_quant: Option<&str>,
    ) -> Result<(&ModelEntry, &ModelVariant), RegistryError> {
        let entry = self
            .find_model(model_id)
            .ok_or_else(|| RegistryError::ModelNotFound(model_id.to_string()))?;

        let matching: Vec<&ModelVariant> = entry
            .variants
            .iter()
            .filter(|v| v.platform == platform || v.platform == "any")
            .collect();

        if matching.is_empty() {
            return Err(RegistryError::UnsupportedPlatform {
                model_id: model_id.to_string(),
                platform: platform.to_string(),
            });
        }

        if let Some(quant) = preferred_quant {
            if let Some(exact) = matching
                .iter()
                .copied()
                .find(|v| v.quant.as_deref() == Some(quant))
            {
                return Ok((entry, exact));
            }
        }

        let platform_preferred = matching
            .iter()
            .copied()
            .find(|v| v.platform == platform)
            .unwrap_or(matching[0]);

        Ok((entry, platform_preferred))
    }

    pub fn variant_dir(models_root: &Path, model_id: &str, variant: &ModelVariant) -> PathBuf {
        models_root.join(model_id).join(&variant.variant_id)
    }

    pub fn is_variant_installed(&self, models_root: &Path, model_id: &str, variant: &ModelVariant) -> bool {
        let dir = Self::variant_dir(models_root, model_id, variant);
        if !dir.is_dir() {
            return false;
        }
        variant.all_files().into_iter().all(|file| {
            let path = dir.join(&file.path);
            match std::fs::metadata(&path) {
                Ok(meta) => meta.is_file() && meta.len() == file.size,
                Err(_) => false,
            }
        })
    }
}

pub fn semver_satisfies(current: &str, min_required: &str) -> bool {
    let parse_triple = |raw: &str| -> Option<(u64, u64, u64)> {
        let core = raw
            .trim()
            .trim_start_matches(['v', 'V'])
            .split(['-', '+'])
            .next()
            .unwrap_or("");
        let mut parts = core.split('.');
        let major = parts.next()?.parse::<u64>().ok()?;
        let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
        let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
        Some((major, minor, patch))
    };
    let Some(cur) = parse_triple(current) else {
        return false;
    };
    let Some(min_req) = parse_triple(min_required) else {
        return true;
    };
    cur >= min_req
}

pub fn compute_default_budget(profile: &HostProfile, tier: BudgetTier) -> ResourceBudget {
    if profile.is_unified_memory {
        let (ram_ratio, ws_ratio) = match tier {
            BudgetTier::Eco => (0.30, 0.55),
            BudgetTier::Balanced => (0.48, 0.72),
            BudgetTier::Performance => (0.65, 0.85),
        };
        let ram_cap = (profile.total_system_ram_mb as f64 * ram_ratio) as u64;
        let ws_cap = profile
            .metal_recommended_max_ws_mb
            .map(|ws| (ws as f64 * ws_ratio) as u64)
            .unwrap_or(ram_cap);
        ResourceBudget {
            tier,
            limits: ResourceVector::unified(ram_cap.min(ws_cap)),
            max_concurrent_gpu: 1,
            max_concurrent_cpu: (profile.cpu_cores / 2).clamp(1, 4),
        }
    } else {
        let (ram_ratio, vram_ratio) = match tier {
            BudgetTier::Eco => (0.25, 0.65),
            BudgetTier::Balanced => (0.35, 0.80),
            BudgetTier::Performance => (0.50, 0.90),
        };
        let mut gpu_limits = BTreeMap::new();
        for (dev, total_vram) in &profile.gpu_vram_total_mb {
            gpu_limits.insert(*dev, (*total_vram as f64 * vram_ratio) as u64);
        }
        ResourceBudget {
            tier,
            limits: ResourceVector {
                unified_mb: 0,
                system_ram_mb: (profile.total_system_ram_mb as f64 * ram_ratio) as u64,
                gpu_vram_mb: gpu_limits,
                allocator: None,
            },
            max_concurrent_gpu: 1,
            max_concurrent_cpu: (profile.cpu_cores / 2).clamp(1, 4),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareRecommendation {
    pub profile_label: String,
    pub recommended_asr: &'static str,
    pub recommended_llm_quant: &'static str,
    pub recommended_tts: &'static str,
    pub allows_dual_hot_residency: bool,
}

pub fn recommend_for_host(profile: &HostProfile) -> HardwareRecommendation {
    if profile.is_unified_memory {
        if profile.total_system_ram_mb < 12 * 1024 {
            HardwareRecommendation {
                profile_label: "Apple Silicon (<=8GB Unified)".to_string(),
                recommended_asr: "qwen3-asr-0.6b",
                recommended_llm_quant: "4bit",
                recommended_tts: "qwen3-tts-0.6b",
                allows_dual_hot_residency: false,
            }
        } else if profile.total_system_ram_mb < 22 * 1024 {
            HardwareRecommendation {
                profile_label: "Apple Silicon (16GB Unified)".to_string(),
                recommended_asr: "qwen3-asr-0.6b",
                recommended_llm_quant: "4bit",
                recommended_tts: "qwen3-tts-0.6b",
                allows_dual_hot_residency: true,
            }
        } else {
            HardwareRecommendation {
                profile_label: "Apple Silicon (24GB+ Unified)".to_string(),
                recommended_asr: "qwen3-asr-1.7b",
                recommended_llm_quant: "4bit",
                recommended_tts: "qwen3-tts-1.7b",
                allows_dual_hot_residency: true,
            }
        }
    } else {
        let vram_mb = profile.gpu_vram_total_mb.get(&0).copied().unwrap_or(0);
        HardwareRecommendation {
            profile_label: format!("Discrete CUDA ({vram_mb} MB VRAM)"),
            recommended_asr: if vram_mb >= 11 * 1024 {
                "qwen3-asr-1.7b"
            } else {
                "qwen3-asr-0.6b"
            },
            recommended_llm_quant: "q4_k_m",
            recommended_tts: if vram_mb >= 11 * 1024 {
                "qwen3-tts-1.7b"
            } else {
                "qwen3-tts-0.6b"
            },
            allows_dual_hot_residency: vram_mb >= 10 * 1024,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use acpm_pal::mock::MockTelemetry;
    use acpm_pal::SystemTelemetry;

    #[test]
    fn parses_embedded_manifest_and_resolves_cross_platform_variants() {
        let registry = ModelRegistry::embedded_default().expect("embedded manifest should parse");
        assert!(registry.models().len() >= 7);

        let (_, mac_llm) = registry
            .resolve_variant("yanmo-correct-4b-cot", "darwin-arm64", Some("4bit"))
            .expect("mac 4bit variant");
        assert_eq!(mac_llm.engine, "mlx-swift");
        assert_eq!(mac_llm.footprint.unified_mb, 2950);

        let (_, win_llm) = registry
            .resolve_variant("yanmo-correct-4b-cot", "windows-x64", None)
            .expect("windows variant");
        assert_eq!(win_llm.engine, "cuda-llamacpp");
        assert_eq!(win_llm.footprint.gpu_vram_mb.get(&0).copied(), Some(3100));

        let (_, vad_mac) = registry
            .resolve_variant("speech-vad-pyannote", "darwin-arm64", None)
            .expect("platform=any variant resolves on mac");
        assert_eq!(vad_mac.engine, "sherpa-onnx");
        assert_eq!(vad_mac.files[0].size, 5_992_913);

        let (shot_entry, shot_mac) = registry
            .resolve_variant("video-shot-transnetv2", "darwin-arm64", None)
            .expect("shot variant resolves on mac");
        assert_eq!(shot_entry.capability, acpm_protocol::Capability::Shot);
        assert_eq!(shot_mac.engine, "onnxruntime");
        assert_eq!(shot_mac.files[0].size, 31_250_929);

        let (_, shot_win) = registry
            .resolve_variant("video-shot-transnetv2", "windows-x64", None)
            .expect("shot variant resolves on windows");
        assert_eq!(shot_win.engine, "onnxruntime");

        let (seg_entry, seg_mac) = registry
            .resolve_variant("video-seg-sam2.1-large", "darwin-arm64", None)
            .expect("sam2 segment variant resolves on mac");
        assert_eq!(seg_entry.capability, acpm_protocol::Capability::Segment);
        assert_eq!(seg_mac.engine, "pytorch-sam2");
        assert_eq!(seg_mac.effective_runtime_id(), "python-torch");
        assert!(seg_mac.weight_spec.is_some());
        assert_eq!(seg_mac.footprint.unified_mb, 3400);

        let (_, seg_win) = registry
            .resolve_variant("video-seg-sam2.1-large", "windows-x64", None)
            .expect("sam2 segment variant resolves on windows");
        assert_eq!(seg_win.engine, "pytorch-sam2");
        assert_eq!(seg_win.effective_runtime_id(), "python-torch");

        let (qwen_entry, _) = registry
            .resolve_variant("qwen3-asr-1.7b", "darwin-arm64", None)
            .expect("qwen3-asr-1.7b resolves on mac");
        assert!(qwen_entry.features.supports_streaming);

        for plat in ["darwin-arm64", "windows-x64"] {
            let (sv_entry, sv_var) = registry
                .resolve_variant("sensevoice-small", plat, None)
                .expect("sensevoice-small resolves cross-platform");
            assert_eq!(sv_entry.capability, acpm_protocol::Capability::Asr);
            assert!(!sv_entry.features.supports_streaming);
            assert_eq!(sv_var.engine, "onnxruntime");
            assert_eq!(sv_var.effective_runtime_id(), "onnx-cpu");
            assert_eq!(sv_var.compute_slot, acpm_protocol::ComputeSlot::Cpu);
            assert_eq!(sv_var.quant.as_deref(), Some("int8"));
            assert_eq!(sv_var.files.len(), 2);
            assert_eq!(
                sv_var.files[0].url,
                "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx"
            );
            assert_eq!(
                sv_var.files[1].url,
                "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt"
            );
        }
    }

    #[test]
    fn computes_platform_budgets_and_hardware_tiers() {
        let mac16 = MockTelemetry::mac_16gb().host_profile().unwrap();
        let b16 = compute_default_budget(&mac16, BudgetTier::Balanced);
        assert!(b16.limits.unified_mb > 7000 && b16.limits.unified_mb < 9000);
        assert_eq!(recommend_for_host(&mac16).recommended_asr, "qwen3-asr-0.6b");

        let mac36 = MockTelemetry::mac_36gb().host_profile().unwrap();
        let rec36 = recommend_for_host(&mac36);
        assert_eq!(rec36.recommended_asr, "qwen3-asr-1.7b");
        assert_eq!(rec36.recommended_tts, "qwen3-tts-1.7b");

        let win12 = MockTelemetry::windows_cuda_12gb().host_profile().unwrap();
        let b_win = compute_default_budget(&win12, BudgetTier::Balanced);
        assert_eq!(b_win.limits.gpu_vram_mb.get(&0).copied(), Some(9830));
    }

    #[test]
    fn validates_semver_manifest_and_mtp_files_installation() {
        assert!(semver_satisfies("0.2.6", "0.2.6"));
        assert!(semver_satisfies("0.3.0", "0.2.9"));
        assert!(semver_satisfies("v1.0.0-beta.1", "0.9.9"));
        assert!(!semver_satisfies("0.2.6", "0.2.7"));

        let default_reg = ModelRegistry::embedded_default().unwrap();
        default_reg.validate().expect("embedded manifest should validate");
        assert!(default_reg.published_at().is_some_and(|s| !s.is_empty()));
        assert!(default_reg.manifest_revision().is_some_and(|s| !s.is_empty()));
        let (_, yanmo_8bit) = default_reg
            .resolve_variant("yanmo-correct-4b-cot", "darwin-arm64", Some("8bit"))
            .unwrap();
        assert!(yanmo_8bit.has_mtp_files());
        assert_eq!(yanmo_8bit.effective_revision(), "v21");

        let (_, yanmo_9b_8bit) = default_reg
            .resolve_variant("yanmo-correct-9b-cot", "darwin-arm64", Some("8bit"))
            .unwrap();
        assert!(yanmo_9b_8bit.has_mtp_files());
        assert_eq!(yanmo_9b_8bit.effective_revision(), "v17");

        let bad_manifest = r#"{
          "schema_version": 1,
          "models": [{
            "id": "bad",
            "capability": "vad",
            "display_name": "Bad",
            "description": "Bad",
            "features": {},
            "lifecycle": {"idle_timeout_sec": 60},
            "variants": [{
              "variant_id": "v1",
              "platform": "any",
              "accelerator": "cpu",
              "engine": "onnx",
              "compute_slot": {"type": "cpu"},
              "footprint": {"unified_mb": 10},
              "disk_mb": 1,
              "files": [{"path": "../escape.bin", "size": 1, "sha256": "aa", "url": "https://example.com/a"}]
            }]
          }]
        }"#;
        let bad_reg = ModelRegistry::from_json_str(bad_manifest).unwrap();
        assert!(bad_reg.validate().is_err());

        let mtp_manifest = r#"{
          "schema_version": 1,
          "models": [{
            "id": "m1",
            "capability": "llm",
            "display_name": "M1",
            "description": "M1",
            "features": {},
            "lifecycle": {"idle_timeout_sec": 60},
            "variants": [{
              "variant_id": "darwin-arm64-mlx-8bit",
              "platform": "darwin-arm64",
              "accelerator": "mlx",
              "quant": "8bit",
              "engine": "mlx-swift",
              "compute_slot": {"type": "gpu", "device_id": 0},
              "footprint": {"unified_mb": 100},
              "disk_mb": 1,
              "files": [{"path": "config.json", "size": 2, "sha256": "aa", "url": "https://example.com/config.json"}],
              "mtp_files": [{"path": "mtp/model.safetensors", "size": 3, "sha256": "bb", "url": "https://example.com/mtp.safetensors"}]
            }]
          }]
        }"#;
        let mtp_reg = ModelRegistry::from_json_str(mtp_manifest).unwrap();
        mtp_reg.validate().unwrap();
        let (_, variant) = mtp_reg.resolve_variant("m1", "darwin-arm64", Some("8bit")).unwrap();
        assert!(variant.effective_revision().starts_with("rev-"));

        let root = std::env::temp_dir().join("acpm-reg-mtp-install-test");
        let _ = std::fs::remove_dir_all(&root);
        let vdir = ModelRegistry::variant_dir(&root, "m1", variant);
        std::fs::create_dir_all(vdir.join("mtp")).unwrap();
        std::fs::write(vdir.join("config.json"), b"{}").unwrap();
        assert!(!mtp_reg.is_variant_installed(&root, "m1", variant));
        std::fs::write(vdir.join("mtp/model.safetensors"), b"mtp").unwrap();
        assert!(mtp_reg.is_variant_installed(&root, "m1", variant));
        let _ = std::fs::remove_dir_all(&root);
    }
}
