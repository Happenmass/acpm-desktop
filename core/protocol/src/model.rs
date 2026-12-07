use crate::resource::{ComputeSlot, Priority, ResourceVector};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Llm,
    Asr,
    Tts,
    Vad,
    Shot,
    Segment,
    Diarization,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WorkerState {
    #[default]
    Stopped,
    Starting,
    Loading,
    Warm,
    Running,
    Unloading,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PinPolicy {
    #[default]
    Auto,
    Pinned,
    Ephemeral,
}

impl PinPolicy {
    /// Lower rank is evicted earlier. Pinned models must never be evicted automatically.
    pub fn eviction_rank(&self) -> Option<u8> {
        match self {
            Self::Ephemeral => Some(0),
            Self::Auto => Some(1),
            Self::Pinned => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFeatures {
    #[serde(default)]
    pub supports_cot: bool,
    #[serde(default)]
    pub supports_prompt_cache: bool,
    #[serde(default)]
    pub supports_voice_clone: bool,
    #[serde(default)]
    pub supports_streaming: bool,
    #[serde(default)]
    pub sample_rate_hz: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LifecyclePolicy {
    #[serde(default)]
    pub default_priority: Priority,
    pub idle_timeout_sec: u64,
    #[serde(default)]
    pub pin_policy: PinPolicy,
    #[serde(default)]
    pub kv_cache_slots: usize,
    #[serde(default)]
    pub voice_cache_slots: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    pub url: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightFormat {
    Safetensors,
    Onnx,
    Gguf,
    Custom,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<WeightFormat>,
    #[serde(default)]
    pub required_files: Vec<String>,
    #[serde(default)]
    pub any_of_files: Vec<String>,
    #[serde(default)]
    pub require_safetensors: bool,
    #[serde(default)]
    pub hf_keywords: Vec<String>,
    #[serde(default)]
    pub hf_exclude_keywords: Vec<String>,
    #[serde(default)]
    pub require_mlx_hint: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codex_subpath: Option<String>,
    #[serde(default)]
    pub local_keywords: Vec<String>,
    #[serde(default)]
    pub local_exclude_keywords: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelVariant {
    pub variant_id: String,
    pub platform: String,
    pub accelerator: String,
    #[serde(default)]
    pub quant: Option<String>,
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_runtime_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_footprint_mb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_spec: Option<WeightSpec>,
    pub compute_slot: ComputeSlot,
    pub footprint: ResourceVector,
    pub disk_mb: u64,
    pub files: Vec<ModelFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mtp_files: Vec<ModelFile>,
}

impl ModelVariant {
    pub fn effective_runtime_id(&self) -> &str {
        if let Some(id) = self.runtime_id.as_deref() {
            let trimmed = id.trim();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
        match self.engine.as_str() {
            "mlx-swift" => "mlx-swift",
            "sherpa-onnx" | "onnxruntime" => "onnx-cpu",
            "pytorch-sam2" => "python-torch",
            other => other,
        }
    }

    pub fn all_files(&self) -> Vec<&ModelFile> {
        self.files.iter().chain(self.mtp_files.iter()).collect()
    }

    pub fn has_mtp_files(&self) -> bool {
        !self.mtp_files.is_empty()
    }

    /// Deterministic revision string: explicit `revision` if non-empty, otherwise
    /// a stable content digest derived from sorted manifest file specs.
    pub fn effective_revision(&self) -> String {
        if let Some(rev) = self.revision.as_deref() {
            let trimmed = rev.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        let mut items: Vec<(&str, u64, &str)> = self
            .all_files()
            .into_iter()
            .map(|f| (f.path.as_str(), f.size, f.sha256.as_str()))
            .collect();
        items.sort_unstable();
        let mut hash: u64 = 0xcbf29ce484222325;
        for (path, size, sha) in items {
            for b in path.as_bytes() {
                hash ^= *b as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            hash ^= 0xff;
            hash = hash.wrapping_mul(0x100000001b3);
            for b in size.to_le_bytes() {
                hash ^= b as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            for b in sha.to_ascii_lowercase().as_bytes() {
                hash ^= *b as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            hash ^= 0xfe;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        format!("rev-{hash:016x}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub capability: Capability,
    pub display_name: String,
    pub description: String,
    pub features: ModelFeatures,
    pub lifecycle: LifecyclePolicy,
    pub variants: Vec<ModelVariant>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistryManifest {
    pub schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub published_at: Option<String>,
    pub models: Vec<ModelEntry>,
}
