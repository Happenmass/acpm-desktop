use crate::error::FailureStage;
use crate::model::WorkerState;
use crate::resource::ResourceVector;
use serde::{Deserialize, Serialize};

pub const FRAME_PREFIX: &str = "ACPM_FRAME\t";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerMode {
    Llm,
    Asr,
    Tts,
    Speech,
    Shot,
    Segment,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerFrame {
    State {
        state: WorkerState,
        #[serde(default)]
        ts_ms: i64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_load_ms: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        memory: Option<ResourceVector>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ipc_endpoint: Option<String>,
    },
    Metric {
        memory: ResourceVector,
        #[serde(default)]
        kv_cache_entries: usize,
        #[serde(default)]
        voice_cache_entries: usize,
    },
    Error {
        stage: FailureStage,
        detail: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        native_code: Option<String>,
        #[serde(default)]
        fatal: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimCacheLevel {
    All,
    Allocator,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum WorkerCommand {
    Shutdown,
    TrimCache {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        level: Option<TrimCacheLevel>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerLaunchConfig {
    pub mode: WorkerMode,
    pub model_id: String,
    pub model_dir: String,
    pub ipc_path: String,
    pub auth_token_env: String,
    pub memory_limit_mb: u64,
    pub threads: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::AllocatorMemorySnapshot;

    #[test]
    fn worker_command_and_resource_allocator_roundtrip() {
        let legacy: WorkerCommand = serde_json::from_str(r#"{"cmd":"trim_cache"}"#).unwrap();
        assert_eq!(legacy, WorkerCommand::TrimCache { level: None });

        let alloc = WorkerCommand::TrimCache {
            level: Some(TrimCacheLevel::Allocator),
        };
        let encoded = serde_json::to_string(&alloc).unwrap();
        assert!(encoded.contains(r#""level":"allocator""#));
        assert_eq!(serde_json::from_str::<WorkerCommand>(&encoded).unwrap(), alloc);

        let rv = ResourceVector {
            unified_mb: 4980,
            allocator: Some(AllocatorMemorySnapshot {
                active_mb: 4560,
                cache_mb: 12,
                peak_mb: 5300,
            }),
            ..Default::default()
        };
        let rv_json = serde_json::to_string(&rv).unwrap();
        let rv_decoded: ResourceVector = serde_json::from_str(&rv_json).unwrap();
        assert_eq!(rv_decoded, rv);
    }
}
