use crate::model::{Capability, PinPolicy, WorkerState};
use crate::resource::{BudgetTier, MemoryPressure, ResourceVector, ThermalState};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TimingMetrics {
    #[serde(default)]
    pub queue_ms: f64,
    #[serde(default)]
    pub model_load_ms: Option<f64>,
    #[serde(default)]
    pub prefill_ms: Option<f64>,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_hit: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_cache_hit: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default = "default_true")]
    pub separate_reasoning: bool,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_acpm_timing: Option<TimingMetrics>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptionRequest {
    pub model: String,
    pub file_path: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default = "default_true")]
    pub vad_filter: bool,
    #[serde(default = "default_true")]
    pub timestamps: bool,
    #[serde(default)]
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResponse {
    pub text: String,
    pub language: Option<String>,
    pub duration_ms: i64,
    #[serde(default)]
    pub segments: Vec<TranscriptSegment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_acpm_timing: Option<TimingMetrics>,
}

fn default_asr_stream_model() -> String {
    "qwen3-asr-1.7b".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrStreamStartRequest {
    #[serde(default = "default_asr_stream_model")]
    pub model: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrStreamStartResponse {
    pub session_id: String,
    pub model: String,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrStreamChunkRequest {
    #[serde(default = "default_asr_stream_model")]
    pub model: String,
    pub session_id: String,
    pub pcm16_base64: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsrStreamChunkResponse {
    pub session_id: String,
    pub confirmed_text: String,
    pub provisional_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub decode_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrStreamResetRequest {
    #[serde(default = "default_asr_stream_model")]
    pub model: String,
    pub session_id: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrStreamFinishRequest {
    #[serde(default = "default_asr_stream_model")]
    pub model: String,
    pub session_id: String,
    #[serde(default)]
    pub pcm16_base64: Option<String>,
    #[serde(default = "default_true")]
    pub close_after: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsrStreamFinishResponse {
    pub session_id: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub decode_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrStreamCloseRequest {
    #[serde(default = "default_asr_stream_model")]
    pub model: String,
    pub session_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrStreamStatusResponse {
    pub session_id: String,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechRequest {
    pub model: String,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub instruct: Option<String>,
    #[serde(default)]
    pub reference_audio: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub x_vector_only_mode: bool,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub output_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechFileResponse {
    pub output_path: String,
    pub bytes: u64,
    pub sample_rate: u32,
    pub duration_ms: i64,
    pub voice_cache_hit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_acpm_timing: Option<TimingMetrics>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub voice_id: String,
    pub name: String,
    pub reference_text: Option<String>,
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    pub duration_ms: i64,
    pub sha256: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateVoiceRequest {
    pub name: String,
    pub reference_audio: String,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
}

fn default_vad_model() -> String {
    "speech-vad-pyannote".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VadRequest {
    #[serde(default = "default_vad_model")]
    pub model: String,
    pub file_path: String,
    #[serde(default)]
    pub min_speech_ms: Option<i64>,
    #[serde(default)]
    pub min_silence_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VadSegment {
    pub start_ms: i64,
    pub end_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VadResponse {
    pub segments: Vec<VadSegment>,
    pub duration_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_acpm_timing: Option<TimingMetrics>,
}

fn default_shot_model() -> String {
    "video-shot-transnetv2".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShotDetectionRequest {
    #[serde(default = "default_shot_model")]
    pub model: String,
    pub file_path: String,
    #[serde(default)]
    pub threshold: Option<f32>,
    #[serde(default)]
    pub min_shot_frames: Option<usize>,
    #[serde(default = "default_true")]
    pub detect_black: bool,
    #[serde(default)]
    pub include_predictions: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShotSegment {
    pub shot_id: usize,
    pub start_frame: usize,
    pub end_frame: usize,
    pub safe_start_frame: usize,
    pub safe_end_frame: usize,
    pub start_ms: i64,
    pub end_ms: i64,
    pub duration_ms: i64,
    pub cut_conf: f32,
    pub cut_source: String,
    pub gradual: bool,
    pub transition: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShotDetectionResponse {
    pub fps: f64,
    pub frame_count: usize,
    pub duration_ms: i64,
    pub threshold: f32,
    pub usable_shot_count: usize,
    pub shots: Vec<ShotSegment>,
    #[serde(default)]
    pub black_segments: Vec<[usize; 2]>,
    #[serde(default)]
    pub review_weak_peaks: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_frame_predictions: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all_frame_predictions: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_acpm_timing: Option<TimingMetrics>,
}



#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeakerTurn {
    pub start_ms: i64,
    pub end_ms: i64,
    pub speaker: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiarizationResponse {
    pub turns: Vec<SpeakerTurn>,
    pub speaker_count: usize,
    pub warning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_acpm_timing: Option<TimingMetrics>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechBatchStatus {
    Queued,
    Running,
    Paused,
    Completed,
    CompletedWithErrors,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechBatchItemState {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechBatchItemInput {
    pub id: String,
    pub text: String,
    pub output_file: String,
    #[serde(default)]
    pub instruct: Option<String>,
}

fn default_tts_model() -> String {
    "qwen3-tts-1.7b".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreateSpeechBatchRequest {
    #[serde(default = "default_tts_model")]
    pub model: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub instruct: Option<String>,
    #[serde(default)]
    pub reference_audio: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub x_vector_only_mode: bool,
    #[serde(default)]
    pub speed: Option<f32>,
    pub output_dir: String,
    pub items: Vec<SpeechBatchItemInput>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechBatchItemStatus {
    pub id: String,
    pub output_path: String,
    pub status: SpeechBatchItemState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_cache_hit: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechBatchState {
    pub batch_id: String,
    pub model: String,
    pub status: SpeechBatchStatus,
    pub total: usize,
    pub completed: usize,
    pub failed: usize,
    pub created_at: String,
    pub updated_at: String,
    pub items: Vec<SpeechBatchItemStatus>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatusInfo {
    pub id: String,
    pub capability: Capability,
    pub display_name: String,
    pub selected_variant: Option<String>,
    pub installed: bool,
    pub state: WorkerState,
    pub pin_policy: PinPolicy,
    pub idle_timeout_sec: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_remaining_sec: Option<u64>,
    #[serde(default)]
    pub available_quants: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    pub memory: ResourceVector,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelDownloadStatus {
    Queued,
    Downloading,
    Verifying,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartDownloadRequest {
    #[serde(default)]
    pub quant: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDownloadState {
    pub model_id: String,
    pub variant_id: String,
    pub status: ModelDownloadStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_file: Option<String>,
    pub files_completed: usize,
    pub files_total: usize,
    pub sha256_verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfigOverrideSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_sec: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin_policy: Option<PinPolicy>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemConfigResponse {
    pub budget_tier: BudgetTier,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_override_mb: Option<u64>,
    pub effective_budget: ResourceVector,
    pub data_dir: String,
    pub models_dir: String,
    pub voices_dir: String,
    pub config_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mdns_hostname: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mdns_base_url: Option<String>,
    pub http_base_url: String,
    #[serde(default)]
    pub model_overrides: BTreeMap<String, ModelConfigOverrideSummary>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateSystemConfigRequest {
    #[serde(default)]
    pub budget_tier: Option<BudgetTier>,
    #[serde(default)]
    pub budget_override_mb: Option<u64>,
    #[serde(default)]
    pub clear_budget_override: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateModelConfigRequest {
    #[serde(default)]
    pub pin_policy: Option<PinPolicy>,
    #[serde(default)]
    pub idle_timeout_sec: Option<u64>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemStatusResponse {
    pub platform: String,
    pub pid: u32,
    pub budget: ResourceVector,
    pub used: ResourceVector,
    pub memory_pressure: MemoryPressure,
    pub thermal_state: ThermalState,
    pub loaded_models: Vec<ModelStatusInfo>,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub caller_counts: BTreeMap<String, u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_partial_worker_timing_metrics() {
        let parsed: TimingMetrics =
            serde_json::from_str(r#"{"decode_ms":123.4}"#).expect("partial timing JSON");
        assert_eq!(parsed.queue_ms, 0.0);
        assert_eq!(parsed.decode_ms, 123.4);
        assert_eq!(parsed.model_load_ms, None);
    }

    #[test]
    fn asr_stream_dtos_roundtrip_and_default_model() {
        let start: AsrStreamStartRequest =
            serde_json::from_str(r#"{"prompt":"Hotwords: 言墨"}"#).expect("default start req");
        assert_eq!(start.model, "qwen3-asr-1.7b");
        assert_eq!(start.language, None);
        assert_eq!(start.prompt.as_deref(), Some("Hotwords: 言墨"));

        let finish_req: AsrStreamFinishRequest =
            serde_json::from_str(r#"{"session_id":"s-1"}"#).expect("default finish req");
        assert_eq!(finish_req.model, "qwen3-asr-1.7b");
        assert_eq!(finish_req.session_id, "s-1");
        assert!(finish_req.close_after);

        let chunk_resp = AsrStreamChunkResponse {
            session_id: "s-1".to_string(),
            confirmed_text: "明天".to_string(),
            provisional_text: "见".to_string(),
            language: Some("Chinese".to_string()),
            decode_ms: 18.5,
        };
        let round: AsrStreamChunkResponse =
            serde_json::from_slice(&serde_json::to_vec(&chunk_resp).unwrap()).unwrap();
        assert_eq!(round, chunk_resp);

        let finish_resp = AsrStreamFinishResponse {
            session_id: "s-1".to_string(),
            text: "明天见。".to_string(),
            language: Some("Chinese".to_string()),
            decode_ms: 11.2,
        };
        let finish_round: AsrStreamFinishResponse =
            serde_json::from_slice(&serde_json::to_vec(&finish_resp).unwrap()).unwrap();
        assert_eq!(finish_round, finish_resp);
    }

    #[test]
    fn shot_detection_dtos_roundtrip_and_defaults() {
        let req: ShotDetectionRequest =
            serde_json::from_str(r#"{"file_path":"/tmp/sample.mp4"}"#).expect("default shot req");
        assert_eq!(req.model, "video-shot-transnetv2");
        assert_eq!(req.file_path, "/tmp/sample.mp4");
        assert_eq!(req.threshold, None);
        assert_eq!(req.min_shot_frames, None);
        assert!(req.detect_black);
        assert!(!req.include_predictions);

        let resp = ShotDetectionResponse {
            fps: 25.0,
            frame_count: 100,
            duration_ms: 4000,
            threshold: 0.5,
            usable_shot_count: 2,
            shots: vec![ShotSegment {
                shot_id: 1,
                start_frame: 0,
                end_frame: 49,
                safe_start_frame: 0,
                safe_end_frame: 49,
                start_ms: 0,
                end_ms: 2000,
                duration_ms: 2000,
                cut_conf: 1.0,
                cut_source: "start".to_string(),
                gradual: false,
                transition: false,
            }],
            black_segments: vec![],
            review_weak_peaks: vec![22],
            single_frame_predictions: None,
            all_frame_predictions: None,
            x_acpm_timing: None,
        };
        let encoded = serde_json::to_vec(&resp).unwrap();
        let decoded: ShotDetectionResponse = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, resp);
    }
}
