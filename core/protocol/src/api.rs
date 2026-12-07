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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_proposed_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_accepted_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_passthrough_reason: Option<String>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatPrefillRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub prompt_cache_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatPrefillResponse {
    pub model: String,
    pub prefix_tokens: u32,
    pub kv_cache_hit: bool,
    pub prefill_ms: f64,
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
    #[serde(default)]
    pub voice_clip_id: Option<String>,
    #[serde(default)]
    pub voice_tags: Vec<String>,
    #[serde(default)]
    pub exclude_clip_ids: Vec<String>,
    #[serde(default)]
    pub exclude_source: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechFileResponse {
    pub output_path: String,
    pub bytes: u64,
    pub sample_rate: u32,
    pub duration_ms: i64,
    pub voice_cache_hit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_clip_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_clip_score: Option<f32>,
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
    #[serde(default)]
    pub clip_count: usize,
    #[serde(default)]
    pub total_duration_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_clip_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceClip {
    pub clip_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_text: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality_score: Option<f32>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub is_default: bool,
    pub duration_ms: i64,
    pub sha256: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceDetailResponse {
    pub voice: VoiceProfile,
    pub clips: Vec<VoiceClip>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CreateVoiceRequest {
    pub name: String,
    #[serde(default)]
    pub reference_audio: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub match_text: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub quality_score: Option<f32>,
    #[serde(default)]
    pub trim_silence: bool,
    #[serde(default)]
    pub auto_transcribe: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateVoiceRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub default_clip_id: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AddVoiceClipItem {
    pub reference_audio: String,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub match_text: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub quality_score: Option<f32>,
    #[serde(default)]
    pub trim_silence: bool,
    #[serde(default)]
    pub auto_transcribe: bool,
    #[serde(default)]
    pub set_default: bool,
    #[serde(default)]
    pub update_if_duplicate: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AddVoiceClipsRequest {
    #[serde(default)]
    pub clips: Option<Vec<AddVoiceClipItem>>,
    #[serde(default)]
    pub reference_audio: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub match_text: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub quality_score: Option<f32>,
    #[serde(default)]
    pub trim_silence: bool,
    #[serde(default)]
    pub auto_transcribe: bool,
    #[serde(default)]
    pub set_default: bool,
    #[serde(default)]
    pub update_if_duplicate: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceImportError {
    pub item: String,
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddVoiceClipsResponse {
    pub voice: VoiceProfile,
    pub added: Vec<VoiceClip>,
    pub deduplicated: Vec<VoiceClip>,
    #[serde(default)]
    pub errors: Vec<VoiceImportError>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UpdateVoiceClipRequest {
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub match_text: Option<String>,
    #[serde(default)]
    pub tags: Option<Vec<String>>,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub quality_score: Option<f32>,
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub set_default: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportVoiceClipsRequest {
    #[serde(default)]
    pub index_path: Option<String>,
    #[serde(default)]
    pub dir_path: Option<String>,
    #[serde(default)]
    pub base_dir: Option<String>,
    #[serde(default)]
    pub trim_silence: bool,
    #[serde(default)]
    pub auto_transcribe: bool,
    #[serde(default)]
    pub update_if_duplicate: bool,
    #[serde(default)]
    pub default_tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportVoiceClipsResponse {
    pub voice: VoiceProfile,
    pub imported_count: usize,
    pub deduplicated_count: usize,
    pub failed_count: usize,
    pub imported_clip_ids: Vec<String>,
    #[serde(default)]
    pub errors: Vec<VoiceImportError>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceMatchRequest {
    pub text: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub exclude_clip_ids: Vec<String>,
    #[serde(default)]
    pub exclude_source: Option<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceMatchCandidate {
    pub clip_id: String,
    pub score: f32,
    pub lexical_score: f32,
    pub structure_score: f32,
    pub tag_bonus: f32,
    pub quality_bonus: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_text: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub duration_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceMatchResponse {
    pub voice_id: String,
    pub fallback_used: bool,
    pub candidates: Vec<VoiceMatchCandidate>,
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

fn default_segment_model() -> String {
    "video-seg-sam2.1-large".to_string()
}

fn default_mask_scale() -> f32 {
    0.5
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoSegmentJobInput {
    #[serde(default)]
    pub id: Option<String>,
    pub start_sec: f64,
    pub end_sec: f64,
    #[serde(default)]
    pub prompt_sec: Option<f64>,
    #[serde(rename = "box", default)]
    pub box_coords: Option<[f32; 4]>,
    #[serde(default)]
    pub positive_points: Vec<[f32; 2]>,
    #[serde(default)]
    pub negative_points: Vec<[f32; 2]>,
    #[serde(default)]
    pub output_path: Option<String>,
    #[serde(default = "default_true")]
    pub skip_existing: bool,
    #[serde(default)]
    pub return_npz_base64: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoSegmentRequest {
    #[serde(default = "default_segment_model")]
    pub model: String,
    pub file_path: String,
    #[serde(default)]
    pub crop: Option<String>,
    #[serde(default)]
    pub fps: Option<f64>,
    #[serde(default = "default_mask_scale")]
    pub mask_scale: f32,
    pub jobs: Vec<VideoSegmentJobInput>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoSegmentJobResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub start_sec: f64,
    pub end_sec: f64,
    pub start_frame: usize,
    pub frame_count: usize,
    pub prompt_frame_offset: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_path: Option<String>,
    pub skipped: bool,
    pub cover_mean: f32,
    pub cover_min: f32,
    pub empty_frames: usize,
    pub decode_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub npz_base64: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoSegmentResponse {
    pub model: String,
    pub device: String,
    pub fps: f64,
    pub mask_width: usize,
    pub mask_height: usize,
    pub jobs: Vec<VideoSegmentJobResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_acpm_timing: Option<TimingMetrics>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeKind {
    NativeBinary,
    PythonVenv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeSetupPhase {
    #[default]
    Idle,
    Installing,
    Ready,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeStatusInfo {
    pub id: String,
    pub display_name: String,
    pub kind: RuntimeKind,
    pub ready: bool,
    pub managed: bool,
    pub can_setup: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable_override: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub managed_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default)]
    pub packages: BTreeMap<String, String>,
    pub setup_phase: RuntimeSetupPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setup_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimesListResponse {
    pub runtimes: Vec<RuntimeStatusInfo>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateRuntimeConfigRequest {
    #[serde(default)]
    pub executable_path: Option<String>,
    #[serde(default)]
    pub clear_override: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelScanCandidate {
    pub model_id: String,
    pub display_name: String,
    pub capability: Capability,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_quant: Option<String>,
    pub source_label: String,
    pub already_installed: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelScanRequest {
    #[serde(default)]
    pub auto_bind: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelScanResponse {
    pub candidates: Vec<ModelScanCandidate>,
    #[serde(default)]
    pub bound_model_ids: Vec<String>,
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
    #[serde(default)]
    pub voice_clip_id: Option<String>,
    #[serde(default)]
    pub voice_tags: Vec<String>,
    #[serde(default)]
    pub exclude_clip_ids: Vec<String>,
    #[serde(default)]
    pub exclude_source: Option<String>,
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
    #[serde(default)]
    pub voice_clip_id: Option<String>,
    #[serde(default)]
    pub voice_tags: Vec<String>,
    #[serde(default)]
    pub exclude_clip_ids: Vec<String>,
    #[serde(default)]
    pub exclude_source: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    pub matched_clip_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_clip_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelInstallSource {
    Managed,
    LocalOverride,
    Bundled,
    HfCache,
    #[default]
    NotInstalled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatusInfo {
    pub id: String,
    pub capability: Capability,
    pub display_name: String,
    pub selected_variant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_id: Option<String>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_path: Option<String>,
    #[serde(default)]
    pub mtp_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_source: Option<ModelInstallSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_revision: Option<String>,
    #[serde(default)]
    pub update_available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update_download_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update_release_notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update_blocked_reason: Option<String>,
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

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckModelUpdatesRequest {
    #[serde(default)]
    pub refresh_remote: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateModelRequest {
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub switch_to_managed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelUpdateSummary {
    pub model_id: String,
    pub variant_id: String,
    pub install_source: ModelInstallSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_revision: Option<String>,
    pub available_revision: String,
    pub update_available: bool,
    pub download_bytes: u64,
    pub total_bytes: u64,
    pub changed_files: usize,
    pub reused_files: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_runtime_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckModelUpdatesResponse {
    pub checked_at: String,
    pub registry_source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_url: Option<String>,
    pub remote_refreshed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_error: Option<String>,
    pub updates_available: usize,
    pub models: Vec<ModelUpdateSummary>,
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
    pub mtp_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_enabled: Option<bool>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_proxy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_url: Option<String>,
    #[serde(default)]
    pub auto_check_model_updates: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_last_checked_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_source: Option<String>,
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
    #[serde(default)]
    pub download_proxy: Option<String>,
    #[serde(default)]
    pub clear_download_proxy: bool,
    #[serde(default)]
    pub registry_url: Option<String>,
    #[serde(default)]
    pub clear_registry_url: bool,
    #[serde(default)]
    pub auto_check_model_updates: Option<bool>,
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
    #[serde(default)]
    pub mtp_path: Option<String>,
    #[serde(default)]
    pub mtp_enabled: Option<bool>,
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

    #[test]
    fn multi_clip_voice_dtos_roundtrip_and_backward_compat() {
        // Legacy VoiceProfile JSON without multi-clip fields still deserializes cleanly.
        let legacy_profile: VoiceProfile = serde_json::from_str(
            r#"{
                "voice_id":"v_abc123",
                "name":"Legacy",
                "reference_text":"hello",
                "language":"zh",
                "duration_ms":1200,
                "sha256":"deadbeef",
                "created_at":"2026-12-01T00:00:00Z"
            }"#,
        )
        .expect("legacy profile deserializes");
        assert_eq!(legacy_profile.clip_count, 0);
        assert_eq!(legacy_profile.total_duration_ms, 0);
        assert!(legacy_profile.tags.is_empty());

        let create_empty: CreateVoiceRequest =
            serde_json::from_str(r#"{"name":"EmptyVoice"}"#).expect("empty create voice");
        assert_eq!(create_empty.reference_audio, None);
        assert!(!create_empty.trim_silence);
        assert!(!create_empty.auto_transcribe);

        let match_resp = VoiceMatchResponse {
            voice_id: "v_abc123".to_string(),
            fallback_used: false,
            candidates: vec![VoiceMatchCandidate {
                clip_id: "c_001".to_string(),
                score: 0.875,
                lexical_score: 0.9,
                structure_score: 0.8,
                tag_bonus: 0.05,
                quality_bonus: 0.02,
                reference_text: Some("大家好".to_string()),
                match_text: Some("大家好".to_string()),
                tags: vec!["intro".to_string()],
                style: Some("plain".to_string()),
                source: Some("ep01".to_string()),
                duration_ms: 4200,
            }],
        };
        let encoded = serde_json::to_vec(&match_resp).unwrap();
        let decoded: VoiceMatchResponse = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, match_resp);

        let speech_req: SpeechRequest = serde_json::from_str(
            r#"{"model":"qwen3-tts-1.7b","input":"测试","voice":"v_abc123","voice_tags":["intro"]}"#,
        )
        .expect("speech req with tags");
        assert_eq!(speech_req.voice_tags, vec!["intro"]);
        assert_eq!(speech_req.voice_clip_id, None);
    }

    #[test]
    fn video_segment_and_runtime_scan_dtos_roundtrip() {
        let seg_req: VideoSegmentRequest = serde_json::from_str(
            r#"{
                "file_path": "/tmp/ep.mp4",
                "jobs": [
                    {
                        "start_sec": 1.2,
                        "end_sec": 2.4,
                        "box": [0.1, 0.2, 0.8, 0.9]
                    }
                ]
            }"#,
        )
        .expect("default video segment req");
        assert_eq!(seg_req.model, "video-seg-sam2.1-large");
        assert!((seg_req.mask_scale - 0.5).abs() < 1e-6);
        assert_eq!(seg_req.jobs.len(), 1);
        assert!(seg_req.jobs[0].skip_existing);
        assert!(!seg_req.jobs[0].return_npz_base64);
        assert_eq!(seg_req.jobs[0].box_coords, Some([0.1, 0.2, 0.8, 0.9]));

        let seg_resp = VideoSegmentResponse {
            model: "video-seg-sam2.1-large".to_string(),
            device: "mps".to_string(),
            fps: 23.976,
            mask_width: 960,
            mask_height: 540,
            jobs: vec![VideoSegmentJobResult {
                id: Some("j1".to_string()),
                start_sec: 1.2,
                end_sec: 2.4,
                start_frame: 29,
                frame_count: 29,
                prompt_frame_offset: 0,
                output_path: Some("/tmp/mask.npz".to_string()),
                skipped: false,
                cover_mean: 0.125,
                cover_min: 0.08,
                empty_frames: 0,
                decode_ms: 420.5,
                npz_base64: None,
            }],
            x_acpm_timing: None,
        };
        let encoded = serde_json::to_vec(&seg_resp).unwrap();
        let decoded: VideoSegmentResponse = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, seg_resp);

        let mut pkgs = BTreeMap::new();
        pkgs.insert("torch".to_string(), "2.9.0".to_string());
        pkgs.insert("transformers".to_string(), "4.57.0".to_string());
        let rt_status = RuntimeStatusInfo {
            id: "python-torch".to_string(),
            display_name: "Python PyTorch (MPS / CUDA)".to_string(),
            kind: RuntimeKind::PythonVenv,
            ready: true,
            managed: true,
            can_setup: true,
            executable_path: Some("/tmp/venvs/python-torch/bin/python".to_string()),
            executable_override: None,
            managed_dir: Some("/tmp/venvs/python-torch".to_string()),
            uv_path: Some("/opt/homebrew/bin/uv".to_string()),
            device: Some("mps".to_string()),
            packages: pkgs,
            setup_phase: RuntimeSetupPhase::Ready,
            setup_message: None,
            error: None,
        };
        let rt_round: RuntimeStatusInfo =
            serde_json::from_slice(&serde_json::to_vec(&rt_status).unwrap()).unwrap();
        assert_eq!(rt_round, rt_status);

        let scan_resp = ModelScanResponse {
            candidates: vec![ModelScanCandidate {
                model_id: "video-seg-sam2.1-large".to_string(),
                display_name: "SAM 2.1".to_string(),
                capability: Capability::Segment,
                path: "/tmp/sam2".to_string(),
                detected_quant: Some("fp32".to_string()),
                source_label: "HuggingFace 标准缓存".to_string(),
                already_installed: true,
            }],
            bound_model_ids: vec![],
        };
        let scan_round: ModelScanResponse =
            serde_json::from_slice(&serde_json::to_vec(&scan_resp).unwrap()).unwrap();
        assert_eq!(scan_round, scan_resp);
    }
}
