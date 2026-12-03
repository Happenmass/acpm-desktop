use crate::voice_matcher::VoiceMatchIndex;
use acpm_protocol::{
    AddVoiceClipItem, ApiError, ErrorCode, FailureStage, ImportVoiceClipsRequest,
    ImportVoiceClipsResponse, UpdateVoiceClipRequest, UpdateVoiceRequest, VoiceClip,
    VoiceDetailResponse, VoiceImportError, VoiceMatchRequest, VoiceMatchResponse, VoiceProfile,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, RwLock};
use tracing::warn;
use uuid::Uuid;

const MIN_VOICE_DURATION_MS: i64 = 100;
const MAX_VOICE_DURATION_MS: i64 = 600_000;
const VOICE_RECORD_VERSION: u32 = 2;
const TRIM_GATE_DB: f32 = -45.0;
const TRIM_HEAD_PAD_SAMPLES: usize = 1_920; // 0.08 s @ 24 kHz
const TRIM_TAIL_PAD_SAMPLES: usize = 7_200; // 0.30 s @ 24 kHz
const TRIM_HOP_SAMPLES: usize = 240; // 10 ms @ 24 kHz

#[derive(Debug, Clone)]
pub struct ResolvedSpeechVoice {
    pub voice: Option<String>,
    pub reference_audio: Option<String>,
    pub reference_text: Option<String>,
    pub matched_clip_id: Option<String>,
    pub matched_clip_score: Option<f32>,
}

#[derive(Debug, Clone)]
pub enum VoiceStoreError {
    InvalidInput { code: &'static str, message: String },
    NotFound { code: &'static str, message: String },
    InvalidAudio { code: &'static str, message: String },
    Internal { message: String },
}

impl VoiceStoreError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidInput { code, .. }
            | Self::NotFound { code, .. }
            | Self::InvalidAudio { code, .. } => code,
            Self::Internal { .. } => "VOICE_STORE_ERROR",
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Self::InvalidInput { message, .. }
            | Self::NotFound { message, .. }
            | Self::InvalidAudio { message, .. }
            | Self::Internal { message } => message,
        }
    }

    pub fn into_api_error(self, request_id: &str) -> ApiError {
        match self {
            Self::InvalidInput { code, message } => ApiError::new(
                ErrorCode::InvalidRequest,
                FailureStage::HttpAdmission,
                code,
                message,
                request_id,
            ),
            Self::NotFound { code, message } => ApiError::new(
                ErrorCode::NotFound,
                FailureStage::HttpAdmission,
                code,
                message,
                request_id,
            ),
            Self::InvalidAudio { code, message } => ApiError::new(
                ErrorCode::AudioValidationFailed,
                FailureStage::AudioValidation,
                code,
                message,
                request_id,
            ),
            Self::Internal { message } => ApiError::new(
                ErrorCode::InferenceFailed,
                FailureStage::HttpAdmission,
                "VOICE_STORE_ERROR",
                message,
                request_id,
            ),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredVoiceRecord {
    version: u32,
    voice_id: String,
    name: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    notes: Option<String>,
    #[serde(default)]
    default_clip_id: Option<String>,
    created_at: String,
    updated_at: String,
    #[serde(default)]
    clips: Vec<VoiceClip>,
}

#[derive(Clone)]
struct VoiceEntry {
    record: StoredVoiceRecord,
    is_legacy: bool,
    match_index: Arc<VoiceMatchIndex>,
}

impl VoiceEntry {
    fn from_record(mut record: StoredVoiceRecord, is_legacy: bool) -> Self {
        sync_default_flags(&mut record);
        let match_index = Arc::new(VoiceMatchIndex::build(&record.clips));
        Self {
            record,
            is_legacy,
            match_index,
        }
    }

    fn to_profile(&self) -> VoiceProfile {
        let default_clip = self.default_clip();
        let mut tag_set = BTreeSet::new();
        let mut total_duration_ms = 0i64;
        for c in &self.record.clips {
            total_duration_ms = total_duration_ms.saturating_add(c.duration_ms);
            for t in &c.tags {
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    tag_set.insert(trimmed.to_string());
                }
            }
        }
        VoiceProfile {
            voice_id: self.record.voice_id.clone(),
            name: self.record.name.clone(),
            reference_text: default_clip.and_then(|c| c.reference_text.clone()),
            language: self.record.language.clone(),
            notes: self.record.notes.clone(),
            duration_ms: default_clip.map(|c| c.duration_ms).unwrap_or(0),
            sha256: default_clip.map(|c| c.sha256.clone()).unwrap_or_default(),
            created_at: self.record.created_at.clone(),
            clip_count: self.record.clips.len(),
            total_duration_ms,
            default_clip_id: self.record.default_clip_id.clone(),
            tags: tag_set.into_iter().collect(),
            updated_at: Some(self.record.updated_at.clone()),
        }
    }

    fn default_clip(&self) -> Option<&VoiceClip> {
        self.record
            .default_clip_id
            .as_deref()
            .and_then(|id| self.record.clips.iter().find(|c| c.clip_id == id))
            .or_else(|| self.record.clips.iter().find(|c| c.is_default))
            .or_else(|| self.record.clips.iter().find(|c| c.enabled))
            .or_else(|| self.record.clips.first())
    }

    fn clip_wav_path(&self, voices_dir: &Path, clip_id: &str) -> PathBuf {
        let voice_dir = voices_dir.join(&self.record.voice_id);
        if self.is_legacy {
            voice_dir.join("ref.wav")
        } else {
            voice_dir.join("clips").join(format!("{clip_id}.wav"))
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct NewClipInput {
    pub reference_text: Option<String>,
    pub match_text: Option<String>,
    pub tags: Vec<String>,
    pub style: Option<String>,
    pub source: Option<String>,
    pub notes: Option<String>,
    pub quality_score: Option<f32>,
    pub trim_silence: bool,
    pub set_default: bool,
    pub update_if_duplicate: bool,
}

#[derive(Debug, Clone)]
pub struct AddedClipOutcome {
    pub voice: VoiceProfile,
    pub clip: VoiceClip,
    pub deduplicated: bool,
}

#[derive(Clone)]
pub struct VoiceStore {
    voices_dir: PathBuf,
    entries: Arc<RwLock<BTreeMap<String, VoiceEntry>>>,
    write_lock: Arc<std::sync::Mutex<()>>,
}

impl VoiceStore {
    pub fn open(voices_dir: impl Into<PathBuf>) -> Result<Self, String> {
        let voices_dir = voices_dir.into();
        std::fs::create_dir_all(&voices_dir)
            .map_err(|e| format!("failed creating voices_dir {}: {e}", voices_dir.display()))?;

        let mut entries = BTreeMap::new();
        let read_dir = std::fs::read_dir(&voices_dir)
            .map_err(|e| format!("failed scanning voices_dir {}: {e}", voices_dir.display()))?;

        for dir_entry in read_dir.flatten() {
            let path = dir_entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(dir_name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if dir_name.starts_with('.') || !is_valid_id(dir_name) {
                continue;
            }
            let meta_path = path.join("meta.json");
            if !meta_path.is_file() {
                continue;
            }
            let Ok(raw_meta) = std::fs::read_to_string(&meta_path) else {
                warn!(dir = %path.display(), "ignoring unreadable voice metadata directory");
                continue;
            };

            if let Ok(mut record) = serde_json::from_str::<StoredVoiceRecord>(&raw_meta) {
                if record.version >= VOICE_RECORD_VERSION {
                    record.voice_id = dir_name.to_string();
                    let clips_dir = path.join("clips");
                    record.clips.retain(|c| {
                        let ok = is_valid_id(&c.clip_id)
                            && clips_dir.join(format!("{}.wav", c.clip_id)).is_file();
                        if !ok {
                            warn!(voice_id = dir_name, clip_id = %c.clip_id, "dropping missing clip wav from meta.json");
                        }
                        ok
                    });
                    let entry = VoiceEntry::from_record(record, false);
                    entries.insert(dir_name.to_string(), entry);
                    continue;
                }
            }

            let legacy_wav = path.join("ref.wav");
            if legacy_wav.is_file() {
                if let Ok(legacy) = serde_json::from_str::<VoiceProfile>(&raw_meta) {
                    let clip_id = "c_legacy".to_string();
                    let clip = VoiceClip {
                        clip_id: clip_id.clone(),
                        reference_text: legacy.reference_text,
                        match_text: None,
                        tags: legacy.tags,
                        style: None,
                        source: None,
                        notes: None,
                        quality_score: None,
                        enabled: true,
                        is_default: true,
                        duration_ms: legacy.duration_ms,
                        sha256: legacy.sha256,
                        created_at: legacy.created_at.clone(),
                    };
                    let record = StoredVoiceRecord {
                        version: VOICE_RECORD_VERSION,
                        voice_id: dir_name.to_string(),
                        name: legacy.name,
                        language: legacy.language,
                        notes: legacy.notes,
                        default_clip_id: Some(clip_id),
                        created_at: legacy.created_at.clone(),
                        updated_at: legacy.updated_at.unwrap_or(legacy.created_at),
                        clips: vec![clip],
                    };
                    entries.insert(dir_name.to_string(), VoiceEntry::from_record(record, true));
                    continue;
                }
            }

            warn!(dir = %path.display(), "ignoring unrecognized voice metadata directory");
        }

        Ok(Self {
            voices_dir,
            entries: Arc::new(RwLock::new(entries)),
            write_lock: Arc::new(std::sync::Mutex::new(())),
        })
    }

    pub async fn create_empty_voice(
        &self,
        name: String,
        language: Option<String>,
        notes: Option<String>,
    ) -> Result<VoiceProfile, VoiceStoreError> {
        let name = clean_required_name(&name)?;
        let language = normalize_opt_string(language);
        let notes = normalize_opt_string(notes);

        let store = self.clone();
        tokio::task::spawn_blocking(move || {
            let short = Uuid::new_v4().simple().to_string();
            let voice_id = format!("v_{}", &short[..12]);
            let now = Utc::now().to_rfc3339();
            let record = StoredVoiceRecord {
                version: VOICE_RECORD_VERSION,
                voice_id: voice_id.clone(),
                name,
                language,
                notes,
                default_clip_id: None,
                created_at: now.clone(),
                updated_at: now,
                clips: Vec::new(),
            };

            let _guard = store.write_lock.lock().unwrap();
            let stage_dir = store.voices_dir.join(format!(".tmp-{voice_id}"));
            let final_dir = store.voices_dir.join(&voice_id);
            if stage_dir.exists() {
                let _ = std::fs::remove_dir_all(&stage_dir);
            }
            std::fs::create_dir_all(stage_dir.join("clips")).map_err(|e| {
                VoiceStoreError::Internal {
                    message: format!("Failed creating staging dir {}: {e}", stage_dir.display()),
                }
            })?;
            let res = (|| -> Result<(), VoiceStoreError> {
                write_meta_atomic(&stage_dir.join("meta.json"), &record)?;
                if final_dir.exists() {
                    let _ = std::fs::remove_dir_all(&final_dir);
                }
                std::fs::rename(&stage_dir, &final_dir).map_err(|e| VoiceStoreError::Internal {
                    message: format!("Failed committing voice dir: {e}"),
                })?;
                Ok(())
            })();
            if let Err(err) = res {
                let _ = std::fs::remove_dir_all(&stage_dir);
                return Err(err);
            }

            let entry = VoiceEntry::from_record(record, false);
            let profile = entry.to_profile();
            store.entries.write().unwrap().insert(voice_id, entry);
            Ok(profile)
        })
        .await
        .map_err(|e| VoiceStoreError::Internal {
            message: format!("Voice creation worker panicked: {e}"),
        })?
    }

    #[allow(dead_code)]
    pub async fn register_from_file(
        &self,
        name: String,
        src_path: &Path,
        reference_text: Option<String>,
        language: Option<String>,
        notes: Option<String>,
    ) -> Result<VoiceProfile, VoiceStoreError> {
        let clip_input = NewClipInput {
            reference_text,
            ..Default::default()
        };
        self.register_from_file_with_options(name, src_path, language, notes, clip_input)
            .await
    }

    pub async fn register_from_file_with_options(
        &self,
        name: String,
        src_path: &Path,
        language: Option<String>,
        notes: Option<String>,
        clip_input: NewClipInput,
    ) -> Result<VoiceProfile, VoiceStoreError> {
        let name = clean_required_name(&name)?;
        if !src_path.is_file() {
            return Err(VoiceStoreError::InvalidAudio {
                code: "REFERENCE_AUDIO_NOT_FOUND",
                message: format!("Reference audio '{}' does not exist.", src_path.display()),
            });
        }
        let src_bytes = std::fs::read(src_path).map_err(|e| VoiceStoreError::InvalidAudio {
            code: "REFERENCE_AUDIO_UNREADABLE",
            message: format!("Failed reading '{}': {e}", src_path.display()),
        })?;
        let filename_hint = src_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToOwned::to_owned);
        self.register_from_bytes_with_options(
            name,
            filename_hint.as_deref(),
            src_bytes,
            language,
            notes,
            clip_input,
        )
        .await
    }

    #[allow(dead_code)]
    pub async fn register_from_bytes(
        &self,
        name: String,
        filename_hint: Option<&str>,
        audio_bytes: Vec<u8>,
        reference_text: Option<String>,
        language: Option<String>,
        notes: Option<String>,
    ) -> Result<VoiceProfile, VoiceStoreError> {
        let clip_input = NewClipInput {
            reference_text,
            ..Default::default()
        };
        self.register_from_bytes_with_options(
            name,
            filename_hint,
            audio_bytes,
            language,
            notes,
            clip_input,
        )
        .await
    }

    pub async fn register_from_bytes_with_options(
        &self,
        name: String,
        filename_hint: Option<&str>,
        audio_bytes: Vec<u8>,
        language: Option<String>,
        notes: Option<String>,
        clip_input: NewClipInput,
    ) -> Result<VoiceProfile, VoiceStoreError> {
        let profile = self
            .create_empty_voice(name, language, notes.clone())
            .await?;
        let mut input = clip_input;
        input.set_default = true;
        if input.notes.is_none() {
            input.notes = notes;
        }
        match self
            .add_clip_from_bytes(&profile.voice_id, filename_hint, audio_bytes, input)
            .await
        {
            Ok(outcome) => Ok(outcome.voice),
            Err(err) => {
                let _ = self.delete(&profile.voice_id);
                Err(err)
            }
        }
    }

    pub async fn add_clip_from_file(
        &self,
        voice_id: &str,
        src_path: &Path,
        input: NewClipInput,
    ) -> Result<AddedClipOutcome, VoiceStoreError> {
        if !is_valid_id(voice_id) {
            return Err(VoiceStoreError::InvalidInput {
                code: "INVALID_VOICE_ID",
                message: format!("Invalid voice_id '{voice_id}'."),
            });
        }
        if !self.exists(voice_id) {
            return Err(VoiceStoreError::NotFound {
                code: "VOICE_NOT_FOUND",
                message: format!("Voice '{voice_id}' not found."),
            });
        }
        if !src_path.is_file() {
            return Err(VoiceStoreError::InvalidAudio {
                code: "REFERENCE_AUDIO_NOT_FOUND",
                message: format!("Reference audio '{}' does not exist.", src_path.display()),
            });
        }
        let src_bytes = std::fs::read(src_path).map_err(|e| VoiceStoreError::InvalidAudio {
            code: "REFERENCE_AUDIO_UNREADABLE",
            message: format!("Failed reading '{}': {e}", src_path.display()),
        })?;
        let filename_hint = src_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(ToOwned::to_owned);
        self.add_clip_from_bytes(voice_id, filename_hint.as_deref(), src_bytes, input)
            .await
    }

    pub async fn add_clip_from_bytes(
        &self,
        voice_id: &str,
        filename_hint: Option<&str>,
        audio_bytes: Vec<u8>,
        input: NewClipInput,
    ) -> Result<AddedClipOutcome, VoiceStoreError> {
        if !is_valid_id(voice_id) {
            return Err(VoiceStoreError::InvalidInput {
                code: "INVALID_VOICE_ID",
                message: format!("Invalid voice_id '{voice_id}'."),
            });
        }
        if !self.exists(voice_id) {
            return Err(VoiceStoreError::NotFound {
                code: "VOICE_NOT_FOUND",
                message: format!("Voice '{voice_id}' not found."),
            });
        }
        if audio_bytes.is_empty() {
            return Err(VoiceStoreError::InvalidAudio {
                code: "EMPTY_REFERENCE_AUDIO",
                message: "Uploaded reference audio is empty.".to_string(),
            });
        }

        let ext = filename_hint
            .and_then(|f| Path::new(f).extension().and_then(|e| e.to_str()))
            .filter(|e| e.chars().all(|c| c.is_ascii_alphanumeric()) && e.len() <= 10)
            .unwrap_or("bin")
            .to_string();

        let store = self.clone();
        let voice_id = voice_id.to_string();
        tokio::task::spawn_blocking(move || {
            let (wav_bytes, duration_ms) =
                normalize_audio_bytes(&audio_bytes, &ext, input.trim_silence)?;
            if !(MIN_VOICE_DURATION_MS..=MAX_VOICE_DURATION_MS).contains(&duration_ms) {
                return Err(VoiceStoreError::InvalidAudio {
                    code: "INVALID_REFERENCE_AUDIO_DURATION",
                    message: format!(
                        "Reference audio duration ({duration_ms} ms) must be between {MIN_VOICE_DURATION_MS} ms and {MAX_VOICE_DURATION_MS} ms."
                    ),
                });
            }

            let sha256 = compute_sha256_hex(&wav_bytes);
            let reference_text = normalize_opt_string(input.reference_text);
            let match_text = normalize_opt_string(input.match_text);
            let tags = clean_tags(input.tags);
            let style = normalize_opt_string(input.style);
            let source = normalize_opt_string(input.source);
            let notes = normalize_opt_string(input.notes);
            let quality_score = input.quality_score.map(|q| q.clamp(0.0, 1.0));

            let _guard = store.write_lock.lock().unwrap();
            let mut entry = store
                .entries
                .read()
                .unwrap()
                .get(&voice_id)
                .cloned()
                .ok_or_else(|| VoiceStoreError::NotFound {
                    code: "VOICE_NOT_FOUND",
                    message: format!("Voice '{voice_id}' not found."),
                })?;

            store.ensure_migrated_v2_locked(&mut entry)?;

            if let Some(existing_idx) = entry
                .record
                .clips
                .iter()
                .position(|c| c.sha256 == sha256)
            {
                let mut mutated = false;
                if input.update_if_duplicate {
                    let clip = &mut entry.record.clips[existing_idx];
                    if reference_text.is_some() && clip.reference_text != reference_text {
                        clip.reference_text = reference_text;
                        mutated = true;
                    }
                    if match_text.is_some() && clip.match_text != match_text {
                        clip.match_text = match_text;
                        mutated = true;
                    }
                    if !tags.is_empty() {
                        let merged = merge_tags(&clip.tags, &tags);
                        if merged != clip.tags {
                            clip.tags = merged;
                            mutated = true;
                        }
                    }
                    if style.is_some() && clip.style != style {
                        clip.style = style;
                        mutated = true;
                    }
                    if source.is_some() && clip.source != source {
                        clip.source = source;
                        mutated = true;
                    }
                    if notes.is_some() && clip.notes != notes {
                        clip.notes = notes;
                        mutated = true;
                    }
                    if quality_score.is_some() && clip.quality_score != quality_score {
                        clip.quality_score = quality_score;
                        mutated = true;
                    }
                }
                if input.set_default {
                    let cid = entry.record.clips[existing_idx].clip_id.clone();
                    if entry.record.default_clip_id.as_deref() != Some(&cid) {
                        entry.record.default_clip_id = Some(cid);
                        mutated = true;
                    }
                }
                if mutated {
                    entry.record.updated_at = Utc::now().to_rfc3339();
                    sync_default_flags(&mut entry.record);
                    store.persist_v2_meta_locked(&entry.record)?;
                    entry = VoiceEntry::from_record(entry.record, false);
                    store
                        .entries
                        .write()
                        .unwrap()
                        .insert(voice_id.clone(), entry.clone());
                }
                let clip = entry.record.clips[existing_idx].clone();
                return Ok(AddedClipOutcome {
                    voice: entry.to_profile(),
                    clip,
                    deduplicated: true,
                });
            }

            let short = Uuid::new_v4().simple().to_string();
            let clip_id = format!("c_{}", &short[..12]);
            let clips_dir = store.voices_dir.join(&voice_id).join("clips");
            std::fs::create_dir_all(&clips_dir).map_err(|e| VoiceStoreError::Internal {
                message: format!("Failed creating clips dir {}: {e}", clips_dir.display()),
            })?;
            let wav_path = clips_dir.join(format!("{clip_id}.wav"));
            write_bytes_atomic(&wav_path, &wav_bytes)?;

            let now = Utc::now().to_rfc3339();
            let make_default = input.set_default
                || entry.record.default_clip_id.is_none()
                || entry.record.clips.is_empty();
            let clip = VoiceClip {
                clip_id: clip_id.clone(),
                reference_text,
                match_text,
                tags,
                style,
                source,
                notes,
                quality_score,
                enabled: true,
                is_default: make_default,
                duration_ms,
                sha256,
                created_at: now.clone(),
            };
            if make_default {
                entry.record.default_clip_id = Some(clip_id.clone());
            }
            entry.record.clips.push(clip.clone());
            entry.record.updated_at = now;
            sync_default_flags(&mut entry.record);

            if let Err(err) = store.persist_v2_meta_locked(&entry.record) {
                let _ = std::fs::remove_file(&wav_path);
                return Err(err);
            }

            let refreshed = VoiceEntry::from_record(entry.record, false);
            let voice_profile = refreshed.to_profile();
            let stored_clip = refreshed
                .record
                .clips
                .iter()
                .find(|c| c.clip_id == clip_id)
                .cloned()
                .unwrap_or(clip);
            store
                .entries
                .write()
                .unwrap()
                .insert(voice_id, refreshed);

            Ok(AddedClipOutcome {
                voice: voice_profile,
                clip: stored_clip,
                deduplicated: false,
            })
        })
        .await
        .map_err(|e| VoiceStoreError::Internal {
            message: format!("Voice clip worker panicked: {e}"),
        })?
    }

    pub fn update_voice(
        &self,
        voice_id: &str,
        req: UpdateVoiceRequest,
    ) -> Result<VoiceProfile, VoiceStoreError> {
        if !is_valid_id(voice_id) {
            return Err(VoiceStoreError::InvalidInput {
                code: "INVALID_VOICE_ID",
                message: format!("Invalid voice_id '{voice_id}'."),
            });
        }

        let _guard = self.write_lock.lock().unwrap();
        let mut entry = self
            .entries
            .read()
            .unwrap()
            .get(voice_id)
            .cloned()
            .ok_or_else(|| VoiceStoreError::NotFound {
                code: "VOICE_NOT_FOUND",
                message: format!("Voice '{voice_id}' not found."),
            })?;

        self.ensure_migrated_v2_locked(&mut entry)?;

        if let Some(name) = req.name {
            entry.record.name = clean_required_name(&name)?;
        }
        if let Some(language) = req.language {
            entry.record.language = normalize_opt_string(Some(language));
        }
        if let Some(notes) = req.notes {
            entry.record.notes = normalize_opt_string(Some(notes));
        }
        if let Some(default_clip_id) = req.default_clip_id {
            let clean = default_clip_id.trim();
            if !entry.record.clips.iter().any(|c| c.clip_id == clean) {
                return Err(VoiceStoreError::NotFound {
                    code: "VOICE_CLIP_NOT_FOUND",
                    message: format!("Clip '{clean}' does not belong to voice '{voice_id}'."),
                });
            }
            entry.record.default_clip_id = Some(clean.to_string());
        }

        entry.record.updated_at = Utc::now().to_rfc3339();
        sync_default_flags(&mut entry.record);
        self.persist_v2_meta_locked(&entry.record)?;

        let refreshed = VoiceEntry::from_record(entry.record, false);
        let profile = refreshed.to_profile();
        self.entries
            .write()
            .unwrap()
            .insert(voice_id.to_string(), refreshed);
        Ok(profile)
    }

    pub fn update_clip(
        &self,
        voice_id: &str,
        clip_id: &str,
        req: UpdateVoiceClipRequest,
    ) -> Result<VoiceClip, VoiceStoreError> {
        if !is_valid_id(voice_id) || !is_valid_id(clip_id) {
            return Err(VoiceStoreError::InvalidInput {
                code: "INVALID_VOICE_OR_CLIP_ID",
                message: "Invalid voice_id or clip_id.".to_string(),
            });
        }

        let _guard = self.write_lock.lock().unwrap();
        let mut entry = self
            .entries
            .read()
            .unwrap()
            .get(voice_id)
            .cloned()
            .ok_or_else(|| VoiceStoreError::NotFound {
                code: "VOICE_NOT_FOUND",
                message: format!("Voice '{voice_id}' not found."),
            })?;

        self.ensure_migrated_v2_locked(&mut entry)?;

        let idx = entry
            .record
            .clips
            .iter()
            .position(|c| c.clip_id == clip_id)
            .ok_or_else(|| VoiceStoreError::NotFound {
                code: "VOICE_CLIP_NOT_FOUND",
                message: format!("Clip '{clip_id}' not found in voice '{voice_id}'."),
            })?;

        {
            let clip = &mut entry.record.clips[idx];
            if let Some(ref_text) = req.reference_text {
                clip.reference_text = normalize_opt_string(Some(ref_text));
            }
            if let Some(match_text) = req.match_text {
                clip.match_text = normalize_opt_string(Some(match_text));
            }
            if let Some(tags) = req.tags {
                clip.tags = clean_tags(tags);
            }
            if let Some(style) = req.style {
                clip.style = normalize_opt_string(Some(style));
            }
            if let Some(source) = req.source {
                clip.source = normalize_opt_string(Some(source));
            }
            if let Some(notes) = req.notes {
                clip.notes = normalize_opt_string(Some(notes));
            }
            if let Some(q) = req.quality_score {
                clip.quality_score = Some(q.clamp(0.0, 1.0));
            }
            if let Some(enabled) = req.enabled {
                clip.enabled = enabled;
            }
        }
        if req.set_default == Some(true) {
            entry.record.default_clip_id = Some(clip_id.to_string());
        }

        entry.record.updated_at = Utc::now().to_rfc3339();
        sync_default_flags(&mut entry.record);
        self.persist_v2_meta_locked(&entry.record)?;

        let refreshed = VoiceEntry::from_record(entry.record, false);
        let updated_clip = refreshed.record.clips[idx].clone();
        self.entries
            .write()
            .unwrap()
            .insert(voice_id.to_string(), refreshed);
        Ok(updated_clip)
    }

    pub fn delete_clip(&self, voice_id: &str, clip_id: &str) -> Result<VoiceProfile, VoiceStoreError> {
        if !is_valid_id(voice_id) || !is_valid_id(clip_id) {
            return Err(VoiceStoreError::InvalidInput {
                code: "INVALID_VOICE_OR_CLIP_ID",
                message: "Invalid voice_id or clip_id.".to_string(),
            });
        }

        let _guard = self.write_lock.lock().unwrap();
        let mut entry = self
            .entries
            .read()
            .unwrap()
            .get(voice_id)
            .cloned()
            .ok_or_else(|| VoiceStoreError::NotFound {
                code: "VOICE_NOT_FOUND",
                message: format!("Voice '{voice_id}' not found."),
            })?;

        self.ensure_migrated_v2_locked(&mut entry)?;

        let Some(pos) = entry.record.clips.iter().position(|c| c.clip_id == clip_id) else {
            return Err(VoiceStoreError::NotFound {
                code: "VOICE_CLIP_NOT_FOUND",
                message: format!("Clip '{clip_id}' not found in voice '{voice_id}'."),
            });
        };

        entry.record.clips.remove(pos);
        if entry.record.default_clip_id.as_deref() == Some(clip_id) {
            entry.record.default_clip_id = entry
                .record
                .clips
                .iter()
                .find(|c| c.enabled)
                .or_else(|| entry.record.clips.first())
                .map(|c| c.clip_id.clone());
        }
        entry.record.updated_at = Utc::now().to_rfc3339();
        sync_default_flags(&mut entry.record);
        self.persist_v2_meta_locked(&entry.record)?;

        let wav_path = self
            .voices_dir
            .join(voice_id)
            .join("clips")
            .join(format!("{clip_id}.wav"));
        if wav_path.is_file() {
            let _ = std::fs::remove_file(&wav_path);
        }

        let refreshed = VoiceEntry::from_record(entry.record, false);
        let profile = refreshed.to_profile();
        self.entries
            .write()
            .unwrap()
            .insert(voice_id.to_string(), refreshed);
        Ok(profile)
    }

    pub async fn import_clips(
        &self,
        voice_id: &str,
        req: &ImportVoiceClipsRequest,
    ) -> Result<ImportVoiceClipsResponse, VoiceStoreError> {
        if !is_valid_id(voice_id) {
            return Err(VoiceStoreError::InvalidInput {
                code: "INVALID_VOICE_ID",
                message: format!("Invalid voice_id '{voice_id}'."),
            });
        }
        if !self.exists(voice_id) {
            return Err(VoiceStoreError::NotFound {
                code: "VOICE_NOT_FOUND",
                message: format!("Voice '{voice_id}' not found."),
            });
        }

        let items = collect_import_items(req)?;
        let mut imported_count = 0usize;
        let mut deduplicated_count = 0usize;
        let mut imported_clip_ids = Vec::new();
        let mut errors = Vec::new();

        for item in items {
            let label = item.reference_audio.clone();
            let input = NewClipInput {
                reference_text: item.reference_text,
                match_text: item.match_text,
                tags: item.tags,
                style: item.style,
                source: item.source,
                notes: item.notes,
                quality_score: item.quality_score,
                trim_silence: item.trim_silence,
                set_default: item.set_default,
                update_if_duplicate: item.update_if_duplicate,
            };
            match self
                .add_clip_from_file(voice_id, Path::new(&item.reference_audio), input)
                .await
            {
                Ok(outcome) => {
                    if outcome.deduplicated {
                        deduplicated_count += 1;
                    } else {
                        imported_count += 1;
                        imported_clip_ids.push(outcome.clip.clip_id);
                    }
                }
                Err(err) => {
                    errors.push(VoiceImportError {
                        item: label,
                        code: err.code().to_string(),
                        message: err.message().to_string(),
                    });
                }
            }
        }

        let voice = self
            .get(voice_id)
            .map(|(p, _)| p)
            .ok_or_else(|| VoiceStoreError::NotFound {
                code: "VOICE_NOT_FOUND",
                message: format!("Voice '{voice_id}' not found."),
            })?;

        Ok(ImportVoiceClipsResponse {
            voice,
            imported_count,
            deduplicated_count,
            failed_count: errors.len(),
            imported_clip_ids,
            errors,
        })
    }

    pub fn exists(&self, voice_id: &str) -> bool {
        is_valid_id(voice_id) && self.entries.read().unwrap().contains_key(voice_id)
    }

    pub fn list(&self) -> Vec<VoiceProfile> {
        let mut items: Vec<VoiceProfile> = self
            .entries
            .read()
            .unwrap()
            .values()
            .map(VoiceEntry::to_profile)
            .collect();
        items.sort_by(|a, b| {
            b.created_at
                .cmp(&a.created_at)
                .then_with(|| a.voice_id.cmp(&b.voice_id))
        });
        items
    }

    pub fn get(&self, voice_id: &str) -> Option<(VoiceProfile, PathBuf)> {
        if !is_valid_id(voice_id) {
            return None;
        }
        let guard = self.entries.read().unwrap();
        let entry = guard.get(voice_id)?;
        let profile = entry.to_profile();
        let wav_path = entry
            .default_clip()
            .map(|c| entry.clip_wav_path(&self.voices_dir, &c.clip_id))
            .unwrap_or_else(|| self.voices_dir.join(voice_id).join("ref.wav"));
        Some((profile, wav_path))
    }

    pub fn get_detail(&self, voice_id: &str) -> Option<VoiceDetailResponse> {
        if !is_valid_id(voice_id) {
            return None;
        }
        let guard = self.entries.read().unwrap();
        let entry = guard.get(voice_id)?;
        Some(VoiceDetailResponse {
            voice: entry.to_profile(),
            clips: entry.record.clips.clone(),
        })
    }

    pub fn sample_path(&self, voice_id: &str) -> Option<PathBuf> {
        if !is_valid_id(voice_id) {
            return None;
        }
        let guard = self.entries.read().unwrap();
        let entry = guard.get(voice_id)?;
        let clip = entry.default_clip()?;
        let path = entry.clip_wav_path(&self.voices_dir, &clip.clip_id);
        path.is_file().then_some(path)
    }

    pub fn clip_sample_path(&self, voice_id: &str, clip_id: &str) -> Option<PathBuf> {
        if !is_valid_id(voice_id) || !is_valid_id(clip_id) {
            return None;
        }
        let guard = self.entries.read().unwrap();
        let entry = guard.get(voice_id)?;
        let clip = entry.record.clips.iter().find(|c| c.clip_id == clip_id)?;
        let path = entry.clip_wav_path(&self.voices_dir, &clip.clip_id);
        path.is_file().then_some(path)
    }

    pub fn delete(&self, voice_id: &str) -> Result<bool, VoiceStoreError> {
        if !is_valid_id(voice_id) {
            return Err(VoiceStoreError::InvalidInput {
                code: "INVALID_VOICE_ID",
                message: format!("Invalid voice_id '{voice_id}'."),
            });
        }
        let _guard = self.write_lock.lock().unwrap();
        let existed_in_map = self.entries.write().unwrap().remove(voice_id).is_some();
        let dir = self.voices_dir.join(voice_id);
        let existed_on_disk = dir.exists();
        if existed_on_disk {
            std::fs::remove_dir_all(&dir).map_err(|e| VoiceStoreError::Internal {
                message: format!("Failed deleting voice '{}': {e}", dir.display()),
            })?;
        }
        Ok(existed_in_map || existed_on_disk)
    }

    pub fn match_clips(
        &self,
        voice_id: &str,
        req: &VoiceMatchRequest,
    ) -> Result<VoiceMatchResponse, VoiceStoreError> {
        if !is_valid_id(voice_id) {
            return Err(VoiceStoreError::InvalidInput {
                code: "INVALID_VOICE_ID",
                message: format!("Invalid voice_id '{voice_id}'."),
            });
        }
        let entry = {
            let guard = self.entries.read().unwrap();
            guard.get(voice_id).cloned().ok_or_else(|| VoiceStoreError::NotFound {
                code: "VOICE_NOT_FOUND",
                message: format!("Voice '{voice_id}' not found."),
            })?
        };
        if entry.record.clips.is_empty() {
            return Err(VoiceStoreError::InvalidAudio {
                code: "VOICE_HAS_NO_CLIPS",
                message: format!("Voice '{voice_id}' has no reference clips yet."),
            });
        }
        Ok(entry.match_index.match_clips(
            voice_id,
            &entry.record.clips,
            entry.record.default_clip_id.as_deref(),
            req,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_for_speech(
        &self,
        input_text: &str,
        voice: Option<String>,
        reference_audio: Option<String>,
        reference_text: Option<String>,
        voice_clip_id: Option<String>,
        voice_tags: &[String],
        exclude_clip_ids: &[String],
        exclude_source: Option<&str>,
        instruct_style: Option<&str>,
    ) -> Result<ResolvedSpeechVoice, VoiceStoreError> {
        let explicit_ref = normalize_opt_string(reference_audio);
        let explicit_text = normalize_opt_string(reference_text);
        let clean_voice = normalize_opt_string(voice);
        let clean_clip_id = normalize_opt_string(voice_clip_id);

        if let Some(ref_audio) = explicit_ref {
            let p = Path::new(&ref_audio);
            if !p.is_file() {
                return Err(VoiceStoreError::InvalidAudio {
                    code: "REFERENCE_AUDIO_NOT_FOUND",
                    message: format!("reference_audio '{ref_audio}' does not exist."),
                });
            }
            return Ok(ResolvedSpeechVoice {
                voice: clean_voice,
                reference_audio: Some(ref_audio),
                reference_text: explicit_text,
                matched_clip_id: None,
                matched_clip_score: None,
            });
        }

        if let Some(ref voice_id) = clean_voice {
            let entry_opt = {
                let guard = self.entries.read().unwrap();
                guard.get(voice_id).cloned()
            };
            if let Some(entry) = entry_opt {
                if entry.record.clips.is_empty() {
                    return Err(VoiceStoreError::InvalidAudio {
                        code: "VOICE_HAS_NO_CLIPS",
                        message: format!("Voice '{voice_id}' has no reference clips yet."),
                    });
                }

                if let Some(ref pinned_id) = clean_clip_id {
                    let clip = entry
                        .record
                        .clips
                        .iter()
                        .find(|c| c.clip_id == *pinned_id)
                        .ok_or_else(|| VoiceStoreError::NotFound {
                            code: "VOICE_CLIP_NOT_FOUND",
                            message: format!(
                                "Clip '{pinned_id}' not found in voice '{voice_id}'."
                            ),
                        })?;
                    let wav_path = entry.clip_wav_path(&self.voices_dir, &clip.clip_id);
                    if !wav_path.is_file() {
                        return Err(VoiceStoreError::InvalidAudio {
                            code: "REFERENCE_AUDIO_NOT_FOUND",
                            message: format!(
                                "Clip WAV '{}' is missing on disk.",
                                wav_path.display()
                            ),
                        });
                    }
                    return Ok(ResolvedSpeechVoice {
                        voice: None,
                        reference_audio: Some(wav_path.to_string_lossy().into_owned()),
                        reference_text: explicit_text.or_else(|| clip.reference_text.clone()),
                        matched_clip_id: Some(clip.clip_id.clone()),
                        matched_clip_score: Some(1.0),
                    });
                }

                let enabled_clips: Vec<&VoiceClip> =
                    entry.record.clips.iter().filter(|c| c.enabled).collect();
                if enabled_clips.len() == 1 {
                    let clip = enabled_clips[0];
                    let wav_path = entry.clip_wav_path(&self.voices_dir, &clip.clip_id);
                    return Ok(ResolvedSpeechVoice {
                        voice: None,
                        reference_audio: Some(wav_path.to_string_lossy().into_owned()),
                        reference_text: explicit_text.or_else(|| clip.reference_text.clone()),
                        matched_clip_id: Some(clip.clip_id.clone()),
                        matched_clip_score: Some(1.0),
                    });
                }

                let match_req = VoiceMatchRequest {
                    text: input_text.to_string(),
                    tags: voice_tags.to_vec(),
                    style: instruct_style.map(ToOwned::to_owned),
                    exclude_clip_ids: exclude_clip_ids.to_vec(),
                    exclude_source: exclude_source.map(ToOwned::to_owned),
                    top_k: Some(1),
                };
                let match_resp = entry.match_index.match_clips(
                    voice_id,
                    &entry.record.clips,
                    entry.record.default_clip_id.as_deref(),
                    &match_req,
                );
                let picked = match_resp
                    .candidates
                    .first()
                    .and_then(|cand| {
                        entry
                            .record
                            .clips
                            .iter()
                            .find(|c| c.clip_id == cand.clip_id)
                            .map(|c| (c, cand.score))
                    })
                    .or_else(|| entry.default_clip().map(|c| (c, 0.0)));

                let Some((clip, score)) = picked else {
                    return Err(VoiceStoreError::InvalidAudio {
                        code: "VOICE_HAS_NO_CLIPS",
                        message: format!("Voice '{voice_id}' has no usable reference clips."),
                    });
                };

                let wav_path = entry.clip_wav_path(&self.voices_dir, &clip.clip_id);
                return Ok(ResolvedSpeechVoice {
                    voice: None,
                    reference_audio: Some(wav_path.to_string_lossy().into_owned()),
                    reference_text: explicit_text.or_else(|| clip.reference_text.clone()),
                    matched_clip_id: Some(clip.clip_id.clone()),
                    matched_clip_score: Some(score),
                });
            }
        }

        Ok(ResolvedSpeechVoice {
            voice: clean_voice,
            reference_audio: None,
            reference_text: explicit_text,
            matched_clip_id: None,
            matched_clip_score: None,
        })
    }

    fn ensure_migrated_v2_locked(&self, entry: &mut VoiceEntry) -> Result<(), VoiceStoreError> {
        if !entry.is_legacy {
            return Ok(());
        }
        let voice_dir = self.voices_dir.join(&entry.record.voice_id);
        let legacy_wav = voice_dir.join("ref.wav");
        let clips_dir = voice_dir.join("clips");
        std::fs::create_dir_all(&clips_dir).map_err(|e| VoiceStoreError::Internal {
            message: format!("Failed creating clips dir during migration: {e}"),
        })?;

        if let Some(clip) = entry.record.clips.first_mut() {
            if legacy_wav.is_file() {
                let short = Uuid::new_v4().simple().to_string();
                let new_clip_id = format!("c_{}", &short[..12]);
                let dst_wav = clips_dir.join(format!("{new_clip_id}.wav"));
                let bytes = std::fs::read(&legacy_wav).map_err(|e| VoiceStoreError::Internal {
                    message: format!("Failed reading legacy ref.wav for migration: {e}"),
                })?;
                write_bytes_atomic(&dst_wav, &bytes)?;
                clip.clip_id = new_clip_id.clone();
                clip.is_default = true;
                entry.record.default_clip_id = Some(new_clip_id);
            }
        }
        entry.record.version = VOICE_RECORD_VERSION;
        entry.record.updated_at = Utc::now().to_rfc3339();
        self.persist_v2_meta_locked(&entry.record)?;
        if legacy_wav.is_file() {
            let _ = std::fs::remove_file(&legacy_wav);
        }
        entry.is_legacy = false;
        Ok(())
    }

    fn persist_v2_meta_locked(&self, record: &StoredVoiceRecord) -> Result<(), VoiceStoreError> {
        let meta_path = self.voices_dir.join(&record.voice_id).join("meta.json");
        write_meta_atomic(&meta_path, record)
    }
}

fn sync_default_flags(record: &mut StoredVoiceRecord) {
    if let Some(ref def_id) = record.default_clip_id {
        if !record.clips.iter().any(|c| c.clip_id == *def_id) {
            record.default_clip_id = None;
        }
    }
    if record.default_clip_id.is_none() {
        record.default_clip_id = record
            .clips
            .iter()
            .find(|c| c.enabled)
            .or_else(|| record.clips.first())
            .map(|c| c.clip_id.clone());
    }
    let def_id = record.default_clip_id.as_deref();
    for clip in &mut record.clips {
        clip.is_default = def_id == Some(clip.clip_id.as_str());
    }
}

fn write_meta_atomic(path: &Path, record: &StoredVoiceRecord) -> Result<(), VoiceStoreError> {
    let bytes = serde_json::to_vec_pretty(record).map_err(|e| VoiceStoreError::Internal {
        message: format!("Failed serializing voice metadata: {e}"),
    })?;
    write_bytes_atomic(path, &bytes)
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), VoiceStoreError> {
    let parent = path.parent().ok_or_else(|| VoiceStoreError::Internal {
        message: format!("Invalid target path {}", path.display()),
    })?;
    let tmp = parent.join(format!(".tmp-{}", Uuid::new_v4().simple()));
    std::fs::write(&tmp, bytes).map_err(|e| VoiceStoreError::Internal {
        message: format!("Failed writing temp file {}: {e}", tmp.display()),
    })?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(VoiceStoreError::Internal {
            message: format!("Failed committing {}: {err}", path.display()),
        });
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct LegacyRefLibFile {
    #[serde(default)]
    clips: Vec<LegacyRefLibClip>,
}

#[derive(Debug, Deserialize)]
struct LegacyRefLibClip {
    #[serde(default)]
    id: Option<String>,
    audio: String,
    #[serde(default)]
    ref_text: Option<String>,
    #[serde(default)]
    reference_text: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    match_text: Option<String>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    style: Option<String>,
    #[serde(default)]
    source_ep: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    notes: Option<String>,
    #[serde(default)]
    sim: Option<f32>,
    #[serde(default)]
    quality_score: Option<f32>,
}

fn collect_import_items(req: &ImportVoiceClipsRequest) -> Result<Vec<AddVoiceClipItem>, VoiceStoreError> {
    if let Some(ref index_path_raw) = req.index_path {
        let index_path = Path::new(index_path_raw.trim());
        if !index_path.is_file() {
            return Err(VoiceStoreError::InvalidInput {
                code: "IMPORT_INDEX_NOT_FOUND",
                message: format!("Import index '{}' does not exist.", index_path.display()),
            });
        }
        let raw = std::fs::read_to_string(index_path).map_err(|e| VoiceStoreError::InvalidInput {
            code: "IMPORT_INDEX_UNREADABLE",
            message: format!("Failed reading '{}': {e}", index_path.display()),
        })?;
        let raw_clips: Vec<LegacyRefLibClip> =
            if let Ok(parsed) = serde_json::from_str::<LegacyRefLibFile>(&raw) {
                parsed.clips
            } else {
                serde_json::from_str::<Vec<LegacyRefLibClip>>(&raw).map_err(|e| {
                    VoiceStoreError::InvalidInput {
                        code: "INVALID_IMPORT_INDEX",
                        message: format!("Failed parsing import index JSON: {e}"),
                    }
                })?
            };

        let index_dir = index_path.parent().unwrap_or_else(|| Path::new("."));
        let base_dir = req
            .base_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let mut items = Vec::with_capacity(raw_clips.len());
        for entry in raw_clips {
            let resolved_audio =
                resolve_import_audio_path(&entry.audio, base_dir.as_deref(), index_dir);
            let tags = merge_tags(
                &req.default_tags,
                &merge_tags(
                    entry.category.as_deref().map(|c| vec![c.to_string()]).unwrap_or_default().as_slice(),
                    &entry.tags,
                ),
            );
            let reference_text = normalize_opt_string(entry.reference_text.or(entry.ref_text));
            let match_text = normalize_opt_string(entry.match_text.or(entry.text));
            let source = normalize_opt_string(entry.source.or(entry.source_ep));
            let notes = normalize_opt_string(entry.notes.or(entry.id));
            items.push(AddVoiceClipItem {
                reference_audio: resolved_audio.to_string_lossy().into_owned(),
                reference_text,
                match_text,
                tags,
                style: normalize_opt_string(entry.style),
                source,
                notes,
                quality_score: entry.quality_score.or(entry.sim),
                trim_silence: req.trim_silence,
                auto_transcribe: req.auto_transcribe,
                set_default: false,
                update_if_duplicate: req.update_if_duplicate,
            });
        }
        return Ok(items);
    }

    if let Some(ref dir_path_raw) = req.dir_path {
        let dir_path = Path::new(dir_path_raw.trim());
        if !dir_path.is_dir() {
            return Err(VoiceStoreError::InvalidInput {
                code: "IMPORT_DIR_NOT_FOUND",
                message: format!("Import directory '{}' does not exist.", dir_path.display()),
            });
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir_path)
            .map_err(|e| VoiceStoreError::InvalidInput {
                code: "IMPORT_DIR_UNREADABLE",
                message: format!("Failed scanning '{}': {e}", dir_path.display()),
            })?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_supported_audio_ext(p))
            .collect();
        files.sort();

        let mut items = Vec::with_capacity(files.len());
        for file in files {
            let sidecar_txt = file.with_extension("txt");
            let reference_text = if sidecar_txt.is_file() {
                std::fs::read_to_string(&sidecar_txt)
                    .ok()
                    .and_then(|s| normalize_opt_string(Some(s)))
            } else {
                None
            };
            items.push(AddVoiceClipItem {
                reference_audio: file.to_string_lossy().into_owned(),
                reference_text,
                match_text: None,
                tags: clean_tags(req.default_tags.clone()),
                style: None,
                source: dir_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(ToOwned::to_owned),
                notes: None,
                quality_score: None,
                trim_silence: req.trim_silence,
                auto_transcribe: req.auto_transcribe,
                set_default: false,
                update_if_duplicate: req.update_if_duplicate,
            });
        }
        return Ok(items);
    }

    Err(VoiceStoreError::InvalidInput {
        code: "MISSING_IMPORT_SOURCE",
        message: "Import request must specify either 'index_path' or 'dir_path'.".to_string(),
    })
}

fn resolve_import_audio_path(raw: &str, base_dir: Option<&Path>, index_dir: &Path) -> PathBuf {
    let p = Path::new(raw.trim());
    if p.is_absolute() {
        return p.to_path_buf();
    }
    if let Some(base) = base_dir {
        let cand = base.join(p);
        if cand.is_file() {
            return cand;
        }
    }
    let direct = index_dir.join(p);
    if direct.is_file() {
        return direct;
    }
    for anc in index_dir.ancestors().take(6) {
        let cand = anc.join(p);
        if cand.is_file() {
            return cand;
        }
    }
    if let Some(file_name) = p.file_name() {
        let in_clips = index_dir.join("clips").join(file_name);
        if in_clips.is_file() {
            return in_clips;
        }
        let in_dir = index_dir.join(file_name);
        if in_dir.is_file() {
            return in_dir;
        }
    }
    direct
}

fn is_supported_audio_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "wav" | "m4a" | "mp3" | "flac" | "ogg" | "aac"
    )
}

fn clean_required_name(raw: &str) -> Result<String, VoiceStoreError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(VoiceStoreError::InvalidInput {
            code: "MISSING_VOICE_NAME",
            message: "Voice 'name' must not be empty.".to_string(),
        });
    }
    if trimmed.len() > 120 {
        return Err(VoiceStoreError::InvalidInput {
            code: "VOICE_NAME_TOO_LONG",
            message: "Voice 'name' must be at most 120 characters.".to_string(),
        });
    }
    Ok(trimmed.to_string())
}

fn normalize_opt_string(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn clean_tags(tags: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for tag in tags {
        let t = tag.trim();
        if !t.is_empty() && seen.insert(t.to_ascii_lowercase()) {
            out.push(t.to_string());
        }
    }
    out
}

fn merge_tags(existing: &[String], extra: &[String]) -> Vec<String> {
    let mut combined = existing.to_vec();
    combined.extend(extra.iter().cloned());
    clean_tags(combined)
}

fn is_valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn compute_sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

struct WavInfo {
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    audio_format: u16,
    data_offset: usize,
    data_len: usize,
    duration_ms: i64,
}

fn inspect_wav(bytes: &[u8]) -> Result<WavInfo, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Not a RIFF/WAVE header".to_string());
    }

    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_offset = 0usize;
    let mut data_len = 0usize;
    let mut found_fmt = false;
    let mut found_data = false;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + chunk_size > bytes.len() {
            return Err("Truncated WAV chunk".to_string());
        }
        let chunk = &bytes[pos..pos + chunk_size];
        if chunk_id == b"fmt " {
            if chunk.len() < 16 {
                return Err("WAV fmt chunk too short".to_string());
            }
            audio_format = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
            found_fmt = true;
        } else if chunk_id == b"data" {
            data_offset = pos;
            data_len = chunk.len();
            found_data = true;
        }
        pos += chunk_size + (chunk_size % 2);
    }

    if !found_fmt || !found_data || sample_rate == 0 || channels == 0 || bits_per_sample == 0 {
        return Err("Missing WAV fmt or data chunk".to_string());
    }
    if !(audio_format == 1 || audio_format == 3) {
        return Err(format!("Unsupported WAV format tag {audio_format}"));
    }
    let bytes_per_sec =
        sample_rate as u64 * channels as u64 * (bits_per_sample as u64 / 8).max(1);
    if bytes_per_sec == 0 {
        return Err("Invalid WAV byte rate".to_string());
    }
    let duration_ms = ((data_len as u64).saturating_mul(1000) / bytes_per_sec) as i64;
    Ok(WavInfo {
        sample_rate,
        channels,
        bits_per_sample,
        audio_format,
        data_offset,
        data_len,
        duration_ms,
    })
}

fn normalize_audio_bytes(
    raw: &[u8],
    ext_hint: &str,
    trim_silence: bool,
) -> Result<(Vec<u8>, i64), VoiceStoreError> {
    if !trim_silence {
        if let Ok(info) = inspect_wav(raw) {
            return Ok((raw.to_vec(), info.duration_ms));
        }
        return transcode_to_24k_mono_pcm16(raw, ext_hint);
    }

    let pcm24k = match inspect_wav(raw) {
        Ok(info)
            if info.audio_format == 1
                && info.channels == 1
                && info.sample_rate == 24_000
                && info.bits_per_sample == 16 =>
        {
            raw.to_vec()
        }
        _ => transcode_to_24k_mono_pcm16(raw, ext_hint)?.0,
    };

    trim_wav_silence_24k_mono(&pcm24k)
}

fn transcode_to_24k_mono_pcm16(
    raw: &[u8],
    ext_hint: &str,
) -> Result<(Vec<u8>, i64), VoiceStoreError> {
    let tmp_dir = std::env::temp_dir().join(format!("acpm-voice-norm-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| VoiceStoreError::Internal {
        message: format!("Failed creating temp normalization dir: {e}"),
    })?;
    let src_file = tmp_dir.join(format!("input.{ext_hint}"));
    let dst_file = tmp_dir.join("normalized.wav");

    let res = (|| -> Result<(Vec<u8>, i64), VoiceStoreError> {
        std::fs::write(&src_file, raw).map_err(|e| VoiceStoreError::Internal {
            message: format!("Failed writing temp audio file: {e}"),
        })?;
        let output = Command::new("ffmpeg")
            .arg("-y")
            .arg("-v")
            .arg("error")
            .arg("-i")
            .arg(&src_file)
            .arg("-ac")
            .arg("1")
            .arg("-ar")
            .arg("24000")
            .arg("-c:a")
            .arg("pcm_s16le")
            .arg(&dst_file)
            .output()
            .map_err(|e| VoiceStoreError::InvalidAudio {
                code: "AUDIO_DECODE_FAILED",
                message: format!(
                    "Input is not a valid PCM/float WAV and ffmpeg could not run to decode it: {e}"
                ),
            })?;

        if !output.status.success() || !dst_file.is_file() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(VoiceStoreError::InvalidAudio {
                code: "AUDIO_DECODE_FAILED",
                message: if stderr.is_empty() {
                    "Unsupported or corrupt reference audio file.".to_string()
                } else {
                    format!("Failed decoding reference audio: {stderr}")
                },
            });
        }

        let wav_bytes = std::fs::read(&dst_file).map_err(|e| VoiceStoreError::Internal {
            message: format!("Failed reading normalized WAV: {e}"),
        })?;
        let info = inspect_wav(&wav_bytes).map_err(|e| VoiceStoreError::InvalidAudio {
            code: "INVALID_WAV_OUTPUT",
            message: e,
        })?;
        Ok((wav_bytes, info.duration_ms))
    })();

    let _ = std::fs::remove_dir_all(&tmp_dir);
    res
}

fn trim_wav_silence_24k_mono(wav_bytes: &[u8]) -> Result<(Vec<u8>, i64), VoiceStoreError> {
    let info = inspect_wav(wav_bytes).map_err(|e| VoiceStoreError::InvalidAudio {
        code: "INVALID_WAV_OUTPUT",
        message: e,
    })?;
    let pcm_bytes = &wav_bytes[info.data_offset..info.data_offset + info.data_len];
    let samples: Vec<i16> = pcm_bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();

    let total_frames = samples.len() / TRIM_HOP_SAMPLES;
    if total_frames == 0 {
        return Err(VoiceStoreError::InvalidAudio {
            code: "SILENT_REFERENCE_AUDIO",
            message: "Reference audio is too short after decoding.".to_string(),
        });
    }

    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;
    for f in 0..total_frames {
        let frame = &samples[f * TRIM_HOP_SAMPLES..(f + 1) * TRIM_HOP_SAMPLES];
        let sum_sq: f64 = frame
            .iter()
            .map(|&s| {
                let x = s as f64 / 32768.0;
                x * x
            })
            .sum();
        let rms = (sum_sq / TRIM_HOP_SAMPLES as f64).sqrt();
        let db = 20.0 * (rms + 1e-9).log10() as f32;
        if db > TRIM_GATE_DB {
            if first_active.is_none() {
                first_active = Some(f);
            }
            last_active = Some(f);
        }
    }

    let (Some(first_f), Some(last_f)) = (first_active, last_active) else {
        return Err(VoiceStoreError::InvalidAudio {
            code: "SILENT_REFERENCE_AUDIO",
            message: "Reference audio contains only silence below -45 dBFS.".to_string(),
        });
    };

    let s0 = first_f * TRIM_HOP_SAMPLES;
    let s1 = ((last_f + 1) * TRIM_HOP_SAMPLES).min(samples.len());
    let core = &samples[s0..s1];

    let total_samples = TRIM_HEAD_PAD_SAMPLES + core.len() + TRIM_TAIL_PAD_SAMPLES;
    let data_bytes = (total_samples * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24_000u32.to_le_bytes());
    out.extend_from_slice(&(24_000u32 * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    out.resize(44 + TRIM_HEAD_PAD_SAMPLES * 2, 0);
    for &sample in core {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out.resize(44 + data_bytes as usize, 0);

    let duration_ms = ((total_samples as u64 * 1000) / 24_000) as i64;
    Ok((out, duration_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm16_wav(sample_rate: u32, num_samples: usize, amplitude: i16) -> Vec<u8> {
        let data_bytes = (num_samples * 2) as u32;
        let riff_size = 36 + data_bytes;
        let mut out = Vec::with_capacity(44 + num_samples * 2);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let s = if amplitude == 0 {
                0
            } else if (i / 100) % 2 == 0 {
                amplitude
            } else {
                -amplitude
            };
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[tokio::test]
    async fn register_multi_clip_dedup_match_update_and_delete() {
        let dir = std::env::temp_dir().join(format!("acpm-voices-v2-{}", Uuid::new_v4()));
        let store = VoiceStore::open(&dir).unwrap();

        let empty = store
            .create_empty_voice("主播A".to_string(), Some("zh".to_string()), None)
            .await
            .unwrap();
        assert_eq!(empty.clip_count, 0);
        assert!(store
            .resolve_for_speech("测试", Some(empty.voice_id.clone()), None, None, None, &[], &[], None, None)
            .is_err());

        let wav1 = make_pcm16_wav(24_000, 24_000, 1200);
        let wav2 = make_pcm16_wav(24_000, 36_000, 2400);

        let c1 = store
            .add_clip_from_bytes(
                &empty.voice_id,
                Some("c1.wav"),
                wav1.clone(),
                NewClipInput {
                    reference_text: Some("大家好，欢迎收看今天的法医物证分析节目。".to_string()),
                    tags: vec!["forensic".to_string()],
                    style: Some("calm".to_string()),
                    source: Some("ep1".to_string()),
                    quality_score: Some(0.88),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(!c1.deduplicated);
        assert_eq!(c1.voice.clip_count, 1);

        // Duplicate wav1 deduplicates cleanly
        let c1_dup = store
            .add_clip_from_bytes(
                &empty.voice_id,
                Some("c1_copy.wav"),
                wav1,
                NewClipInput {
                    reference_text: Some("ignored".to_string()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(c1_dup.deduplicated);
        assert_eq!(c1_dup.clip.clip_id, c1.clip.clip_id);

        let c2 = store
            .add_clip_from_bytes(
                &empty.voice_id,
                Some("c2.wav"),
                wav2,
                NewClipInput {
                    reference_text: Some("幕后真凶究竟是谁？为什么现场没有留下任何脚印？".to_string()),
                    tags: vec!["question".to_string()],
                    style: Some("tense".to_string()),
                    source: Some("ep2".to_string()),
                    quality_score: Some(0.91),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(c2.voice.clip_count, 2);

        // Auto-match picks the question clip for a question query
        let resolved = store
            .resolve_for_speech(
                "真凶究竟是谁？现场脚印去哪了？",
                Some(empty.voice_id.clone()),
                None,
                None,
                None,
                &[],
                &[],
                None,
                None,
            )
            .unwrap();
        assert_eq!(resolved.matched_clip_id.as_deref(), Some(c2.clip.clip_id.as_str()));
        assert!(resolved.matched_clip_score.unwrap() > 0.0);

        // Exclude c2 -> picks c1
        let excluded = store
            .resolve_for_speech(
                "真凶究竟是谁？",
                Some(empty.voice_id.clone()),
                None,
                None,
                None,
                &[],
                &[c2.clip.clip_id.clone()],
                None,
                None,
            )
            .unwrap();
        assert_eq!(excluded.matched_clip_id.as_deref(), Some(c1.clip.clip_id.as_str()));

        // Re-open from disk verifies persistence
        let reopened = VoiceStore::open(&dir).unwrap();
        let detail = reopened.get_detail(&empty.voice_id).unwrap();
        assert_eq!(detail.clips.len(), 2);
        assert_eq!(detail.voice.tags, vec!["forensic", "question"]);

        // Update clip and delete clip
        let updated = reopened
            .update_clip(
                &empty.voice_id,
                &c2.clip.clip_id,
                UpdateVoiceClipRequest {
                    set_default: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(updated.is_default);

        let after_del = reopened
            .delete_clip(&empty.voice_id, &c2.clip.clip_id)
            .unwrap();
        assert_eq!(after_del.clip_count, 1);
        assert_eq!(
            after_del.default_clip_id.as_deref(),
            Some(c1.clip.clip_id.as_str())
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn migrates_legacy_v1_voice_on_mutation() {
        let dir = std::env::temp_dir().join(format!("acpm-voices-legacy-{}", Uuid::new_v4()));
        let v_dir = dir.join("v_legacy123456");
        std::fs::create_dir_all(&v_dir).unwrap();
        let wav1 = make_pcm16_wav(24_000, 24_000, 1200);
        let sha = compute_sha256_hex(&wav1);
        std::fs::write(v_dir.join("ref.wav"), &wav1).unwrap();
        let v1_profile = VoiceProfile {
            voice_id: "v_legacy123456".to_string(),
            name: "LegacyVoice".to_string(),
            reference_text: Some("你好世界".to_string()),
            language: Some("zh".to_string()),
            notes: None,
            duration_ms: 1000,
            sha256: sha.clone(),
            created_at: "2026-11-25T00:00:00Z".to_string(),
            clip_count: 0,
            total_duration_ms: 0,
            default_clip_id: None,
            tags: vec![],
            updated_at: None,
        };
        std::fs::write(
            v_dir.join("meta.json"),
            serde_json::to_vec_pretty(&v1_profile).unwrap(),
        )
        .unwrap();

        let store = VoiceStore::open(&dir).unwrap();
        assert_eq!(store.list().len(), 1);
        assert!(v_dir.join("ref.wav").is_file());

        // Adding a second clip triggers atomic v1 -> v2 migration
        let wav2 = make_pcm16_wav(24_000, 24_000, 2600);
        let res = store
            .add_clip_from_bytes(
                "v_legacy123456",
                Some("second.wav"),
                wav2,
                NewClipInput {
                    reference_text: Some("第二条参考音频".to_string()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(res.voice.clip_count, 2);
        assert!(!v_dir.join("ref.wav").exists());
        assert!(v_dir.join("clips").is_dir());

        let reopened = VoiceStore::open(&dir).unwrap();
        let detail = reopened.get_detail("v_legacy123456").unwrap();
        assert_eq!(detail.clips.len(), 2);
        assert!(detail.clips.iter().any(|c| c.sha256 == sha));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trims_silence_and_rejects_pure_silence() {
        let mut samples = vec![0i16; 24_000]; // 1s silence
        samples.extend(std::iter::repeat_n(3000i16, 12_000)); // 0.5s tone
        samples.extend(std::iter::repeat_n(0i16, 24_000)); // 1s silence

        let mut wav = Vec::with_capacity(44 + samples.len() * 2);
        let data_bytes = (samples.len() * 2) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&24_000u32.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let (trimmed, dur_ms) = normalize_audio_bytes(&wav, "wav", true).unwrap();
        assert_eq!(dur_ms, 880); // 80ms head + 500ms core + 300ms tail
        assert!(trimmed.len() < wav.len());

        let silent = make_pcm16_wav(24_000, 24_000, 0);
        assert!(normalize_audio_bytes(&silent, "wav", true).is_err());
    }

    #[tokio::test]
    async fn imports_acpm_ref_lib_index_schema() {
        let dir = std::env::temp_dir().join(format!("acpm-voices-import-{}", Uuid::new_v4()));
        let src_root = dir.join("proj");
        let index_dir = src_root.join("work/_voice/acpm_ref_lib");
        let clips_dir = index_dir.join("clips");
        std::fs::create_dir_all(&clips_dir).unwrap();

        let wav1 = make_pcm16_wav(24_000, 24_000, 1800);
        std::fs::write(clips_dir.join("ep1_n001.wav"), &wav1).unwrap();
        let index_json = serde_json::json!({
            "version": 1,
            "clips": [
                {
                    "id": "ep1_n001",
                    "source_ep": "ep1",
                    "category": "intro_greeting",
                    "style": "plain",
                    "audio": "work/_voice/acpm_ref_lib/clips/ep1_n001.wav",
                    "text": "大家好，我是三更。",
                    "ref_text": "大家好，我是三耕。",
                    "sim": 0.86
                }
            ]
        });
        let index_path = index_dir.join("index.json");
        std::fs::write(&index_path, serde_json::to_vec_pretty(&index_json).unwrap()).unwrap();

        let store = VoiceStore::open(dir.join("store")).unwrap();
        let voice = store
            .create_empty_voice("阳光播客男".to_string(), Some("zh".to_string()), None)
            .await
            .unwrap();
        let res = store
            .import_clips(
                &voice.voice_id,
                &ImportVoiceClipsRequest {
                    index_path: Some(index_path.to_string_lossy().into_owned()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(res.imported_count, 1);
        assert_eq!(res.failed_count, 0);

        let detail = store.get_detail(&voice.voice_id).unwrap();
        assert_eq!(detail.clips[0].reference_text.as_deref(), Some("大家好，我是三耕。"));
        assert_eq!(detail.clips[0].match_text.as_deref(), Some("大家好，我是三更。"));
        assert_eq!(detail.clips[0].tags, vec!["intro_greeting"]);

        // Second import is idempotent
        let res2 = store
            .import_clips(
                &voice.voice_id,
                &ImportVoiceClipsRequest {
                    index_path: Some(index_path.to_string_lossy().into_owned()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(res2.imported_count, 0);
        assert_eq!(res2.deduplicated_count, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
