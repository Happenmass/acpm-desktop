use crate::pipelines::{post_worker_and_release, PipelineEnv};
use crate::weight_store::ResolvedModel;
use crate::worker_client::post_json;
use crate::worker_pool::RequestContext;
use acpm_protocol::{
    ApiError, AsrStreamChunkRequest, AsrStreamChunkResponse, AsrStreamCloseRequest,
    AsrStreamFinishRequest, AsrStreamFinishResponse, AsrStreamResetRequest, AsrStreamStartRequest,
    AsrStreamStartResponse, AsrStreamStatusResponse, Capability, ErrorCode, FailureStage,
    TimingMetrics, TranscriptSegment, TranscriptionRequest, TranscriptionResponse, VadRequest,
    VadResponse, VadSegment,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use uuid::Uuid;

pub async fn vad(
    env: &Arc<PipelineEnv>,
    req: VadRequest,
    ctx: RequestContext,
) -> Result<VadResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    let file_path = req.file_path.trim();
    if file_path.is_empty() || !Path::new(file_path).is_file() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "vad",
            FailureStage::AudioValidation,
            ErrorCode::AudioValidationFailed,
            "AUDIO_FILE_NOT_FOUND",
            &format!("Audio file '{file_path}' does not exist or is unreadable."),
            None,
            0,
            None,
        ));
    }

    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Vad,
        &format!("Model '{}' is not a VAD model.", req.model),
        &ctx,
        "vad",
    )?;

    let lease = env
        .scheduler
        .acquire_execution(&env.pool, &resolved, &ctx, "vad", true, true)
        .await?;

    let worker_body = serde_json::json!({
        "model": resolved.entry.id,
        "file_path": req.file_path,
        "min_speech_ms": req.min_speech_ms,
        "min_silence_ms": req.min_silence_ms,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();

    let (resp, meta) = post_worker_and_release(
        env,
        lease,
        "/infer/vad",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "vad",
        started,
        ErrorCode::AudioValidationFailed,
        "WORKER_VAD_FAILED",
        false,
    )
    .await?;

    let mut parsed: VadResponse = serde_json::from_slice(&resp.body).map_err(|e| {
        env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "vad",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_VAD_JSON",
            &format!("Failed parsing worker VAD response: {e}"),
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        )
    })?;

    let decode_ms = parsed
        .x_acpm_timing
        .as_ref()
        .map(|t| t.decode_ms)
        .unwrap_or(0.0);
    parsed.x_acpm_timing = Some(TimingMetrics {
        queue_ms: meta.queue_ms,
        model_load_ms: Some(meta.model_load_ms),
        prefill_ms: None,
        decode_ms,
        kv_cache_hit: None,
        voice_cache_hit: None,
        ..Default::default()
    });
    Ok(parsed)
}

async fn transcribe_single_file(
    env: &Arc<PipelineEnv>,
    resolved: &ResolvedModel,
    req: &TranscriptionRequest,
    ctx: &RequestContext,
    started: Instant,
) -> Result<TranscriptionResponse, ApiError> {
    let lease = env
        .scheduler
        .acquire_execution(&env.pool, resolved, ctx, "transcriptions", true, true)
        .await?;

    let worker_body = serde_json::json!({
        "model": resolved.entry.id,
        "file_path": req.file_path,
        "language": req.language,
        "prompt": req.prompt,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();

    let (resp, meta) = post_worker_and_release(
        env,
        lease,
        "/infer/asr",
        &resolved.entry.id,
        &bytes,
        ctx,
        "transcriptions",
        started,
        ErrorCode::AudioValidationFailed,
        "WORKER_ASR_FAILED",
        false,
    )
    .await?;

    let mut parsed: TranscriptionResponse = serde_json::from_slice(&resp.body).map_err(|e| {
        env.pool.record_failure(
            ctx,
            Some(&resolved.entry.id),
            "transcriptions",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_ASR_JSON",
            &format!("Failed parsing worker ASR response: {e}"),
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        )
    })?;

    let decode_ms = parsed
        .x_acpm_timing
        .as_ref()
        .map(|t| t.decode_ms)
        .unwrap_or(0.0);
    parsed.x_acpm_timing = Some(TimingMetrics {
        queue_ms: meta.queue_ms,
        model_load_ms: Some(meta.model_load_ms),
        prefill_ms: None,
        decode_ms,
        kv_cache_hit: None,
        voice_cache_hit: None,
        ..Default::default()
    });
    Ok(parsed)
}

pub async fn transcribe(
    env: &Arc<PipelineEnv>,
    req: TranscriptionRequest,
    ctx: RequestContext,
) -> Result<TranscriptionResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    let file_path = req.file_path.trim();
    if file_path.is_empty() || !Path::new(file_path).is_file() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "transcriptions",
            FailureStage::AudioValidation,
            ErrorCode::AudioValidationFailed,
            "AUDIO_FILE_NOT_FOUND",
            &format!("Audio file '{file_path}' does not exist or is unreadable."),
            None,
            0,
            None,
        ));
    }

    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Asr,
        &format!("Model '{}' is not an ASR model.", req.model),
        &ctx,
        "transcriptions",
    )?;

    const VAD_CHUNK_THRESHOLD_MS: i64 = 28_000;
    const MAX_ASR_WINDOW_MS: i64 = 25_000;

    let vad_ready = req.vad_filter
        && env
            .resolve_model("speech-vad-pyannote", None, &ctx, "transcriptions")
            .is_ok();

    if vad_ready {
        let known_short_wav = probe_wav_file_duration_ms(Path::new(file_path))
            .map(|dur| dur <= VAD_CHUNK_THRESHOLD_MS)
            .unwrap_or(false);
        if !known_short_wav {
            let vad_resp = vad(
                env,
                VadRequest {
                    model: "speech-vad-pyannote".to_string(),
                    file_path: req.file_path.clone(),
                    min_speech_ms: Some(250),
                    min_silence_ms: Some(500),
                },
                ctx.clone(),
            )
            .await?;

            if vad_resp.duration_ms > VAD_CHUNK_THRESHOLD_MS {
                if vad_resp.segments.is_empty() {
                    return Ok(TranscriptionResponse {
                        text: String::new(),
                        language: req.language,
                        duration_ms: vad_resp.duration_ms,
                        segments: Vec::new(),
                        x_acpm_timing: vad_resp.x_acpm_timing,
                    });
                }
                let windows = pack_vad_windows(&vad_resp.segments, MAX_ASR_WINDOW_MS);
                let src_path = PathBuf::from(file_path);
                let windows_clone = windows.clone();
                let sliced = tokio::task::spawn_blocking(move || {
                    slice_audio_windows_to_wavs(&src_path, &windows_clone)
                })
                .await
                .map_err(|e| {
                    env.pool.record_failure(
                        &ctx,
                        Some(&resolved.entry.id),
                        "transcriptions",
                        FailureStage::AudioValidation,
                        ErrorCode::InferenceFailed,
                        "VAD_SLICE_PANIC",
                        &e.to_string(),
                        None,
                        started.elapsed().as_millis() as i64,
                        None,
                    )
                })?
                .map_err(|msg| {
                    env.pool.record_failure(
                        &ctx,
                        Some(&resolved.entry.id),
                        "transcriptions",
                        FailureStage::AudioValidation,
                        ErrorCode::AudioValidationFailed,
                        "VAD_SLICE_FAILED",
                        &msg,
                        None,
                        started.elapsed().as_millis() as i64,
                        None,
                    )
                })?;

                let temp_dir = sliced.temp_dir;
                let mut combined_text = Vec::new();
                let mut all_segments = Vec::new();
                let mut detected_lang = req.language.clone();
                let mut total_queue_ms = vad_resp
                    .x_acpm_timing
                    .as_ref()
                    .map(|t| t.queue_ms)
                    .unwrap_or(0.0);
                let mut total_decode_ms = vad_resp
                    .x_acpm_timing
                    .as_ref()
                    .map(|t| t.decode_ms)
                    .unwrap_or(0.0);
                let mut first_load_ms = None;

                for (win, chunk_path) in sliced.chunks {
                    let chunk_req = TranscriptionRequest {
                        model: req.model.clone(),
                        file_path: chunk_path.to_string_lossy().into_owned(),
                        language: req.language.clone(),
                        vad_filter: false,
                        timestamps: req.timestamps,
                        prompt: req.prompt.clone(),
                    };
                    let chunk_res =
                        transcribe_single_file(env, &resolved, &chunk_req, &ctx, started).await;
                    let chunk_resp = match chunk_res {
                        Ok(r) => r,
                        Err(err) => {
                            let _ = std::fs::remove_dir_all(&temp_dir);
                            return Err(err);
                        }
                    };

                    if detected_lang.is_none() {
                        detected_lang = chunk_resp.language;
                    }
                    if let Some(t) = chunk_resp.x_acpm_timing {
                        total_queue_ms += t.queue_ms;
                        total_decode_ms += t.decode_ms;
                        if first_load_ms.is_none() {
                            first_load_ms = t.model_load_ms;
                        }
                    }
                    let trimmed = chunk_resp.text.trim();
                    if !trimmed.is_empty() {
                        combined_text.push(trimmed.to_string());
                    }
                    if chunk_resp.segments.is_empty() {
                        if !trimmed.is_empty() {
                            all_segments.push(TranscriptSegment {
                                start_ms: win.start_ms,
                                end_ms: win.end_ms,
                                text: trimmed.to_string(),
                            });
                        }
                    } else {
                        for seg in chunk_resp.segments {
                            all_segments.push(TranscriptSegment {
                                start_ms: win.start_ms + seg.start_ms,
                                end_ms: (win.start_ms + seg.end_ms).min(win.end_ms),
                                text: seg.text,
                            });
                        }
                    }
                    // Allow Interactive requests between long-audio chunks.
                    tokio::task::yield_now().await;
                }
                let _ = std::fs::remove_dir_all(&temp_dir);

                return Ok(TranscriptionResponse {
                    text: combined_text.join(" "),
                    language: detected_lang,
                    duration_ms: vad_resp.duration_ms,
                    segments: all_segments,
                    x_acpm_timing: Some(TimingMetrics {
                        queue_ms: total_queue_ms,
                        model_load_ms: first_load_ms,
                        prefill_ms: None,
                        decode_ms: total_decode_ms,
                        kv_cache_hit: None,
                        voice_cache_hit: None,
                        ..Default::default()
                    }),
                });
            }
        }
    }

    transcribe_single_file(env, &resolved, &req, &ctx, started).await
}

pub async fn start_asr_stream(
    env: &Arc<PipelineEnv>,
    req: AsrStreamStartRequest,
    ctx: RequestContext,
) -> Result<AsrStreamStartResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Asr,
        &format!("Model '{}' is not an ASR model.", req.model),
        &ctx,
        "asr_stream_start",
    )?;

    if !resolved.entry.features.supports_streaming {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "asr_stream_start",
            FailureStage::HttpAdmission,
            ErrorCode::NotImplemented,
            "STREAMING_NOT_SUPPORTED",
            &format!(
                "Model '{}' does not support streaming transcription; use POST /v1/audio/transcriptions instead.",
                resolved.entry.id
            ),
            None,
            0,
            None,
        ));
    }

    let lease = env
        .scheduler
        .acquire_execution(&env.pool, &resolved, &ctx, "asr_stream_start", true, true)
        .await?;

    let worker_body = serde_json::json!({
        "model": resolved.entry.id,
        "language": req.language,
        "prompt": req.prompt,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();
    let (resp, meta) = post_worker_and_release(
        env,
        lease,
        "/infer/asr/stream/start",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "asr_stream_start",
        started,
        ErrorCode::InvalidRequest,
        "WORKER_ASR_STREAM_START_FAILED",
        false,
    )
    .await?;

    let parsed: AsrStreamStartResponse = serde_json::from_slice(&resp.body).map_err(|e| {
        env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "asr_stream_start",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_ASR_STREAM_JSON",
            &format!("Failed parsing worker ASR stream start response: {e}"),
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        )
    })?;
    env.pool
        .mark_asr_stream_active(&resolved.entry.id, &parsed.session_id);
    Ok(parsed)
}

pub async fn feed_asr_stream_chunk(
    env: &Arc<PipelineEnv>,
    req: AsrStreamChunkRequest,
    ctx: RequestContext,
) -> Result<AsrStreamChunkResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Asr,
        &format!("Model '{}' is not an ASR model.", req.model),
        &ctx,
        "asr_stream_chunk",
    )?;

    let Some(lease) = env
        .scheduler
        .acquire_running_execution(&env.pool, &resolved, &ctx, "asr_stream_chunk", true)
        .await?
    else {
        return Err(ApiError::new(
            ErrorCode::NotFound,
            FailureStage::Inference,
            "STREAM_NOT_FOUND",
            "ASR stream session is not active.",
            &ctx.request_id,
        ));
    };

    let worker_body = serde_json::json!({
        "session_id": req.session_id,
        "pcm16_base64": req.pcm16_base64,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();
    let (resp, meta) = match post_worker_and_release(
        env,
        lease,
        "/infer/asr/stream/chunk",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "asr_stream_chunk",
        started,
        ErrorCode::AudioValidationFailed,
        "WORKER_ASR_STREAM_CHUNK_FAILED",
        true,
    )
    .await
    {
        Ok(ok) => ok,
        Err(err) => {
            if err.detail == "STREAM_NOT_FOUND" {
                env.pool
                    .clear_asr_stream(&resolved.entry.id, Some(&req.session_id));
            }
            return Err(err);
        }
    };

    let parsed: AsrStreamChunkResponse = serde_json::from_slice(&resp.body).map_err(|e| {
        env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "asr_stream_chunk",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_ASR_STREAM_JSON",
            &format!("Failed parsing worker ASR stream chunk response: {e}"),
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        )
    })?;
    env.pool
        .touch_asr_stream(&resolved.entry.id, &req.session_id);
    Ok(parsed)
}

pub async fn reset_asr_stream(
    env: &Arc<PipelineEnv>,
    req: AsrStreamResetRequest,
    ctx: RequestContext,
) -> Result<AsrStreamStatusResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Asr,
        &format!("Model '{}' is not an ASR model.", req.model),
        &ctx,
        "asr_stream_reset",
    )?;

    let Some(lease) = env
        .scheduler
        .acquire_running_execution(&env.pool, &resolved, &ctx, "asr_stream_reset", true)
        .await?
    else {
        return Err(ApiError::new(
            ErrorCode::NotFound,
            FailureStage::Inference,
            "STREAM_NOT_FOUND",
            "ASR stream session is not active.",
            &ctx.request_id,
        ));
    };

    let worker_body = serde_json::json!({
        "session_id": req.session_id,
        "language": req.language,
        "prompt": req.prompt,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();
    let (resp, meta) = match post_worker_and_release(
        env,
        lease,
        "/infer/asr/stream/reset",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "asr_stream_reset",
        started,
        ErrorCode::InvalidRequest,
        "WORKER_ASR_STREAM_RESET_FAILED",
        true,
    )
    .await
    {
        Ok(ok) => ok,
        Err(err) => {
            if err.detail == "STREAM_NOT_FOUND" {
                env.pool
                    .clear_asr_stream(&resolved.entry.id, Some(&req.session_id));
            }
            return Err(err);
        }
    };

    let parsed: AsrStreamStatusResponse = serde_json::from_slice(&resp.body).map_err(|e| {
        env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "asr_stream_reset",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_ASR_STREAM_JSON",
            &format!("Failed parsing worker ASR stream reset response: {e}"),
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        )
    })?;
    env.pool
        .touch_asr_stream(&resolved.entry.id, &req.session_id);
    Ok(parsed)
}

pub async fn finish_asr_stream(
    env: &Arc<PipelineEnv>,
    req: AsrStreamFinishRequest,
    ctx: RequestContext,
) -> Result<AsrStreamFinishResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Asr,
        &format!("Model '{}' is not an ASR model.", req.model),
        &ctx,
        "asr_stream_finish",
    )?;

    let Some(lease) = env
        .scheduler
        .acquire_running_execution(&env.pool, &resolved, &ctx, "asr_stream_finish", true)
        .await?
    else {
        return Err(ApiError::new(
            ErrorCode::NotFound,
            FailureStage::Inference,
            "STREAM_NOT_FOUND",
            "ASR stream session is not active.",
            &ctx.request_id,
        ));
    };

    let worker_body = serde_json::json!({
        "session_id": req.session_id,
        "pcm16_base64": req.pcm16_base64,
        "close_after": req.close_after,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();
    let (resp, meta) = match post_worker_and_release(
        env,
        lease,
        "/infer/asr/stream/finish",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "asr_stream_finish",
        started,
        ErrorCode::AudioValidationFailed,
        "WORKER_ASR_STREAM_FINISH_FAILED",
        true,
    )
    .await
    {
        Ok(ok) => ok,
        Err(err) => {
            if err.detail == "STREAM_NOT_FOUND" || req.close_after {
                env.pool
                    .clear_asr_stream(&resolved.entry.id, Some(&req.session_id));
            }
            return Err(err);
        }
    };

    let parsed: AsrStreamFinishResponse = serde_json::from_slice(&resp.body).map_err(|e| {
        if req.close_after {
            env.pool
                .clear_asr_stream(&resolved.entry.id, Some(&req.session_id));
        }
        env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "asr_stream_finish",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_ASR_STREAM_JSON",
            &format!("Failed parsing worker ASR stream finish response: {e}"),
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        )
    })?;
    if req.close_after {
        env.pool
            .clear_asr_stream(&resolved.entry.id, Some(&req.session_id));
    } else {
        env.pool
            .touch_asr_stream(&resolved.entry.id, &req.session_id);
    }
    Ok(parsed)
}

pub async fn close_asr_stream(
    env: &Arc<PipelineEnv>,
    req: AsrStreamCloseRequest,
    ctx: RequestContext,
) -> Result<AsrStreamStatusResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Asr,
        &format!("Model '{}' is not an ASR model.", req.model),
        &ctx,
        "asr_stream_close",
    )?;

    env.pool
        .clear_asr_stream(&resolved.entry.id, Some(&req.session_id));

    let Some(lease) = env
        .scheduler
        .acquire_running_execution(&env.pool, &resolved, &ctx, "asr_stream_close", true)
        .await?
    else {
        return Ok(AsrStreamStatusResponse {
            session_id: req.session_id,
            status: "closed".to_string(),
        });
    };

    let worker_body = serde_json::json!({
        "session_id": req.session_id,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();
    let _ = post_json(
        lease.endpoint(),
        "/infer/asr/stream/close",
        lease.token(),
        &ctx.request_id,
        &bytes,
    )
    .await;
    drop(lease);

    Ok(AsrStreamStatusResponse {
        session_id: req.session_id,
        status: "closed".to_string(),
    })
}

struct SlicedAudioChunks {
    temp_dir: PathBuf,
    chunks: Vec<(VadSegment, PathBuf)>,
}

fn parse_wav_chunks_from_slice(bytes: &[u8]) -> Option<(u16, u16, u32, Option<(usize, usize)>, u32)> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut found_fmt = false;
    let mut data_range: Option<(usize, usize)> = None;
    let mut data_len_header = 0u32;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let data_start = pos + 8;
        if id == b"fmt " {
            if data_start + size > bytes.len() || size < 16 {
                return None;
            }
            let chunk = &bytes[data_start..data_start + size];
            audio_format = u16::from_le_bytes(chunk[0..2].try_into().ok()?);
            channels = u16::from_le_bytes(chunk[2..4].try_into().ok()?);
            sample_rate = u32::from_le_bytes(chunk[4..8].try_into().ok()?);
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().ok()?);
            found_fmt = true;
        } else if id == b"data" {
            data_len_header = size as u32;
            let avail_end = data_start.saturating_add(size).min(bytes.len());
            data_range = Some((data_start, avail_end));
            break;
        }
        let padded = size + (size % 2);
        let Some(next) = data_start.checked_add(padded) else {
            break;
        };
        pos = next;
    }

    if !found_fmt || data_range.is_none() || sample_rate == 0 || channels == 0 || bits_per_sample == 0
    {
        return None;
    }
    Some((
        audio_format,
        (channels << 8) | bits_per_sample,
        sample_rate,
        data_range,
        data_len_header,
    ))
}

fn probe_wav_file_duration_ms(path: &Path) -> Option<i64> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; 64 * 1024];
    let n = file.read(&mut buf).ok()?;
    buf.truncate(n);
    let (audio_format, chan_bits, sample_rate, _, data_len_header) =
        parse_wav_chunks_from_slice(&buf)?;
    if !(audio_format == 1 || audio_format == 3) {
        return None;
    }
    let channels = (chan_bits >> 8) as u64;
    let bits = (chan_bits & 0xff) as u64;
    let bytes_per_sec = sample_rate as u64 * channels * (bits / 8).max(1);
    if bytes_per_sec == 0 {
        return None;
    }
    Some(((data_len_header as u64 * 1000) / bytes_per_sec) as i64)
}

fn pack_vad_windows(segments: &[VadSegment], max_window_ms: i64) -> Vec<VadSegment> {
    let max_win = max_window_ms.max(1000);
    let mut split_segs = Vec::new();
    for seg in segments {
        if seg.end_ms <= seg.start_ms {
            continue;
        }
        let mut cursor = seg.start_ms;
        while cursor < seg.end_ms {
            let next_end = (cursor + max_win).min(seg.end_ms);
            split_segs.push(VadSegment {
                start_ms: cursor,
                end_ms: next_end,
            });
            cursor = next_end;
        }
    }

    let mut packed: Vec<VadSegment> = Vec::new();
    for seg in split_segs {
        if let Some(last) = packed.last_mut() {
            if seg.end_ms - last.start_ms <= max_win {
                last.end_ms = seg.end_ms;
                continue;
            }
        }
        packed.push(seg);
    }
    packed
}

fn decode_wav_mono_pcm16(bytes: &[u8]) -> Result<(u32, Vec<i16>), String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Not a RIFF/WAVE file".to_string());
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0usize;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0usize;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err("Truncated WAV chunk".to_string());
        }
        let chunk = &bytes[pos..pos + size];
        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap()) as usize;
            sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().unwrap()) as usize;
        } else if id == b"data" {
            data_slice = Some(chunk);
        }
        pos += size + (size % 2);
    }

    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;
    if sample_rate == 0 || channels == 0 || bits_per_sample == 0 {
        return Err("Invalid WAV fmt parameters".to_string());
    }

    let frame_bytes = channels * (bits_per_sample / 8);
    if frame_bytes == 0 {
        return Err("Invalid WAV frame size".to_string());
    }
    let num_frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(num_frames);

    match (audio_format, bits_per_sample) {
        (1, 16) => {
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0i32;
                for ch in 0..channels {
                    let s = i16::from_le_bytes(frame[ch * 2..ch * 2 + 2].try_into().unwrap());
                    acc += s as i32;
                }
                mono.push((acc / channels as i32) as i16);
            }
        }
        (3, 32) => {
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0f32;
                for ch in 0..channels {
                    let s = f32::from_le_bytes(frame[ch * 4..ch * 4 + 4].try_into().unwrap());
                    acc += s;
                }
                let scaled = (acc / channels as f32).clamp(-1.0, 1.0) * i16::MAX as f32;
                mono.push(scaled.round() as i16);
            }
        }
        _ => return Err(format!("Unsupported WAV format={audio_format} bits={bits_per_sample}")),
    }
    Ok((sample_rate, mono))
}

pub(crate) fn encode_mono_pcm16_wav(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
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
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn slice_audio_windows_to_wavs(
    src: &Path,
    windows: &[VadSegment],
) -> Result<SlicedAudioChunks, String> {
    let temp_dir = std::env::temp_dir().join(format!("acpmd-vad-chunks-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&temp_dir)
        .map_err(|e| format!("Failed creating VAD temp dir {}: {e}", temp_dir.display()))?;

    let decode_res = (|| -> Result<(u32, Vec<i16>), String> {
        if let Ok(raw) = std::fs::read(src) {
            if let Ok(decoded) = decode_wav_mono_pcm16(&raw) {
                return Ok(decoded);
            }
        }
        let norm_wav = temp_dir.join("normalized.wav");
        let output = std::process::Command::new("ffmpeg")
            .arg("-y")
            .arg("-v")
            .arg("error")
            .arg("-i")
            .arg(src)
            .arg("-ac")
            .arg("1")
            .arg("-ar")
            .arg("16000")
            .arg("-c:a")
            .arg("pcm_s16le")
            .arg(&norm_wav)
            .output()
            .map_err(|e| format!("Failed invoking ffmpeg to normalize long audio: {e}"))?;
        if !output.status.success() || !norm_wav.is_file() {
            return Err(format!(
                "Failed normalizing audio '{}': {}",
                src.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        let norm_bytes = std::fs::read(&norm_wav)
            .map_err(|e| format!("Failed reading normalized audio: {e}"))?;
        let _ = std::fs::remove_file(&norm_wav);
        decode_wav_mono_pcm16(&norm_bytes)
    })();

    let (sample_rate, mono_samples) = match decode_res {
        Ok(ok) => ok,
        Err(err) => {
            let _ = std::fs::remove_dir_all(&temp_dir);
            return Err(err);
        }
    };

    let mut chunks = Vec::with_capacity(windows.len());
    for (idx, win) in windows.iter().enumerate() {
        let start_idx = ((win.start_ms.max(0) as u64 * sample_rate as u64) / 1000) as usize;
        let end_idx = ((win.end_ms.max(0) as u64 * sample_rate as u64) / 1000) as usize;
        let clamped_start = start_idx.min(mono_samples.len());
        let clamped_end = end_idx.min(mono_samples.len());
        if clamped_end <= clamped_start {
            continue;
        }
        let wav_bytes =
            encode_mono_pcm16_wav(sample_rate, &mono_samples[clamped_start..clamped_end]);
        let chunk_path = temp_dir.join(format!("chunk_{idx:03}.wav"));
        if let Err(e) = std::fs::write(&chunk_path, wav_bytes) {
            let _ = std::fs::remove_dir_all(&temp_dir);
            return Err(format!("Failed writing audio chunk: {e}"));
        }
        chunks.push((win.clone(), chunk_path));
    }

    Ok(SlicedAudioChunks { temp_dir, chunks })
}
