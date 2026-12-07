use crate::pipelines::{post_worker_and_release, PipelineEnv};
use crate::worker_pool::{RequestContext, SpeechOutput};
use acpm_protocol::{
    ApiError, Capability, ErrorCode, FailureStage, SpeechFileResponse, SpeechRequest, TimingMetrics,
};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub async fn synthesize(
    env: &Arc<PipelineEnv>,
    req: SpeechRequest,
    ctx: RequestContext,
) -> Result<SpeechOutput, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    if req.input.trim().is_empty() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "speech",
            FailureStage::HttpAdmission,
            ErrorCode::InvalidRequest,
            "EMPTY_INPUT_TEXT",
            "input text must not be empty.",
            None,
            0,
            None,
        ));
    }

    if let Some(ref_audio) = &req.reference_audio {
        if !ref_audio.trim().is_empty() && !Path::new(ref_audio).is_file() {
            return Err(env.pool.record_failure(
                &ctx,
                Some(&req.model),
                "speech",
                FailureStage::AudioValidation,
                ErrorCode::AudioValidationFailed,
                "REFERENCE_AUDIO_NOT_FOUND",
                &format!("reference_audio '{ref_audio}' does not exist."),
                None,
                0,
                None,
            ));
        }
    }

    if let Some(out_path) = &req.output_path {
        let p = Path::new(out_path);
        if out_path.trim().is_empty() {
            return Err(env.pool.record_failure(
                &ctx,
                Some(&req.model),
                "speech",
                FailureStage::HttpAdmission,
                ErrorCode::InvalidRequest,
                "INVALID_OUTPUT_PATH",
                "output_path must not be empty.",
                None,
                0,
                None,
            ));
        }
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    return Err(env.pool.record_failure(
                        &ctx,
                        Some(&req.model),
                        "speech",
                        FailureStage::HttpAdmission,
                        ErrorCode::InvalidRequest,
                        "UNWRITABLE_OUTPUT_PATH",
                        &format!("Cannot create output directory '{}': {e}", parent.display()),
                        None,
                        0,
                        None,
                    ));
                }
            }
        }
    }

    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Tts,
        &format!("Model '{}' is not a TTS model.", req.model),
        &ctx,
        "speech",
    )?;

    let lease = env
        .scheduler
        .acquire_execution(&env.pool, &resolved, &ctx, "speech", true, true)
        .await?;

    let worker_body = serde_json::json!({
        "model": resolved.entry.id,
        "input": req.input,
        "voice": req.voice,
        "instruct": req.instruct,
        "reference_audio": req.reference_audio,
        "reference_text": req.reference_text,
        "x_vector_only_mode": req.x_vector_only_mode,
        "speed": req.speed,
        "response_format": req.response_format,
        "output_path": req.output_path,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();

    let (resp, meta) = post_worker_and_release(
        env,
        lease,
        "/infer/tts",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "speech",
        started,
        ErrorCode::InvalidRequest,
        "WORKER_TTS_FAILED",
        false,
    )
    .await?;

    if req.output_path.is_some() {
        let mut file_resp: SpeechFileResponse = serde_json::from_slice(&resp.body).map_err(|e| {
            env.pool.record_failure(
                &ctx,
                Some(&resolved.entry.id),
                "speech",
                FailureStage::ResultValidation,
                ErrorCode::InferenceFailed,
                "INVALID_TTS_JSON",
                &format!("Failed parsing worker TTS response: {e}"),
                None,
                started.elapsed().as_millis() as i64,
                Some(meta.pid),
            )
        })?;
        let decode_ms = file_resp
            .x_acpm_timing
            .as_ref()
            .map(|t| t.decode_ms)
            .unwrap_or(0.0);
        file_resp.x_acpm_timing = Some(TimingMetrics {
            queue_ms: meta.queue_ms,
            model_load_ms: Some(meta.model_load_ms),
            prefill_ms: None,
            decode_ms,
            kv_cache_hit: None,
            voice_cache_hit: Some(file_resp.voice_cache_hit),
            ..Default::default()
        });
        return Ok(SpeechOutput::File(file_resp));
    }

    let duration_ms = resp
        .headers
        .get("x-ai-audio-duration-ms")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(0);
    let decode_ms = resp
        .headers
        .get("x-ai-timing-decode-ms")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    let voice_cache_hit = resp
        .headers
        .get("x-ai-voice-cache-hit")
        .map(|v| v == "true")
        .unwrap_or(false);

    Ok(SpeechOutput::AudioBytes {
        wav: resp.body,
        duration_ms,
        decode_ms,
        voice_cache_hit,
        queue_ms: meta.queue_ms,
        model_load_ms: meta.model_load_ms,
    })
}
