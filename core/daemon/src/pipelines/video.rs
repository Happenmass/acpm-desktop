use crate::pipelines::{post_worker_and_release, PipelineEnv};
use crate::worker_pool::RequestContext;
use acpm_protocol::{
    ApiError, Capability, ErrorCode, FailureStage, ShotDetectionRequest, ShotDetectionResponse,
    TimingMetrics, VideoSegmentRequest, VideoSegmentResponse,
};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub async fn segment_video(
    env: &Arc<PipelineEnv>,
    req: VideoSegmentRequest,
    ctx: RequestContext,
) -> Result<VideoSegmentResponse, ApiError> {
    let started = Instant::now();
    env.record_caller(&ctx.caller);

    let file_path = req.file_path.trim();
    if file_path.is_empty() || !Path::new(file_path).is_file() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "segment_video",
            FailureStage::AudioValidation,
            ErrorCode::AudioValidationFailed,
            "VIDEO_FILE_NOT_FOUND",
            &format!("Video file '{file_path}' does not exist or is unreadable."),
            None,
            0,
            None,
        ));
    }
    if req.jobs.is_empty() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "segment_video",
            FailureStage::HttpAdmission,
            ErrorCode::InvalidRequest,
            "EMPTY_SEGMENT_JOBS",
            "'jobs' must contain at least one segmentation job.",
            None,
            0,
            None,
        ));
    }
    for (idx, job) in req.jobs.iter().enumerate() {
        if job.end_sec <= job.start_sec {
            return Err(env.pool.record_failure(
                &ctx,
                Some(&req.model),
                "segment_video",
                FailureStage::HttpAdmission,
                ErrorCode::InvalidRequest,
                "INVALID_SEGMENT_RANGE",
                &format!(
                    "Job {idx}: end_sec ({}) must be greater than start_sec ({}).",
                    job.end_sec, job.start_sec
                ),
                None,
                0,
                None,
            ));
        }
        if job.box_coords.is_none() && job.positive_points.is_empty() {
            return Err(env.pool.record_failure(
                &ctx,
                Some(&req.model),
                "segment_video",
                FailureStage::HttpAdmission,
                ErrorCode::InvalidRequest,
                "MISSING_SEGMENT_PROMPT",
                &format!(
                    "Job {idx}: at least one of 'box' or 'positive_points' is required."
                ),
                None,
                0,
                None,
            ));
        }
    }

    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Segment,
        &format!("Model '{}' is not a video segmentation model.", req.model),
        &ctx,
        "segment_video",
    )?;

    let job_count = req.jobs.len();
    let mut combined_jobs = Vec::with_capacity(job_count);
    let mut total_queue_ms = 0.0f64;
    let mut total_decode_ms = 0.0f64;
    let mut first_load_ms: Option<f64> = None;
    let mut device = String::new();
    let mut fps = 0.0f64;
    let mut mask_width = 0usize;
    let mut mask_height = 0usize;
    let mut out_model = resolved.entry.id.clone();

    for (idx, job) in req.jobs.into_iter().enumerate() {
        // Acquire and release the GPU compute slot per job so Interactive requests can preempt
        // between segments while keeping the SAM 2.1 worker process warm.
        let lease = env
            .scheduler
            .acquire_execution(&env.pool, &resolved, &ctx, "segment_video", true, true)
            .await?;

        let worker_body = serde_json::json!({
            "model": resolved.entry.id,
            "file_path": req.file_path,
            "crop": req.crop,
            "fps": req.fps,
            "mask_scale": req.mask_scale,
            "jobs": [job],
        });
        let bytes = serde_json::to_vec(&worker_body).unwrap();

        let (resp, meta) = post_worker_and_release(
            env,
            lease,
            "/infer/segment/video",
            &resolved.entry.id,
            &bytes,
            &ctx,
            "segment_video",
            started,
            ErrorCode::InvalidRequest,
            "WORKER_SEGMENT_FAILED",
            false,
        )
        .await?;

        let parsed: VideoSegmentResponse = serde_json::from_slice(&resp.body).map_err(|e| {
            env.pool.record_failure(
                &ctx,
                Some(&resolved.entry.id),
                "segment_video",
                FailureStage::ResultValidation,
                ErrorCode::InferenceFailed,
                "INVALID_SEGMENT_JSON",
                &format!("Failed parsing worker video segmentation response: {e}"),
                None,
                started.elapsed().as_millis() as i64,
                Some(meta.pid),
            )
        })?;

        if idx == 0 {
            out_model = parsed.model;
            device = parsed.device;
            fps = parsed.fps;
            mask_width = parsed.mask_width;
            mask_height = parsed.mask_height;
        }
        total_queue_ms += meta.queue_ms;
        if first_load_ms.is_none() {
            first_load_ms = Some(meta.model_load_ms);
        }
        let job_decode_ms = parsed
            .x_acpm_timing
            .as_ref()
            .map(|t| t.decode_ms)
            .unwrap_or(0.0);
        total_decode_ms += job_decode_ms;
        combined_jobs.extend(parsed.jobs);

        if idx + 1 < job_count {
            tokio::task::yield_now().await;
        }
    }

    if total_decode_ms == 0.0 {
        total_decode_ms = started.elapsed().as_secs_f64() * 1000.0;
    }

    Ok(VideoSegmentResponse {
        model: out_model,
        device,
        fps,
        mask_width,
        mask_height,
        jobs: combined_jobs,
        x_acpm_timing: Some(TimingMetrics {
            queue_ms: total_queue_ms,
            model_load_ms: first_load_ms,
            prefill_ms: None,
            decode_ms: total_decode_ms,
            kv_cache_hit: None,
            voice_cache_hit: None,
            ..Default::default()
        }),
    })
}

pub async fn detect_shots(
    env: &Arc<PipelineEnv>,
    req: ShotDetectionRequest,
    ctx: RequestContext,
) -> Result<ShotDetectionResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    let file_path = req.file_path.trim();
    if file_path.is_empty() || !Path::new(file_path).is_file() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "shots",
            FailureStage::AudioValidation,
            ErrorCode::AudioValidationFailed,
            "VIDEO_FILE_NOT_FOUND",
            &format!("Video file '{file_path}' does not exist or is unreadable."),
            None,
            0,
            None,
        ));
    }

    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Shot,
        &format!("Model '{}' is not a shot detection model.", req.model),
        &ctx,
        "shots",
    )?;

    let lease = env
        .scheduler
        .acquire_execution(&env.pool, &resolved, &ctx, "shots", true, true)
        .await?;

    let worker_body = serde_json::json!({
        "model": resolved.entry.id,
        "file_path": req.file_path,
        "threshold": req.threshold,
        "min_shot_frames": req.min_shot_frames,
        "detect_black": req.detect_black,
        "include_predictions": req.include_predictions,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();

    let (resp, meta) = post_worker_and_release(
        env,
        lease,
        "/infer/shots",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "shots",
        started,
        ErrorCode::AudioValidationFailed,
        "WORKER_SHOT_FAILED",
        false,
    )
    .await?;

    let mut parsed: ShotDetectionResponse = serde_json::from_slice(&resp.body).map_err(|e| {
        env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "shots",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_SHOT_JSON",
            &format!("Failed parsing worker shot detection response: {e}"),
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
