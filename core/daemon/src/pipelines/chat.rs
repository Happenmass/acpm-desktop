use crate::pipelines::{post_worker_and_release, PipelineEnv};
use crate::worker_client::open_chat_stream;
use crate::worker_pool::RequestContext;
use acpm_protocol::{
    ApiError, Capability, ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage,
    ChatPrefillRequest, ChatPrefillResponse, ErrorCode, FailureStage, TimingMetrics, UsageStats,
};
use acpm_scheduler::{CotChunk, CotStreamSplitter};
use axum::response::sse::Event;
use chrono::Utc;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use uuid::Uuid;

pub async fn chat_completion(
    env: &Arc<PipelineEnv>,
    req: ChatCompletionRequest,
    ctx: RequestContext,
) -> Result<ChatCompletionResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    if req.messages.is_empty() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "chat_completions",
            FailureStage::HttpAdmission,
            ErrorCode::InvalidRequest,
            "EMPTY_MESSAGES",
            "messages array must not be empty.",
            None,
            0,
            None,
        ));
    }

    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Llm,
        &format!("Model '{}' is not an LLM.", req.model),
        &ctx,
        "chat_completions",
    )?;

    let lease = env
        .scheduler
        .acquire_execution(&env.pool, &resolved, &ctx, "chat_completions", true, true)
        .await?;

    let worker_body = serde_json::json!({
        "model": resolved.entry.id,
        "messages": req.messages,
        "temperature": req.temperature.unwrap_or(0.0),
        "max_tokens": req.max_tokens.unwrap_or(512),
        "separate_reasoning": false,
        "prompt_cache_key": req.prompt_cache_key,
        "enable_thinking": req.enable_thinking.unwrap_or(true),
        "stream": false,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();

    let (resp, meta) = post_worker_and_release(
        env,
        lease,
        "/infer/chat",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "chat_completions",
        started,
        ErrorCode::InvalidRequest,
        "WORKER_HTTP_ERROR",
        false,
    )
    .await?;

    let raw_val: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
        env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "chat_completions",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_WORKER_JSON",
            &format!("Failed parsing worker /infer/chat response: {e}"),
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        )
    })?;

    let raw_text = raw_val
        .get("raw_text")
        .and_then(|v| v.as_str())
        .or_else(|| {
            raw_val
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(|v| v.as_str())
        })
        .unwrap_or("")
        .to_string();

    let (reasoning, content) = split_cot_complete(&raw_text, req.separate_reasoning);

    let usage = raw_val
        .get("usage")
        .and_then(|u| serde_json::from_value::<UsageStats>(u.clone()).ok());
    let worker_timing = raw_val.get("x_acpm_timing");
    let prefill_ms = worker_timing
        .and_then(|t| t.get("prefill_ms"))
        .and_then(|v| v.as_f64());
    let decode_ms = worker_timing
        .and_then(|t| t.get("decode_ms"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let kv_cache_hit = worker_timing
        .and_then(|t| t.get("kv_cache_hit"))
        .and_then(|v| v.as_bool());

    let speculative_proposed_tokens = worker_timing
        .and_then(|t| t.get("speculative_proposed_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as u32);
    let speculative_accepted_tokens = worker_timing
        .and_then(|t| t.get("speculative_accepted_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as u32);
    let speculative_passthrough_reason = worker_timing
        .and_then(|t| t.get("speculative_passthrough_reason"))
        .and_then(|v| v.as_str())
        .map(ToString::to_string);

    let finish_reason = raw_val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("stop")
        .to_string();

    Ok(ChatCompletionResponse {
        id: raw_val
            .get("id")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("chatcmpl-{}", Uuid::new_v4().simple())),
        object: "chat.completion".to_string(),
        created: Utc::now().timestamp(),
        model: resolved.entry.id,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content,
                reasoning_content: if reasoning.is_empty() {
                    None
                } else {
                    Some(reasoning)
                },
            },
            finish_reason,
        }],
        usage,
        x_acpm_timing: Some(TimingMetrics {
            queue_ms: meta.queue_ms,
            model_load_ms: Some(meta.model_load_ms),
            prefill_ms,
            decode_ms,
            kv_cache_hit,
            voice_cache_hit: None,
            speculative_proposed_tokens,
            speculative_accepted_tokens,
            speculative_passthrough_reason,
        }),
    })
}

pub async fn chat_completion_stream(
    env: &Arc<PipelineEnv>,
    req: ChatCompletionRequest,
    ctx: RequestContext,
) -> Result<mpsc::Receiver<Result<Event, Infallible>>, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    if req.messages.is_empty() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "chat_completions_stream",
            FailureStage::HttpAdmission,
            ErrorCode::InvalidRequest,
            "EMPTY_MESSAGES",
            "messages array must not be empty.",
            None,
            0,
            None,
        ));
    }

    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Llm,
        &format!("Model '{}' is not an LLM.", req.model),
        &ctx,
        "chat_completions_stream",
    )?;

    let lease = env
        .scheduler
        .acquire_execution(
            &env.pool,
            &resolved,
            &ctx,
            "chat_completions_stream",
            true,
            true,
        )
        .await?;

    let worker_body = serde_json::json!({
        "model": resolved.entry.id,
        "messages": req.messages,
        "temperature": req.temperature.unwrap_or(0.0),
        "max_tokens": req.max_tokens.unwrap_or(512),
        "separate_reasoning": false,
        "prompt_cache_key": req.prompt_cache_key,
        "enable_thinking": req.enable_thinking.unwrap_or(true),
        "stream": true,
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();

    let mut ndjson = match open_chat_stream(
        lease.endpoint(),
        "/infer/chat",
        lease.token(),
        &ctx.request_id,
        &bytes,
    )
    .await
    {
        Ok(s) => s,
        Err((status_opt, err_msg)) => {
            let pid = lease.pid();
            let fatal = status_opt.map(|s| s >= 500).unwrap_or(true);
            drop(lease);
            if fatal {
                env.discard_failed_worker(&resolved.entry.id).await;
            }
            return Err(env.pool.record_failure(
                &ctx,
                Some(&resolved.entry.id),
                "chat_completions_stream",
                FailureStage::WorkerIo,
                if fatal {
                    ErrorCode::WorkerCrashed
                } else {
                    ErrorCode::InvalidRequest
                },
                "WORKER_STREAM_OPEN_FAILED",
                &err_msg,
                None,
                started.elapsed().as_millis() as i64,
                Some(pid),
            ));
        }
    };

    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let env_ref = Arc::clone(env);
    let model_id = resolved.entry.id;
    let separate_reasoning = req.separate_reasoning;

    tokio::spawn(async move {
        let lease_guard = lease;
        let chat_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
        let created = Utc::now().timestamp();
        let mut splitter: Option<CotStreamSplitter> = None;
        let mut sent_role = false;
        let mut done_timing: Option<TimingMetrics> = None;
        let mut done_usage: Option<UsageStats> = None;
        let mut client_disconnected = false;
        let mut worker_failed = false;

        while !client_disconnected {
            match ndjson.next_line().await {
                Ok(Some(line)) => {
                    let Ok(ev) = serde_json::from_str::<serde_json::Value>(&line) else {
                        continue;
                    };
                    match ev.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                        "start" => {
                            let starts_think = ev
                                .get("prompt_starts_think")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            splitter = Some(CotStreamSplitter::new_with_initial_think(
                                separate_reasoning,
                                starts_think,
                            ));
                        }
                        "delta" => {
                            let text = ev.get("text").and_then(|v| v.as_str()).unwrap_or("");
                            let sp = splitter
                                .get_or_insert_with(|| CotStreamSplitter::new(separate_reasoning));
                            for chunk in sp.push(text) {
                                if !emit_sse_cot_chunk(
                                    &tx,
                                    &chat_id,
                                    created,
                                    &model_id,
                                    chunk,
                                    &mut sent_role,
                                )
                                .await
                                {
                                    client_disconnected = true;
                                    break;
                                }
                            }
                        }
                        "done" => {
                            let prompt_tokens = ev
                                .get("prompt_tokens")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0) as u32;
                            let completion_tokens = ev
                                .get("completion_tokens")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0) as u32;
                            done_usage = Some(UsageStats {
                                prompt_tokens,
                                completion_tokens,
                                total_tokens: prompt_tokens + completion_tokens,
                            });
                            done_timing = Some(TimingMetrics {
                                queue_ms: lease_guard.queue_ms,
                                model_load_ms: Some(lease_guard.model_load_ms()),
                                prefill_ms: ev.get("prefill_ms").and_then(|v| v.as_f64()),
                                decode_ms: ev
                                    .get("decode_ms")
                                    .and_then(|v| v.as_f64())
                                    .unwrap_or(0.0),
                                kv_cache_hit: ev.get("kv_cache_hit").and_then(|v| v.as_bool()),
                                voice_cache_hit: None,
                                speculative_proposed_tokens: ev
                                    .get("speculative_proposed_tokens")
                                    .and_then(|v| v.as_u64())
                                    .map(|v| v as u32),
                                speculative_accepted_tokens: ev
                                    .get("speculative_accepted_tokens")
                                    .and_then(|v| v.as_u64())
                                    .map(|v| v as u32),
                                speculative_passthrough_reason: ev
                                    .get("speculative_passthrough_reason")
                                    .and_then(|v| v.as_str())
                                    .map(ToString::to_string),
                            });
                            break;
                        }
                        "error" => {
                            worker_failed = true;
                            let detail = ev
                                .get("detail")
                                .and_then(|v| v.as_str())
                                .unwrap_or("WORKER_STREAM_ERROR");
                            let msg = ev
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("Worker streaming error");
                            let api_err = env_ref.pool.record_failure(
                                &ctx,
                                Some(&model_id),
                                "chat_completions_stream",
                                FailureStage::Inference,
                                ErrorCode::InferenceFailed,
                                detail,
                                msg,
                                None,
                                started.elapsed().as_millis() as i64,
                                Some(lease_guard.pid()),
                            );
                            let err_payload = serde_json::json!({ "error": api_err });
                            let _ = tx
                                .send(Ok(Event::default()
                                    .event("error")
                                    .data(err_payload.to_string())))
                                .await;
                            break;
                        }
                        _ => {}
                    }
                }
                Ok(None) => break,
                Err(err) => {
                    worker_failed = true;
                    let api_err = env_ref.pool.record_failure(
                        &ctx,
                        Some(&model_id),
                        "chat_completions_stream",
                        FailureStage::WorkerIo,
                        ErrorCode::WorkerCrashed,
                        "WORKER_STREAM_READ_FAILED",
                        &err,
                        None,
                        started.elapsed().as_millis() as i64,
                        Some(lease_guard.pid()),
                    );
                    let err_payload = serde_json::json!({ "error": api_err });
                    let _ = tx
                        .send(Ok(Event::default()
                            .event("error")
                            .data(err_payload.to_string())))
                        .await;
                    break;
                }
            }
        }

        if !client_disconnected && !worker_failed {
            if let Some(sp) = splitter.as_mut() {
                for chunk in sp.finish() {
                    if !emit_sse_cot_chunk(
                        &tx,
                        &chat_id,
                        created,
                        &model_id,
                        chunk,
                        &mut sent_role,
                    )
                    .await
                    {
                        client_disconnected = true;
                        break;
                    }
                }
            }
            if !client_disconnected {
                let mut final_obj = serde_json::json!({
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }],
                });
                if let Some(usage) = done_usage {
                    final_obj["usage"] = serde_json::to_value(usage).unwrap();
                }
                if let Some(timing) = done_timing {
                    final_obj["x_acpm_timing"] = serde_json::to_value(timing).unwrap();
                }
                let _ = tx
                    .send(Ok(Event::default().data(final_obj.to_string())))
                    .await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            }
        }

        drop(ndjson);
        drop(lease_guard);
        if worker_failed {
            env_ref.discard_failed_worker(&model_id).await;
        }
    });

    Ok(rx)
}

fn split_cot_complete(raw_text: &str, enabled: bool) -> (String, String) {
    let mut splitter = CotStreamSplitter::new(enabled);
    let mut reasoning = String::new();
    let mut content = String::new();
    for chunk in splitter.push(raw_text) {
        match chunk {
            CotChunk::Reasoning(r) => reasoning.push_str(&r),
            CotChunk::Content(c) => content.push_str(&c),
        }
    }
    for chunk in splitter.finish() {
        match chunk {
            CotChunk::Reasoning(r) => reasoning.push_str(&r),
            CotChunk::Content(c) => content.push_str(&c),
        }
    }
    (reasoning.trim().to_string(), content)
}

async fn emit_sse_cot_chunk(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    chat_id: &str,
    created: i64,
    model_id: &str,
    chunk: CotChunk,
    sent_role: &mut bool,
) -> bool {
    let mut delta = serde_json::Map::new();
    if !*sent_role {
        delta.insert(
            "role".to_string(),
            serde_json::Value::String("assistant".to_string()),
        );
        *sent_role = true;
    }
    match chunk {
        CotChunk::Reasoning(r) if !r.is_empty() => {
            delta.insert(
                "reasoning_content".to_string(),
                serde_json::Value::String(r),
            );
        }
        CotChunk::Content(c) if !c.is_empty() => {
            delta.insert("content".to_string(), serde_json::Value::String(c));
        }
        _ => return true,
    }
    let payload = serde_json::json!({
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": serde_json::Value::Null,
        }],
    });
    tx.send(Ok(Event::default().data(payload.to_string())))
        .await
        .is_ok()
}

pub async fn chat_prefill(
    env: &Arc<PipelineEnv>,
    req: ChatPrefillRequest,
    ctx: RequestContext,
) -> Result<ChatPrefillResponse, ApiError> {
    env.record_caller(&ctx.caller);
    let started = Instant::now();
    let cache_key = req.prompt_cache_key.trim();
    if req.messages.is_empty() || cache_key.is_empty() {
        return Err(env.pool.record_failure(
            &ctx,
            Some(&req.model),
            "chat_prefill",
            FailureStage::HttpAdmission,
            ErrorCode::InvalidRequest,
            "INVALID_PREFILL_REQUEST",
            "messages array and prompt_cache_key must not be empty.",
            None,
            0,
            None,
        ));
    }

    let resolved = env.resolve_model_for_capability(
        &req.model,
        None,
        Capability::Llm,
        &format!("Model '{}' is not an LLM.", req.model),
        &ctx,
        "chat_prefill",
    )?;

    let lease = env
        .scheduler
        .acquire_execution(&env.pool, &resolved, &ctx, "chat_prefill", true, true)
        .await?;

    let worker_body = serde_json::json!({
        "model": resolved.entry.id,
        "messages": req.messages,
        "prompt_cache_key": cache_key,
        "base_cache_key": req.base_cache_key,
        "enable_thinking": req.enable_thinking.unwrap_or(true),
    });
    let bytes = serde_json::to_vec(&worker_body).unwrap();

    let (resp, meta) = post_worker_and_release(
        env,
        lease,
        "/infer/chat/prefill",
        &resolved.entry.id,
        &bytes,
        &ctx,
        "chat_prefill",
        started,
        ErrorCode::InvalidRequest,
        "WORKER_PREFILL_ERROR",
        false,
    )
    .await?;

    serde_json::from_slice(&resp.body).map_err(|e| {
        env.pool.record_failure(
            &ctx,
            Some(&resolved.entry.id),
            "chat_prefill",
            FailureStage::ResultValidation,
            ErrorCode::InferenceFailed,
            "INVALID_WORKER_JSON",
            &format!("Failed parsing worker /infer/chat/prefill response: {e}"),
            None,
            started.elapsed().as_millis() as i64,
            Some(meta.pid),
        )
    })
}
