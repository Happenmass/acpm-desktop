# AcpmRuntime Media API & SDK Reference

Reference for direct HTTP/Multipart/SDK integration alongside [SKILL.md](../SKILL.md) and [scripts/acpm_audio.py](../scripts/acpm_audio.py).

---

## 1. Discovery, Auth & Headers

- **Same-machine discovery**: Read `~/Library/Application Support/acpm-desktop/runtime.json`:
  - `http_base_url`: typically `http://127.0.0.1:18790`
  - `mdns_base_url`: `http://acpm.local:18790` (`_acpm._tcp`)
  - `token`: Bearer token
  - `pid`: verify process liveness with `kill(pid, 0)`
- **Required headers (all endpoints except `GET /healthz`)**:
  - `Authorization: Bearer <token>`
  - Optional scheduling/tracking headers:
    - `X-AI-Priority`: `interactive` | `normal` | `batch` (`interactive` preempts active `batch` jobs between sentences)
    - `X-AI-Caller`: caller tag shown in `AcpmRuntime` Overview metrics
    - `X-AI-Request-Id`: echoed back in `x-ai-request-id` and error logs
- **Security constraints**:
  - Requests containing an `Origin` header are rejected (`403 ORIGIN_HEADER_REJECTED`).
  - Max request body size (including multipart uploads): **128 MB**.

---

## 2. Managed Model IDs

| Logical Model ID | Capability | Engine | Notes |
| --- | --- | --- | --- |
| `qwen3-asr-0.6b` | `asr` | `MLXAudioSTT` | Lightweight multilingual ASR (requires MLX format weights, not raw PyTorch `-hf`) |
| `qwen3-asr-1.7b` | `asr` | `MLXAudioSTT` | High-accuracy Chinese/English/dialect ASR |
| `sensevoice-small` | `asr` | `onnxruntime` (CPU) | CPU ONNX multilingual ASR (`zh`/`yue`/`en`/`ja`/`ko`, int8); zero GPU/MLX memory usage; offline `POST /v1/audio/transcriptions` only (streaming returns `501 STREAMING_NOT_SUPPORTED`) |
| `qwen3-tts-0.6b` | `tts` | `MLXAudioTTS` | Lightweight zero-shot voice cloning & TTS |
| `qwen3-tts-1.7b` | `tts` | `MLXAudioTTS` | High-quality cloning (`Base`) or instruction style (`VoiceDesign`) |
| `speech-vad-pyannote` | `vad` | `sherpa-onnx` (CPU) | Pyannote Segmentation 3.0 bundled inside `AcpmRuntime.app` |
| `video-shot-transnetv2` | `shot` | `onnxruntime` (CPU) | TransNetV2 video shot boundary & transition detection (`elya5/transnetv2`) |
| `yanmo-correct-4b-cot` | `llm` | `MLXLLM` | Optional post-ASR punctuation & homophone correction (`Happenmasss/yanmo-correct-4b-cot-mlx-8bit`) |
| `yanmo-correct-9b-cot` | `llm` | `MLXLLM` | High-precision 9B post-ASR CoT correction (`Happenmasss/yanmo-correct-9b-cot-mlx-8bit`) |

> Note: `POST /v1/audio/diarization` (`speech-speaker-eres2net`) is currently deferred and returns `501 DIARIZATION_DEFERRED`.

---

## 3. Raw HTTP Endpoints & `curl` Examples

### 3.1 CPU VAD: `POST /v1/audio/vad`

Local JSON:
```bash
curl -sS -X POST http://127.0.0.1:18790/v1/audio/vad \
  -H "Authorization: Bearer $ACPM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"speech-vad-pyannote","file_path":"/tmp/audio.wav","min_speech_ms":250,"min_silence_ms":300}'
```

Remote Multipart (`file` part):
```bash
curl -sS -X POST http://acpm.local:18790/v1/audio/vad \
  -H "Authorization: Bearer $ACPM_TOKEN" \
  -F "model=speech-vad-pyannote" \
  -F "file=@/path/to/audio.wav"
```

Response:
```json
{
  "segments": [{"start_ms": 180, "end_ms": 3420}],
  "duration_ms": 3800,
  "x_acpm_timing": {"queue_ms": 0.1, "decode_ms": 42.3}
}
```

### 3.2 Speech-to-Text (ASR): `POST /v1/audio/transcriptions`

Local JSON:
```bash
curl -sS -X POST http://127.0.0.1:18790/v1/audio/transcriptions \
  -H "Authorization: Bearer $ACPM_TOKEN" \
  -H "X-AI-Priority: interactive" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-asr-1.7b","file_path":"/tmp/speech.wav","language":"auto","vad_filter":true,"timestamps":true}'
```

Remote Multipart (`file` part):
```bash
curl -sS -X POST http://acpm.local:18790/v1/audio/transcriptions \
  -H "Authorization: Bearer $ACPM_TOKEN" \
  -F "model=qwen3-asr-1.7b" \
  -F "language=zh" \
  -F "vad_filter=true" \
  -F "timestamps=true" \
  -F "file=@/path/to/voice.m4a"
```

Response:
```json
{
  "text": "完整转写文本",
  "language": "Chinese",
  "duration_ms": 4120,
  "segments": [{"start_ms": 120, "end_ms": 3980, "text": "完整转写文本"}],
  "x_acpm_timing": {"queue_ms": 0.2, "decode_ms": 310.5}
}
```

### 3.3 Voice Library: `/v1/audio/voices`

Register via Multipart (`audio` or `file`):
```bash
curl -sS -X POST http://127.0.0.1:18790/v1/audio/voices \
  -H "Authorization: Bearer $ACPM_TOKEN" \
  -F "name=新闻主播" \
  -F "language=zh" \
  -F "reference_text=大家好，欢迎收听今天的科技早报。" \
  -F "audio=@/path/to/ref.wav"
```

Register via JSON (local host path):
```json
{
  "name": "新闻主播",
  "reference_audio": "/tmp/ref.wav",
  "reference_text": "大家好，欢迎收听今天的科技早报。",
  "language": "zh",
  "notes": "optional"
}
```

Other routes:
- `GET /v1/audio/voices` -> `{"voices": [VoiceProfile...]}` (with `clip_count`, `total_duration_ms`, `default_clip_id`, `tags`)
- `GET /v1/audio/voices/:id` -> `VoiceProfile`
- `PATCH /v1/audio/voices/:id` -> update `name`, `language`, `notes`, `default_clip_id`
- `GET /v1/audio/voices/:id/sample` -> default clip `audio/wav` bytes
- `DELETE /v1/audio/voices/:id` -> `204 No Content`
- `GET /v1/audio/voices/:id/clips` -> `{"voice": VoiceProfile, "clips": [VoiceClip...]}`
- `POST /v1/audio/voices/:id/clips` -> add 1+ clips via JSON (`clips: [...]`) or `multipart/form-data` (`audio` parts, `trim_silence`, `auto_transcribe`, `tags`, `style`)
- `PATCH /v1/audio/voices/:id/clips/:clip_id` -> update `reference_text`, `match_text`, `tags`, `style`, `notes`, `enabled`, `set_default`
- `GET /v1/audio/voices/:id/clips/:clip_id/sample` -> clip `audio/wav` bytes
- `DELETE /v1/audio/voices/:id/clips/:clip_id` -> returns updated `VoiceProfile`
- `POST /v1/audio/voices/:id/import` -> bulk import from `index_path` (`acpm_ref_lib/index.json`) or `dir_path` (with SHA-256 deduplication)
- `POST /v1/audio/voices/:id/match` -> read-only Top-K content + structure match preview (`text`, `tags`, `style`, `exclude_clip_ids`, `exclude_source`, `top_k`)

### 3.4 Single Speech Synthesis: `POST /v1/audio/speech`

Request JSON fields:
- `model` (`string`, e.g. `"qwen3-tts-1.7b"`)
- `input` (`string`)
- `voice` (`string | null`, registered `voice_id` — automatically matches best reference clip when multiple clips exist)
- `voice_clip_id` (`string | null`, optional pinned clip ID inside `voice`)
- `voice_tags` (`string[]`, optional preferred tags filter; falls back to full voice if empty)
- `exclude_clip_ids` (`string[]`, optional clip IDs to skip for retry rotation)
- `exclude_source` (`string | null`, optional source filter to exclude)
- `instruct` (`string | null`)
- `reference_audio` (`string | null`, daemon-local path for ad-hoc cloning)
- `reference_text` (`string | null`, enables higher-fidelity ICL mode when non-empty)
- `x_vector_only_mode` (`bool`, default `false`)
- `speed` (`float | null`)
- `response_format` (`"wav"`)
- `output_path` (`string | null`; if set on same machine, writes file and returns JSON metadata with `matched_clip_id` and `matched_clip_score` instead of binary WAV)

Binary WAV response headers:
- `Content-Type: audio/wav`
- `x-ai-audio-duration-ms`
- `x-ai-timing-decode-ms`
- `x-ai-timing-queue-ms`
- `x-ai-timing-model-load-ms`
- `x-ai-voice-cache-hit`: `"true"` | `"false"`
- `x-ai-matched-clip-id`: matched `c_...` when using a registered voice
- `x-ai-matched-score`: similarity score string when using a registered voice

### 3.5 Batch Dubbing: `/v1/audio/speech/batches`

- `POST /v1/audio/speech/batches` -> `{ "batch_id", "status", "total", "completed", "failed", "items": [...] }`
- `GET /v1/audio/speech/batches`
- `GET /v1/audio/speech/batches/:id`
- `GET /v1/audio/speech/batches/:id/events` (SSE stream)
- `POST /v1/audio/speech/batches/:id/pause`
- `POST /v1/audio/speech/batches/:id/resume`
- `POST /v1/audio/speech/batches/:id/cancel`

### 3.6 Video Shot Boundary Detection: `POST /v1/video/shots`

Local JSON:
```bash
curl -sS -X POST http://127.0.0.1:18790/v1/video/shots \
  -H "Authorization: Bearer $ACPM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"video-shot-transnetv2","file_path":"/tmp/episode.mp4","threshold":0.5,"min_shot_frames":6,"detect_black":true,"include_predictions":false}'
```

Remote Multipart (`file` part):
```bash
curl -sS -X POST http://acpm.local:18790/v1/video/shots \
  -H "Authorization: Bearer $ACPM_TOKEN" \
  -F "model=video-shot-transnetv2" \
  -F "threshold=0.5" \
  -F "file=@/path/to/clip.mp4"
```

Response:
```json
{
  "fps": 25.0,
  "frame_count": 126,
  "duration_ms": 5040,
  "threshold": 0.5,
  "usable_shot_count": 3,
  "shots": [
    {
      "shot_id": 1,
      "start_frame": 0,
      "end_frame": 37,
      "safe_start_frame": 0,
      "safe_end_frame": 37,
      "start_ms": 0,
      "end_ms": 1520,
      "duration_ms": 1520,
      "cut_conf": 1.0,
      "cut_source": "start",
      "gradual": false,
      "transition": false
    }
  ],
  "black_segments": [],
  "review_weak_peaks": [],
  "x_acpm_timing": {"queue_ms": 0.1, "model_load_ms": 95.2, "decode_ms": 210.4}
}
```

### 3.7 Video Object Segmentation (SAM 2.1) & Runtime / Scan Management: `POST /v1/video/segments`, `/v1/system/runtimes*`, `/v1/models/scan`

Inspect or provision execution runtimes (`mlx-swift`, `onnx-cpu`, `python-torch`):
- `GET /v1/system/runtimes` -> `{ "runtimes": [ { "id", "display_name", "kind", "ready", "managed", "can_setup", "executable_path", "executable_override", "managed_dir", "device", "packages", "setup_phase", "setup_message", "error" } ] }`
- `GET /v1/system/runtimes/{id}` -> single `RuntimeStatusInfo`
- `POST /v1/system/runtimes/{id}/setup` -> `202 Accepted` (for `python-torch`, provisions `<data_dir>/venvs/python-torch` via `uv`)
- `PATCH /v1/system/runtimes/{id}` -> `{"executable_path": "/path/to/bin_or_python"}` or `{"clear_override": true}`
- `POST /v1/models/scan` -> `{"auto_bind": false|true}` -> discovers cached weights across `<models_dir>`, `~/.cache/huggingface/hub`, and `~/.cache/codex/models`

Run SAM 2.1 video tracking jobs (`POST /v1/video/segments`):
```bash
curl -sS -X POST http://127.0.0.1:18790/v1/video/segments \
  -H "Authorization: Bearer $ACPM_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "video-seg-sam2.1-large",
    "file_path": "/tmp/episode.mkv",
    "crop": "1920:1080:0:0",
    "fps": 23.976,
    "mask_scale": 0.5,
    "jobs": [
      {
        "id": "shot_01",
        "start_sec": 12.4,
        "end_sec": 15.8,
        "prompt_sec": 13.0,
        "box": [0.25, 0.30, 0.65, 0.80],
        "positive_points": [[0.45, 0.55]],
        "negative_points": [],
        "output_path": "/tmp/shot_01.npz",
        "skip_existing": true
      }
    ]
  }'
```

---

## 4. Official Python & Swift SDK Snippets

### Python (`clients/python/acpm_client`)
```python
from acpm_client import AcpmClient

client = AcpmClient.from_default_discovery(caller="my-media-pipeline")
vad = client.vad("/tmp/input.wav")
asr = client.transcribe("/tmp/input.wav", model="qwen3-asr-1.7b", vad_filter=True)
shots = client.detect_shots("/tmp/episode.mp4", threshold=0.5)
voice = client.register_voice("主播", "/tmp/ref.wav", reference_text="参考文本", language="zh")
wav_bytes = client.speech("合成测试文本。", model="qwen3-tts-1.7b", voice=voice["voice_id"])
```

### Swift (`clients/swift` / `AcpmClient`)
```swift
import AcpmClient

let client = try AcpmClient.fromDefaultDiscovery(caller: "my-mac-app")
let asr = try await client.transcribe(
    TranscriptionRequest(model: "qwen3-asr-1.7b", filePath: "/tmp/input.wav", vadFilter: true),
    priority: .interactive
)
let shots = try await client.detectShots(
    ShotDetectionRequest(filePath: "/tmp/episode.mp4", threshold: 0.5)
)
let wavData = try await client.speechAudio(
    SpeechRequest(model: "qwen3-tts-1.7b", input: "合成测试", voice: "v_xxx")
)
```

---

## 5. Error Codes

| `code` | HTTP | Retryable | Action |
| --- | --- | --- | --- |
| `INVALID_REQUEST` / `AUDIO_VALIDATION_FAILED` | 400 | No | Check JSON schema, media file path/existence, or format |
| `UNAUTHORIZED` | 401 | No | Re-read `runtime.json` or copy fresh token from `AcpmRuntime` |
| `FORBIDDEN` | 403 | No | Remove `Origin` header or fix `Host` |
| `NOT_FOUND` | 404 | No | Invalid `model_id`, `voice_id`, or `batch_id` |
| `MODEL_NOT_INSTALLED` | 424 | No | Bind/download weights in `AcpmRuntime -> 模型` |
| `DIARIZATION_DEFERRED` (`NOT_IMPLEMENTED`) | 501 | No | Use `/v1/audio/vad`; speaker diarization is deferred |
| `WORKER_CRASHED` / `SCHEDULER_BUSY` / `QUEUE_TIMEOUT` | 502/503/504 | Yes | Exponential backoff retry |
| `INSUFFICIENT_MEMORY` | 507 | No | Call `POST /v1/system/unload-all` or increase memory budget tier |
