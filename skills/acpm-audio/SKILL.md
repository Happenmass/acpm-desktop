---
name: acpm-audio
description: >-
  Local Apple Silicon ASR (speech-to-text, transcription, SRT subtitles), TTS (speech synthesis,
  voiceover, zero-shot voice cloning, voice library, preemptible batch dubbing), CPU Pyannote 3.0 VAD,
  and CPU ONNX TransNetV2 video shot boundary detection via AcpmRuntime (acpmd / AcpmRuntime.app).
  Use when the user asks to transcribe audio or video, generate subtitles, synthesize speech or voiceovers,
  clone voices, register reusable voice profiles, batch-dub scripts locally without cloud APIs,
  detect speech timestamps, or detect video shot cuts / scene boundaries.
  当用户需要本地语音转文字（ASR）、音频/视频提取字幕（SRT）、文本转语音配音（TTS）、零样本音色克隆、
  管理复用音色库、批量有声配音、人声活动检测（VAD）或视频分镜切点检测（TransNetV2）时使用本技能。
---

# AcpmRuntime Media Skill (`acpm-audio`)

Run local Apple Silicon MLX **ASR**, **TTS** (with zero-shot voice cloning & reusable voice library), preemptible **batch dubbing**, built-in **CPU Pyannote 3.0 VAD**, and **CPU ONNX TransNetV2 shot boundary detection** through [scripts/acpm_audio.py](./scripts/acpm_audio.py) (zero third-party Python dependencies).

## 1. Preflight & Connection

Check service status, loaded models, memory budget, and registered voices before running heavy media tasks:

```bash
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py status
```

- **Local Mac (zero-config)**: Automatically reads `~/Library/Application Support/acpm-desktop/runtime.json` and verifies the `acpmd` PID.
- **If `AcpmRuntime` is offline**: Launch `open -a AcpmRuntime` (or `open ~/code/acpm-desktop/dist/AcpmRuntime.app`), wait ~2 seconds, and re-run `status`.
- **Cross-device over LAN (mDNS)**: Pass `--url http://acpm.local:18790 --token "$ACPM_TOKEN"` (copy the Bearer Token from the menu bar right-click menu with `⌥⌘C`, or Settings `⌘,`). When targeting a non-loopback host, `vad`, `asr`, `shots`, and `voice register` automatically upload media via `multipart/form-data`.

## 2. Task Decision Table

| Need | Command | Notes |
| --- | --- | --- |
| Check health / models / memory | `acpm_audio.py status` | Confirms `asr` / `tts` / `vad` / `shot` readiness |
| Transcribe audio or video to text / SRT | `acpm_audio.py asr <file>` | Video containers (`.mp4`/`.mov`/`.mkv`) auto-extract 16 kHz WAV via `ffmpeg` |
| Synthesize speech (`wav`) | `acpm_audio.py tts "文本" -o out.wav` | Add `--play` on macOS to audition via `afplay` |
| Zero-shot ad-hoc voice cloning | `acpm_audio.py tts "文本" --ref-audio ref.wav --auto-ref-text -o out.wav` | Auto-transcribes reference audio for ICL higher fidelity |
| Register reusable voice profile | `acpm_audio.py voice register --name 主播 --audio ref.wav --auto-ref-text` | Persists normalized WAV + metadata; reuse via `--voice 主播` |
| Batch dubbing from text script | `acpm_audio.py batch create --output-dir out/ --lines-file lines.txt --voice 主播 --wait` | Sentence-level preemptible by interactive requests |
| Speech activity detection (timestamps) | `acpm_audio.py vad <file>` | Runs CPU Pyannote 3.0 ONNX without touching MLX GPU memory |
| Video shot boundary detection | `acpm_audio.py shots <video> -o shots.json --json` | Runs CPU TransNetV2 ONNX + `blackdetect`; outputs frame-accurate cuts & `safe_*` ranges |
| Reclaim unified memory | `acpm_audio.py unload` | Unloads idle non-pinned workers |

## 3. Core Workflows

### A. Audio / Video Transcription & Subtitles (ASR)

`acpm_audio.py asr` automatically picks a warm native MLX ASR model (`qwen3-asr-1.7b` or `qwen3-asr-0.6b`) unless `--model` is specified, and runs CPU VAD segmentation by default so audio > 28s does not degrade.

```bash
# Plain text transcription (auto language detection)
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py asr /path/to/recording.m4a

# Generate SRT subtitles from an MP4 video
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py asr /path/to/video.mp4 \
  --language zh --format srt -o /path/to/subtitles.srt

# Pass domain hotwords / context prompt and request interactive priority
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py asr /path/to/clip.wav \
  --prompt "AcpmRuntime, 言墨输入法, Qwen3-ASR" --priority interactive --json
```

### B. Text-to-Speech & Zero-Shot Voice Cloning (TTS)

`qwen3-tts-1.7b` (Base) supports zero-shot reference cloning with an in-memory SHA-256 LRU conditioning cache (`voice_cache_hit=true` on subsequent calls with the same reference clip).

```bash
# Direct synthesis to WAV and play immediately
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py tts \
  "欢迎使用本地桌面推理引擎 AcpmRuntime。" \
  -o /tmp/welcome.wav --play

# Ad-hoc zero-shot clone with explicit transcript (recommended ICL fidelity)
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py tts \
  "接下来为您播报今日技术快讯。" \
  --ref-audio /path/to/speaker_8s.wav \
  --ref-text "大家好，我是今天的栏目主持人。" \
  -o /tmp/news.wav

# Auto-transcribe reference clip via ASR when transcript is unknown, or use x-vector-only
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py tts \
  --text-file /path/to/script.txt \
  --ref-audio /path/to/speaker_8s.wav --auto-ref-text \
  -o /tmp/cloned.wav
```

- **Base vs VoiceDesign**: `Qwen3-TTS-12Hz-1.7B-Base` excels at `--ref-audio` / `--voice` cloning; if using a `VoiceDesign` / `CustomVoice` weights directory, pass `--instruct "<style or speaker instruction>"`.
- **Speed**: Use `--speed 1.0` (e.g., `0.85`–`1.25`).
- **Remote mDNS callers**: `/v1/audio/speech` reads `reference_audio` on the daemon host, so remote clients should register the voice once via `voice register --audio ...` (multipart upload) and then synthesize with `--voice <name>`.

### C. Reusable Voice Library

Register a clean 3–15 second speech sample once, then reference it by **name** or `voice_id` across both single `tts` and `batch create`:

```bash
# Register (supports WAV/M4A/MP3/MP4; auto-normalized to 24kHz mono WAV by daemon)
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py voice register \
  --name 科技早报 \
  --audio /path/to/ref.m4a \
  --auto-ref-text \
  --language zh

# List registered voices
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py voice list

# Synthesize using the saved voice name
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py tts "早安，今天有三项技术更新。" \
  --voice 科技早报 -o /tmp/morning.wav
```

### D. Preemptible Batch Dubbing

For audiobooks, multi-slide video narration, or dialogue scripts (automatically yields between sentences to `interactive` requests):

```bash
# Plain text file: one line per utterance -> 001.wav, 002.wav, ...
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py batch create \
  --output-dir /tmp/dubbing_out \
  --lines-file /path/to/lines.txt \
  --voice 科技早报 \
  --wait

# Control an active batch
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py batch pause <batch_id>
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py batch resume <batch_id>
```

For per-line custom filenames or `instruct` overrides, pass `--items-json items.json` with schema `[{"id": "s1", "text": "...", "output_file": "intro.wav", "instruct": "..."}]`.

### E. CPU Speech Activity Detection (VAD)

Runs locally on CPU ONNX (`speech-vad-pyannote`) bundled inside `AcpmRuntime.app` — fast (~几十 ms) and zero impact on GPU/unified memory MLX models:

```bash
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py vad /path/to/audio.wav \
  --min-speech-ms 250 --min-silence-ms 300 --json
```

### F. Video Shot Boundary Detection (TransNetV2)

Runs locally on CPU ONNX (`video-shot-transnetv2` / `elya5/transnetv2`) combined with `ffmpeg` `blackdetect` — zero impact on GPU/unified memory MLX models:

```bash
# Detect shots and save structured JSON (start/end frames, safe frames, cut_conf, gradual, transition)
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py shots /path/to/episode.mp4 \
  -o /path/to/shots.json --json

# Custom threshold, skip blackdetect, and include per-frame probability arrays
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py shots /path/to/episode.mp4 \
  --threshold 0.45 --min-shot-frames 6 --no-black --include-predictions -o /path/to/shots.json --json

# Remote LAN call (automatically uploads video via multipart/form-data)
python3 ~/.agents/skills/acpm-audio/scripts/acpm_audio.py \
  --url http://acpm.local:18790 --token "$ACPM_TOKEN" \
  shots /path/to/clip.mp4 --json
```

## 4. Verification & Error Recovery

Always validate generated artifacts before finishing a task:
- **TTS WAV**: Confirm the output file exists, is `> 44` bytes (valid WAV header + PCM frames), and optionally verify intelligibility by running `acpm_audio.py asr <out.wav>` or listening with `--play`.
- **SRT / Transcript**: Confirm non-empty output and monotonic timestamps (`HH:MM:SS,mmm --> HH:MM:SS,mmm`).
- **Shot Detection JSON**: Confirm `frame_count > 0`, `shots` is non-empty with contiguous `start_frame..=end_frame`, and `fps > 0`.
- **Common Errors**:
  - `MODEL_NOT_INSTALLED` (424): Prompt the user to bind or download the missing model in `AcpmRuntime -> 模型`.
  - `INSUFFICIENT_MEMORY` (507): Run `acpm_audio.py unload` to evict idle workers, or raise the budget tier in `AcpmRuntime -> 设置`.
  - `ORIGIN_HEADER_REJECTED` (403): Never send a browser `Origin` header.

For raw HTTP endpoints, Swift/Python SDK snippets, and full request/response schemas, read [references/api-reference.md](./references/api-reference.md).
