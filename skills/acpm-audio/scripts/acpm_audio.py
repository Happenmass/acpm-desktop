#!/usr/bin/env python3
"""Zero-dependency CLI wrapper for AcpmRuntime ASR, TTS, Voice Library, Batch Dubbing, CPU VAD, and Shot Detection."""

from __future__ import annotations

import argparse
import base64
import contextlib
import ipaddress
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts", ".flv"}
SUPPORTED_PRIORITIES = ("interactive", "normal", "batch")


class AcpmCliError(RuntimeError):
    """Structured CLI error with optional AcpmRuntime API error envelope."""

    def __init__(self, message: str, *, code: str | None = None, http_status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status


@dataclass(frozen=True)
class RuntimeConnection:
    base_url: str
    token: str
    caller: str
    timeout_sec: float
    mdns_base_url: str | None = None
    is_local: bool = True
    force_upload: bool = False


def default_data_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "acpm-desktop"
    if sys.platform.startswith("win"):
        local_app = os.environ.get("LOCALAPPDATA")
        base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
        return base / "acpm-desktop"
    return Path.home() / ".local" / "share" / "acpm-desktop"


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "posix":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    return True


def is_loopback_url(base_url: str) -> bool:
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").strip().lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def resolve_connection(args: argparse.Namespace) -> RuntimeConnection:
    url_override = getattr(args, "url", None) or os.environ.get("ACPM_URL")
    token_override = getattr(args, "token", None) or os.environ.get("ACPM_TOKEN")
    caller = getattr(args, "caller", None) or os.environ.get("ACPM_CALLER") or "acpm-audio-skill"
    raw_timeout = getattr(args, "timeout", None)
    if raw_timeout is not None:
        timeout_sec = float(raw_timeout)
    elif getattr(args, "command", None) == "shots":
        timeout_sec = 600.0
    else:
        timeout_sec = 300.0
    force_upload = bool(getattr(args, "upload", False))

    if url_override and token_override:
        base_url = str(url_override).rstrip("/")
        local = is_loopback_url(base_url)
        return RuntimeConnection(
            base_url=base_url,
            token=str(token_override),
            caller=caller,
            timeout_sec=timeout_sec,
            is_local=local,
            force_upload=force_upload or (not local),
        )

    runtime_file = default_data_dir() / "runtime.json"
    if not runtime_file.is_file():
        if url_override and not token_override:
            raise AcpmCliError(
                f"Specified --url {url_override} without --token / ACPM_TOKEN, and {runtime_file} does not exist."
            )
        raise AcpmCliError(
            f"AcpmRuntime is not running ({runtime_file} not found).\n"
            "Start it with: open -a AcpmRuntime  (or pass --url http://acpm.local:18790 --token <TOKEN>)"
        )

    try:
        raw = json.loads(runtime_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AcpmCliError(f"Failed reading {runtime_file}: {exc}") from exc

    pid = int(raw.get("pid", 0))
    if not url_override and not _is_pid_alive(pid):
        raise AcpmCliError(
            f"AcpmRuntime daemon (pid={pid}) from {runtime_file} is no longer running.\n"
            "Start it with: open -a AcpmRuntime  (or launch AcpmRuntime.app from the menu bar)."
        )

    base_url = str(url_override or raw["http_base_url"]).rstrip("/")
    token = str(token_override or raw["token"])
    mdns_url = raw.get("mdns_base_url")
    local = is_loopback_url(base_url)
    return RuntimeConnection(
        base_url=base_url,
        token=token,
        caller=caller,
        timeout_sec=timeout_sec,
        mdns_base_url=str(mdns_url).rstrip("/") if mdns_url else None,
        is_local=local,
        force_upload=force_upload or (not local),
    )


class AcpmHttpClient:
    """Thin stdlib HTTP/Multipart client matching AcpmRuntime security headers."""

    def __init__(self, conn: RuntimeConnection) -> None:
        self.conn = conn
        self._opener = urllib.request.build_opener()

    def request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        priority: str = "normal",
        authenticated: bool = True,
    ) -> dict[str, Any]:
        raw, _, _ = self.request_raw(
            method,
            path,
            payload=payload,
            priority=priority,
            authenticated=authenticated,
        )
        return json.loads(raw.decode("utf-8")) if raw else {}

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        multipart_fields: list[tuple[str, str]] | None = None,
        multipart_files: list[tuple[str, Path]] | None = None,
        priority: str = "normal",
        authenticated: bool = True,
    ) -> tuple[bytes, dict[str, str], int]:
        url = f"{self.conn.base_url}{path}"
        headers: dict[str, str] = {
            "X-AI-Priority": priority,
            "X-AI-Caller": self.conn.caller,
            "X-AI-Request-Id": str(uuid.uuid4()),
        }
        if authenticated:
            headers["Authorization"] = f"Bearer {self.conn.token}"

        data: bytes | None = None
        if multipart_fields is not None or multipart_files is not None:
            data, content_type = encode_multipart(
                fields=multipart_fields or [],
                files=multipart_files or [],
            )
            headers["Content-Type"] = content_type
        elif payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.conn.timeout_sec) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.read(), resp_headers, resp.status
        except urllib.error.HTTPError as exc:
            body = exc.read()
            raise decode_api_error(exc.code, body) from exc
        except urllib.error.URLError as exc:
            raise AcpmCliError(
                f"Failed connecting to {url}: {exc.reason}\n"
                "Verify AcpmRuntime is running (open -a AcpmRuntime) or check --url."
            ) from exc


def encode_multipart(
    *,
    fields: list[tuple[str, str]],
    files: list[tuple[str, Path]],
) -> tuple[bytes, str]:
    boundary = f"----AcpmSkillBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    for field_name, file_path in files:
        mime, _ = mimetypes.guess_type(file_path.name)
        content_type = mime or "application/octet-stream"
        file_bytes = file_path.read_bytes()
        safe_name = file_path.name.replace('"', "_")
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{safe_name}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
        )
        chunks.append(file_bytes)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def decode_api_error(status: int, body: bytes) -> AcpmCliError:
    try:
        parsed = json.loads(body.decode("utf-8"))
        err = parsed["error"]
        code = str(err.get("code", "INFERENCE_FAILED"))
        stage = str(err.get("stage", "UNKNOWN"))
        detail = str(err.get("detail", ""))
        msg = str(err.get("message", ""))
        hint = ""
        if code == "MODEL_NOT_INSTALLED":
            hint = "\nHint: Bind or download the model in AcpmRuntime -> 模型 (Models)."
        elif code == "INSUFFICIENT_MEMORY":
            hint = "\nHint: Run 'acpm_audio.py unload' or raise the memory budget tier in AcpmRuntime Settings."
        elif code == "UNAUTHORIZED":
            hint = "\nHint: Refresh Bearer token from runtime.json or right-click menu bar icon (⌥⌘C)."
        return AcpmCliError(
            f"[{code}] {stage}/{detail}: {msg} (HTTP {status}){hint}",
            code=code,
            http_status=status,
        )
    except Exception:
        text = body.decode("utf-8", errors="replace").strip() or f"HTTP {status}"
        return AcpmCliError(f"HTTP {status}: {text}", http_status=status)


def select_model(client: AcpmHttpClient, capability: str, requested: str | None) -> str:
    models = list(client.request_json("GET", "/v1/models").get("models", []))
    by_id = {m["id"]: m for m in models}
    if requested:
        info = by_id.get(requested)
        if info is None:
            available = ", ".join(m["id"] for m in models if m.get("capability") == capability)
            raise AcpmCliError(f"Unknown model '{requested}' for {capability}. Available: {available or 'none'}")
        if not info.get("installed"):
            raise AcpmCliError(
                f"Model '{requested}' is not installed (path={info.get('model_path')}). "
                "Bind or download it in AcpmRuntime."
            )
        return requested

    candidates = [m for m in models if m.get("capability") == capability and m.get("installed")]
    if not candidates:
        all_cap = ", ".join(m["id"] for m in models if m.get("capability") == capability)
        raise AcpmCliError(
            f"No installed '{capability}' model found in AcpmRuntime (candidates: {all_cap or 'none'}).\n"
            "Bind or download a model in AcpmRuntime -> 模型."
        )

    def score(m: dict[str, Any]) -> tuple[int, int, str]:
        s = 0
        mid = str(m["id"]).lower()
        state = str(m.get("state", "STOPPED")).upper()
        variant = str(m.get("selected_variant") or "").lower()
        model_path = str(m.get("model_path") or "").lower()
        is_raw_hf = (
            capability == "asr"
            and "mlx" not in model_path
            and (model_path.endswith("-hf") or "-hf/" in model_path)
        )
        if capability == "asr" and mid.startswith("qwen3-asr") and not is_raw_hf:
            s += 200
        elif capability == "asr" and "cpu" not in variant and not is_raw_hf:
            s += 100
        if state in {"WARM", "RUNNING"}:
            s += 50
        elif state == "LOADING":
            s += 25
        if "mlx" in model_path:
            s += 30
        if is_raw_hf:
            s -= 50
        if "1.7b" in mid:
            s += 10
        return (s, 1 if "1.7b" in mid else 0, m["id"])

    candidates.sort(key=score, reverse=True)
    return str(candidates[0]["id"])


def resolve_voice_id(client: AcpmHttpClient, voice_ref: str) -> str:
    voices = list(client.request_json("GET", "/v1/audio/voices").get("voices", []))
    for v in voices:
        if v.get("voice_id") == voice_ref:
            return str(v["voice_id"])
    exact_name = [v for v in voices if v.get("name") == voice_ref]
    if len(exact_name) == 1:
        return str(exact_name[0]["voice_id"])
    lower_name = [v for v in voices if str(v.get("name", "")).lower() == voice_ref.lower()]
    if len(lower_name) == 1:
        return str(lower_name[0]["voice_id"])
    if len(exact_name) > 1 or len(lower_name) > 1:
        matches = ", ".join(f"{v['name']} ({v['voice_id']})" for v in (exact_name or lower_name))
        raise AcpmCliError(f"Ambiguous voice name '{voice_ref}': {matches}. Pass exact voice_id.")
    available = ", ".join(f"{v['name']} ({v['voice_id']})" for v in voices)
    raise AcpmCliError(
        f"Voice '{voice_ref}' not found. Registered voices: {available or 'none'}."
    )


@contextlib.contextmanager
def prepared_audio_input(raw_path: str) -> Iterator[Path]:
    src = Path(raw_path).expanduser().resolve()
    if not src.is_file():
        raise AcpmCliError(f"Audio/video file does not exist: {src}")

    if src.suffix.lower() not in VIDEO_EXTENSIONS:
        yield src
        return

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AcpmCliError(
            f"Input '{src.name}' looks like a video container, but 'ffmpeg' is not on PATH to extract 16kHz WAV."
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="acpm-audio-extract-"))
    wav_path = tmp_dir / f"{src.stem}.wav"
    try:
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
            raise AcpmCliError(f"ffmpeg failed extracting audio from {src.name}: {proc.stderr.strip()}")
        yield wav_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_asr_once(
    client: AcpmHttpClient,
    audio_path: Path,
    *,
    model: str | None = None,
    language: str = "auto",
    vad_filter: bool = True,
    timestamps: bool = True,
    prompt: str | None = None,
    priority: str = "normal",
) -> dict[str, Any]:
    resolved_model = select_model(client, "asr", model)
    if client.conn.force_upload:
        fields = [
            ("model", resolved_model),
            ("language", language),
            ("vad_filter", "true" if vad_filter else "false"),
            ("timestamps", "true" if timestamps else "false"),
        ]
        if prompt:
            fields.append(("prompt", prompt))
        raw, _, _ = client.request_raw(
            "POST",
            "/v1/audio/transcriptions",
            multipart_fields=fields,
            multipart_files=[("file", audio_path)],
            priority=priority,
        )
        return json.loads(raw.decode("utf-8"))

    payload: dict[str, Any] = {
        "model": resolved_model,
        "file_path": str(audio_path),
        "language": language,
        "vad_filter": vad_filter,
        "timestamps": timestamps,
    }
    if prompt:
        payload["prompt"] = prompt
    return client.request_json("POST", "/v1/audio/transcriptions", payload=payload, priority=priority)


def format_srt_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def transcription_to_srt(resp: dict[str, Any]) -> str:
    segments = [s for s in resp.get("segments", []) if str(s.get("text", "")).strip()]
    if not segments:
        full_text = str(resp.get("text", "")).strip()
        if not full_text:
            return ""
        end_ms = max(1000, int(resp.get("duration_ms") or 1000))
        return f"1\n{format_srt_timestamp(0)} --> {format_srt_timestamp(end_ms)}\n{full_text}\n"

    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start_ms = int(seg.get("start_ms", 0))
        end_ms = max(start_ms + 100, int(seg.get("end_ms", start_ms + 500)))
        text = str(seg.get("text", "")).strip()
        blocks.append(f"{idx}\n{format_srt_timestamp(start_ms)} --> {format_srt_timestamp(end_ms)}\n{text}\n")
    return "\n".join(blocks)


def read_text_input(positional_text: str | None, text_file: str | None) -> str:
    if text_file:
        path = Path(text_file).expanduser().resolve()
        if not path.is_file():
            raise AcpmCliError(f"Text file does not exist: {path}")
        content = path.read_text(encoding="utf-8").strip()
    elif positional_text == "-":
        content = sys.stdin.read().strip()
    elif positional_text is not None:
        content = positional_text.strip()
    elif not sys.stdin.isatty():
        content = sys.stdin.read().strip()
    else:
        raise AcpmCliError("Provide text argument, --text-file PATH, or '-' / stdin.")

    if not content:
        raise AcpmCliError("TTS input text is empty.")
    return content


def play_wav_if_supported(path: Path) -> None:
    if sys.platform != "darwin":
        print(f"Playback skipped (non-macOS); saved at {path}", file=sys.stderr)
        return
    afplay = shutil.which("afplay")
    if not afplay:
        print(f"Playback skipped ('afplay' not found); saved at {path}", file=sys.stderr)
        return
    subprocess.run([afplay, str(path)], check=True)


# MARK: - Command Handlers

def _memory_mb(vec: dict[str, Any] | None) -> int:
    if not isinstance(vec, dict):
        return 0
    if "total_mb" in vec:
        return int(vec["total_mb"] or 0)
    if "unified_mb" in vec:
        return int(vec["unified_mb"] or 0)
    return int(vec.get("vram_mb", 0) or 0) + int(vec.get("ram_mb", 0) or 0)


def cmd_status(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    health = client.request_json("GET", "/healthz", authenticated=False)
    status = client.request_json("GET", "/v1/system/status")
    models = list(client.request_json("GET", "/v1/models").get("models", []))
    voices = list(client.request_json("GET", "/v1/audio/voices").get("voices", []))
    out = {"health": health, "status": status, "models": models, "voices": voices}
    if getattr(args, "as_json", False):
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    used = _memory_mb(status.get("used"))
    budget = _memory_mb(status.get("budget"))
    pressure = status.get("memory_pressure", "unknown")
    mdns = health.get("mdns_base_url") or client.conn.mdns_base_url or "-"
    print(f"AcpmRuntime ONLINE  url={client.conn.base_url}  mdns={mdns}")
    print(
        f"Memory: {used} / {budget} MB (pressure={pressure})  "
        f"active_requests={status.get('active_requests', 0)}  queued={status.get('queued_requests', 0)}"
    )
    print(f"Voices registered: {len(voices)}")
    print("Audio & Video Models:")
    for m in models:
        if m.get("capability") in {"asr", "tts", "vad", "shot"}:
            mem = _memory_mb(m.get("memory"))
            installed = "ready" if m.get("installed") else "uninstalled"
            print(f"  - {m['id']:22s} [{m['capability']:4s}]  {installed:11s}  state={m['state']:8s}  mem={mem} MB")


def cmd_models(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    models = list(client.request_json("GET", "/v1/models").get("models", []))
    cap = getattr(args, "capability", None)
    if cap:
        models = [m for m in models if m.get("capability") == cap]
    if getattr(args, "as_json", False):
        print(json.dumps({"models": models}, ensure_ascii=False, indent=2))
        return
    for m in models:
        mem = _memory_mb(m.get("memory"))
        installed = "ready" if m.get("installed") else "uninstalled"
        print(f"{m['id']:24s} {m['capability']:11s} {installed:11s} {m['state']:8s} {mem:5d}MB  {m.get('model_path') or ''}")


def cmd_unload(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    res = client.request_json(
        "POST",
        "/v1/system/unload-all",
        payload={"include_pinned": bool(getattr(args, "include_pinned", False))},
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_vad(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    with prepared_audio_input(args.audio) as audio_path:
        if client.conn.force_upload:
            fields = [("model", args.model)]
            if args.min_speech_ms is not None:
                fields.append(("min_speech_ms", str(args.min_speech_ms)))
            if args.min_silence_ms is not None:
                fields.append(("min_silence_ms", str(args.min_silence_ms)))
            raw, _, _ = client.request_raw(
                "POST",
                "/v1/audio/vad",
                multipart_fields=fields,
                multipart_files=[("file", audio_path)],
                priority=args.priority,
            )
            res = json.loads(raw.decode("utf-8"))
        else:
            payload: dict[str, Any] = {"model": args.model, "file_path": str(audio_path)}
            if args.min_speech_ms is not None:
                payload["min_speech_ms"] = args.min_speech_ms
            if args.min_silence_ms is not None:
                payload["min_silence_ms"] = args.min_silence_ms
            res = client.request_json("POST", "/v1/audio/vad", payload=payload, priority=args.priority)

    if getattr(args, "as_json", False):
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    segs = res.get("segments", [])
    dur = res.get("duration_ms", 0)
    print(f"Speech segments: {len(segs)} (total duration {dur} ms)")
    for idx, seg in enumerate(segs, start=1):
        s_ms = int(seg.get("start_ms", 0))
        e_ms = int(seg.get("end_ms", 0))
        print(f"  {idx:2d}. {s_ms / 1000.0:6.2f}s - {e_ms / 1000.0:6.2f}s  ({s_ms}..{e_ms} ms)")


def cmd_shots(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.is_file():
        raise AcpmCliError(f"Video file does not exist: {video_path}")

    resolved_model = select_model(client, "shot", args.model)
    if client.conn.force_upload:
        fields = [
            ("model", resolved_model),
            ("threshold", str(args.threshold)),
            ("min_shot_frames", str(args.min_shot_frames)),
            ("detect_black", "false" if args.no_black else "true"),
            ("include_predictions", "true" if args.include_predictions else "false"),
        ]
        raw, _, _ = client.request_raw(
            "POST",
            "/v1/video/shots",
            multipart_fields=fields,
            multipart_files=[("file", video_path)],
            priority=args.priority,
        )
        res = json.loads(raw.decode("utf-8"))
    else:
        payload: dict[str, Any] = {
            "model": resolved_model,
            "file_path": str(video_path),
            "threshold": float(args.threshold),
            "min_shot_frames": int(args.min_shot_frames),
            "detect_black": not args.no_black,
            "include_predictions": bool(args.include_predictions),
        }
        res = client.request_json("POST", "/v1/video/shots", payload=payload, priority=args.priority)

    rendered = json.dumps(res, ensure_ascii=False, indent=2)
    if args.output:
        out_path = Path(args.output).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
        if getattr(args, "as_json", False):
            print(rendered)
        else:
            print(
                f"Detected {res.get('usable_shot_count', 0)} usable shots / "
                f"{len(res.get('shots', []))} total ({res.get('frame_count', 0)} frames @ "
                f"{res.get('fps', 0):.3f} fps) -> {out_path}"
            )
        return

    if getattr(args, "as_json", False):
        print(rendered)
        return

    shots = res.get("shots", [])
    print(
        f"Shots: {res.get('usable_shot_count', 0)} usable / {len(shots)} total "
        f"({res.get('frame_count', 0)} frames, {res.get('fps', 0):.3f} fps, {res.get('duration_ms', 0)} ms)"
    )
    for s in shots[:50]:
        flags = []
        if s.get("transition"):
            flags.append("transition")
        if s.get("gradual"):
            flags.append("gradual")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        print(
            f"  #{s['shot_id']:3d}  {s['start_frame']:5d}..{s['end_frame']:<5d} "
            f"(safe {s['safe_start_frame']}..{s['safe_end_frame']})  "
            f"{s['start_ms'] / 1000.0:6.2f}s - {s['end_ms'] / 1000.0:6.2f}s  "
            f"src={s['cut_source']} conf={s['cut_conf']:.3f}{flag_str}"
        )
    if len(shots) > 50:
        print(f"  ... ({len(shots) - 50} more shots; pass -o shots.json or --json for full output)")


def _parse_point_arg(raw: str) -> list[float]:
    parts = [float(v.strip()) for v in raw.split(",")]
    if len(parts) != 2:
        raise AcpmCliError(f"Expected 'x,y' normalized coordinates, got '{raw}'.")
    return parts


def _normalize_segment_job(raw: dict[str, Any], *, skip_existing_default: bool) -> dict[str, Any]:
    if "t" in raw and ("start_sec" not in raw or "end_sec" not in raw):
        t_pair = raw["t"]
        if not isinstance(t_pair, list) or len(t_pair) != 2:
            raise AcpmCliError(f"Invalid legacy 't' range in job: {raw!r}")
        start_sec = float(t_pair[0])
        end_sec = float(t_pair[1])
    else:
        start_sec = float(raw["start_sec"])
        end_sec = float(raw["end_sec"])

    job: dict[str, Any] = {
        "start_sec": start_sec,
        "end_sec": end_sec,
        "skip_existing": bool(raw.get("skip_existing", skip_existing_default)),
    }
    if raw.get("id") is not None:
        job["id"] = str(raw["id"])
    prompt_sec = raw.get("prompt_sec", raw.get("at"))
    if prompt_sec is not None:
        job["prompt_sec"] = float(prompt_sec)
    if raw.get("box") is not None:
        job["box"] = [float(v) for v in raw["box"]]
    pos = raw.get("positive_points", raw.get("pos", []))
    if pos:
        job["positive_points"] = [[float(p[0]), float(p[1])] for p in pos]
    neg = raw.get("negative_points", raw.get("neg", []))
    if neg:
        job["negative_points"] = [[float(p[0]), float(p[1])] for p in neg]
    out = raw.get("output_path", raw.get("out"))
    if out:
        job["output_path"] = str(Path(str(out)).expanduser().resolve())
    if raw.get("return_npz_base64"):
        job["return_npz_base64"] = True
    return job


def cmd_segment(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.is_file():
        raise AcpmCliError(f"Video file does not exist: {video_path}")

    skip_existing_default = not args.no_skip_existing
    raw_jobs: list[dict[str, Any]]
    if args.jobs_json:
        jobs_file = Path(args.jobs_json).expanduser().resolve()
        if not jobs_file.is_file():
            raise AcpmCliError(f"Jobs JSON file does not exist: {jobs_file}")
        parsed = json.loads(jobs_file.read_text(encoding="utf-8"))
        if not isinstance(parsed, list) or not parsed:
            raise AcpmCliError(f"Jobs JSON '{jobs_file}' must be a non-empty list.")
        raw_jobs = [_normalize_segment_job(item, skip_existing_default=skip_existing_default) for item in parsed]
    else:
        if args.start is None or args.end is None:
            raise AcpmCliError("Provide either --jobs-json <file> or both --start and --end.")
        box_list: list[float] | None = None
        if args.box:
            box_parts = [float(v.strip()) for v in args.box.split(",")]
            if len(box_parts) != 4:
                raise AcpmCliError(f"--box expects 'x0,y0,x1,y1', got '{args.box}'.")
            box_list = box_parts
        pos_list = [_parse_point_arg(p) for p in (args.pos or [])]
        neg_list = [_parse_point_arg(p) for p in (args.neg or [])]
        if box_list is None and not pos_list:
            raise AcpmCliError("Provide at least one prompt via --box or --pos.")
        single: dict[str, Any] = {
            "start_sec": float(args.start),
            "end_sec": float(args.end),
            "skip_existing": skip_existing_default,
        }
        if args.at is not None:
            single["prompt_sec"] = float(args.at)
        if box_list is not None:
            single["box"] = box_list
        if pos_list:
            single["positive_points"] = pos_list
        if neg_list:
            single["negative_points"] = neg_list
        if args.output:
            single["output_path"] = str(Path(args.output).expanduser().resolve())
        raw_jobs = [single]

    resolved_model = select_model(client, "segment", args.model)
    if client.conn.force_upload:
        local_outputs = [j.get("output_path") for j in raw_jobs]
        upload_jobs = []
        for j in raw_jobs:
            uj = dict(j)
            uj.pop("output_path", None)
            uj["return_npz_base64"] = True
            upload_jobs.append(uj)
        fields = [
            ("model", resolved_model),
            ("mask_scale", str(args.mask_scale)),
            ("jobs", json.dumps(upload_jobs, ensure_ascii=False)),
        ]
        if args.crop:
            fields.append(("crop", args.crop))
        if args.fps is not None:
            fields.append(("fps", str(args.fps)))
        raw, _, _ = client.request_raw(
            "POST",
            "/v1/video/segments",
            multipart_fields=fields,
            multipart_files=[("file", video_path)],
            priority=args.priority,
        )
        res = json.loads(raw.decode("utf-8"))
        for idx, job_res in enumerate(res.get("jobs", [])):
            target_out = local_outputs[idx] if idx < len(local_outputs) else None
            b64 = job_res.pop("npz_base64", None)
            if target_out and b64:
                out_p = Path(target_out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(base64.b64decode(b64))
                job_res["output_path"] = str(out_p)
    else:
        payload: dict[str, Any] = {
            "model": resolved_model,
            "file_path": str(video_path),
            "mask_scale": float(args.mask_scale),
            "jobs": raw_jobs,
        }
        if args.crop:
            payload["crop"] = args.crop
        if args.fps is not None:
            payload["fps"] = float(args.fps)
        res = client.request_json("POST", "/v1/video/segments", payload=payload, priority=args.priority)

    if getattr(args, "as_json", False):
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print(
        f"SAM 2.1 segmented {len(res.get('jobs', []))} clip(s) on {res.get('device', '?')} "
        f"({res.get('mask_width', 0)}x{res.get('mask_height', 0)} @ {res.get('fps', 0):.3f} fps)"
    )
    for idx, j in enumerate(res.get("jobs", []), 1):
        status_tag = "skipped" if j.get("skipped") else f"{j.get('decode_ms', 0):.0f}ms"
        out_info = j.get("output_path") or "(in-memory)"
        print(
            f"  #{idx} [{j.get('start_sec', 0):.2f}s..{j.get('end_sec', 0):.2f}s] "
            f"frames={j.get('frame_count', 0)} cover_mean={j.get('cover_mean', 0):.3f} "
            f"empty={j.get('empty_frames', 0)} ({status_tag}) -> {out_info}"
        )


def _print_runtime_status(status: dict[str, Any]) -> None:
    ready_str = "READY" if status.get("ready") else f"NOT READY ({status.get('setup_phase', 'idle')})"
    print(f"Runtime [{status.get('id', '?')}] ({status.get('display_name', '')}): {ready_str}")
    print(f"  Kind:       {status.get('kind', '-')}")
    print(f"  Executable: {status.get('executable_path') or '-'}")
    if status.get("executable_override"):
        print(f"  Override:   {status.get('executable_override')}")
    if status.get("managed_dir"):
        print(f"  Managed:    {status.get('managed_dir')}")
    print(f"  Device:     {status.get('device') or '-'}")
    packages = status.get("packages") or {}
    if packages:
        pkg_summary = ", ".join(f"{k}={v}" for k, v in packages.items())
        print(f"  Packages:   {pkg_summary}")
    if status.get("setup_message"):
        print(f"  Status:     {status.get('setup_message')}")
    if status.get("error"):
        print(f"  Error:      {status.get('error')}")


def cmd_runtime(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    action = args.runtime_action
    if action == "list":
        data = client.request_json("GET", "/v1/system/runtimes")
        if getattr(args, "as_json", False):
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return
        for rt in data.get("runtimes", []):
            _print_runtime_status(rt)
        return

    runtime_id = args.runtime_id
    if action == "status":
        status = client.request_json("GET", f"/v1/system/runtimes/{runtime_id}")
    elif action == "setup":
        status = client.request_json("POST", f"/v1/system/runtimes/{runtime_id}/setup", payload={})
        if args.wait:
            while status.get("setup_phase") == "installing":
                time.sleep(2.0)
                status = client.request_json("GET", f"/v1/system/runtimes/{runtime_id}")
    elif action == "set-path":
        status = client.request_json(
            "PATCH",
            f"/v1/system/runtimes/{runtime_id}",
            payload={"executable_path": str(Path(args.path).expanduser())},
        )
    elif action == "clear-path":
        status = client.request_json(
            "PATCH",
            f"/v1/system/runtimes/{runtime_id}",
            payload={"clear_override": True},
        )
    else:
        raise RuntimeError(f"Unsupported runtime action: {action}")

    if getattr(args, "as_json", False):
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return
    _print_runtime_status(status)


def cmd_asr(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    with prepared_audio_input(args.audio) as audio_path:
        res = run_asr_once(
            client,
            audio_path,
            model=args.model,
            language=args.language,
            vad_filter=not args.no_vad,
            timestamps=not args.no_timestamps,
            prompt=args.prompt,
            priority=args.priority,
        )

    fmt = "json" if getattr(args, "as_json", False) else args.format
    if fmt == "json":
        rendered = json.dumps(res, ensure_ascii=False, indent=2)
    elif fmt == "srt":
        rendered = transcription_to_srt(res)
    else:
        rendered = str(res.get("text", "")).strip()

    if args.output:
        out_path = Path(args.output).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + ("\n" if rendered and not rendered.endswith("\n") else ""), encoding="utf-8")
        print(f"Saved {fmt} transcript ({len(rendered)} chars) -> {out_path}", file=sys.stderr)
    else:
        print(rendered)


def cmd_tts(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    text = read_text_input(args.text, args.text_file)
    resolved_model = select_model(client, "tts", args.model)

    if args.voice and args.ref_audio:
        raise AcpmCliError("Pass either --voice or --ref-audio, not both.")

    voice_id = resolve_voice_id(client, args.voice) if args.voice else None
    ref_audio_resolved: str | None = None
    ref_text = args.ref_text

    if args.ref_audio:
        if client.conn.force_upload:
            raise AcpmCliError(
                "Remote /v1/audio/speech cannot read a client-side --ref-audio path.\n"
                "Register the reference clip once via 'acpm_audio.py voice register --name ... --audio ...' "
                "(multipart upload), then pass '--voice <name>'."
            )
        ref_path = Path(args.ref_audio).expanduser().resolve()
        if not ref_path.is_file():
            raise AcpmCliError(f"Reference audio does not exist: {ref_path}")
        ref_audio_resolved = str(ref_path)
        if args.auto_ref_text and not ref_text:
            asr_res = run_asr_once(client, ref_path, vad_filter=False, timestamps=False, priority=args.priority)
            ref_text = str(asr_res.get("text", "")).strip() or None

    out_path: Path | None = Path(args.output).expanduser().resolve() if args.output else None
    temp_play_file: Path | None = None
    if out_path is None:
        if not args.play and not getattr(args, "as_json", False):
            raise AcpmCliError("Provide -o OUTPUT.wav (or --play) for synthesized audio.")
        fd, tmp_name = tempfile.mkstemp(prefix="acpm-tts-", suffix=".wav")
        os.close(fd)
        temp_play_file = Path(tmp_name)
        out_path = temp_play_file
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model": resolved_model,
        "input": text,
        "x_vector_only_mode": bool(args.x_vector_only),
        "speed": float(args.speed),
        "response_format": "wav",
    }
    if voice_id:
        payload["voice"] = voice_id
    if getattr(args, "clip_id", None):
        payload["voice_clip_id"] = args.clip_id
    if getattr(args, "voice_tags", None):
        payload["voice_tags"] = [t.strip() for t in args.voice_tags.split(",") if t.strip()]
    if getattr(args, "exclude_clips", None):
        payload["exclude_clip_ids"] = [c.strip() for c in args.exclude_clips.split(",") if c.strip()]
    if getattr(args, "exclude_source", None):
        payload["exclude_source"] = args.exclude_source
    if args.instruct:
        payload["instruct"] = args.instruct
    if ref_audio_resolved:
        payload["reference_audio"] = ref_audio_resolved
    if ref_text:
        payload["reference_text"] = ref_text

    # Use zero-copy host write only for local daemon when keeping file at out_path
    use_output_path = client.conn.is_local and temp_play_file is None
    if use_output_path:
        payload["output_path"] = str(out_path)

    try:
        raw, headers, _ = client.request_raw("POST", "/v1/audio/speech", payload=payload, priority=args.priority)
        if "application/json" in headers.get("content-type", ""):
            meta = json.loads(raw.decode("utf-8"))
        else:
            out_path.write_bytes(raw)
            meta = {
                "output_path": str(out_path),
                "bytes": len(raw),
                "duration_ms": int(headers.get("x-ai-audio-duration-ms", 0)),
                "voice_cache_hit": headers.get("x-ai-voice-cache-hit", "false").lower() == "true",
                "decode_ms": float(headers.get("x-ai-timing-decode-ms", 0.0)),
            }
            if headers.get("x-ai-matched-clip-id"):
                meta["matched_clip_id"] = headers["x-ai-matched-clip-id"]
            if headers.get("x-ai-matched-score"):
                meta["matched_clip_score"] = float(headers["x-ai-matched-score"])

        if not out_path.is_file() or out_path.stat().st_size <= 44:
            raise AcpmCliError(f"Synthesized WAV is missing or invalid: {out_path}")

        if getattr(args, "as_json", False):
            print(json.dumps(meta, ensure_ascii=False, indent=2))
        else:
            dur = meta.get("duration_ms", 0)
            cache = meta.get("voice_cache_hit", False)
            clip_info = ""
            if meta.get("matched_clip_id"):
                sc = meta.get("matched_clip_score")
                clip_info = f", clip={meta['matched_clip_id']}" + (f" ({sc:.3f})" if sc is not None else "")
            print(f"Synthesized {dur} ms ({out_path.stat().st_size} bytes, voice_cache_hit={cache}{clip_info}) -> {out_path}")

        if args.play:
            play_wav_if_supported(out_path)
    finally:
        if temp_play_file is not None:
            temp_play_file.unlink(missing_ok=True)


def cmd_voice_list(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    voices = list(client.request_json("GET", "/v1/audio/voices").get("voices", []))
    if getattr(args, "as_json", False):
        print(json.dumps({"voices": voices}, ensure_ascii=False, indent=2))
        return
    if not voices:
        print("No registered voices.")
        return
    for v in voices:
        lang = v.get("language") or "-"
        clips_n = v.get("clip_count", 1 if v.get("sha256") else 0)
        dur = v.get("total_duration_ms") or v.get("duration_ms", 0)
        ref = (v.get("reference_text") or "").replace("\n", " ")
        if len(ref) > 44:
            ref = ref[:41] + "..."
        print(f"{v['voice_id']}  {v['name']:18s}  clips={clips_n:3d}  lang={lang:4s}  {dur:6d}ms  {ref}")


def cmd_voice_register(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    if not args.audio:
        payload: dict[str, Any] = {"name": args.name}
        if args.language:
            payload["language"] = args.language
        if args.notes:
            payload["notes"] = args.notes
        profile = client.request_json("POST", "/v1/audio/voices", payload=payload)
        print(json.dumps(profile, ensure_ascii=False, indent=2))
        return

    with prepared_audio_input(args.audio) as audio_path:
        ref_text = args.ref_text
        if args.auto_ref_text and not ref_text:
            asr_res = run_asr_once(
                client,
                audio_path,
                language=args.language or "auto",
                vad_filter=False,
                timestamps=False,
            )
            ref_text = str(asr_res.get("text", "")).strip() or None

        if client.conn.force_upload:
            fields = [("name", args.name)]
            if ref_text:
                fields.append(("reference_text", ref_text))
            if args.language:
                fields.append(("language", args.language))
            if args.notes:
                fields.append(("notes", args.notes))
            if tags:
                fields.append(("tags", ",".join(tags)))
            if args.style:
                fields.append(("style", args.style))
            if args.trim_silence:
                fields.append(("trim_silence", "true"))
            raw, _, _ = client.request_raw(
                "POST",
                "/v1/audio/voices",
                multipart_fields=fields,
                multipart_files=[("audio", audio_path)],
            )
            profile = json.loads(raw.decode("utf-8"))
        else:
            payload = {
                "name": args.name,
                "reference_audio": str(audio_path),
                "trim_silence": bool(args.trim_silence),
            }
            if ref_text:
                payload["reference_text"] = ref_text
            if args.language:
                payload["language"] = args.language
            if args.notes:
                payload["notes"] = args.notes
            if tags:
                payload["tags"] = tags
            if args.style:
                payload["style"] = args.style
            profile = client.request_json("POST", "/v1/audio/voices", payload=payload)

    print(json.dumps(profile, ensure_ascii=False, indent=2))


def cmd_voice_clips(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    voice_id = resolve_voice_id(client, args.voice)
    detail = client.request_json("GET", f"/v1/audio/voices/{voice_id}/clips")
    if getattr(args, "as_json", False):
        print(json.dumps(detail, ensure_ascii=False, indent=2))
        return
    clips = detail.get("clips", [])
    print(f"Voice {detail['voice']['name']} ({voice_id}): {len(clips)} clips")
    for c in clips:
        mark = "*" if c.get("is_default") else " "
        tags = ",".join(c.get("tags", [])) or "-"
        txt = (c.get("match_text") or c.get("reference_text") or "").replace("\n", " ")
        if len(txt) > 48:
            txt = txt[:45] + "..."
        print(f" {mark} {c['clip_id']}  {c.get('duration_ms', 0):5d}ms  [{tags}]  {txt}")


def cmd_voice_add_clip(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    voice_id = resolve_voice_id(client, args.voice)
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    if client.conn.force_upload:
        fields: list[tuple[str, str]] = []
        if args.ref_text:
            fields.append(("reference_text", args.ref_text))
        if tags:
            fields.append(("tags", ",".join(tags)))
        if args.style:
            fields.append(("style", args.style))
        if args.trim_silence:
            fields.append(("trim_silence", "true"))
        if args.auto_ref_text:
            fields.append(("auto_transcribe", "true"))
        if args.set_default:
            fields.append(("set_default", "true"))
        files = [("audio", Path(p).expanduser().resolve()) for p in args.audio]
        raw, _, _ = client.request_raw(
            "POST",
            f"/v1/audio/voices/{voice_id}/clips",
            multipart_fields=fields,
            multipart_files=files,
        )
        res = json.loads(raw.decode("utf-8"))
    else:
        items = []
        for idx, audio in enumerate(args.audio):
            ap = str(Path(audio).expanduser().resolve())
            items.append({
                "reference_audio": ap,
                "reference_text": args.ref_text if idx == 0 else None,
                "tags": tags,
                "style": args.style,
                "trim_silence": bool(args.trim_silence),
                "auto_transcribe": bool(args.auto_ref_text),
                "set_default": bool(args.set_default and idx == 0),
            })
        res = client.request_json("POST", f"/v1/audio/voices/{voice_id}/clips", payload={"clips": items})
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_voice_import(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    if bool(args.index) == bool(args.dir):
        raise AcpmCliError("Specify exactly one of --index or --dir.")
    voice_id = resolve_voice_id(client, args.voice)
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    payload: dict[str, Any] = {
        "trim_silence": bool(args.trim_silence),
        "auto_transcribe": bool(args.auto_ref_text),
        "update_if_duplicate": bool(args.update_duplicates),
    }
    if args.index:
        payload["index_path"] = str(Path(args.index).expanduser().resolve())
    if args.dir:
        payload["dir_path"] = str(Path(args.dir).expanduser().resolve())
    if args.base_dir:
        payload["base_dir"] = str(Path(args.base_dir).expanduser().resolve())
    if tags:
        payload["default_tags"] = tags
    res = client.request_json("POST", f"/v1/audio/voices/{voice_id}/import", payload=payload)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_voice_match(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    voice_id = resolve_voice_id(client, args.voice)
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    payload: dict[str, Any] = {"text": args.text, "top_k": int(args.top_k)}
    if tags:
        payload["tags"] = tags
    if args.style:
        payload["style"] = args.style
    res = client.request_json("POST", f"/v1/audio/voices/{voice_id}/match", payload=payload)
    if getattr(args, "as_json", False):
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    print(f"Matched voice={voice_id} fallback={res.get('fallback_used')}:")
    for c in res.get("candidates", []):
        txt = (c.get("match_text") or c.get("reference_text") or "").replace("\n", " ")
        if len(txt) > 60:
            txt = txt[:57] + "..."
        print(f"  {c['clip_id']}  score={c['score']:.4f}  lex={c['lexical_score']:.3f}  {txt}")


def cmd_voice_delete_clip(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    voice_id = resolve_voice_id(client, args.voice)
    res = client.request_json("DELETE", f"/v1/audio/voices/{voice_id}/clips/{args.clip_id}")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_voice_delete(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    voice_id = resolve_voice_id(client, args.voice)
    client.request_raw("DELETE", f"/v1/audio/voices/{voice_id}")
    print(json.dumps({"deleted": voice_id}, ensure_ascii=False))


def cmd_voice_sample(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    voice_id = resolve_voice_id(client, args.voice)
    raw, _, _ = client.request_raw("GET", f"/v1/audio/voices/{voice_id}/sample")
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    print(f"Saved voice sample ({len(raw)} bytes) -> {out_path}")


def cmd_batch_create(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    if not client.conn.is_local:
        raise AcpmCliError("Batch dubbing writes output files directly on the daemon host; run against local daemon or use host output_dir with explicit --url.")
    if bool(args.items_json) == bool(args.lines_file):
        raise AcpmCliError("Specify exactly one of --items-json or --lines-file.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_model = select_model(client, "tts", args.model)

    if args.items_json:
        items_path = Path(args.items_json).expanduser().resolve()
        items = json.loads(items_path.read_text(encoding="utf-8"))
        if not isinstance(items, list) or not items:
            raise AcpmCliError(f"{items_path} must be a non-empty JSON array of {{id, text, output_file}}.")
    else:
        lines_path = Path(args.lines_file).expanduser().resolve()
        lines = [ln.strip() for ln in lines_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise AcpmCliError(f"{lines_path} contains no non-empty lines.")
        items = [
            {"id": f"line_{idx:03d}", "text": line, "output_file": f"{idx:03d}.wav"}
            for idx, line in enumerate(lines, start=1)
        ]

    payload: dict[str, Any] = {
        "model": resolved_model,
        "output_dir": str(output_dir),
        "items": items,
        "x_vector_only_mode": bool(args.x_vector_only),
    }
    if args.voice:
        payload["voice"] = resolve_voice_id(client, args.voice)
    if args.ref_audio:
        ref_path = Path(args.ref_audio).expanduser().resolve()
        if not ref_path.is_file():
            raise AcpmCliError(f"Reference audio does not exist: {ref_path}")
        payload["reference_audio"] = str(ref_path)
        if args.auto_ref_text and not args.ref_text:
            asr_res = run_asr_once(client, ref_path, vad_filter=False, timestamps=False)
            if str(asr_res.get("text", "")).strip():
                payload["reference_text"] = str(asr_res["text"]).strip()
    if args.ref_text:
        payload["reference_text"] = args.ref_text
    if args.instruct:
        payload["instruct"] = args.instruct
    if args.speed is not None:
        payload["speed"] = float(args.speed)

    state = client.request_json("POST", "/v1/audio/speech/batches", payload=payload, priority="batch")
    if not args.wait:
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return

    batch_id = state["batch_id"]
    terminal = {"completed", "completed_with_errors", "cancelled"}
    last_completed = -1
    while str(state.get("status")) not in terminal:
        comp = int(state.get("completed", 0))
        tot = int(state.get("total", 0))
        if comp != last_completed:
            print(f"[batch {batch_id}] {state.get('status')} {comp}/{tot}", file=sys.stderr)
            last_completed = comp
        time.sleep(max(0.2, float(args.poll_sec)))
        state = client.request_json("GET", f"/v1/audio/speech/batches/{batch_id}")

    print(json.dumps(state, ensure_ascii=False, indent=2))
    if state.get("status") != "completed":
        raise AcpmCliError(f"Batch {batch_id} ended with status '{state.get('status')}' (failed={state.get('failed', 0)}).")


def cmd_batch_list(client: AcpmHttpClient, _args: argparse.Namespace) -> None:
    print(json.dumps(client.request_json("GET", "/v1/audio/speech/batches"), ensure_ascii=False, indent=2))


def cmd_batch_status(client: AcpmHttpClient, args: argparse.Namespace) -> None:
    print(json.dumps(client.request_json("GET", f"/v1/audio/speech/batches/{args.batch_id}"), ensure_ascii=False, indent=2))


def cmd_batch_action(client: AcpmHttpClient, args: argparse.Namespace, action: str) -> None:
    print(json.dumps(client.request_json("POST", f"/v1/audio/speech/batches/{args.batch_id}/{action}", payload={}), ensure_ascii=False, indent=2))


# MARK: - CLI Parser

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--url", help="Override daemon HTTP base URL (e.g. http://acpm.local:18790)")
    common.add_argument("--token", help="Override Bearer token (otherwise from runtime.json or $ACPM_TOKEN)")
    common.add_argument("--caller", help="X-AI-Caller identifier (default: acpm-audio-skill)")
    common.add_argument("--timeout", type=float, help="HTTP request timeout in seconds (default: 300)")
    common.add_argument("--upload", action="store_true", help="Upload audio via multipart/form-data instead of passing file_path")
    common.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")

    root = argparse.ArgumentParser(
        prog="acpm_audio.py",
        description="Local Apple Silicon ASR, TTS, Voice Cloning, Batch Dubbing, and CPU VAD via AcpmRuntime.",
        parents=[common],
    )
    sub = root.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", parents=[common], help="Check AcpmRuntime health, memory, audio models, and voices")
    p_status.set_defaults(handler=cmd_status)

    p_models = sub.add_parser("models", parents=[common], help="List AcpmRuntime models and installation state")
    p_models.add_argument("--capability", choices=["asr", "tts", "vad", "shot", "segment", "llm"], help="Filter by capability")
    p_models.set_defaults(handler=cmd_models)

    p_unload = sub.add_parser("unload", parents=[common], help="Unload idle models to reclaim unified memory")
    p_unload.add_argument("--include-pinned", action="store_true", help="Also unload pinned models")
    p_unload.set_defaults(handler=cmd_unload)

    p_vad = sub.add_parser("vad", parents=[common], help="Detect speech segments with built-in CPU Pyannote 3.0 VAD")
    p_vad.add_argument("audio", help="Input audio or video file path")
    p_vad.add_argument("--model", default="speech-vad-pyannote", help="VAD model ID (default: speech-vad-pyannote)")
    p_vad.add_argument("--min-speech-ms", type=int, default=None, help="Minimum speech segment duration (ms)")
    p_vad.add_argument("--min-silence-ms", type=int, default=None, help="Minimum silence split duration (ms)")
    p_vad.add_argument("--priority", choices=SUPPORTED_PRIORITIES, default="normal", help="Request scheduling priority")
    p_vad.set_defaults(handler=cmd_vad)

    p_shots = sub.add_parser("shots", parents=[common], help="Detect video shot boundaries with CPU ONNX TransNetV2")
    p_shots.add_argument("video", help="Input video file path")
    p_shots.add_argument("--model", default=None, help="Shot model ID (defaults to video-shot-transnetv2)")
    p_shots.add_argument("--threshold", type=float, default=0.5, help="Hard cut probability threshold (default: 0.5)")
    p_shots.add_argument("--min-shot-frames", type=int, default=6, help="Minimum usable shot frames (default: 6)")
    p_shots.add_argument("--no-black", action="store_true", help="Disable ffmpeg blackdetect segment fusion")
    p_shots.add_argument("--include-predictions", action="store_true", help="Include per-frame prediction arrays")
    p_shots.add_argument("--priority", choices=SUPPORTED_PRIORITIES, default="batch", help="Request scheduling priority")
    p_shots.add_argument("-o", "--output", default=None, help="Write full shot detection JSON to file")
    p_shots.set_defaults(handler=cmd_shots)

    p_seg = sub.add_parser("segment", parents=[common], help="Track & segment video objects with SAM 2.1 (outputs .npz masks)")
    p_seg.add_argument("video", help="Input video file path")
    p_seg.add_argument("--jobs-json", default=None, help="JSON file of segment jobs (supports ACPM schema or legacy sam2_mask.py schema)")
    p_seg.add_argument("--start", type=float, default=None, help="Single-job start time (seconds)")
    p_seg.add_argument("--end", type=float, default=None, help="Single-job end time (seconds)")
    p_seg.add_argument("--at", type=float, default=None, help="Prompt frame timestamp in seconds (defaults to --start)")
    p_seg.add_argument("--box", default=None, help="Normalized prompt box x0,y0,x1,y1")
    p_seg.add_argument("--pos", action="append", default=None, help="Normalized positive point x,y (repeatable)")
    p_seg.add_argument("--neg", action="append", default=None, help="Normalized negative point x,y (repeatable)")
    p_seg.add_argument("--crop", default=None, help="Optional ffmpeg crop w:h:x:y")
    p_seg.add_argument("--fps", type=float, default=None, help="Override video FPS")
    p_seg.add_argument("--mask-scale", type=float, default=0.5, help="Output mask scale relative to cropped frame (default: 0.5)")
    p_seg.add_argument("--no-skip-existing", action="store_true", help="Re-run even if output .npz already exists")
    p_seg.add_argument("--model", default=None, help="Segment model ID (defaults to video-seg-sam2.1-large)")
    p_seg.add_argument("--priority", choices=SUPPORTED_PRIORITIES, default="batch", help="Request scheduling priority")
    p_seg.add_argument("-o", "--output", default=None, help="Output .npz path for single-job mode")
    p_seg.set_defaults(handler=cmd_segment)

    p_rt = sub.add_parser("runtime", help="Inspect, provision, or configure AcpmRuntime execution environments")
    rt_sub = p_rt.add_subparsers(dest="runtime_action", required=True)

    p_rt_list = rt_sub.add_parser("list", parents=[common], help="List all registered runtimes")
    p_rt_list.set_defaults(handler=cmd_runtime)

    p_rt_status = rt_sub.add_parser("status", parents=[common], help="Inspect a runtime by ID (e.g. python-torch)")
    p_rt_status.add_argument("runtime_id", help="Runtime ID (mlx-swift, onnx-cpu, python-torch)")
    p_rt_status.set_defaults(handler=cmd_runtime)

    p_rt_setup = rt_sub.add_parser("setup", parents=[common], help="Provision a managed runtime environment")
    p_rt_setup.add_argument("runtime_id", help="Runtime ID to setup (e.g. python-torch)")
    p_rt_setup.add_argument("--wait", action="store_true", help="Wait for setup installation to finish")
    p_rt_setup.set_defaults(handler=cmd_runtime)

    p_rt_set = rt_sub.add_parser("set-path", parents=[common], help="Bind a custom runtime executable/interpreter path")
    p_rt_set.add_argument("runtime_id", help="Runtime ID")
    p_rt_set.add_argument("path", help="Executable / Python interpreter path")
    p_rt_set.set_defaults(handler=cmd_runtime)

    p_rt_clear = rt_sub.add_parser("clear-path", parents=[common], help="Clear custom executable path override")
    p_rt_clear.add_argument("runtime_id", help="Runtime ID")
    p_rt_clear.set_defaults(handler=cmd_runtime)

    p_asr = sub.add_parser("asr", parents=[common], help="Transcribe audio/video to plain text, SRT subtitles, or JSON")
    p_asr.add_argument("audio", help="Input audio or video file path")
    p_asr.add_argument("--model", default=None, help="ASR model ID (auto-selects warm/MLX model when omitted)")
    p_asr.add_argument("--language", default="auto", help="Language code such as auto, zh, en, ja")
    p_asr.add_argument("--no-vad", action="store_true", help="Disable CPU VAD pre-segmentation")
    p_asr.add_argument("--no-timestamps", action="store_true", help="Skip timestamped segments")
    p_asr.add_argument("--prompt", default=None, help="Optional ASR hotwords / context prompt")
    p_asr.add_argument("--priority", choices=SUPPORTED_PRIORITIES, default="normal", help="Request scheduling priority")
    p_asr.add_argument("--format", choices=["text", "srt", "json"], default="text", help="Output format")
    p_asr.add_argument("-o", "--output", default=None, help="Write transcript/SRT/JSON to file")
    p_asr.set_defaults(handler=cmd_asr)

    p_tts = sub.add_parser("tts", parents=[common], help="Synthesize speech with Qwen3-TTS (supports voice cloning)")
    p_tts.add_argument("text", nargs="?", default=None, help="Text to synthesize (or '-' for stdin)")
    p_tts.add_argument("--text-file", default=None, help="Read synthesis text from UTF-8 file")
    p_tts.add_argument("-o", "--output", default=None, help="Output WAV file path")
    p_tts.add_argument("--model", default=None, help="TTS model ID (auto-selects warm/installed model when omitted)")
    p_tts.add_argument("--voice", default=None, help="Registered voice ID or exact name")
    p_tts.add_argument("--clip-id", default=None, help="Pin a specific clip ID inside the registered voice")
    p_tts.add_argument("--voice-tags", default=None, help="Comma-separated tags to filter reference clip matching")
    p_tts.add_argument("--exclude-clips", default=None, help="Comma-separated clip IDs to exclude (retry rotation)")
    p_tts.add_argument("--exclude-source", default=None, help="Exclude clips from this source identifier")
    p_tts.add_argument("--ref-audio", default=None, help="Ad-hoc reference audio file path for cloning")
    p_tts.add_argument("--ref-text", default=None, help="Transcript matching --ref-audio (enables higher-fidelity ICL)")
    p_tts.add_argument("--auto-ref-text", action="store_true", help="Auto-transcribe --ref-audio via ASR first")
    p_tts.add_argument("--x-vector-only", action="store_true", help="Speaker embedding only (no reference text needed)")
    p_tts.add_argument("--instruct", default=None, help="Style/emotion instruction (VoiceDesign models or speaker tag)")
    p_tts.add_argument("--speed", type=float, default=1.0, help="Speech speed factor (default: 1.0)")
    p_tts.add_argument("--priority", choices=SUPPORTED_PRIORITIES, default="normal", help="Request scheduling priority")
    p_tts.add_argument("--play", action="store_true", help="Play output WAV via afplay on macOS")
    p_tts.set_defaults(handler=cmd_tts)

    p_voice = sub.add_parser("voice", parents=[common], help="Manage reusable cloned voice profiles")
    v_sub = p_voice.add_subparsers(dest="voice_command", required=True)

    p_vl = v_sub.add_parser("list", parents=[common], help="List registered voices")
    p_vl.set_defaults(handler=cmd_voice_list)

    p_vr = v_sub.add_parser("register", parents=[common], help="Register a persistent voice profile (empty or with reference audio)")
    p_vr.add_argument("--name", required=True, help="Display name for the voice")
    p_vr.add_argument("--audio", default=None, help="Optional initial reference audio or video file")
    p_vr.add_argument("--ref-text", default=None, help="Exact transcript of the reference audio")
    p_vr.add_argument("--auto-ref-text", action="store_true", help="Auto-transcribe reference audio via ASR")
    p_vr.add_argument("--trim-silence", action="store_true", help="Trim leading/trailing silence to -45 dBFS")
    p_vr.add_argument("--tags", default=None, help="Comma-separated tags for the initial clip")
    p_vr.add_argument("--style", default=None, help="Optional style tag for the initial clip")
    p_vr.add_argument("--language", default=None, help="Language tag (e.g. zh, en)")
    p_vr.add_argument("--notes", default=None, help="Optional notes")
    p_vr.set_defaults(handler=cmd_voice_register)

    p_vc = v_sub.add_parser("clips", parents=[common], help="List all reference clips inside a voice")
    p_vc.add_argument("voice", help="Voice ID or name")
    p_vc.set_defaults(handler=cmd_voice_clips)

    p_vac = v_sub.add_parser("add-clip", parents=[common], help="Add one or more reference audio clips to a voice")
    p_vac.add_argument("voice", help="Voice ID or name")
    p_vac.add_argument("--audio", nargs="+", required=True, help="One or more audio files")
    p_vac.add_argument("--ref-text", default=None, help="Transcript (applied when adding a single clip)")
    p_vac.add_argument("--auto-ref-text", action="store_true", help="Auto-transcribe missing reference texts via ASR")
    p_vac.add_argument("--trim-silence", action="store_true", help="Trim leading/trailing silence to -45 dBFS")
    p_vac.add_argument("--tags", default=None, help="Comma-separated tags")
    p_vac.add_argument("--style", default=None, help="Style label")
    p_vac.add_argument("--set-default", action="store_true", help="Set first added clip as voice default")
    p_vac.set_defaults(handler=cmd_voice_add_clip)

    p_vi = v_sub.add_parser("import", parents=[common], help="Bulk import clips from an index.json or directory")
    p_vi.add_argument("voice", help="Voice ID or name")
    p_vi.add_argument("--index", default=None, help="Path to acpm_ref_lib index.json")
    p_vi.add_argument("--dir", default=None, help="Directory of WAV/M4A/MP3 files (optional .txt sidecars)")
    p_vi.add_argument("--base-dir", default=None, help="Optional base directory for relative paths in index.json")
    p_vi.add_argument("--tags", default=None, help="Default comma-separated tags for imported clips")
    p_vi.add_argument("--trim-silence", action="store_true", help="Trim silence during import")
    p_vi.add_argument("--auto-ref-text", action="store_true", help="Auto-transcribe clips without transcripts")
    p_vi.add_argument("--update-duplicates", action="store_true", help="Update metadata if duplicate sha256 exists")
    p_vi.set_defaults(handler=cmd_voice_import)

    p_vm = v_sub.add_parser("match", parents=[common], help="Preview top matching reference clips for a target text")
    p_vm.add_argument("voice", help="Voice ID or name")
    p_vm.add_argument("text", help="Target synthesis text")
    p_vm.add_argument("--tags", default=None, help="Optional comma-separated tag filter")
    p_vm.add_argument("--style", default=None, help="Optional style filter")
    p_vm.add_argument("--top-k", type=int, default=5, help="Number of candidates to show (default: 5)")
    p_vm.set_defaults(handler=cmd_voice_match)

    p_vdc = v_sub.add_parser("delete-clip", parents=[common], help="Delete a single clip from a voice")
    p_vdc.add_argument("voice", help="Voice ID or name")
    p_vdc.add_argument("clip_id", help="Clip ID (c_...)")
    p_vdc.set_defaults(handler=cmd_voice_delete_clip)

    p_vd = v_sub.add_parser("delete", parents=[common], help="Delete a registered voice by ID or name")
    p_vd.add_argument("voice", help="Voice ID or name")
    p_vd.set_defaults(handler=cmd_voice_delete)

    p_vs = v_sub.add_parser("sample", parents=[common], help="Download a registered voice's normalized reference WAV")
    p_vs.add_argument("voice", help="Voice ID or name")
    p_vs.add_argument("-o", "--output", required=True, help="Destination WAV path")
    p_vs.set_defaults(handler=cmd_voice_sample)

    p_batch = sub.add_parser("batch", parents=[common], help="Run preemptible multi-line TTS batch dubbing jobs")
    b_sub = p_batch.add_subparsers(dest="batch_command", required=True)

    p_bc = b_sub.add_parser("create", parents=[common], help="Create a batch dubbing job")
    p_bc.add_argument("--output-dir", required=True, help="Directory to write generated WAVs into")
    p_bc.add_argument("--items-json", default=None, help="JSON file of [{id, text, output_file, instruct?}]")
    p_bc.add_argument("--lines-file", default=None, help="Plain text file (one utterance per non-empty line -> 001.wav...)")
    p_bc.add_argument("--model", default=None, help="TTS model ID")
    p_bc.add_argument("--voice", default=None, help="Registered voice ID or name")
    p_bc.add_argument("--ref-audio", default=None, help="Ad-hoc reference audio file path")
    p_bc.add_argument("--ref-text", default=None, help="Transcript for --ref-audio")
    p_bc.add_argument("--auto-ref-text", action="store_true", help="Auto-transcribe --ref-audio via ASR")
    p_bc.add_argument("--x-vector-only", action="store_true", help="Speaker embedding only")
    p_bc.add_argument("--instruct", default=None, help="Optional shared style instruction")
    p_bc.add_argument("--speed", type=float, default=None, help="Optional speech speed")
    p_bc.add_argument("--wait", action="store_true", help="Poll until batch finishes")
    p_bc.add_argument("--poll-sec", type=float, default=1.0, help="Polling interval when --wait is enabled")
    p_bc.set_defaults(handler=cmd_batch_create)

    p_bl = b_sub.add_parser("list", parents=[common], help="List all speech batches")
    p_bl.set_defaults(handler=cmd_batch_list)

    p_bs = b_sub.add_parser("status", parents=[common], help="Get status of a speech batch")
    p_bs.add_argument("batch_id", help="Batch ID")
    p_bs.set_defaults(handler=cmd_batch_status)

    for action in ("pause", "resume", "cancel"):
        p_ba = b_sub.add_parser(action, parents=[common], help=f"{action.title()} a speech batch")
        p_ba.add_argument("batch_id", help="Batch ID")
        p_ba.set_defaults(handler=lambda c, a, act=action: cmd_batch_action(c, a, act))

    return root


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        conn = resolve_connection(args)
        client = AcpmHttpClient(conn)
        args.handler(client, args)
        return 0
    except AcpmCliError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
