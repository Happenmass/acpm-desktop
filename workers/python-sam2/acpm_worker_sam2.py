#!/usr/bin/env python3
"""ACPM Worker for Meta SAM 2.1 Video Object Segmentation & Tracking.

Implements the ACPM Worker Process Protocol:
  - stdout `ACPM_FRAME\\t<json>` lifecycle & metric frames
  - stdin command reader (`shutdown`, `trim_cache`) with EOF self-exit (<500 ms)
  - private HTTP server over UDS (Unix) or loopback TCP (Windows) with X-Worker-Token auth
"""

from __future__ import annotations

import argparse
import base64
import gc
import hmac
import http.server
import io
import json
import math
import os
import resource
import shutil
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


FRAME_PREFIX = "ACPM_FRAME\t"
_STDOUT_LOCK = threading.Lock()


def emit_frame(payload: dict[str, Any]) -> None:
    line = FRAME_PREFIX + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _STDOUT_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def current_memory_vector() -> dict[str, Any]:
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports in KiB.
    if sys.platform == "darwin":
        rss_mb = max(1, int(rss_bytes // (1024 * 1024)))
        return {"unified_mb": rss_mb}
    rss_mb = max(1, int(rss_bytes // 1024))
    return {"system_ram_mb": rss_mb}


def resolve_tool_binary(name: str, env_var: str) -> str:
    env_override = os.environ.get(env_var, "").strip()
    if env_override and Path(env_override).is_file():
        return env_override
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        f"/opt/homebrew/bin/{name}",
        f"/usr/local/bin/{name}",
        f"/usr/bin/{name}",
    ):
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate '{name}' binary (checked {env_var}, PATH, and standard Homebrew paths).")


def seg_frames(start_sec: float, end_sec: float, fps: float) -> tuple[int, int]:
    """Match gore_mask.py / sam2_mask.py frame boundary convention: f0 <= f < f1."""
    f0 = math.ceil(start_sec * fps - 0.01)
    f1 = math.ceil(end_sec * fps - 0.01)
    return max(0, f0), max(0, f1)


def compute_mask_dimensions(crop_w: int, crop_h: int, mask_scale: float) -> tuple[int, int]:
    if abs(mask_scale - 0.5) < 1e-6:
        w = max(2, (crop_w // 4) * 2)
        h = max(2, (crop_h // 4) * 2)
        return w, h
    w = max(2, (int(round(crop_w * mask_scale)) // 2) * 2)
    h = max(2, (int(round(crop_h * mask_scale)) // 2) * 2)
    return w, h


def parse_crop(crop: str) -> tuple[int, int, int, int]:
    parts = [int(v) for v in crop.split(":")]
    if len(parts) != 4 or parts[0] <= 0 or parts[1] <= 0 or parts[2] < 0 or parts[3] < 0:
        raise ValueError(f"Invalid crop format '{crop}', expected 'w:h:x:y'.")
    return parts[0], parts[1], parts[2], parts[3]


def probe_video_metadata(ffprobe_bin: str, video_path: str) -> tuple[int, int, float]:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise ValueError(f"No video stream found in '{video_path}'.")
    st = streams[0]
    width = int(st["width"])
    height = int(st["height"])
    fps_raw = st.get("r_frame_rate") or st.get("avg_frame_rate") or "30/1"
    if "/" in str(fps_raw):
        num_s, den_s = str(fps_raw).split("/", 1)
        num, den = float(num_s), float(den_s)
        fps = num / den if den > 0 else 30.0
    else:
        fps = float(fps_raw)
    if fps <= 0:
        fps = 30.0
    return width, height, fps


def _encode_npy_header(descr: str, shape: tuple[int, ...]) -> bytes:
    header_dict = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}"
    # Pad header to 64-byte alignment (including 10-byte magic+version+len prefix and trailing '\n')
    raw = header_dict.encode("latin1")
    pad_len = (64 - ((10 + len(raw) + 1) % 64)) % 64
    header = raw + b" " * pad_len + b"\n"
    import struct

    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header


def _encode_npz_bytes(masks: Any, f0: int) -> bytes:
    if isinstance(masks, tuple):
        # Pure-stdlib fallback tuple: (n, h, w, flat_bool_bytes)
        import struct
        import zipfile

        n, h, w, flat_bytes = masks
        masks_npy = _encode_npy_header("|b1", (n, h, w)) + flat_bytes
        f0_npy = _encode_npy_header("<i8", ()) + struct.pack("<q", f0)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("masks.npy", masks_npy)
            zf.writestr("f0.npy", f0_npy)
        return buf.getvalue()

    import numpy as np

    buf = io.BytesIO()
    np.savez_compressed(buf, masks=masks.astype(bool), f0=np.int64(f0))
    return buf.getvalue()


def _read_npz_stats_stdlib(path: Path) -> tuple[int, float, float, int]:
    import ast
    import zipfile

    with zipfile.ZipFile(path, "r") as zf:
        raw = zf.read("masks.npy")
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("Invalid masks.npy header")
    major = raw[6]
    if major == 1:
        hlen = int.from_bytes(raw[8:10], "little")
        off = 10 + hlen
        hdr_bytes = raw[10:off]
    else:
        hlen = int.from_bytes(raw[8:12], "little")
        off = 12 + hlen
        hdr_bytes = raw[12:off]
    hdr = ast.literal_eval(hdr_bytes.decode("latin1").strip())
    n, h, w = hdr["shape"]
    data = raw[off:]
    frame_size = h * w
    covers = []
    for i in range(n):
        frame_bytes = data[i * frame_size : (i + 1) * frame_size]
        ones = sum(1 for b in frame_bytes if b)
        covers.append(ones / frame_size if frame_size else 0.0)
    cover_mean = sum(covers) / len(covers) if covers else 0.0
    cover_min = min(covers) if covers else 0.0
    empty_frames = sum(1 for c in covers if c < 0.0005)
    return int(n), cover_mean, cover_min, empty_frames


def _write_bytes_atomic(out_path: Path, payload: bytes) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class Sam2InferenceEngine:
    def __init__(self, model_dir: str, mock: bool = False) -> None:
        self.model_dir = model_dir
        self.mock = mock
        self.device = "mock" if mock else "cpu"
        self.model = None
        self.processor = None
        self._torch = None
        self._np = None
        self.infer_lock = threading.Lock()

    def load(self) -> float:
        t0 = time.perf_counter()
        if self.mock:
            try:
                import numpy as np  # type: ignore

                self._np = np
            except ImportError:
                self._np = None
            self.device = "mock"
            return (time.perf_counter() - t0) * 1000.0

        import numpy as np
        import torch
        from transformers import AttentionInterface, Sam2VideoModel, Sam2VideoProcessor
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession

        self._np = np
        self._torch = torch

        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        self.device = device

        if device == "mps":
            # Torch 2.9 MPS no_grad SDPA requires contiguous tensors.
            def sdpa_contiguous(module, query, key, value, attention_mask, **kwargs):
                return sdpa_attention_forward(
                    module,
                    query.contiguous(),
                    key.contiguous(),
                    value.contiguous(),
                    attention_mask,
                    **kwargs,
                )

            # Avoid async CPU->MPS source tensor free before copy completes.
            def add_point_inputs(self_sess, obj_idx, frame_idx, inputs):
                self_sess.point_inputs_per_obj[obj_idx][frame_idx] = {
                    k: v.to(self_sess.inference_device) if torch.is_tensor(v) else v
                    for k, v in inputs.items()
                }

            try:
                AttentionInterface.register("sdpa_contiguous", sdpa_contiguous)
            except Exception:
                pass
            Sam2VideoInferenceSession.add_point_inputs = add_point_inputs
            attn_impl = "sdpa_contiguous"
        else:
            attn_impl = "sdpa"

        self.model = Sam2VideoModel.from_pretrained(
            self.model_dir,
            attn_implementation=attn_impl,
            local_files_only=True,
        ).to(device, dtype=torch.float32)
        self.model.eval()
        self.processor = Sam2VideoProcessor.from_pretrained(self.model_dir, local_files_only=True)
        return (time.perf_counter() - t0) * 1000.0

    def trim_cache(self) -> None:
        gc.collect()
        if self._torch is not None:
            if self.device == "mps" and hasattr(self._torch, "mps"):
                try:
                    self._torch.mps.empty_cache()
                except Exception:
                    pass
            elif self.device == "cuda" and self._torch.cuda.is_available():
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass

    def run_jobs(self, payload: dict[str, Any], model_id: str) -> tuple[int, dict[str, Any]]:
        t_start = time.perf_counter()
        file_path = str(payload.get("file_path") or "").strip()
        if not file_path or not Path(file_path).is_file():
            return 400, {"error": f"Video file '{file_path}' does not exist or is unreadable."}

        jobs = payload.get("jobs")
        if not isinstance(jobs, list) or not jobs:
            return 400, {"error": "'jobs' must be a non-empty list."}

        crop_str = payload.get("crop")
        fps_opt = payload.get("fps")
        mask_scale = float(payload.get("mask_scale", 0.5))
        if mask_scale <= 0.0 or mask_scale > 2.0:
            return 400, {"error": f"Invalid mask_scale {mask_scale}, expected (0, 2.0]."}

        if self.mock:
            fps = float(fps_opt) if fps_opt is not None else 30.0
            if crop_str:
                cw, ch, _, _ = parse_crop(str(crop_str))
            else:
                cw, ch = 1920, 1080
        else:
            ffprobe_bin = resolve_tool_binary("ffprobe", "ACPM_FFPROBE_BIN")
            ffmpeg_bin = resolve_tool_binary("ffmpeg", "ACPM_FFMPEG_BIN")
            vid_w, vid_h, probed_fps = probe_video_metadata(ffprobe_bin, file_path)
            fps = float(fps_opt) if fps_opt is not None else probed_fps
            if crop_str:
                cw, ch, _, _ = parse_crop(str(crop_str))
            else:
                cw, ch = vid_w, vid_h

        w, h = compute_mask_dimensions(cw, ch, mask_scale)
        results: list[dict[str, Any]] = []
        np = self._np

        with self.infer_lock:
            for idx, job in enumerate(jobs):
                jt0 = time.perf_counter()
                job_id = job.get("id")
                start_sec = float(job["start_sec"])
                end_sec = float(job["end_sec"])
                if end_sec <= start_sec:
                    return 400, {"error": f"Job {idx}: end_sec ({end_sec}) must be greater than start_sec ({start_sec})."}

                box = job.get("box")
                pos_pts = job.get("positive_points") or []
                neg_pts = job.get("negative_points") or []
                if box is None and not pos_pts:
                    return 400, {"error": f"Job {idx}: at least one of 'box' or 'positive_points' is required."}
                if box is not None and len(box) != 4:
                    return 400, {"error": f"Job {idx}: 'box' must have 4 normalized coordinates [x0, y0, x1, y1]."}

                f0, f1 = seg_frames(start_sec, end_sec, fps)
                n = f1 - f0
                if n <= 0:
                    return 400, {"error": f"Job {idx}: frame range [{start_sec}, {end_sec}) at {fps} fps yielded 0 frames."}

                prompt_sec = job.get("prompt_sec")
                anchor_sec = float(prompt_sec) if prompt_sec is not None else start_sec
                k = min(max(round(anchor_sec * fps) - f0, 0), n - 1)

                out_path_raw = job.get("output_path")
                out_path = Path(out_path_raw) if out_path_raw else None
                skip_existing = bool(job.get("skip_existing", True))
                want_b64 = bool(job.get("return_npz_base64", False)) or out_path is None

                if out_path is not None and skip_existing and out_path.is_file():
                    if np is not None:
                        with np.load(out_path) as existing:
                            ex_masks = existing["masks"]
                        ex_cover = ex_masks.mean((1, 2))
                        ex_n = int(ex_masks.shape[0])
                        ex_mean = float(ex_cover.mean())
                        ex_min = float(ex_cover.min())
                        ex_empty = int((ex_cover < 0.0005).sum())
                    else:
                        ex_n, ex_mean, ex_min, ex_empty = _read_npz_stats_stdlib(out_path)
                    npz_b64 = (
                        base64.b64encode(out_path.read_bytes()).decode("ascii")
                        if want_b64
                        else None
                    )
                    results.append(
                        {
                            "id": job_id,
                            "start_sec": start_sec,
                            "end_sec": end_sec,
                            "start_frame": f0,
                            "frame_count": ex_n,
                            "prompt_frame_offset": k,
                            "output_path": str(out_path),
                            "skipped": True,
                            "cover_mean": round(ex_mean, 4),
                            "cover_min": round(ex_min, 4),
                            "empty_frames": ex_empty,
                            "decode_ms": round((time.perf_counter() - jt0) * 1000.0, 2),
                            **({"npz_base64": npz_b64} if npz_b64 is not None else {}),
                        }
                    )
                    continue

                if self.mock:
                    if np is not None:
                        masks = np.zeros((n, h, w), dtype=bool)
                        if box is not None:
                            x0 = max(0, min(w - 1, int(round(float(box[0]) * w))))
                            y0 = max(0, min(h - 1, int(round(float(box[1]) * h))))
                            x1 = max(x0 + 1, min(w, int(round(float(box[2]) * w))))
                            y1 = max(y0 + 1, min(h, int(round(float(box[3]) * h))))
                            masks[:, y0:y1, x0:x1] = True
                        else:
                            px, py = pos_pts[0]
                            cx = max(0, min(w - 1, int(round(float(px) * w))))
                            cy = max(0, min(h - 1, int(round(float(py) * h))))
                            masks[:, max(0, cy - 8) : min(h, cy + 8), max(0, cx - 8) : min(w, cx + 8)] = True
                        cover = masks.mean((1, 2))
                        cover_mean = float(cover.mean())
                        cover_min = float(cover.min())
                        empty_frames = int((cover < 0.0005).sum())
                        npz_bytes = _encode_npz_bytes(masks, f0)
                        del masks
                    else:
                        row = bytearray(w)
                        if box is not None:
                            x0 = max(0, min(w - 1, int(round(float(box[0]) * w))))
                            y0 = max(0, min(h - 1, int(round(float(box[1]) * h))))
                            x1 = max(x0 + 1, min(w, int(round(float(box[2]) * w))))
                            y1 = max(y0 + 1, min(h, int(round(float(box[3]) * h))))
                        else:
                            px, py = pos_pts[0]
                            cx = max(0, min(w - 1, int(round(float(px) * w))))
                            cy = max(0, min(h - 1, int(round(float(py) * h))))
                            x0, x1 = max(0, cx - 8), min(w, cx + 8)
                            y0, y1 = max(0, cy - 8), min(h, cy + 8)
                        for x in range(x0, x1):
                            row[x] = 1
                        frame_buf = bytearray(h * w)
                        for y in range(y0, y1):
                            frame_buf[y * w : (y + 1) * w] = row
                        flat = bytes(frame_buf) * n
                        c_val = ((x1 - x0) * (y1 - y0)) / (w * h)
                        cover_mean = c_val
                        cover_min = c_val
                        empty_frames = n if c_val < 0.0005 else 0
                        npz_bytes = _encode_npz_bytes((n, h, w, flat), f0)
                else:
                    vf_parts = []
                    if crop_str:
                        vf_parts.append(f"crop={crop_str}")
                    vf_parts.append(f"scale={w}:{h}")
                    vf = ",".join(vf_parts)
                    ss_sec = max(0.0, (f0 - 0.4) / fps)
                    ff_cmd = [
                        ffmpeg_bin,
                        "-v",
                        "error",
                        "-ss",
                        f"{ss_sec:.5f}",
                        "-i",
                        file_path,
                        "-frames:v",
                        str(n),
                        "-vf",
                        vf,
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-",
                    ]
                    raw = subprocess.run(ff_cmd, capture_output=True, check=True).stdout
                    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
                    if len(frames) != n:
                        return 422, {
                            "error": f"Job {idx} ({start_sec}-{end_sec}s): ffmpeg extracted {len(frames)} frames, expected {n}."
                        }

                    torch = self._torch
                    sess = self.processor.init_video_session(
                        video=list(frames),
                        inference_device=self.device,
                        dtype=torch.float32,
                    )
                    input_kwargs: dict[str, Any] = {
                        "inference_session": sess,
                        "frame_idx": k,
                        "obj_ids": 1,
                    }
                    if box is not None:
                        x0, y0, x1, y1 = [float(v) for v in box]
                        input_kwargs["input_boxes"] = [[[x0 * w, y0 * h, x1 * w, y1 * h]]]
                    pts = [[float(px) * w, float(py) * h] for px, py in list(pos_pts) + list(neg_pts)]
                    labels = [1] * len(pos_pts) + [0] * len(neg_pts)
                    if pts:
                        input_kwargs["input_points"] = [[pts]]
                        input_kwargs["input_labels"] = [[labels]]

                    self.processor.add_inputs_to_inference_session(**input_kwargs)
                    masks = np.zeros((n, h, w), dtype=bool)
                    with torch.no_grad():
                        self.model(inference_session=sess, frame_idx=k)
                        for rev in ([False, True] if k > 0 else [False]):
                            for out_obj in self.model.propagate_in_video_iterator(
                                sess, start_frame_idx=k, reverse=rev
                            ):
                                post = self.processor.post_process_masks(
                                    [out_obj.pred_masks],
                                    original_sizes=[[h, w]],
                                    binarize=True,
                                )
                                masks[out_obj.frame_idx] = post[0][0, 0].cpu().numpy()
                    del sess
                    del frames
                    cover = masks.mean((1, 2))
                    cover_mean = float(cover.mean())
                    cover_min = float(cover.min())
                    empty_frames = int((cover < 0.0005).sum())
                    npz_bytes = _encode_npz_bytes(masks, f0)
                    del masks

                if out_path is not None:
                    _write_bytes_atomic(out_path, npz_bytes)

                npz_b64 = base64.b64encode(npz_bytes).decode("ascii") if want_b64 else None
                results.append(
                    {
                        "id": job_id,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "start_frame": f0,
                        "frame_count": n,
                        "prompt_frame_offset": k,
                        "output_path": str(out_path) if out_path is not None else None,
                        "skipped": False,
                        "cover_mean": round(cover_mean, 4),
                        "cover_min": round(cover_min, 4),
                        "empty_frames": empty_frames,
                        "decode_ms": round((time.perf_counter() - jt0) * 1000.0, 2),
                        **({"npz_base64": npz_b64} if npz_b64 is not None else {}),
                    }
                )

            if not self.mock:
                self.trim_cache()

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        emit_frame(
            {
                "type": "metric",
                "memory": current_memory_vector(),
                "kv_cache_entries": 0,
                "voice_cache_entries": 0,
            }
        )
        return 200, {
            "model": model_id,
            "device": self.device,
            "fps": fps,
            "mask_width": w,
            "mask_height": h,
            "jobs": results,
            "x_acpm_timing": {"decode_ms": total_ms},
        }


class WorkerContext:
    def __init__(self, args: argparse.Namespace, token: str, engine: Sam2InferenceEngine) -> None:
        self.args = args
        self.token = token
        self.engine = engine
        self.state = "WARM"
        self.shutdown_event = threading.Event()
        self.server: socketserver.BaseServer | None = None


def make_handler(ctx: WorkerContext):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            provided = self.headers.get("X-Worker-Token", "")
            if not ctx.token or not hmac.compare_digest(provided, ctx.token):
                self._send_json(401, {"error": "unauthorized worker token"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "state": ctx.state,
                        "mode": ctx.args.mode,
                        "model_id": ctx.args.model_id,
                        "device": ctx.engine.device,
                    },
                )
                return
            self._send_json(404, {"error": f"unknown GET path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/cache/clear":
                ctx.engine.trim_cache()
                self._send_json(200, {"cleared": True})
                return
            if self.path == "/shutdown":
                self._send_json(200, {"shutting_down": True})
                ctx.shutdown_event.set()
                if ctx.server is not None:
                    threading.Thread(target=ctx.server.shutdown, daemon=True).start()
                return
            if self.path == "/infer/segment/video":
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"error": f"invalid JSON payload: {exc}"})
                    return
                ctx.state = "RUNNING"
                try:
                    status, resp = ctx.engine.run_jobs(payload, ctx.args.model_id)
                except subprocess.CalledProcessError as exc:
                    stderr_txt = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
                    self._send_json(500, {"error": f"ffmpeg/ffprobe failed: {stderr_txt or exc}"})
                    return
                except Exception as exc:
                    self._send_json(500, {"error": f"SAM 2.1 inference error: {exc}"})
                    return
                finally:
                    ctx.state = "WARM"
                self._send_json(status, resp)
                return
            self._send_json(404, {"error": f"unknown POST path {self.path}"})

    return Handler


def start_stdin_watcher(ctx: WorkerContext) -> None:
    def _watch() -> None:
        try:
            while True:
                line = sys.stdin.readline()
                if not line:
                    # Parent process closed stdin or crashed: enforce <500ms orphan suicide invariant.
                    os._exit(0)
                text = line.strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except Exception:
                    continue
                cmd = msg.get("cmd")
                if cmd == "shutdown":
                    ctx.shutdown_event.set()
                    if ctx.server is not None:
                        try:
                            ctx.server.shutdown()
                        except Exception:
                            pass
                    return
                if cmd == "trim_cache":
                    ctx.engine.trim_cache()
                    emit_frame(
                        {
                            "type": "metric",
                            "memory": current_memory_vector(),
                            "kv_cache_entries": 0,
                            "voice_cache_entries": 0,
                        }
                    )
        except Exception:
            os._exit(0)

    t = threading.Thread(target=_watch, name="acpm-stdin-watcher", daemon=True)
    t.start()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ACPM SAM 2.1 video segmentation worker")
    p.add_argument("--mode", default="segment")
    p.add_argument("--model-id", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--ipc-path", required=True)
    p.add_argument("--auth-token-env", default="ACPM_WORKER_TOKEN")
    p.add_argument("--memory-limit-mb", type=int, default=4096)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--mock-inference", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = os.environ.get(args.auth_token_env, "")
    if not token:
        emit_frame(
            {
                "type": "error",
                "stage": "WORKER_START",
                "detail": "MISSING_WORKER_TOKEN",
                "fatal": True,
            }
        )
        return 1

    emit_frame(
        {
            "type": "state",
            "state": "STARTING",
            "ts_ms": int(time.time() * 1000),
        }
    )

    engine = Sam2InferenceEngine(args.model_dir, mock=args.mock_inference)
    ctx = WorkerContext(args, token, engine)
    start_stdin_watcher(ctx)

    emit_frame(
        {
            "type": "state",
            "state": "LOADING",
            "ts_ms": int(time.time() * 1000),
        }
    )

    try:
        load_ms = engine.load()
    except Exception as exc:
        emit_frame(
            {
                "type": "error",
                "stage": "MODEL_LOAD",
                "detail": f"SAM2_LOAD_FAILED: {exc}",
                "fatal": True,
            }
        )
        return 1

    handler_cls = make_handler(ctx)
    ipc_endpoint: str | None = None
    if ":" in args.ipc_path and not args.ipc_path.startswith("/"):
        host, port_s = args.ipc_path.rsplit(":", 1)
        port = int(port_s)
        server = http.server.ThreadingHTTPServer((host, port), handler_cls)
        bound_host, bound_port = server.server_address[:2]
        ipc_endpoint = f"{bound_host}:{bound_port}"
    else:
        sock_path = Path(args.ipc_path)
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        if sock_path.exists():
            sock_path.unlink()

        class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        server = ThreadingUnixHTTPServer(str(sock_path), handler_cls)
        try:
            os.chmod(sock_path, 0o600)
        except OSError:
            pass

    ctx.server = server
    emit_frame(
        {
            "type": "state",
            "state": "WARM",
            "ts_ms": int(time.time() * 1000),
            "model_load_ms": round(load_ms, 2),
            "memory": current_memory_vector(),
            **({"ipc_endpoint": ipc_endpoint} if ipc_endpoint is not None else {}),
        }
    )

    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        if not args.ipc_path.startswith(":") and ":" not in args.ipc_path:
            try:
                Path(args.ipc_path).unlink(missing_ok=True)
            except OSError:
                pass
        emit_frame(
            {
                "type": "state",
                "state": "STOPPED",
                "ts_ms": int(time.time() * 1000),
            }
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
