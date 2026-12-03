from __future__ import annotations

import base64
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

WORKER_DIR = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = WORKER_DIR / "acpm_worker_sam2.py"
sys.path.insert(0, str(WORKER_DIR))

import acpm_worker_sam2 as worker  # noqa: E402


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, sock_path: str, timeout: float = 10.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._sock_path = sock_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._sock_path)
        self.sock = sock


class Sam2WorkerUnitTests(unittest.TestCase):
    def test_frame_and_mask_dimension_math_matches_legacy(self) -> None:
        # Matches gore_mask.seg_frames and sam2_mask.py dimension formula
        f0, f1 = worker.seg_frames(1.0, 2.5, 24.0)
        self.assertEqual((f0, f1), (24, 60))
        self.assertEqual(worker.compute_mask_dimensions(1920, 1080, 0.5), (960, 540))
        self.assertEqual(worker.compute_mask_dimensions(1442, 1082, 0.5), (720, 540))
        self.assertEqual(worker.compute_mask_dimensions(1920, 1080, 0.25), (480, 270))

    def test_mock_worker_uds_lifecycle_auth_infer_and_eof_suicide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video_path = tmp_path / "dummy.mp4"
            video_path.write_bytes(b"mock-video")
            sock_path = tmp_path / "worker.sock"
            out_npz = tmp_path / "mask_out.npz"
            model_dir = tmp_path / "model"
            model_dir.mkdir()

            env = os.environ.copy()
            env["ACPM_WORKER_TOKEN"] = "secret-token-123"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(WORKER_SCRIPT),
                    "--mode",
                    "segment",
                    "--model-id",
                    "video-seg-sam2.1-large",
                    "--model-dir",
                    str(model_dir),
                    "--ipc-path",
                    str(sock_path),
                    "--auth-token-env",
                    "ACPM_WORKER_TOKEN",
                    "--mock-inference",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                states: list[str] = []
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    self.assertTrue(line.startswith("ACPM_FRAME\t"), f"unexpected line: {line!r}")
                    frame = json.loads(line[len("ACPM_FRAME\t") :])
                    if frame.get("type") == "state":
                        states.append(frame["state"])
                        if frame["state"] == "WARM":
                            break
                self.assertEqual(states, ["STARTING", "LOADING", "WARM"])

                # Wrong token -> 401
                conn = _UnixHTTPConnection(str(sock_path))
                conn.request("GET", "/health", headers={"X-Worker-Token": "wrong"})
                r_bad = conn.getresponse()
                r_bad.read()
                conn.close()
                self.assertEqual(r_bad.status, 401)

                # Valid token -> /health
                conn = _UnixHTTPConnection(str(sock_path))
                conn.request("GET", "/health", headers={"X-Worker-Token": "secret-token-123"})
                r_ok = conn.getresponse()
                health = json.loads(r_ok.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r_ok.status, 200)
                self.assertEqual(health["state"], "WARM")
                self.assertEqual(health["device"], "mock")

                # Inference request writes .npz and returns base64 when requested
                req_body = json.dumps(
                    {
                        "file_path": str(video_path),
                        "fps": 25.0,
                        "crop": "1000:600:0:0",
                        "mask_scale": 0.5,
                        "jobs": [
                            {
                                "id": "seg_1",
                                "start_sec": 0.0,
                                "end_sec": 0.4,
                                "box": [0.2, 0.2, 0.6, 0.6],
                                "output_path": str(out_npz),
                                "return_npz_base64": True,
                            }
                        ],
                    }
                ).encode("utf-8")
                conn = _UnixHTTPConnection(str(sock_path))
                conn.request(
                    "POST",
                    "/infer/segment/video",
                    body=req_body,
                    headers={
                        "Content-Type": "application/json",
                        "Content-Length": str(len(req_body)),
                        "X-Worker-Token": "secret-token-123",
                    },
                )
                r_inf = conn.getresponse()
                inf_json = json.loads(r_inf.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r_inf.status, 200)
                self.assertEqual(inf_json["mask_width"], 500)
                self.assertEqual(inf_json["mask_height"], 300)
                job_res = inf_json["jobs"][0]
                self.assertEqual(job_res["frame_count"], 10)
                self.assertFalse(job_res["skipped"])
                self.assertGreater(job_res["cover_mean"], 0.1)
                self.assertTrue(out_npz.is_file())

                import ast
                import struct
                import zipfile

                def read_npz_shapes(raw_bytes: bytes) -> tuple[tuple[int, ...], int]:
                    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
                        m_raw = zf.read("masks.npy")
                        f0_raw = zf.read("f0.npy")
                    m_hlen = int.from_bytes(m_raw[8:10], "little")
                    m_hdr = ast.literal_eval(m_raw[10 : 10 + m_hlen].decode("latin1").strip())
                    f_hlen = int.from_bytes(f0_raw[8:10], "little")
                    f0_val = struct.unpack("<q", f0_raw[10 + f_hlen : 10 + f_hlen + 8])[0]
                    return tuple(m_hdr["shape"]), int(f0_val)

                shape1, f0_1 = read_npz_shapes(out_npz.read_bytes())
                self.assertEqual(shape1, (10, 300, 500))
                self.assertEqual(f0_1, 0)
                decoded_bytes = base64.b64decode(job_res["npz_base64"])
                shape2, f0_2 = read_npz_shapes(decoded_bytes)
                self.assertEqual(shape2, (10, 300, 500))
                self.assertEqual(f0_2, 0)

                # Second call with skip_existing=True skips re-inference
                conn = _UnixHTTPConnection(str(sock_path))
                conn.request(
                    "POST",
                    "/infer/segment/video",
                    body=req_body,
                    headers={
                        "Content-Type": "application/json",
                        "Content-Length": str(len(req_body)),
                        "X-Worker-Token": "secret-token-123",
                    },
                )
                r_skip = conn.getresponse()
                skip_json = json.loads(r_skip.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r_skip.status, 200)
                self.assertTrue(skip_json["jobs"][0]["skipped"])

                # Closing stdin triggers EOF exit within 1s
                assert proc.stdin is not None
                proc.stdin.close()
                rc = proc.wait(timeout=2.0)
                self.assertEqual(rc, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
