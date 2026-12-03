import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acpm_client import AcpmClient, AcpmError, discover_runtime


class FakeResponse:
    def __init__(self, body: bytes, content_type: str = "application/json") -> None:
        self._body = body
        self.headers = Message()
        self.headers["Content-Type"] = content_type

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeOpener:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append((req, timeout))
        return self.handler(req)


class AcpmClientTests(unittest.TestCase):
    def test_discover_runtime_validates_live_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime_path = Path(tmp) / "runtime.json"
            runtime_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "pid": os.getpid(),
                        "started_at": "2026-11-23T12:40:00Z",
                        "http_base_url": "http://127.0.0.1:18790/",
                        "native_ipc_path": "/tmp/daemon.sock",
                        "token": "tok_123",
                        "platform": "darwin-arm64",
                        "capabilities": ["llm", "asr", "tts"],
                        "mdns_hostname": "acpm.local",
                        "mdns_base_url": "http://acpm.local:18790/",
                    }
                ),
                encoding="utf-8",
            )
            info = discover_runtime(tmp)
            self.assertEqual(info.http_base_url, "http://127.0.0.1:18790")
            self.assertEqual(info.token, "tok_123")
            self.assertEqual(info.mdns_hostname, "acpm.local")
            self.assertEqual(info.mdns_base_url, "http://acpm.local:18790")

            mdns_client = AcpmClient.from_mdns("tok_123", host="acpm.local.", port=18790)
            self.assertEqual(mdns_client.base_url, "http://acpm.local:18790")

    def test_speech_voice_cloning_and_headers(self) -> None:
        def handler(req):
            return FakeResponse(
                json.dumps(
                    {
                        "output_path": "/tmp/out.wav",
                        "bytes": 240044,
                        "sample_rate": 24000,
                        "duration_ms": 5000,
                        "voice_cache_hit": True,
                    }
                ).encode("utf-8")
            )

        opener = FakeOpener(handler)
        client = AcpmClient("http://127.0.0.1:18790", "secret", caller="video-agent", opener=opener)
        res = client.speech(
            "第一句配音",
            reference_audio="/tmp/ref.wav",
            reference_text="参考台词",
            output_path="/tmp/out.wav",
            priority="batch",
        )
        self.assertIsInstance(res, dict)
        self.assertTrue(res["voice_cache_hit"])

        req, _ = opener.requests[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer secret")
        self.assertEqual(req.get_header("X-ai-priority"), "batch")
        self.assertEqual(req.get_header("X-ai-caller"), "video-agent")
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["reference_audio"], "/tmp/ref.wav")
        self.assertEqual(body["reference_text"], "参考台词")
        self.assertEqual(body["output_path"], "/tmp/out.wav")

    def test_structured_error_decoding(self) -> None:
        def handler(req):
            err_body = json.dumps(
                {
                    "error": {
                        "code": "INSUFFICIENT_MEMORY",
                        "message": "Budget exceeded",
                        "request_id": "req-42",
                        "stage": "SCHEDULER_QUEUE",
                        "detail": "UNIFIED_MEMORY_FULL",
                        "native_code": None,
                        "elapsed_ms": 11,
                        "retryable": True,
                    }
                }
            ).encode("utf-8")
            raise urllib.error.HTTPError(
                req.full_url, 507, "Insufficient Storage", Message(), io.BytesIO(err_body)
            )

        client = AcpmClient("http://127.0.0.1:18790", "secret", opener=FakeOpener(handler))
        with self.assertRaises(AcpmError) as ctx:
            client.chat_completions([{"role": "user", "content": "测试"}], prompt_cache_key="k1")

        self.assertEqual(ctx.exception.code, "INSUFFICIENT_MEMORY")
        self.assertEqual(ctx.exception.stage, "SCHEDULER_QUEUE")
        self.assertEqual(ctx.exception.request_id, "req-42")
        self.assertTrue(ctx.exception.retryable)

    def test_vad_voice_library_and_speech_batch_apis(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        def handler(req):
            path = req.full_url.removeprefix("http://127.0.0.1:18790")
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            calls.append((req.get_method(), path, body))
            if path == "/v1/audio/vad":
                return FakeResponse(
                    json.dumps(
                        {"segments": [{"start_ms": 100, "end_ms": 1400}], "duration_ms": 1500}
                    ).encode("utf-8")
                )
            if req.get_method() == "POST" and path == "/v1/audio/voices":
                return FakeResponse(
                    json.dumps(
                        {
                            "voice_id": "v_abc",
                            "name": "Alice",
                            "reference_text": "hello",
                            "language": "en",
                            "notes": "bright",
                            "duration_ms": 1200,
                            "sha256": "deadbeef",
                            "created_at": "2026-11-23T12:00:00Z",
                        }
                    ).encode("utf-8")
                )
            if path == "/v1/audio/voices":
                return FakeResponse(
                    json.dumps({"voices": [{"voice_id": "v_abc", "name": "Alice"}]}).encode(
                        "utf-8"
                    )
                )
            if path == "/v1/audio/voices/v_abc/sample":
                return FakeResponse(b"RIFF....WAVEfmt ", content_type="audio/wav")
            if path == "/v1/audio/voices/v_abc" and req.get_method() == "GET":
                return FakeResponse(
                    json.dumps({"voice_id": "v_abc", "name": "Alice"}).encode("utf-8")
                )
            if path == "/v1/audio/voices/v_abc" and req.get_method() == "DELETE":
                return FakeResponse(b"")
            if req.get_method() == "POST" and path == "/v1/audio/speech/batches":
                return FakeResponse(
                    json.dumps(
                        {"batch_id": "sb_1", "status": "queued", "total": 2, "completed": 0}
                    ).encode("utf-8")
                )
            if path == "/v1/audio/speech/batches":
                return FakeResponse(
                    json.dumps({"batches": [{"batch_id": "sb_1", "status": "running"}]}).encode(
                        "utf-8"
                    )
                )
            return FakeResponse(
                json.dumps({"batch_id": "sb_1", "status": "paused"}).encode("utf-8")
            )

        opener = FakeOpener(handler)
        client = AcpmClient("http://127.0.0.1:18790", "secret", caller="ime", opener=opener)

        vad = client.vad("/tmp/a.wav", min_speech_ms=250, min_silence_ms=500)
        self.assertEqual(vad["segments"], [{"start_ms": 100, "end_ms": 1400}])

        voice = client.register_voice(
            "Alice", "/tmp/ref.wav", reference_text="hello", language="en", notes="bright"
        )
        self.assertEqual(voice["voice_id"], "v_abc")
        self.assertEqual(len(client.list_voices()), 1)
        self.assertEqual(client.get_voice("v_abc")["name"], "Alice")
        self.assertTrue(client.download_voice_sample("v_abc").startswith(b"RIFF"))
        client.delete_voice("v_abc")

        batch = client.create_speech_batch(
            "/tmp/out",
            [
                {"id": "1", "text": "one", "output_file": "1.wav"},
                {"id": "2", "text": "two", "output_file": "2.wav"},
            ],
            voice="v_abc",
        )
        self.assertEqual(batch["batch_id"], "sb_1")
        self.assertEqual(len(client.list_speech_batches()), 1)
        self.assertEqual(client.get_speech_batch("sb_1")["status"], "paused")
        self.assertEqual(client.pause_speech_batch("sb_1")["status"], "paused")
        self.assertEqual(client.resume_speech_batch("sb_1")["status"], "paused")
        self.assertEqual(client.cancel_speech_batch("sb_1")["status"], "paused")

        self.assertEqual(calls[0][0:2], ("POST", "/v1/audio/vad"))
        self.assertEqual(calls[1][2]["notes"], "bright")
        self.assertEqual(calls[-1][0:2], ("POST", "/v1/audio/speech/batches/sb_1/cancel"))

    def test_system_config_and_model_download_apis(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        def handler(req):
            path = req.full_url.removeprefix("http://127.0.0.1:18790")
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            calls.append((req.get_method(), path, body))
            if path == "/v1/system/config":
                return FakeResponse(json.dumps({"budget_tier": "eco"}).encode("utf-8"))
            if path == "/v1/models/yanmo-correct-4b-cot/config":
                return FakeResponse(
                    json.dumps({"id": "yanmo-correct-4b-cot", "pin_policy": "pinned"}).encode(
                        "utf-8"
                    )
                )
            if path == "/v1/models/downloads":
                return FakeResponse(
                    json.dumps({"downloads": [{"model_id": "qwen3-asr-0.6b", "status": "completed"}]}).encode(
                        "utf-8"
                    )
                )
            if path.startswith("/v1/models/qwen3-asr-0.6b/download"):
                return FakeResponse(
                    json.dumps({"model_id": "qwen3-asr-0.6b", "status": "queued"}).encode("utf-8")
                )
            return FakeResponse(b"")

        client = AcpmClient("http://127.0.0.1:18790", "secret", opener=FakeOpener(handler))
        self.assertEqual(client.update_system_config(budget_tier="eco")["budget_tier"], "eco")
        self.assertEqual(
            client.update_model_config("yanmo-correct-4b-cot", pin_policy="pinned")["pin_policy"],
            "pinned",
        )
        self.assertEqual(client.start_model_download("qwen3-asr-0.6b", quant="4bit")["status"], "queued")
        self.assertEqual(len(client.list_downloads()), 1)
        self.assertEqual(client.cancel_model_download("qwen3-asr-0.6b")["status"], "queued")
        client.delete_model("qwen3-asr-0.6b", quant="4bit")
        self.assertEqual(calls[-1][0:2], ("DELETE", "/v1/models/qwen3-asr-0.6b?quant=4bit"))

    def test_detect_shots_api(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        def handler(req):
            path = req.full_url.removeprefix("http://127.0.0.1:18790")
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            calls.append((req.get_method(), path, body))
            return FakeResponse(
                json.dumps(
                    {
                        "fps": 25.0,
                        "frame_count": 100,
                        "duration_ms": 4000,
                        "threshold": 0.5,
                        "usable_shot_count": 2,
                        "shots": [
                            {
                                "shot_id": 1,
                                "start_frame": 0,
                                "end_frame": 49,
                                "safe_start_frame": 0,
                                "safe_end_frame": 49,
                                "start_ms": 0,
                                "end_ms": 2000,
                                "duration_ms": 2000,
                                "cut_conf": 1.0,
                                "cut_source": "start",
                                "gradual": False,
                                "transition": False,
                            }
                        ],
                        "black_segments": [],
                        "review_weak_peaks": [],
                    }
                ).encode("utf-8")
            )

        opener = FakeOpener(handler)
        client = AcpmClient("http://127.0.0.1:18790", "secret", caller="film-agent", opener=opener)
        res = client.detect_shots("/tmp/ep1.mp4", threshold=0.45, include_predictions=True)
        self.assertEqual(res["usable_shot_count"], 2)
        self.assertEqual(calls[0][0:2], ("POST", "/v1/video/shots"))
        self.assertEqual(calls[0][2]["model"], "video-shot-transnetv2")
        self.assertEqual(calls[0][2]["threshold"], 0.45)
        self.assertTrue(calls[0][2]["include_predictions"])

    def test_multi_clip_voice_management_and_matching(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        def handler(req):
            path = req.full_url.removeprefix("http://127.0.0.1:18790")
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            calls.append((req.get_method(), path, body))
            if path == "/v1/audio/voices/v_1/clips" and req.get_method() == "GET":
                return FakeResponse(json.dumps({"voice": {"voice_id": "v_1"}, "clips": [{"clip_id": "c_1"}]}).encode("utf-8"))
            if path == "/v1/audio/voices/v_1/match":
                return FakeResponse(json.dumps({"voice_id": "v_1", "fallback_used": False, "candidates": [{"clip_id": "c_1", "score": 0.91}]}).encode("utf-8"))
            if path == "/v1/audio/voices/v_1/import":
                return FakeResponse(json.dumps({"imported_count": 3, "deduplicated_count": 0, "failed_count": 0}).encode("utf-8"))
            if path == "/v1/audio/voices/v_1/clips/c_1/sample":
                return FakeResponse(b"RIFF....WAVEfmt ", content_type="audio/wav")
            return FakeResponse(json.dumps({"voice_id": "v_1", "clip_count": 3}).encode("utf-8"))

        opener = FakeOpener(handler)
        client = AcpmClient("http://127.0.0.1:18790", "secret", opener=opener)

        empty = client.register_voice("空音色", language="zh")
        self.assertEqual(empty["voice_id"], "v_1")
        self.assertIsNone(calls[0][2].get("reference_audio"))

        client.update_voice("v_1", name="新名", default_clip_id="c_1")
        detail = client.list_voice_clips("v_1")
        self.assertEqual(detail["clips"][0]["clip_id"], "c_1")

        client.add_voice_clips("v_1", [{"reference_audio": "/tmp/a.wav", "tags": ["intro"]}])
        client.update_voice_clip("v_1", "c_1", reference_text="你好", set_default=True)
        self.assertTrue(client.download_voice_clip_sample("v_1", "c_1").startswith(b"RIFF"))
        imp = client.import_voice_clips("v_1", index_path="/tmp/index.json", trim_silence=True)
        self.assertEqual(imp["imported_count"], 3)
        matched = client.match_voice_clips("v_1", "你好", tags=["intro"], top_k=3)
        self.assertEqual(matched["candidates"][0]["clip_id"], "c_1")
        client.delete_voice_clip("v_1", "c_1")

    def test_segment_video_and_runtime_scan_apis(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        def handler(req):
            path = req.full_url.removeprefix("http://127.0.0.1:18790")
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            calls.append((req.get_method(), path, body))
            if path == "/v1/system/runtimes":
                return FakeResponse(json.dumps({"runtimes": [{"id": "python-torch", "ready": True, "device": "mps"}]}).encode("utf-8"))
            if path == "/v1/system/runtimes/python-torch" and req.get_method() == "GET":
                return FakeResponse(json.dumps({"id": "python-torch", "ready": True, "device": "mps"}).encode("utf-8"))
            if path == "/v1/system/runtimes/python-torch" and req.get_method() == "PATCH":
                return FakeResponse(json.dumps({"id": "python-torch", "ready": True, "executable_path": "/opt/torch/bin/python"}).encode("utf-8"))
            if path == "/v1/system/runtimes/python-torch/setup":
                return FakeResponse(json.dumps({"id": "python-torch", "ready": False, "setup_phase": "installing"}).encode("utf-8"))
            if path == "/v1/models/scan":
                return FakeResponse(json.dumps({"candidates": [{"model_id": "video-seg-sam2.1-large"}], "bound_model_ids": ["video-seg-sam2.1-large"]}).encode("utf-8"))
            if path == "/v1/video/segments":
                return FakeResponse(
                    json.dumps(
                        {
                            "model": "video-seg-sam2.1-large",
                            "device": "mps",
                            "fps": 24.0,
                            "mask_width": 960,
                            "mask_height": 540,
                            "jobs": [{"start_sec": 0.0, "end_sec": 1.0, "frame_count": 24, "cover_mean": 0.25}],
                        }
                    ).encode("utf-8")
                )
            return FakeResponse(b"{}")

        client = AcpmClient("http://127.0.0.1:18790", "secret", opener=FakeOpener(handler))
        self.assertEqual(client.list_runtimes()["runtimes"][0]["id"], "python-torch")
        self.assertTrue(client.get_runtime("python-torch")["ready"])
        self.assertEqual(client.setup_runtime("python-torch")["setup_phase"], "installing")
        rt = client.update_runtime("python-torch", executable_path="/opt/torch/bin/python")
        self.assertEqual(rt["executable_path"], "/opt/torch/bin/python")
        scanned = client.scan_models(auto_bind=True)
        self.assertEqual(scanned["bound_model_ids"], ["video-seg-sam2.1-large"])
        seg = client.segment_video(
            "/tmp/ep.mp4",
            [{"start_sec": 0.0, "end_sec": 1.0, "box": [0.1, 0.1, 0.5, 0.5], "output_path": "/tmp/m.npz"}],
            crop="1920:1080:0:0",
        )
        self.assertEqual(seg["device"], "mps")
        self.assertEqual(calls[-1][0:2], ("POST", "/v1/video/segments"))
        self.assertEqual(calls[-1][2]["model"], "video-seg-sam2.1-large")


if __name__ == "__main__":
    unittest.main()
