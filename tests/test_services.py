"""服务级开关（config/services.yaml）的单元测试，无需 GPU。"""
import os
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.common.services import SERVICE_NAMES, ServiceConfig
from src.server import service_gate
from src.tts.router import router as tts_router


class StubServices:
    """只关掉指定服务，其余视为启用。"""

    def __init__(self, disabled=()):
        self.disabled = set(disabled)

    def enabled(self, name):
        return name not in self.disabled

    def label(self, name):
        return name


class TestServiceConfig(unittest.TestCase):
    """用不存在的配置路径测默认值，避免受本机 config/services.yaml 影响。"""

    def _cfg(self):
        import tempfile
        from pathlib import Path
        self._tmp = tempfile.TemporaryDirectory()
        return ServiceConfig(config_path=Path(self._tmp.name) / "missing.yaml")

    def tearDown(self):
        if getattr(self, "_tmp", None):
            self._tmp.cleanup()

    def test_defaults_all_enabled(self):
        cfg = self._cfg()
        self.assertEqual(cfg.disabled(), [])
        self.assertTrue(all(cfg.enabled(n) for n in SERVICE_NAMES))

    def test_env_override(self):
        os.environ["SERVICECONF_OCR"] = "false"
        try:
            cfg = self._cfg()
            self.assertFalse(cfg.enabled("ocr"))
            self.assertIn("ocr", cfg.disabled())
        finally:
            os.environ.pop("SERVICECONF_OCR", None)


class TestServiceGate(unittest.TestCase):
    def _client(self, disabled):
        app = FastAPI()
        app.middleware("http")(service_gate)
        app.include_router(tts_router)
        app.state.services = StubServices(disabled)
        app.state.clone_manager = None
        app.state.tts_config = None
        return TestClient(app)

    def test_gated_prefix_returns_503(self):
        client = self._client({"asr"})
        r = client.post("/api/v1/asr/transcribe", files={"audio": ("a.wav", b"x", "audio/wav")})
        self.assertEqual(r.status_code, 503)
        body = r.json()
        self.assertFalse(body["enabled"])
        self.assertEqual(body["service"], "asr")

    def test_other_services_not_gated(self):
        client = self._client({"asr"})
        # ocr 未关闭：不应被中间件拦截（没有上传文件 → 422，而不是 503）
        r = client.post("/api/v1/ocr/scan", files={})
        self.assertNotEqual(r.status_code, 503)

    def test_tts_disabled_synthesize_503_but_voices_ok(self):
        client = self._client({"tts"})
        r = client.post("/api/v1/tts/synthesize", json={"text": "hello"})
        self.assertEqual(r.status_code, 503)
        self.assertIn("暂时未启用", r.json()["detail"])
        # 音色列表不依赖模型，仍应 200
        v = client.get("/api/v1/tts/voices")
        self.assertEqual(v.status_code, 200)


if __name__ == "__main__":
    unittest.main()
