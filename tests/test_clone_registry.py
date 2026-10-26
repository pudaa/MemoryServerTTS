"""克隆音色注册表与端点开关的单元测试（无需 GPU）。"""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.clone.config import CloneConfig
from src.clone.manager import CloneManager
from src.clone.registry import VoiceRegistry, VoiceValidationError, decode_reference
from src.tts.router import router as tts_router


def wav_bytes(dur=3.0, sr=24000, freq=220.0, amp=0.5, silent=False) -> bytes:
    t = np.arange(int(dur * sr)) / sr
    data = np.zeros_like(t) if silent else amp * np.sin(2 * np.pi * freq * t)
    buf = io.BytesIO()
    sf.write(buf, data.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


class TestDecodeReference(unittest.TestCase):
    def test_resamples_to_24k_mono(self):
        raw = wav_bytes(dur=3.0, sr=48000)
        mono, info = decode_reference(raw, min_s=1.5, max_s=15)
        self.assertEqual(info["original_sr"], 48000)
        self.assertAlmostEqual(info["duration"], 3.0, delta=0.05)
        self.assertGreater(info["voiced_pct"], 90)
        self.assertEqual(mono.ndim, 1)

    def test_rejects_too_short(self):
        with self.assertRaises(VoiceValidationError):
            decode_reference(wav_bytes(dur=0.5), min_s=1.5, max_s=15)

    def test_rejects_too_long(self):
        with self.assertRaises(VoiceValidationError):
            decode_reference(wav_bytes(dur=20.0), min_s=1.5, max_s=15)

    def test_rejects_silence(self):
        with self.assertRaises(VoiceValidationError):
            decode_reference(wav_bytes(dur=3.0, silent=True), min_s=1.5, max_s=15)

    def test_rejects_garbage(self):
        with self.assertRaises(VoiceValidationError):
            decode_reference(b"not an audio file", min_s=1.5, max_s=15)


class TestVoiceRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.reg = VoiceRegistry(Path(self.tmp.name) / "voices")

    def tearDown(self):
        self.tmp.cleanup()

    def _create(self, **kw):
        params = dict(name="测试音色", language="Chinese", prompt_mode="icl",
                      transcript="这是一段参考文本", model="./models/qwen-0.6b-base",
                      min_s=1.5, max_s=15)
        params.update(kw)
        return self.reg.create(wav_bytes(), **params)

    def test_create_and_list(self):
        meta = self._create()
        self.assertTrue(meta["id"].startswith("cloned_"))
        self.assertEqual(meta["status"], "ready")
        self.assertTrue((self.reg.voice_dir(meta["id"]) / "ref.wav").exists())
        self.assertTrue((self.reg.voice_dir(meta["id"]) / "meta.json").exists())
        self.assertEqual(len(self.reg.list()), 1)
        self.assertEqual(self.reg.get(meta["id"])["name"], "测试音色")

    def test_update_and_delete(self):
        meta = self._create()
        updated = self.reg.update(meta["id"], name="改名", transcript="新文本")
        self.assertEqual(updated["name"], "改名")
        self.assertEqual(updated["transcript"], "新文本")
        self.reg.delete(meta["id"])
        self.assertEqual(self.reg.list(), [])
        with self.assertRaises(FileNotFoundError):
            self.reg.get(meta["id"])

    def test_rejects_path_traversal(self):
        with self.assertRaises(VoiceValidationError):
            self.reg.get("../../etc/passwd")
        with self.assertRaises(VoiceValidationError):
            self.reg.delete("../outside")

    def test_no_dir_created_before_first_voice(self):
        reg = VoiceRegistry(Path(self.tmp.name) / "empty")
        self.assertFalse(reg.root.exists())
        self.assertEqual(reg.list(), [])


class TestCloneDisabled(unittest.TestCase):
    """enabled=false 时：/clone 必须 501，/voices 不得出现克隆音色。

    用不存在的配置路径隔离真实 config/tts.yaml——避免开发机把 clone 打开后
    让这些断言失效。
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        cfg = CloneConfig(config_path=base / "missing.yaml")
        app = FastAPI()
        app.include_router(tts_router)
        mgr = CloneManager(cfg)
        mgr.registry = VoiceRegistry(base / "voices")
        app.state.clone_manager = mgr
        app.state.tts_config = None
        self.client = TestClient(app)

    def tearDown(self):
        self.tmp.cleanup()

    def test_clone_returns_501(self):
        r = self.client.post(
            "/api/v1/tts/clone",
            files={"reference_audio": ("ref.wav", wav_bytes(), "audio/wav")},
            data={"voice_name": "x"},
        )
        self.assertEqual(r.status_code, 501)

    def test_voices_has_no_cloned(self):
        r = self.client.get("/api/v1/tts/voices")
        self.assertEqual(r.status_code, 200)
        voices = r.json()["voices"]
        self.assertEqual(len(voices), 9)
        self.assertTrue(all(v["type"] == "preset" for v in voices))


if __name__ == "__main__":
    unittest.main()
