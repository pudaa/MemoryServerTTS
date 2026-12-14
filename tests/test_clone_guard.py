"""克隆 sidecar 的显存互斥保护（tts.clone.allow_with_main_tts）单测。

不加载任何模型、不启动 sidecar：只验证「主 TTS 已加载 → 默认拒绝拉起」这条路径。
"""
import asyncio
import os
import unittest

from src.clone.config import CloneConfig
from src.clone.manager import CloneManager, CloneUnavailable


class CloneGuardTest(unittest.TestCase):
    def setUp(self):
        os.environ["CLONECONF_ENABLED"] = "true"
        self.addCleanup(os.environ.pop, "CLONECONF_ENABLED", None)
        self.addCleanup(os.environ.pop, "CLONECONF_ALLOW_WITH_MAIN_TTS", None)

    def test_blocks_when_main_tts_loaded(self):
        cfg = CloneConfig()
        self.assertTrue(cfg.enabled)
        self.assertFalse(cfg.allow_with_main_tts)
        mgr = CloneManager(cfg, main_tts_loaded=lambda: True)
        with self.assertRaises(CloneUnavailable) as ctx:
            asyncio.run(mgr.ensure_started())
        self.assertIn("allow_with_main_tts", str(ctx.exception))

    def test_allows_when_main_tts_idle(self):
        cfg = CloneConfig()
        mgr = CloneManager(cfg, main_tts_loaded=lambda: False)
        # 通过保护后把后续步骤打桩，避免真的检查显存/拉起 sidecar
        mgr._check_vram = lambda: None  # noqa: SLF001
        mgr._spawn = lambda: None  # noqa: SLF001

        async def _fake_wait():
            return None

        mgr._wait_ready = _fake_wait  # noqa: SLF001
        asyncio.run(mgr.ensure_started())  # 不抛异常即通过

    def test_allow_flag_bypasses_guard(self):
        os.environ["CLONECONF_ALLOW_WITH_MAIN_TTS"] = "true"
        cfg = CloneConfig()
        self.assertTrue(cfg.allow_with_main_tts)
        mgr = CloneManager(cfg, main_tts_loaded=lambda: True)
        mgr._check_vram = lambda: None  # noqa: SLF001
        mgr._spawn = lambda: None  # noqa: SLF001

        async def _fake_wait():
            return None

        mgr._wait_ready = _fake_wait  # noqa: SLF001
        asyncio.run(mgr.ensure_started())


if __name__ == "__main__":
    unittest.main()
