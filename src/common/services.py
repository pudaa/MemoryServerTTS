"""服务级开关 —— 读取 config/services.yaml。

用途单一：测试/演示时临时关闭某些服务以腾出显存。
默认全部启用；关闭后启动不加载模型，接口返回 503。
"""
from pathlib import Path

from src.common.base_config import BaseConfig

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "services.yaml"

SERVICE_NAMES = ("tts", "asr", "pronunciation", "ocr", "dictation")

# 服务名 → 面向用户/日志的中文名
SERVICE_LABELS = {
    "tts": "TTS 语音合成（CustomVoice）",
    "asr": "ASR 语音识别",
    "pronunciation": "发音评价",
    "ocr": "OCR 文字识别",
    "dictation": "听写词库",
}


class ServiceConfig(BaseConfig):
    env_prefix = "SERVICECONF_"
    _default_config_path = DEFAULT_CONFIG_PATH

    def enabled(self, name: str) -> bool:
        if name not in SERVICE_NAMES:
            return True
        env = self._env(name)
        if env is not None:
            return str(env).strip().lower() in ("1", "true", "yes", "on")
        val = self._get(f"services.{name}", True)
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "on")
        return bool(val)

    def summary(self) -> dict:
        return {n: self.enabled(n) for n in SERVICE_NAMES}

    def disabled(self) -> list[str]:
        return [n for n in SERVICE_NAMES if not self.enabled(n)]

    def label(self, name: str) -> str:
        return SERVICE_LABELS.get(name, name)
