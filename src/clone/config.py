"""音色克隆配置 —— 读取 config/tts.yaml 的 tts.clone 段。

与 TTSConfig 共用同一个 YAML，但独立读取：克隆是可选能力，默认关闭。
环境变量前缀 CLONECONF_，例如 CLONECONF_ENABLED=true 可临时开启。
"""
from pathlib import Path

from src.common.base_config import BaseConfig

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "tts.yaml"


class CloneConfig(BaseConfig):
    env_prefix = "CLONECONF_"
    _default_config_path = DEFAULT_CONFIG_PATH

    # ── 辅助 ──

    def _as_bool(self, key: str, default: bool) -> bool:
        env = self._env(key)
        if env is not None:
            return str(env).strip().lower() in ("1", "true", "yes", "on")
        val = self._get(f"tts.clone.{key}", default)
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "on")
        return bool(val)

    def _as_int(self, key: str, default: int) -> int:
        env = self._env(key)
        return int(env) if env is not None else int(self._get(f"tts.clone.{key}", default))

    def _as_float(self, key: str, default: float) -> float:
        env = self._env(key)
        return float(env) if env is not None else float(self._get(f"tts.clone.{key}", default))

    # ── 总开关与形态 ──

    @property
    def enabled(self) -> bool:
        return self._as_bool("enabled", False)

    @property
    def mode(self) -> str:
        """sidecar（第一版唯一支持）。inline 预留，未实现。"""
        return str(self._get("tts.clone.mode", "sidecar")).strip().lower()

    @property
    def prompt_mode(self) -> str:
        """icl | xvec。ICL 需要逐字 ref_text，节奏更接近参考；xvec 免文本但更平缓。"""
        return str(self._get("tts.clone.prompt_mode", "icl")).strip().lower()

    # ── 路径与时长 ──

    @property
    def model_path(self) -> str:
        return self._env("model_path") or self._get(
            "tts.clone.model_path", "./models/qwen-0.6b-base")

    @property
    def voices_dir(self) -> Path:
        p = self._env("voices_dir") or self._get("tts.clone.voices_dir", "voices")
        return Path(p)

    @property
    def ref_target_seconds(self) -> float:
        return self._as_float("ref_target_seconds", 5.0)

    @property
    def min_ref_seconds(self) -> float:
        return self._as_float("min_ref_seconds", 1.5)

    @property
    def max_ref_seconds(self) -> float:
        return self._as_float("max_ref_seconds", 15.0)

    @property
    def warmup_on_start(self) -> bool:
        return self._as_bool("warmup_on_start", True)

    @property
    def allow_with_main_tts(self) -> bool:
        """主 TTS（CustomVoice）已加载时，是否允许再拉起克隆 sidecar。

        默认 False：8GB 显存上 CustomVoice(0.6B) + Base(0.6B) + ASR/OCR 会逼近上限，
        两个模型同时驻留极易 OOM。确实要同跑时显式置 true。
        """
        return self._as_bool("allow_with_main_tts", False)

    @property
    def min_free_vram_mb(self) -> int:
        return self._as_int("min_free_vram_mb", 3200)

    # ── sidecar ──

    @property
    def sidecar_port(self) -> int:
        return self._as_int("sidecar.port", 8010)

    @property
    def idle_unload_seconds(self) -> int:
        return self._as_int("sidecar.idle_unload_seconds", 600)

    @property
    def start_timeout_seconds(self) -> int:
        return self._as_int("sidecar.start_timeout_seconds", 90)

    # ── 生成参数 ──

    @property
    def stream_chunk_steps(self) -> int:
        return self._as_int("stream.chunk_steps", 4)

    @property
    def stream_repetition_penalty(self) -> float:
        return self._as_float("stream.repetition_penalty", 1.2)

    @property
    def stream_max_new_tokens(self) -> int:
        return self._as_int("stream.max_new_tokens", 2048)

    def summary(self) -> dict:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "prompt_mode": self.prompt_mode,
            "model_path": self.model_path,
            "voices_dir": str(self.voices_dir),
            "sidecar_port": self.sidecar_port,
            "idle_unload_seconds": self.idle_unload_seconds,
            "ref_target_seconds": self.ref_target_seconds,
            "allow_with_main_tts": self.allow_with_main_tts,
        }
