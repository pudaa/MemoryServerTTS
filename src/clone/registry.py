"""克隆音色注册表 —— voices/<id>/{meta.json, ref.wav}。

职责边界：
- 只负责**落盘与元数据**，不加载任何模型；
- 参考音频统一转 24kHz / 单声道 / float32 WAV；
- prompt 由 sidecar 内存构建（第一版不落盘 prompt.pt，见设计文档 §2.4）。

写入采用「临时目录 + os.replace」，避免并发读到半个音色。
"""
import hashlib
import io
import json
import os
import re
import shutil
import uuid
from datetime import datetime
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from src.common.logging import get_logger

_logger = get_logger("CLONE")

_VOICE_ID_RE = re.compile(r"^cloned_[0-9a-f]{8}$")
_TARGET_SR = 24000
_SILENCE_RMS = 0.005


class VoiceValidationError(ValueError):
    """参考音频不满足克隆要求（客户端错误，应对应 400）。"""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _resample(mono: np.ndarray, sr: int) -> np.ndarray:
    if sr == _TARGET_SR:
        return mono.astype(np.float32)
    from scipy.signal import resample_poly
    g = gcd(_TARGET_SR, sr)
    return resample_poly(mono, _TARGET_SR // g, sr // g).astype(np.float32)


def decode_reference(raw: bytes, *, min_s: float, max_s: float) -> tuple[np.ndarray, dict]:
    """把任意格式的参考音频解码为 24k 单声道 float32，并做基本校验。

    Returns: (mono, info)  info 含 original_sr / duration / rms / clipping_pct
    Raises: VoiceValidationError
    """
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise VoiceValidationError(f"无法解码音频（支持 wav/mp3/flac/m4a 等）: {e}") from e

    if data.size == 0:
        raise VoiceValidationError("音频为空")
    mono = data.mean(axis=1)
    orig_dur = len(mono) / sr
    if orig_dur < min_s:
        raise VoiceValidationError(f"参考音频过短：{orig_dur:.2f}s（最少 {min_s}s）")
    if orig_dur > max_s:
        raise VoiceValidationError(f"参考音频过长：{orig_dur:.2f}s（最多 {max_s}s，请先裁剪）")

    mono = _resample(mono, sr)
    peak = float(np.max(np.abs(mono)))
    if peak < 0.01:
        raise VoiceValidationError("音频几乎无声，请检查录音")
    # 归一化到 -1.1 dBFS，避免 ICL 受到音量差异影响
    mono = mono / peak * 0.88

    frame = int(0.02 * _TARGET_SR)
    rms = np.sqrt(np.convolve(mono.astype(np.float64) ** 2, np.ones(frame) / frame, mode="same"))
    voiced = float((rms > _SILENCE_RMS).mean())
    if voiced < 0.2:
        raise VoiceValidationError(f"有效语音过少（{voiced * 100:.0f}%），请换一段清晰录音")

    info = {
        "original_sr": int(sr),
        "duration": round(len(mono) / _TARGET_SR, 2),
        "voiced_pct": round(voiced * 100, 1),
        "clipping_pct": round(float((np.abs(mono) >= 0.999).mean()) * 100, 2),
    }
    return mono, info


class VoiceRegistry:
    def __init__(self, voices_dir: Path):
        # 不在这里 mkdir：clone.enabled=false 时不应留下任何运行痕迹
        self.root = Path(voices_dir)

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    # ── 路径 ──

    def voice_dir(self, voice_id: str) -> Path:
        if not _VOICE_ID_RE.match(voice_id or ""):
            raise VoiceValidationError(f"非法 voice_id: {voice_id!r}")
        return self.root / voice_id

    def ref_path(self, voice_id: str) -> Path:
        return self.voice_dir(voice_id) / "ref.wav"

    # ── 写入 ──

    def create(
        self,
        ref_raw: bytes,
        *,
        name: str,
        language: str,
        prompt_mode: str,
        transcript: str,
        model: str,
        min_s: float,
        max_s: float,
    ) -> dict:
        mono, info = decode_reference(ref_raw, min_s=min_s, max_s=max_s)

        voice_id = f"cloned_{uuid.uuid4().hex[:8]}"
        self._ensure_root()
        tmp = self.root / f".tmp_{voice_id}"
        final = self.root / voice_id
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            sf.write(str(tmp / "ref.wav"), mono, _TARGET_SR, format="WAV", subtype="PCM_16")
            meta = {
                "id": voice_id,
                "name": (name or "").strip() or voice_id,
                "language": language or "Chinese",
                "prompt_mode": prompt_mode,
                "transcript": (transcript or "").strip(),
                "ref_duration": info["duration"],
                "ref_sha256": hashlib.sha256(mono.tobytes()).hexdigest()[:16],
                "model": model,
                "status": "ready",
                "created_at": _now(),
                "use_count": 0,
                "audio_info": info,
            }
            (tmp / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, final)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

        _logger.success(
            f"音色已登记: {voice_id} name={meta['name']} "
            f"dur={info['duration']}s mode={prompt_mode}")
        return meta

    def update(self, voice_id: str, **fields) -> dict:
        meta = self.get(voice_id)
        allowed = {"name", "transcript", "language"}
        for k, v in fields.items():
            if k in allowed and v is not None:
                meta[k] = v.strip() if isinstance(v, str) else v
        path = self.voice_dir(voice_id) / "meta.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return meta

    def delete(self, voice_id: str) -> None:
        d = self.voice_dir(voice_id)
        if not d.exists():
            raise FileNotFoundError(voice_id)
        shutil.rmtree(d)

    def touch(self, voice_id: str) -> None:
        """记录一次使用（失败不影响合成）。"""
        try:
            meta = self.get(voice_id)
            meta["use_count"] = int(meta.get("use_count", 0)) + 1
            path = self.voice_dir(voice_id) / "meta.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except Exception:  # noqa: BLE001
            pass

    # ── 读取 ──

    def get(self, voice_id: str) -> dict:
        path = self.voice_dir(voice_id) / "meta.json"
        if not path.exists():
            raise FileNotFoundError(voice_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self, ready_only: bool = True) -> list[dict]:
        out: list[dict] = []
        if not self.root.exists():
            return out
        for d in sorted(self.root.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            meta_file = d / "meta.json"
            if not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                _logger.warning(f"跳过损坏的音色元数据: {meta_file}")
                continue
            if ready_only and meta.get("status") != "ready":
                continue
            out.append(meta)
        return out

    def exists(self, voice_id: str) -> bool:
        try:
            return self.voice_dir(voice_id).is_dir()
        except VoiceValidationError:
            return False
