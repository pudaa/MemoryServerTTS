"""主服务侧的 sidecar 管理：按需拉起、健康检查、显存门槛、流式代理。

主进程**不加载 Base 模型**——所有克隆推理都在 sidecar 进程里。
因此 `clone.enabled=false` 时这里的代码不会被调用，主 TTS 路径零影响。
"""
import asyncio
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import httpx

from src.clone.config import CloneConfig
from src.clone.registry import VoiceRegistry
from src.common.logging import get_logger

_logger = get_logger("CLONE")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class CloneUnavailable(RuntimeError):
    """克隆能力当前不可用（未启用 / 显存不足 / sidecar 启动失败）。"""


class CloneManager:
    def __init__(self, cfg: CloneConfig | None = None,
                 main_tts_loaded: Callable[[], bool] | None = None):
        self.cfg = cfg or CloneConfig()
        self.registry = VoiceRegistry(_PROJECT_ROOT / self.cfg.voices_dir)
        self._proc: subprocess.Popen | None = None
        self._start_lock = asyncio.Lock()
        self._base = f"http://127.0.0.1:{self.cfg.sidecar_port}"
        # 主 TTS 是否已加载（用于显存互斥保护）；None 表示调用方未提供，跳过保护
        self._main_tts_loaded = main_tts_loaded

    # ── 能力判断 ──

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    def is_cloned_voice(self, voice_id: str) -> bool:
        if not self.enabled or not voice_id:
            return False
        try:
            meta = self.registry.get(voice_id)
        except (FileNotFoundError, ValueError):
            return False
        return meta.get("status") == "ready"

    def voice_meta(self, voice_id: str) -> dict:
        return self.registry.get(voice_id)

    # ── 启动 / 停止 ──

    async def ensure_started(self) -> None:
        """确保 sidecar 可用；必要时拉起并等待就绪。"""
        if not self.enabled:
            raise CloneUnavailable("音色克隆未启用（tts.clone.enabled=false）")

        async with self._start_lock:
            if await self._healthy():
                return
            self._check_main_tts_conflict()
            self._check_vram()
            self._spawn()
            await self._wait_ready()

    async def _healthy(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{self._base}/health")
                return r.status_code == 200 and bool(r.json().get("ready"))
        except Exception:  # noqa: BLE001
            return False

    def _check_main_tts_conflict(self) -> None:
        """主 TTS 常驻时默认拒绝拉起 sidecar，避免 8GB 显存被两个模型同时占满。"""
        if self.cfg.allow_with_main_tts or self._main_tts_loaded is None:
            return
        if not self._main_tts_loaded():
            return
        raise CloneUnavailable(
            "主 TTS（CustomVoice）已加载，默认不再拉起克隆 sidecar（显存互斥保护）。"
            "先停掉主 TTS 服务，或设 tts.clone.allow_with_main_tts: true 并自行确认显存余量"
        )

    def _check_vram(self) -> None:
        """拉起前检查空闲显存，不足则明确拒绝而不是硬上 OOM。"""
        try:
            import torch
            if not torch.cuda.is_available():
                raise CloneUnavailable("CUDA 不可用，无法运行克隆 sidecar")
            free_b, total_b = torch.cuda.mem_get_info()
        except CloneUnavailable:
            raise
        except Exception as e:  # noqa: BLE001
            _logger.warning(f"显存检查失败（跳过）: {e}")
            return

        free_mb = free_b / 2**20
        if free_mb < self.cfg.min_free_vram_mb:
            raise CloneUnavailable(
                f"空闲显存不足：{free_mb:.0f}MB < {self.cfg.min_free_vram_mb}MB。"
                f"请先停止占用 GPU 的其他服务，或调低 tts.clone.min_free_vram_mb"
            )
        _logger.info(f"显存检查通过：free={free_mb:.0f}MB / total={total_b / 2**20:.0f}MB")

    def _spawn(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        log_dir = _PROJECT_ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        log_file = open(log_dir / "clone-sidecar.log", "a", encoding="utf-8")  # noqa: SIM115
        cmd = [sys.executable, "-m", "src.clone.sidecar", "--port", str(self.cfg.sidecar_port)]
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        _logger.info(f"拉起克隆 sidecar: {' '.join(cmd)}")
        self._proc = subprocess.Popen(
            cmd, cwd=str(_PROJECT_ROOT), stdout=log_file, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, **kwargs)

    async def _wait_ready(self) -> None:
        deadline = time.time() + self.cfg.start_timeout_seconds
        last_err = None
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise CloneUnavailable(
                    f"克隆 sidecar 启动即退出（code={self._proc.returncode}），"
                    f"详见 logs/clone-sidecar.log")
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    r = await client.get(f"{self._base}/health")
                    data = r.json()
                    if data.get("ready"):
                        _logger.success(
                            f"克隆 sidecar 就绪（vram={data.get('vram_mb')}MB）")
                        return
                    last_err = data.get("error")
            except Exception as e:  # noqa: BLE001
                last_err = e
            await asyncio.sleep(0.5)
        raise CloneUnavailable(
            f"克隆 sidecar 在 {self.cfg.start_timeout_seconds}s 内未就绪: {last_err}")

    async def stop(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                await client.post(f"{self._base}/shutdown")
        except Exception:  # noqa: BLE001
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        _logger.info("克隆 sidecar 已停止")

    # ── 代理 ──

    async def invalidate(self, voice_id: str) -> None:
        """让 sidecar 丢掉该音色的 prompt 缓存（transcript 修改/删除后调用）。"""
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                await client.post(f"{self._base}/invalidate/{voice_id}")
        except Exception:  # noqa: BLE001
            pass

    async def proxy_stream(self, payload: dict, stats: dict):
        """把 sidecar 的 PCM 流原样转发给客户端（逐块，不缓冲整段）。"""
        await self.ensure_started()
        url = f"{self._base}/synthesize-stream"
        t0 = time.perf_counter()
        first = True
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "ignore")[:300]
                    raise CloneUnavailable(f"sidecar 返回 {resp.status_code}: {body}")
                stats["sample_rate"] = int(resp.headers.get("X-Audio-Sample-Rate", 24000))
                async for chunk in resp.aiter_bytes():
                    if first:
                        first = False
                        stats["ttfa_ms"] = (time.perf_counter() - t0) * 1000
                    yield chunk
