"""
MemoryServerTTS API 主入口
模块化路由: tts / asr / pronunciation / ocr / dashboard
管理后台: http://localhost:8000/admin
"""
import asyncio
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.tts.router import router as tts_router
from src.asr.router import router as asr_router
from src.pronunciation.router import router as pronunciation_router
from src.ocr.router import router as ocr_router
from src.dictation.router import router as dictation_router
from src.dashboard.router import router as dashboard_router

from src.tts.model_loader import TTSModelManager
from src.asr.model_loader import ASRModelManager
from src.pronunciation.evaluator import PronunciationEvaluator
from src.pronunciation.phoneme_evaluator import PhonemeEvaluator
from src.ocr.engine import OCREngine
from src.ocr.config import OCRConfig
from src.tts.config import TTSConfig
from src.clone.config import CloneConfig
from src.clone.manager import CloneManager
from src.common.logging import get_logger

_server_logger = get_logger("SERVER")

app = FastAPI(title="MemoryServerTTS API", version="1.0.0")
app.state.model_lock = asyncio.Lock()


async def _event_loop_lag_monitor(interval: float = 0.25, warn_ms: float = 300.0):
    """事件循环卡顿监测（服务内部自测，排除客户端干扰）。

    为什么需要：ASR/OCR 的处理器是 `async def` 但内部调用**阻塞**推理，
    会把事件循环占住，导致同时进行的流式 TTS 分片发不出去
    （实测：ASR 跑 4.2s 期间健康接口延迟 3.7s，而空闲时只有 17ms）。
    这个心跳把"事件循环被占用多久"直接量化到日志里，便于判断与回归。
    """
    import time as _t
    loop = asyncio.get_running_loop()
    while True:
        t0 = _t.perf_counter()
        await asyncio.sleep(interval)
        lag = (_t.perf_counter() - t0 - interval) * 1000
        if lag >= warn_ms:
            _server_logger.warning(f"[EVLOOP] 事件循环卡顿 {lag:.0f}ms")

app.include_router(tts_router)
app.include_router(asr_router)
app.include_router(pronunciation_router)
app.include_router(ocr_router)
app.include_router(dictation_router)
app.include_router(dashboard_router)

# 流式/合成输出音频的静态访问（/stream、include_meta 返回的 audioUrl 依赖此挂载）
app.mount("/tts-audio", StaticFiles(directory="tts-audio", check_dir=False), name="tts-audio")


@app.on_event("startup")
async def startup_event():
    # 供流式端点把音频分片从工作线程安全送回事件循环（见 src/tts/router.py）
    app.state.stream_loop = asyncio.get_running_loop()
    app.state.tts_config = TTSConfig()
    app.state.model = TTSModelManager(config=app.state.tts_config)
    app.state.asr_model = ASRModelManager()
    app.state.pronunciation_evaluator = PronunciationEvaluator()
    app.state.phoneme_evaluator = PhonemeEvaluator(app.state.asr_model)
    app.state.ocr_config = OCRConfig()
    app.state.ocr_engine = OCREngine(config=app.state.ocr_config)
    app.state.ocr_engine.load()
    # 音色克隆：默认关闭。这里只创建管理器，不加载 Base 模型、不启动 sidecar。
    app.state.clone_config = CloneConfig()
    app.state.clone_manager = CloneManager(app.state.clone_config)
    if app.state.clone_config.enabled:
        _server_logger.info(
            f"音色克隆已启用: mode={app.state.clone_config.mode} "
            f"sidecar_port={app.state.clone_config.sidecar_port} "
            f"(Base 模型按需加载)")
    else:
        _server_logger.info("音色克隆未启用（tts.clone.enabled=false），/tts/clone 将返回 501")
    # 事件循环卡顿监测（见 _event_loop_lag_monitor 说明）
    app.state.lag_task = asyncio.create_task(_event_loop_lag_monitor())


@app.on_event("shutdown")
async def shutdown_event():
    mgr = getattr(app.state, "clone_manager", None)
    if mgr is not None:
        await mgr.stop()


# ── 健康检查 ──
@app.get("/api/v1/health")
async def health_check():
    try:
        import torch
        if torch.cuda.is_available():
            vu = torch.cuda.memory_allocated() / 1024**2
            vt = torch.cuda.get_device_properties(0).total_memory / 1024**2
        else:
            vu = vt = 0
        return {"status": "healthy", "model_loaded": True, "gpu_available": torch.cuda.is_available(), "vram_used_mb": vu, "vram_total_mb": vt}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.server:app", host="0.0.0.0", port=8000, reload=True)
