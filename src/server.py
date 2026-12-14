"""
MemoryServerTTS API 主入口
模块化路由: tts / asr / pronunciation / ocr / dashboard
管理后台: http://localhost:8000/admin
"""
import asyncio
from fastapi import FastAPI
from fastapi.responses import JSONResponse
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
from src.common.services import ServiceConfig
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


# ── 服务级开关（config/services.yaml）──
# 只拦截"整块服务"的前缀；TTS 因为克隆音色例外，在路由内部单独判断。
_GATED_PREFIXES = {
    "/api/v1/asr": "asr",
    "/api/v1/ocr": "ocr",
    "/api/v1/pronunciation": "pronunciation",
    "/api/v1/dictation": "dictation",
}


@app.middleware("http")
async def service_gate(request, call_next):
    path = request.url.path
    gate = next((name for prefix, name in _GATED_PREFIXES.items() if path.startswith(prefix)), None)
    if gate:
        svc = getattr(request.app.state, "services", None)
        if svc is not None and not svc.enabled(gate):
            return JSONResponse(
                status_code=503,
                content={
                    "detail": f"{svc.label(gate)} 暂时未启用（config/services.yaml）",
                    "service": gate,
                    "enabled": False,
                },
            )
    return await call_next(request)

# 流式/合成输出音频的静态访问（/stream、include_meta 返回的 audioUrl 依赖此挂载）
app.mount("/tts-audio", StaticFiles(directory="tts-audio", check_dir=False), name="tts-audio")


@app.on_event("startup")
async def startup_event():
    # 供流式端点把音频分片从工作线程安全送回事件循环（见 src/tts/router.py）
    app.state.stream_loop = asyncio.get_running_loop()

    # ── 服务级开关：关闭的服务不加载模型，接口由中间件/路由返回 503 ──
    services = ServiceConfig()
    app.state.services = services
    disabled = services.disabled()
    if disabled:
        _server_logger.warning(
            "以下服务已关闭（config/services.yaml）: "
            + ", ".join(f"{services.label(n)}({n})" for n in disabled)
        )

    app.state.tts_config = TTSConfig()
    if services.enabled("tts"):
        app.state.model = TTSModelManager(config=app.state.tts_config)
    else:
        app.state.model = None
        _server_logger.warning(
            "TTS(CustomVoice) 未启用：/tts/synthesize* 将返回 503；克隆音色不受影响")

    if services.enabled("asr"):
        app.state.asr_model = ASRModelManager()
    else:
        app.state.asr_model = None

    if services.enabled("pronunciation"):
        app.state.pronunciation_evaluator = PronunciationEvaluator()
        # 音素评价依赖 ASR；ASR 关闭时置 None，由路由返回 503
        app.state.phoneme_evaluator = (
            PhonemeEvaluator(app.state.asr_model) if app.state.asr_model else None)
    else:
        app.state.pronunciation_evaluator = None
        app.state.phoneme_evaluator = None

    if services.enabled("ocr"):
        app.state.ocr_config = OCRConfig()
        app.state.ocr_engine = OCREngine(config=app.state.ocr_config)
        app.state.ocr_engine.load()
    else:
        app.state.ocr_config = None
        app.state.ocr_engine = None

    # 音色克隆：默认关闭。这里只创建管理器，不加载 Base 模型、不启动 sidecar。
    app.state.clone_config = CloneConfig()
    app.state.clone_manager = CloneManager(
        app.state.clone_config,
        # 显存互斥保护：主 TTS 常驻时默认拒绝拉起克隆 sidecar（tts.clone.allow_with_main_tts）
        main_tts_loaded=lambda: getattr(app.state, "model", None) is not None)
    if app.state.clone_config.enabled:
        _server_logger.info(
            f"音色克隆已启用: mode={app.state.clone_config.mode} "
            f"sidecar_port={app.state.clone_config.sidecar_port} "
            f"(Base 模型按需加载)")
        if services.enabled("tts") and not app.state.clone_config.allow_with_main_tts:
            _server_logger.warning(
                "主 TTS 与音色克隆同时启用，但 allow_with_main_tts=false："
                "克隆 sidecar 将被拒绝启动（避免 8GB 显存被两个模型同时占满）。"
                "确实需要同跑，请设 tts.clone.allow_with_main_tts: true 并自行确认显存余量。")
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
        services = getattr(app.state, "services", None)
        clone_cfg = getattr(app.state, "clone_config", None)
        return {
            "status": "healthy",
            "model_loaded": getattr(app.state, "model", None) is not None,
            "gpu_available": torch.cuda.is_available(),
            "vram_used_mb": vu,
            "vram_total_mb": vt,
            "services": services.summary() if services else {},
            "clone_enabled": bool(clone_cfg.enabled) if clone_cfg else False,
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.server:app", host="0.0.0.0", port=8000, reload=True)
