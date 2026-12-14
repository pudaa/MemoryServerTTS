"""端到端测试用的轻量主服务：只挂 TTS 路由 + 克隆管理器 + ASR。

不加载 CustomVoice/OCR，避免和 sidecar 抢 8GB 显存。仅用于验证：
    /tts/clone（含 ICL 自动转写）→ /tts/synthesize-stream（代理到 sidecar）

启动：python bench/clone_test_app.py  （监听 8011）

⚠️ 运行前先停掉主服务（8000）：本 app 会把 CLONECONF_ENABLED 置 true 并可能拉起克隆 sidecar，
   与主服务的 CustomVoice 同时驻留会抢 8GB 显存。主服务里的互斥保护（allow_with_main_tts）
   只对主服务生效，覆盖不到这个独立进程。
"""
import os

os.environ.setdefault("CLONECONF_ENABLED", "true")

import uvicorn
from fastapi import FastAPI

from src.asr.model_loader import ASRModelManager
from src.clone.config import CloneConfig
from src.clone.manager import CloneManager
from src.tts.router import router as tts_router

app = FastAPI(title="clone-e2e")
app.include_router(tts_router)
app.state.clone_manager = CloneManager(CloneConfig())
app.state.asr_model = ASRModelManager()
app.state.tts_config = None


@app.get("/ping")
def ping():
    return {"ok": True, "clone_enabled": app.state.clone_manager.enabled}


@app.on_event("shutdown")
async def _shutdown():
    await app.state.clone_manager.stop()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8011, log_level="warning")
