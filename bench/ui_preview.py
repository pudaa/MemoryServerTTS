"""UI 预览用最小服务：只挂 /admin 与几个 mock 接口，不加载任何模型。

用法：python bench/ui_preview.py  → http://127.0.0.1:8012/admin
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import uvicorn
from fastapi import FastAPI

from src.dashboard.router import router as dashboard_router

app = FastAPI(title="ui-preview")
app.include_router(dashboard_router)


@app.get("/api/v1/health")
def health():
    return {
        "status": "healthy", "model_loaded": True, "gpu_available": True,
        "vram_used_mb": 3400, "vram_total_mb": 8188,
        "services": {"tts": True, "asr": True, "pronunciation": True, "ocr": True, "dictation": True},
        "clone_enabled": True,
    }


@app.get("/api/v1/tts/voices")
def voices():
    return {"voices": [
        {"id": "cloned_demo0001", "name": "张老师", "language": "Chinese", "type": "cloned",
         "promptMode": "icl", "refDuration": 5.9, "transcript": "好，我们再来看一下第三个叫教育的隐喻。"},
        {"id": "cloned_demo0002", "name": "Lily", "language": "English", "type": "cloned",
         "promptMode": "xvec", "refDuration": 4.2, "transcript": ""},
        {"id": "aiden", "name": "Aiden", "language": "English", "type": "preset", "desc": "阳光美式男声"},
        {"id": "vivian", "name": "Vivian", "language": "Chinese", "type": "preset", "desc": "明亮女声"},
    ]}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8012, log_level="warning")
