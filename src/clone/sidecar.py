"""克隆音色 sidecar —— 独立进程，持有 Base 模型与 CUDA Graph。

为什么单独一个进程：
- 默认不占显存，`enabled=false` 时主 TTS 完全不受影响；
- 克隆是低频能力，空闲 N 秒后自行退出，把显存还给系统；
- 崩溃隔离：sidecar 挂掉不影响主服务的合成/ASR/OCR。

协议（仅 127.0.0.1）：
    GET  /health               → {ready, model, vram_mb, cached_prompts}
    POST /synthesize-stream    → 裸 PCM int16LE / 24kHz / 单声道
    POST /shutdown             → 主动退出（测试/运维用）

启动：
    python -m src.clone.sidecar --port 8010
"""
import argparse
import asyncio
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.clone.config import CloneConfig
from src.clone.registry import VoiceRegistry
from src.common.logging import get_logger

_logger = get_logger("CLONE-SIDECAR")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT / ".backport"))


class SynthRequest(BaseModel):
    text: str
    voice_id: str
    language: str = "Chinese"
    chunk_steps: int | None = None
    max_new_tokens: int | None = None


class State:
    cfg = CloneConfig()
    registry = VoiceRegistry(_PROJECT_ROOT / cfg.voices_dir)
    model = None
    ready = False
    error: str | None = None
    prompts: dict = {}          # voice_id -> voice_clone_prompt dict
    lock = asyncio.Lock()       # 串行化 GPU 调用
    last_request = time.time()
    inflight = 0


state = State()
app = FastAPI(title="MemoryServerTTS Clone Sidecar", version="0.1.0")


def _load_model():
    from faster_qwen3_tts import FasterQwen3TTS

    cfg = state.cfg
    path = cfg.model_path
    if not Path(path).exists():
        raise RuntimeError(f"Base 模型不存在: {path}（请先下载 Qwen3-TTS-12Hz-0.6B-Base）")
    _logger.info(f"[sidecar] 加载 {path}")
    t0 = time.perf_counter()
    model = FasterQwen3TTS.from_pretrained(
        path, device="cuda", dtype=torch.bfloat16,
        attn_implementation="sdpa", max_seq_len=2048,
    )
    model.warmup(prefill_len=120)
    _logger.success(f"[sidecar] 模型就绪 ({time.perf_counter() - t0:.1f}s)")

    # 预热克隆路径：首次 create_voice_clone_prompt 有一次性初始化（3.6–22s）。
    # 有已注册音色就用它跑一次最短生成，把这段开销挪到启动期。
    if cfg.warmup_on_start:
        voices = state.registry.list()
        if voices:
            try:
                v = voices[0]
                prompt = _build_prompt(v["id"])
                for _wav, _sr, _t in model.generate_voice_clone_streaming(
                    text="你好。", language=v.get("language", "Chinese"),
                    voice_clone_prompt=prompt, ref_text=v.get("transcript", ""),
                    chunk_size=cfg.stream_chunk_steps, max_new_tokens=1,
                ):
                    break
                _logger.success(f"[sidecar] 克隆路径预热完成（参考音色 {v['id']}）")
            except Exception as e:  # noqa: BLE001
                _logger.warning(f"[sidecar] 克隆预热失败（首次请求会稍慢）: {e}")
        else:
            _logger.info("[sidecar] 暂无已注册音色，跳过克隆预热")
    return model


def _build_prompt(voice_id: str):
    """按 meta 构建并缓存 clone prompt（首次约 40ms，进程级初始化另计）。"""
    if voice_id in state.prompts:
        return state.prompts[voice_id]

    meta = state.registry.get(voice_id)
    mode = meta.get("prompt_mode") or state.cfg.prompt_mode
    ref = str(state.registry.ref_path(voice_id))
    if not Path(ref).exists():
        raise FileNotFoundError(f"参考音频缺失: {ref}")

    t0 = time.perf_counter()
    if mode == "icl":
        ref_text = (meta.get("transcript") or "").strip()
        if not ref_text:
            raise ValueError(f"音色 {voice_id} 为 ICL 模式但缺少 transcript")
        # 与 wrapper 的 ICL 路径一致：参考音频尾部补 0.5s 静音
        ref_input = state.model._load_ref_audio_with_silence(ref, silence_secs=0.5)
        items = state.model.model.create_voice_clone_prompt(
            ref_audio=ref_input, ref_text=ref_text)
    else:
        items = state.model.model.create_voice_clone_prompt(
            ref_audio=ref, ref_text="", x_vector_only_mode=True)

    prompt = state.model.model._prompt_items_to_voice_clone_prompt(items)
    state.prompts[voice_id] = prompt
    _logger.info(f"[sidecar] prompt 已构建: {voice_id} mode={mode} "
                 f"({(time.perf_counter() - t0) * 1000:.0f}ms)")
    return prompt


@app.on_event("startup")
async def startup():
    state.cfg = CloneConfig()
    state.registry = VoiceRegistry(_PROJECT_ROOT / state.cfg.voices_dir)
    _logger.info(f"[sidecar] 启动，配置: {state.cfg.summary()}")
    try:
        state.model = await asyncio.to_thread(_load_model)
        state.ready = True
    except Exception as e:  # noqa: BLE001
        state.error = str(e)
        _logger.error(f"[sidecar] 模型加载失败: {e}")
    asyncio.create_task(_idle_watchdog())


async def _idle_watchdog():
    cfg = state.cfg
    while True:
        await asyncio.sleep(10)
        if not state.ready:
            continue
        idle = time.time() - state.last_request
        if state.inflight == 0 and idle > cfg.idle_unload_seconds:
            _logger.info(f"[sidecar] 空闲 {idle:.0f}s，退出并归还显存")
            os._exit(0)


def _vram_mb() -> float | None:
    try:
        return round(torch.cuda.memory_allocated() / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


@app.get("/health")
async def health():
    return {
        "ready": state.ready,
        "model": state.cfg.model_path,
        "error": state.error,
        "vram_mb": _vram_mb(),
        "cached_prompts": list(state.prompts.keys()),
    }


@app.post("/shutdown")
async def shutdown():
    _logger.info("[sidecar] 收到 shutdown")
    threading.Timer(0.3, lambda: os._exit(0)).start()
    return {"ok": True}


@app.post("/invalidate/{voice_id}")
async def invalidate(voice_id: str):
    """丢弃某个音色的 prompt 缓存（参考文本被修正后必须重建）。"""
    state.prompts.pop(voice_id, None)
    return {"ok": True, "voice_id": voice_id}


@app.post("/synthesize-stream")
async def synthesize_stream(req: SynthRequest):
    """裸 PCM 流式合成（int16LE / 24kHz / 单声道）。"""
    if not state.ready:
        raise HTTPException(503, f"sidecar 未就绪: {state.error or 'loading'}")
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, "text is required")
    try:
        meta = state.registry.get(req.voice_id)
    except FileNotFoundError:
        raise HTTPException(404, f"音色不存在: {req.voice_id}")

    state.last_request = time.time()
    cfg = state.cfg
    chunk_steps = req.chunk_steps or cfg.stream_chunk_steps
    max_new = req.max_new_tokens or cfg.stream_max_new_tokens

    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue(maxsize=8)
    flags = {"cancel": False, "error": None}
    state.inflight += 1

    def worker():
        def enqueue(item) -> bool:
            while True:
                if flags["cancel"]:
                    return False
                try:
                    asyncio.run_coroutine_threadsafe(q.put(item), loop).result(timeout=0.2)
                    return True
                except TimeoutError:
                    continue
                except Exception:  # noqa: BLE001
                    return False

        try:
            prompt = _build_prompt(req.voice_id)
            ref_text = (meta.get("transcript") or "") if meta.get("prompt_mode") == "icl" else ""
            for wav, sr, _t in state.model.generate_voice_clone_streaming(
                text=text, language=req.language or meta.get("language", "Chinese"),
                voice_clone_prompt=prompt, ref_text=ref_text,
                chunk_size=chunk_steps, max_new_tokens=max_new,
                repetition_penalty=cfg.stream_repetition_penalty,
            ):
                if flags["cancel"]:
                    break
                pcm = (np.asarray(wav, dtype=np.float32) * 32767.0).clip(-32768, 32767).astype(np.int16)
                if not enqueue(("audio", pcm.tobytes(), sr)):
                    break
        except Exception as e:  # noqa: BLE001
            flags["error"] = e
            _logger.error(f"[sidecar] 生成失败: {e}")
        finally:
            try:
                asyncio.run_coroutine_threadsafe(
                    q.put(("end", None, None)), loop).result(timeout=2)
            except Exception:  # noqa: BLE001
                pass

    await state.lock.acquire()
    th = threading.Thread(target=worker, daemon=True)
    th.start()
    t0 = time.perf_counter()
    try:
        first = await asyncio.wait_for(q.get(), timeout=120.0)
    except asyncio.TimeoutError:
        flags["cancel"] = True
        th.join(timeout=5)
        state.lock.release()
        state.inflight -= 1
        raise HTTPException(504, "克隆合成首片超时（120s）")

    if flags["error"] is not None:
        th.join(timeout=5)
        state.lock.release()
        state.inflight -= 1
        raise HTTPException(500, f"克隆合成失败: {flags['error']}")

    kind0, payload0, sr0 = first
    first_ms = (time.perf_counter() - t0) * 1000
    sr_hint = sr0 or 24000

    async def body():
        total = 0
        try:
            if kind0 == "audio" and payload0:
                _logger.info(f"[sidecar] 首片: ttfa={first_ms:.0f}ms voice={req.voice_id} "
                             f"text_len={len(text)}")
                total += len(payload0)
                yield payload0
            while True:
                kind, payload, _ = await q.get()
                if kind == "end":
                    break
                total += len(payload)
                yield payload
        except asyncio.CancelledError:
            flags["cancel"] = True
            raise
        finally:
            flags["cancel"] = True
            th.join(timeout=5)
            state.last_request = time.time()
            state.inflight -= 1
            if state.lock.locked():
                try:
                    state.lock.release()
                except RuntimeError:
                    pass
            _logger.success(
                f"[sidecar] 完成: {total} bytes (~{total / 2 / sr_hint:.1f}s), "
                f"首片 {first_ms:.0f}ms")
            state.registry.touch(req.voice_id)

    return StreamingResponse(
        body(), media_type=f"audio/L16;rate={sr_hint};channels=1",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Audio-Sample-Rate": str(sr_hint),
            "X-Audio-Channels": "1",
            "X-Audio-Bits": "16",
            "X-Audio-Format": "pcm_s16le",
            "X-TTS-TTFA-Ms": f"{first_ms:.0f}",
            "X-Clone-Voice": req.voice_id,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args()
    cfg = CloneConfig()
    port = args.port or cfg.sidecar_port
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
