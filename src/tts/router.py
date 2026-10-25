"""TTS 模块路由 —— 文本转语音 API (WebSocket 由 server.py 管理)"""
import asyncio, os, re, threading, time, uuid, tempfile, json, urllib.parse
from pathlib import Path
import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel

from src.common.logging import get_logger

_logger = get_logger("TTS")

router = APIRouter(prefix="/api/v1/tts", tags=["TTS"])

class TTSRequest(BaseModel):
    text: str
    voice: str = ""
    language: str = "English"
    instructions: str | None = None
    output_format: str = "wav"
    # ── 校验闭环参数 ──
    # verify: None=自动（短文本走 ASR 校验闭环，长文本仅轻量时长校验）
    #         True=强制 ASR 校验（仅对短文本生效），False=跳过 ASR 校验
    verify: bool | None = None
    seed: int | None = None       # 基础随机种子（短文本重试时 seed+i）
    include_meta: bool = False    # True 时返回 JSON（含 verified/attempts/asrText），否则返回 WAV 流

class TTSStreamPcmRequest(BaseModel):
    """流式 PCM 合成请求（对话朗读用，见 docs/STREAMING_ARCHITECTURE_ANALYSIS.md）"""
    text: str
    voice: str = "aiden"
    language: str = "English"
    instructions: str | None = None
    chunk_steps: int | None = None   # 覆盖配置；每片帧数（1 帧≈80ms 音频）
    max_new_tokens: int | None = None
    # 采样种子。缺省（null）时由服务端**按文本派生固定 seed**，
    # 保证同一文本每次点击生成出完全相同的音频（可复现，无需缓存）。
    seed: int | None = None


class VoicePatch(BaseModel):
    name: str | None = None
    transcript: str | None = None
    language: str | None = None


def _clone_mgr(request: Request):
    return getattr(request.app.state, "clone_manager", None)


def _service_enabled(request: Request, name: str) -> bool:
    svc = getattr(request.app.state, "services", None)
    return True if svc is None else svc.enabled(name)


_TTS_DISABLED_DETAIL = (
    "TTS(CustomVoice) 暂时未启用（config/services.yaml 的 services.tts=false）；"
    "克隆音色不受影响，仍可用 /api/v1/tts/synthesize-stream")


def _cleanup(path: str):
    try: os.remove(path)
    except OSError: pass


async def _transcribe_reference(request: Request, raw: bytes, language: str) -> str:
    """用现有 Faster-Whisper 自动转写参考音频（ICL 需要逐字文本）。"""
    lang_map = {"Chinese": "zh", "English": "en", "Japanese": "ja", "Korean": "ko"}
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
            tf.write(raw)
            tmp = tf.name
        asr = getattr(request.app.state, "asr_model", None)
        if asr is None:
            return ""
        res = await asyncio.to_thread(
            asr.transcribe, tmp, lang_map.get(language, ""), "transcribe", 5, False)
        return (res.get("text") or "").strip()
    except Exception as e:  # noqa: BLE001
        _logger.warning(f"参考音频自动转写失败: {e}")
        return ""
    finally:
        if tmp:
            _cleanup(tmp)

def _save_wav(wav_data, sr, prefix="tts"):
    """保存音频到临时文件并返回路径和文件名"""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", prefix=f"{prefix}_")
    sf.write(tmp.name, wav_data, sr)
    return tmp.name

def _meta_headers(meta: dict) -> dict:
    """把校验元信息附加为响应头（保持 WAV 流响应兼容）"""
    return {
        "X-TTS-Verified": str(meta.get("verified", False)).lower(),
        "X-TTS-Attempts": str(meta.get("attempts", 0)),
        "X-TTS-Strategy": str(meta.get("strategy", "")),
        "X-TTS-Duration": f'{meta.get("duration", 0.0):.3f}',
        "X-TTS-Seed": str(meta.get("seed") if meta.get("seed") is not None else ""),
        "X-TTS-Asr-Text": urllib.parse.quote(meta.get("asr_text") or ""),
        "X-TTS-Asr-Confidence": (f'{meta["confidence"]:.3f}' if meta.get("confidence") is not None else ""),
    }

@router.post("/synthesize")
async def synthesize(request: Request, req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text is required")
    if req.output_format.lower() != "wav":
        raise HTTPException(status_code=400, detail="Only wav output is supported currently.")
    mgr = _clone_mgr(request)
    if mgr is not None and mgr.is_cloned_voice(req.voice):
        raise HTTPException(
            status_code=400,
            detail="克隆音色目前仅支持 /api/v1/tts/synthesize-stream（流式 PCM）")
    if not _service_enabled(request, "tts"):
        raise HTTPException(status_code=503, detail=_TTS_DISABLED_DETAIL)
    try:
        async with request.app.state.model_lock:
            wavs, sr, meta = request.app.state.model.generate(
                text=req.text, voice=req.voice, language=req.language,
                instructions=req.instructions, verify=req.verify, seed=req.seed,
            )
        wav = wavs[0]

        if req.include_meta:
            # JSON 模式：返回音频 URL + 校验元信息（适合听写客户端读取）
            audio_dir = Path("tts-audio")
            audio_dir.mkdir(parents=True, exist_ok=True)
            filename = f"tts_{uuid.uuid4().hex}.wav"
            filepath = audio_dir / filename
            sf.write(str(filepath), wav, sr)
            return JSONResponse({
                "audioUrl": f"/tts-audio/{filename}",
                "duration": round(meta.get("duration", len(wav) / sr), 3),
                "verified": meta.get("verified", False),
                "attempts": meta.get("attempts", 0),
                "strategy": meta.get("strategy"),
                "seed": meta.get("seed"),
                "asrText": meta.get("asr_text"),
                "asrConfidence": meta.get("confidence"),
            })

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
            tmp = tf.name
        sf.write(tmp, wav, sr)
        return FileResponse(
            tmp, media_type="audio/wav",
            filename=f"tts_{uuid.uuid4().hex}.wav",
            headers=_meta_headers(meta),
            background=BackgroundTask(_cleanup, tmp),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

async def _proxy_clone_stream(mgr, req: TTSStreamPcmRequest) -> StreamingResponse:
    """把克隆合成代理到 sidecar，并保持逐块转发（不缓冲整段）。

    先把第一片取出来，才能把真实首片耗时写进响应头；首片之前 sidecar 可能
    正在冷启动（加载 Base 约 21–48s），这段时间客户端会等待。
    """
    payload = {
        "text": req.text,
        "voice_id": req.voice,
        "language": req.language,
        "chunk_steps": req.chunk_steps,
        "max_new_tokens": req.max_new_tokens,
    }
    stats: dict = {}
    agen = mgr.proxy_stream(payload, stats)
    try:
        first = await anext(agen)
    except Exception as e:  # noqa: BLE001
        try:
            await agen.aclose()
        except Exception:  # noqa: BLE001
            pass
        raise HTTPException(status_code=503, detail=f"克隆合成不可用: {e}")

    async def body():
        try:
            yield first
            async for chunk in agen:
                yield chunk
        finally:
            try:
                await agen.aclose()
            except Exception:  # noqa: BLE001
                pass

    sr = stats.get("sample_rate", 24000)
    ttfa = stats.get("ttfa_ms", 0.0)
    _logger.info(f"克隆流式首片: voice={req.voice} ttfa={ttfa:.0f}ms")
    return StreamingResponse(
        body(),
        media_type=f"audio/L16;rate={sr};channels=1",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Audio-Sample-Rate": str(sr),
            "X-Audio-Channels": "1",
            "X-Audio-Bits": "16",
            "X-Audio-Format": "pcm_s16le",
            "X-TTS-TTFA-Ms": f"{ttfa:.0f}",
            "X-Clone-Voice": req.voice,
        },
    )


@router.post("/synthesize-stream")
async def synthesize_stream_pcm(request: Request, req: TTSStreamPcmRequest):
    """
    流式合成 —— 边生成边下发**裸 PCM**（int16LE / 单声道）。

    与 /synthesize 的区别：
    - /synthesize        ：整段生成完才返回，首字节要等全部生成（长文本 30s+）
    - /synthesize-stream ：首片约 330ms 即到达（实测与文本长度无关）

    响应：
    - Content-Type: audio/L16;rate=<sr>;channels=1   （原始有符号 16bit 小端 PCM）
    - X-Audio-Sample-Rate / X-Audio-Channels / X-Audio-Bits / X-Audio-Format
    - X-TTS-TTFA-Ms：服务端测得的首片耗时（便于定位链路瓶颈）

    注意：PCM **不含**头部与时长信息，客户端必须按响应头解释
    （采样率 24000、单声道、16bit、小端）；总时长只能靠字节数累计推断。

    实现要点：
    - 生成跑在**独立线程**里（模型是阻塞的），通过 `asyncio.Queue` 把分片
      送回事件循环，保证顺序且不阻塞其他请求；
    - 全程持有 `app.state.model_lock`（约束 P1：GPU 调用必须串行）；
    - 客户端断开时置取消标志，尽快停掉生成，避免空跑占用 GPU。
    """
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    # ── 克隆音色：转交 sidecar（主服务不持有 Base 模型）──
    mgr = _clone_mgr(request)
    if mgr is not None and mgr.is_cloned_voice(req.voice):
        return await _proxy_clone_stream(mgr, req)

    if not _service_enabled(request, "tts"):
        raise HTTPException(status_code=503, detail=_TTS_DISABLED_DETAIL)

    cfg = getattr(request.app.state, "tts_config", None)
    chunk_steps = req.chunk_steps or (cfg.stream_chunk_steps if cfg else 8)
    max_new = req.max_new_tokens or (cfg.stream_max_new_tokens if cfg else 4096)

    # 极短文本补标点（与 /stream 保持一致；不注入任何情绪指令，约束 C1）
    if len(text) < 80 and not re.search(r'[.!?]$', text):
        text = text.rstrip(',;:') + '.'

    app = request.app
    q: asyncio.Queue = asyncio.Queue(maxsize=8)   # 有界：给 GPU 侧反压，避免无界堆积
    state = {"cancel": False, "error": None}

    def _worker():
        """独立线程里跑阻塞式流式生成，把分片塞进队列（顺序由队列保证）。

        ⚠️ 这里**不能在满队列上无限阻塞**：客户端停止播放后就不再读取，
        队列（maxsize=8）很快填满，若此时 worker 阻塞在 put 上，它就永远看不到
        `state["cancel"]`，会一直卡到 join 超时——表现为"停止后再朗读要等好几秒"。
        因此用带超时的 put：超时即检查取消标志，取消则立刻退出（实测把
        "取消→释放"从 ~5s 降到 ~0.7s，见 bench/measure_cancel_latency.py）。
        """
        def enqueue(item) -> bool:
            """带超时入队；返回 False 表示应停止（取消/超时）。"""
            while True:
                if state["cancel"]:
                    return False
                try:
                    asyncio.run_coroutine_threadsafe(
                        q.put(item), app.state.stream_loop).result(timeout=0.2)
                    return True
                except TimeoutError:
                    continue
                except Exception:
                    return False

        try:
            for wav, sr in app.state.model.generate_stream(
                text=text, voice=req.voice, language=req.language,
                instructions=req.instructions,
                chunk_steps=chunk_steps, max_new_tokens=max_new,
                seed=req.seed,
            ):
                if state["cancel"]:
                    break
                pcm = np.asarray(wav, dtype=np.float32) * 32767.0
                pcm = pcm.clip(-32768, 32767).astype(np.int16)
                if not enqueue(("audio", pcm.tobytes(), sr)):
                    _logger.info("流式 PCM 客户端已断开，提前停止生成")
                    break
        except Exception as e:  # noqa: BLE001
            state["error"] = e
        finally:
            try:
                asyncio.run_coroutine_threadsafe(
                    q.put(("end", None, None)), app.state.stream_loop).result(timeout=2)
            except Exception:  # 事件循环已关闭 / 队列已满
                pass

    # ── 预取首片 ──
    # 目的：① 响应头能带上**真实采样率**；② 把"等首片"的时间准确计入 TTFA 日志。
    # 锁在「预取前获取」，在「生成结束时释放」——生成期间必须一直持锁（约束 P1）。
    await app.state.model_lock.acquire()
    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    t0 = time.perf_counter()
    try:
        first = await asyncio.wait_for(q.get(), timeout=60.0)
    except asyncio.TimeoutError:
        state["cancel"] = True
        th.join(timeout=5)
        app.state.model_lock.release()
        raise HTTPException(status_code=504, detail="TTS 流式生成首片超时（60s）")

    if state["error"] is not None:
        th.join(timeout=5)
        app.state.model_lock.release()
        raise HTTPException(status_code=500, detail=f"TTS 流式生成失败: {state['error']}")

    kind0, payload0, sr0 = first
    first_ms = (time.perf_counter() - t0) * 1000
    sr_hint = sr0 or 24000

    async def body():
        total = 0
        try:
            if kind0 == "audio" and payload0:
                _logger.info(
                    f"流式 PCM 首片: text_len={len(text)} ttfa={first_ms:.0f}ms sr={sr_hint}"
                )
                total += len(payload0)
                yield payload0
            while True:
                kind, payload, _ = await q.get()
                if kind == "end":
                    break
                total += len(payload)
                yield payload
        except asyncio.CancelledError:
            # 客户端断开：尽快停掉生成，避免空跑占 GPU
            state["cancel"] = True
            raise
        finally:
            state["cancel"] = True
            th.join(timeout=5)
            if state["error"] is not None:
                _logger.error(f"流式 PCM 生成失败: {state['error']}")
            else:
                _logger.success(
                    f"流式 PCM 完成: {total} bytes "
                    f"(~{total / 2 / sr_hint:.1f}s 音频), 首片 {first_ms:.0f}ms"
                )
            if app.state.model_lock.locked():
                try:
                    app.state.model_lock.release()
                except RuntimeError:
                    pass

    return StreamingResponse(
        body(),
        media_type=f"audio/L16;rate={sr_hint};channels=1",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Audio-Sample-Rate": str(sr_hint),
            "X-Audio-Channels": "1",
            "X-Audio-Bits": "16",
            "X-Audio-Format": "pcm_s16le",
            "X-TTS-TTFA-Ms": f"{first_ms:.0f}",
        },
    )

@router.get("/voices")
async def get_voices(request: Request):
    # 与模型 README 官方音色清单一致（推荐使用音色母语生成最佳质量）
    voices = [
        {"id": "ryan", "name": "Ryan", "gender": "Male", "language": "English", "desc": "富有节奏感的动感男声", "type": "preset", "native": "English"},
        {"id": "aiden", "name": "Aiden", "gender": "Male", "language": "English", "desc": "阳光的美式男声，音色明亮", "type": "preset", "native": "English"},
        {"id": "vivian", "name": "Vivian", "gender": "Female", "language": "Chinese", "desc": "明亮、略带锋芒的年轻女性声音", "type": "preset", "native": "Chinese"},
        {"id": "serena", "name": "Serena", "gender": "Female", "language": "Chinese", "desc": "温暖、温柔的年轻女性声音", "type": "preset", "native": "Chinese"},
        {"id": "uncle_fu", "name": "Uncle_Fu", "gender": "Male", "language": "Chinese", "desc": "经验丰富的成熟男性嗓音", "type": "preset", "native": "Chinese"},
        {"id": "dylan", "name": "Dylan", "gender": "Male", "language": "Chinese", "desc": "年轻的北京男性嗓音", "type": "preset", "native": "Chinese (Beijing Dialect)"},
        {"id": "eric", "name": "Eric", "gender": "Male", "language": "Chinese", "desc": "活泼的成都男声", "type": "preset", "native": "Chinese (Sichuan Dialect)"},
        {"id": "ono_anna", "name": "Ono_Anna", "gender": "Female", "language": "Japanese", "desc": "活泼的日本女性声音", "type": "preset", "native": "Japanese"},
        {"id": "sohee", "name": "Sohee", "gender": "Female", "language": "Korean", "desc": "温暖的韩国女性声音", "type": "preset", "native": "Korean"},
    ]
    # 克隆音色只在显式启用时出现；enabled=false 时列表与改造前完全一致
    mgr = _clone_mgr(request)
    if mgr is not None and mgr.enabled:
        for m in mgr.registry.list():
            voices.append({
                "id": m["id"],
                "name": m.get("name") or m["id"],
                "gender": None,
                "language": m.get("language"),
                "desc": "克隆音色",
                "type": "cloned",
                "promptMode": m.get("prompt_mode"),
                "transcript": m.get("transcript"),
                "refDuration": m.get("ref_duration"),
                "status": m.get("status"),
            })
    return {"voices": voices}


@router.post("/clone")
async def clone_voice(
    request: Request,
    reference_audio: UploadFile = File(...),
    transcript: str = Form(""),
    voice_name: str = Form(""),
    language: str = Form(""),
    prompt_mode: str = Form(""),
):
    """登记一个克隆音色：校验参考音频 → 落盘 → （ICL 时）自动转写。

    真正的 prompt 构建与推理在 sidecar 进程里按需完成，这里不加载 Base 模型。
    """
    mgr = _clone_mgr(request)
    if mgr is None or not mgr.enabled:
        raise HTTPException(
            status_code=501,
            detail="音色克隆未启用（config/tts.yaml 的 tts.clone.enabled=false）")

    raw = await reference_audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="reference_audio is empty")
    if len(raw) > 30 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="参考音频过大（上限 30MB）")

    cfg = mgr.cfg
    mode = (prompt_mode or cfg.prompt_mode).strip().lower()
    if mode not in ("icl", "xvec"):
        raise HTTPException(status_code=400, detail="prompt_mode 仅支持 icl / xvec")
    lang = (language or "Chinese").strip()
    txt = (transcript or "").strip()

    # ICL 需要与音频逐字对应的文本；缺失时用现有 ASR 自动转写（可在管理页再修正）
    if mode == "icl" and not txt:
        txt = await _transcribe_reference(request, raw, lang)
        if not txt:
            raise HTTPException(
                status_code=400,
                detail="ICL 模式需要参考文本，自动转写失败；请手动提供 transcript 或改用 prompt_mode=xvec")

    try:
        meta = await asyncio.to_thread(
            mgr.registry.create, raw,
            name=voice_name, language=lang, prompt_mode=mode, transcript=txt,
            model=cfg.model_path,
            min_s=cfg.min_ref_seconds, max_s=cfg.max_ref_seconds,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001
        _logger.error(f"登记克隆音色失败: {e}")
        raise HTTPException(status_code=500, detail=f"登记克隆音色失败: {e}")

    tip = None
    if mode == "icl":
        tip = "已自动转写参考文本，如读音不准请在管理页修正 transcript（会影响克隆还原度）"
    return {**meta, "tip": tip}


@router.get("/voices/{voice_id}/reference")
async def get_voice_reference(request: Request, voice_id: str):
    """试听克隆音色的参考音频（管理页用）。"""
    mgr = _clone_mgr(request)
    if mgr is None or not mgr.enabled:
        raise HTTPException(status_code=501, detail="音色克隆未启用")
    try:
        path = mgr.registry.ref_path(voice_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"音色不存在: {voice_id}")
    return FileResponse(path, media_type="audio/wav", filename=f"{voice_id}.wav")


@router.delete("/voices/{voice_id}")
async def delete_cloned_voice(request: Request, voice_id: str):
    mgr = _clone_mgr(request)
    if mgr is None or not mgr.enabled:
        raise HTTPException(status_code=501, detail="音色克隆未启用")
    try:
        mgr.registry.delete(voice_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"音色不存在: {voice_id}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    await mgr.invalidate(voice_id)
    return {"deleted": voice_id}


@router.patch("/voices/{voice_id}")
async def update_cloned_voice(request: Request, voice_id: str, patch: VoicePatch):
    mgr = _clone_mgr(request)
    if mgr is None or not mgr.enabled:
        raise HTTPException(status_code=501, detail="音色克隆未启用")
    try:
        meta = await asyncio.to_thread(
            mgr.registry.update, voice_id,
            name=patch.name, transcript=patch.transcript, language=patch.language)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"音色不存在: {voice_id}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if patch.transcript is not None:
        await mgr.invalidate(voice_id)
    return meta
