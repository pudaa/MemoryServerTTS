"""Base 0.6B 音色克隆基准：xvec vs ICL 的 prompt 开销、TTFA、RTF、显存。

只做测量，不接入服务代码。用法（项目根目录，memory-tts 环境）：

    python bench/probe_clone_base.py \
        --model ./models/qwen-0.6b-base \
        --ref bench/out/fast_nostream_aiden.wav \
        --ref-text "Hello. This is a speed benchmark test."

结论用于定 sidecar 的空闲退出阈值、默认 prompt_mode、以及 8GB 上能否与主服务共存。
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.getcwd(), ".numba-cache"))
os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)
sys.path.insert(0, os.path.join(os.getcwd(), ".backport"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

LONG_TEXT = (
    "Good morning. Today we are going to talk about how the weather changes across "
    "the four seasons, and why the days get shorter in winter. When the earth moves "
    "around the sun, the angle of sunlight changes, so different places receive "
    "different amounts of heat. In spring, the air becomes warmer and plants begin "
    "to grow again. Summer brings long days and strong sunshine, which is why we "
    "often feel tired after playing outside. Autumn is cooler, and the leaves turn "
    "yellow and red before they fall. Winter is cold and quiet, and in many places "
    "snow covers the ground for weeks. Understanding these changes helps us choose "
    "the right clothes and plan our daily activities better."
)


def vram() -> dict:
    torch.cuda.synchronize()
    return {
        "alloc_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
    }


def run_stream(model, *, text, ref, ref_text, xvec, chunk_size, max_new_tokens,
               language="English", out=None):
    """跑一次流式克隆，返回 TTFA / 总耗时 / RTF / 当次峰值显存。"""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    first = None
    chunks = []
    sr = 24000
    for wav, sr, _timing in model.generate_voice_clone_streaming(
        text=text,
        language=language,
        ref_audio=ref,
        ref_text=ref_text,
        xvec_only=xvec,
        chunk_size=chunk_size,
        max_new_tokens=max_new_tokens,
    ):
        if first is None:
            first = time.perf_counter() - t0
        chunks.append(np.asarray(wav, dtype=np.float32))
    total = time.perf_counter() - t0
    torch.cuda.synchronize()

    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    dur = len(audio) / sr if sr else 0.0
    if out:
        import soundfile as sf
        sf.write(out, audio, sr)
    return {
        "ttfa_ms": round((first or 0.0) * 1000, 1),
        "total_s": round(total, 3),
        "audio_s": round(dur, 2),
        "rtf_wall": round(total / dur, 3) if dur else None,
        "chunks": len(chunks),
        "vram": vram(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/qwen-0.6b-base")
    ap.add_argument("--ref", default="bench/out/fast_nostream_aiden.wav")
    ap.add_argument("--ref-text", default="Hello. This is a speed benchmark test.")
    ap.add_argument("--short-text", default="Hello. This is a speed benchmark test.")
    ap.add_argument("--language", default="English")
    ap.add_argument("--long-text", default=LONG_TEXT)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--outdir", default="bench/clone-out")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    result = {"model": args.model, "ref": args.ref, "ref_text": args.ref_text,
              "chunk_size": args.chunk_size, "max_seq_len": args.max_seq_len}

    from faster_qwen3_tts import FasterQwen3TTS

    print(f"=== load {args.model} ===", flush=True)
    t0 = time.perf_counter()
    model = FasterQwen3TTS.from_pretrained(
        args.model, device="cuda", dtype=torch.bfloat16,
        attn_implementation="sdpa", max_seq_len=args.max_seq_len,
    )
    result["load_s"] = round(time.perf_counter() - t0, 2)
    result["after_load"] = vram()
    print(f"load={result['load_s']}s vram={result['after_load']}", flush=True)

    t0 = time.perf_counter()
    model.warmup(prefill_len=120)
    result["warmup_s"] = round(time.perf_counter() - t0, 2)
    result["after_warmup"] = vram()
    print(f"warmup={result['warmup_s']}s vram={result['after_warmup']}", flush=True)

    # ── 1. xvec：首次（含 prompt 构建）与热态（缓存命中）──
    for label, xvec in (("xvec", True), ("icl", False)):
        for attempt in (1, 2):
            tag = f"{label}_short_run{attempt}"
            r = run_stream(
                model, text=args.short_text, ref=args.ref, ref_text=args.ref_text,
                xvec=xvec, chunk_size=args.chunk_size,
                max_new_tokens=args.max_new_tokens, language=args.language,
                out=os.path.join(args.outdir, f"{tag}.wav"),
            )
            result[tag] = r
            print(f"[{tag}] TTFA={r['ttfa_ms']}ms total={r['total_s']}s "
                  f"audio={r['audio_s']}s RTF={r['rtf_wall']} vram_peak={r['vram']['peak_mb']}MB",
                  flush=True)

    # ── 2. 长文本（热态 prompt）：xvec 与 ICL ──
    for label, xvec in (("xvec", True), ("icl", False)):
        tag = f"{label}_long"
        r = run_stream(
            model, text=args.long_text, ref=args.ref, ref_text=args.ref_text,
            xvec=xvec, chunk_size=args.chunk_size,
            max_new_tokens=args.max_new_tokens, language=args.language,
            out=os.path.join(args.outdir, f"{tag}.wav"),
        )
        result[tag] = r
        print(f"[{tag}] TTFA={r['ttfa_ms']}ms total={r['total_s']}s "
              f"audio={r['audio_s']}s RTF={r['rtf_wall']} chunks={r['chunks']} "
              f"vram_peak={r['vram']['peak_mb']}MB", flush=True)

    result["final"] = vram()
    path = os.path.join(args.outdir, "result.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n=== saved {path} ===", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
