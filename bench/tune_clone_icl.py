"""ICL 克隆短音频失真调优：对照 append_silence / 参考长度 / temperature / chunk_size。

只做测量，不接入服务。文本与参考音频由命令行传入（避免把个人音频文本写进仓库）。

用法：
    python bench/tune_clone_icl.py \
        --ref-long <长参考.wav> --ref-text-long "<长参考逐字文本>" \
        --ref-short <短参考.wav> --ref-text-short "<短参考逐字文本>" \
        --text "<要合成的短句>" --language Chinese

每个变体跑两次，取第二次（热态）落盘；同时打印时长、静音占比、峰值、TTFA。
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


def stats(audio: np.ndarray, sr: int) -> dict:
    frame = int(0.02 * sr)
    rms = np.sqrt(np.convolve(audio.astype(np.float64) ** 2, np.ones(frame) / frame, mode="same"))
    return {
        "dur_s": round(len(audio) / sr, 2),
        "peak": round(float(np.max(np.abs(audio))), 3),
        "silence_pct": round(float((rms < 0.005).mean()) * 100, 1),
    }


def run(model, *, text, language, ref, ref_text, xvec, append_silence,
        temperature, chunk_size, max_new_tokens):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first = None
    chunks = []
    sr = 24000
    for wav, sr, _ in model.generate_voice_clone_streaming(
        text=text, language=language, ref_audio=ref, ref_text=ref_text,
        xvec_only=xvec, append_silence=append_silence,
        temperature=temperature, chunk_size=chunk_size,
        max_new_tokens=max_new_tokens,
    ):
        if first is None:
            first = time.perf_counter() - t0
        chunks.append(np.asarray(wav, dtype=np.float32))
    total = time.perf_counter() - t0
    torch.cuda.synchronize()
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return audio, sr, {
        "ttfa_ms": round((first or 0) * 1000, 1),
        "total_s": round(total, 3),
        "chunks": len(chunks),
        **stats(audio, sr),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/qwen-0.6b-base")
    ap.add_argument("--ref-long", required=True)
    ap.add_argument("--ref-text-long", required=True)
    ap.add_argument("--ref-short", required=True)
    ap.add_argument("--ref-text-short", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--outdir", default="bench/clone-out/tune")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    from faster_qwen3_tts import FasterQwen3TTS

    print("loading...", flush=True)
    model = FasterQwen3TTS.from_pretrained(
        args.model, device="cuda", dtype=torch.bfloat16,
        attn_implementation="sdpa", max_seq_len=2048,
    )
    model.warmup(prefill_len=120)

    variants = [
        # tag, ref, ref_text, xvec, append_silence, temperature, chunk_size
        ("xvec_base",        args.ref_long,  args.ref_text_long,  True,  True,  0.9, 8),
        ("icl_base",         args.ref_long,  args.ref_text_long,  False, True,  0.9, 8),
        ("icl_nosil",        args.ref_long,  args.ref_text_long,  False, False, 0.9, 8),
        ("icl_shortref",     args.ref_short, args.ref_text_short, False, True,  0.9, 8),
        ("icl_shortref_nosil", args.ref_short, args.ref_text_short, False, False, 0.9, 8),
        ("icl_temp07",       args.ref_long,  args.ref_text_long,  False, True,  0.7, 8),
        ("icl_chunk4",       args.ref_long,  args.ref_text_long,  False, True,  0.9, 4),
    ]

    result = {}
    for tag, ref, ref_text, xvec, sil, temp, chunk in variants:
        # 第一次预热该 prompt/参数组合，第二次取结果
        run(model, text=args.text, language=args.language, ref=ref, ref_text=ref_text,
            xvec=xvec, append_silence=sil, temperature=temp, chunk_size=chunk,
            max_new_tokens=1024)
        audio, sr, m = run(
            model, text=args.text, language=args.language, ref=ref, ref_text=ref_text,
            xvec=xvec, append_silence=sil, temperature=temp, chunk_size=chunk,
            max_new_tokens=1024,
        )
        import soundfile as sf
        sf.write(os.path.join(args.outdir, f"{tag}.wav"), audio, sr)
        result[tag] = {**m, "ref": "long" if ref == args.ref_long else "short",
                       "append_silence": sil, "temperature": temp, "chunk_size": chunk}
        print(f"[{tag}] dur={m['dur_s']}s sil={m['silence_pct']}% peak={m['peak']} "
              f"TTFA={m['ttfa_ms']}ms chunks={m['chunks']}", flush=True)

    path = os.path.join(args.outdir, "result.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
