"""压 ICL 前导静音：对照 non_streaming_mode / 参考裁尾 / repetition_penalty / chunk_size。

只做测量。长参考 + append_silence=True 的正文质量最好，但开头会生成数秒静音；
本脚本找"正文质量不变、前导静音变短"的组合。

用法：
    python bench/tune_clone_lead.py --ref <参考.wav> --ref-text "<逐字文本>" \
        --text "<合成文本>" --language Chinese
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
import soundfile as sf  # noqa: E402
import torch  # noqa: E402


def trim_tail_silence(path: str, out: str, thresh: float = 0.01):
    d, sr = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    fr = int(0.02 * sr)
    rms = np.sqrt(np.convolve(d.astype(np.float64) ** 2, np.ones(fr) / fr, mode="same"))
    idx = np.flatnonzero(rms > thresh)
    end = min(len(d), idx[-1] + int(0.05 * sr)) if len(idx) else len(d)
    sf.write(out, d[:end], sr)
    return round(end / sr, 2)


def stats(audio: np.ndarray, sr: int) -> dict:
    fr = int(0.02 * sr)
    rms = np.sqrt(np.convolve(audio.astype(np.float64) ** 2, np.ones(fr) / fr, mode="same"))
    voiced = rms > 0.01
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return {"dur_s": round(len(audio) / sr, 2), "lead_s": 0, "tail_s": 0,
                "inner_gap_s": 0, "voiced_pct": 0}
    gaps, run = [], 0
    for v in voiced:
        if not v:
            run += 1
        else:
            if run:
                gaps.append(run / sr)
                run = 0
    return {
        "dur_s": round(len(audio) / sr, 2),
        "lead_s": round(idx[0] / sr, 2),
        "tail_s": round((len(audio) - idx[-1]) / sr, 2),
        "inner_gap_s": round(max(gaps) if gaps else 0.0, 2),
        "voiced_pct": round(float(voiced.mean()) * 100, 1),
    }


def run(model, *, text, language, ref, ref_text, chunk, temp, nsm, rp):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first = None
    chunks = []
    sr = 24000
    for wav, sr, _ in model.generate_voice_clone_streaming(
        text=text, language=language, ref_audio=ref, ref_text=ref_text,
        xvec_only=False, append_silence=True, temperature=temp,
        chunk_size=chunk, non_streaming_mode=nsm, repetition_penalty=rp,
        max_new_tokens=1024,
    ):
        if first is None:
            first = time.perf_counter() - t0
        chunks.append(np.asarray(wav, dtype=np.float32))
    total = time.perf_counter() - t0
    torch.cuda.synchronize()
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return audio, sr, {"ttfa_ms": round((first or 0) * 1000, 1),
                       "total_s": round(total, 3), "chunks": len(chunks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/qwen-0.6b-base")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-text", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--outdir", default="bench/clone-out/lead")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    ref_trim = os.path.join(args.outdir, "ref_trim.wav")
    trimmed_s = trim_tail_silence(args.ref, ref_trim)
    print(f"ref trimmed tail -> {trimmed_s}s", flush=True)

    from faster_qwen3_tts import FasterQwen3TTS

    print("loading...", flush=True)
    model = FasterQwen3TTS.from_pretrained(
        args.model, device="cuda", dtype=torch.bfloat16,
        attn_implementation="sdpa", max_seq_len=2048,
    )
    model.warmup(prefill_len=120)

    variants = [
        # tag, ref, chunk, temp, nsm, rp
        ("lead_base",   args.ref, 8,  0.9, None, 1.05),
        ("lead_nsm",    args.ref, 8,  0.9, True, 1.05),
        ("lead_trimref", ref_trim, 8, 0.9, None, 1.05),
        ("lead_rep12",  args.ref, 8,  0.9, None, 1.20),
        ("lead_chunk12", args.ref, 12, 0.9, None, 1.05),
    ]

    result = {}
    for tag, ref, chunk, temp, nsm, rp in variants:
        run(model, text=args.text, language=args.language, ref=ref,
            ref_text=args.ref_text, chunk=chunk, temp=temp, nsm=nsm, rp=rp)
        audio, sr, m = run(model, text=args.text, language=args.language, ref=ref,
                           ref_text=args.ref_text, chunk=chunk, temp=temp, nsm=nsm, rp=rp)
        sf.write(os.path.join(args.outdir, f"{tag}.wav"), audio, sr)
        s = stats(audio, sr)
        result[tag] = {**m, **s, "ref": "trim" if ref == ref_trim else "raw",
                       "chunk": chunk, "nsm": nsm, "rp": rp}
        print(f"[{tag}] dur={s['dur_s']}s lead={s['lead_s']}s inner={s['inner_gap_s']}s "
              f"voiced={s['voiced_pct']}% ttfa={m['ttfa_ms']}ms", flush=True)

    with open(os.path.join(args.outdir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved", args.outdir, flush=True)


if __name__ == "__main__":
    main()
