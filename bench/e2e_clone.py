"""端到端验证：/tts/clone → 自动转写 → 落盘 → 流式克隆合成 → 清理。

前置：python bench/clone_test_app.py（另一个终端，监听 8011）
本脚本只做客户端，不加载模型。

用法：python bench/e2e_clone.py --ref bench/clone-out/ref_teacher.wav
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8011"


def wait_ping(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = httpx.get(f"{BASE}/ping", timeout=2)
            if r.status_code == 200:
                return r.json()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)
    raise SystemExit("测试服务未就绪（先运行 python bench/clone_test_app.py）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="bench/clone-out/ref_teacher.wav")
    ap.add_argument("--name", default="e2e-教师音色")
    ap.add_argument("--text", default="同学们好，今天我们来学习教育学的基本概念。")
    ap.add_argument("--keep", action="store_true", help="保留登记的音色，不删除")
    args = ap.parse_args()

    if not Path(args.ref).exists():
        raise SystemExit(f"参考音频不存在: {args.ref}")
    print("ping:", wait_ping())

    # ── 1. 登记音色（ICL，不传 transcript → 走 ASR 自动转写）──
    t0 = time.time()
    with open(args.ref, "rb") as f:
        files = {"reference_audio": (Path(args.ref).name, f, "audio/wav")}
        data = {"voice_name": args.name, "language": "Chinese", "prompt_mode": "icl"}
        r = httpx.post(f"{BASE}/api/v1/tts/clone", files=files, data=data, timeout=180)
    print(f"clone: {r.status_code} ({time.time() - t0:.1f}s)")
    if r.status_code != 200:
        raise SystemExit(r.text)
    meta = r.json()
    voice_id = meta["id"]
    print(f"  voice_id={voice_id} dur={meta['ref_duration']}s "
          f"transcript={meta['transcript'][:40]!r}...")

    # ── 2. 流式合成（首次会拉起 sidecar，冷启动约 30-60s）──
    payload = {"text": args.text, "voice": voice_id, "language": "Chinese"}
    t0 = time.time()
    first_ms = None
    total = 0
    with httpx.stream("POST", f"{BASE}/api/v1/tts/synthesize-stream",
                      json=payload, timeout=300) as resp:
        print(f"stream: {resp.status_code} headers_ttfa={resp.headers.get('X-TTS-TTFA-Ms')}")
        if resp.status_code != 200:
            raise SystemExit(resp.read().decode("utf-8", "ignore"))
        for chunk in resp.iter_bytes(16384):
            if first_ms is None:
                first_ms = (time.time() - t0) * 1000
            total += len(chunk)
    wall = time.time() - t0
    audio_s = total / 2 / 24000
    print(f"  first_byte={first_ms:.0f}ms wall={wall:.2f}s bytes={total} "
          f"audio={audio_s:.2f}s rtf={wall / audio_s if audio_s else 0:.2f}x")

    # ── 3. 列表可见性 ──
    voices = httpx.get(f"{BASE}/api/v1/tts/voices", timeout=10).json()["voices"]
    cloned = [v for v in voices if v.get("type") == "cloned"]
    print(f"voices: total={len(voices)} cloned={[v['id'] for v in cloned]}")

    # ── 4. 清理 ──
    if not args.keep:
        d = httpx.delete(f"{BASE}/api/v1/tts/voices/{voice_id}", timeout=10)
        print(f"delete: {d.status_code}")


if __name__ == "__main__":
    main()
