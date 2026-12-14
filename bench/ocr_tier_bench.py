"""OCR 档位基准：同一批图片分别用 PP-OCRv6 各档位跑，输出文本、置信度、耗时。

用途：
  1) 冒烟验证 model_tier 切换（small / medium）在本机 onnxruntime-gpu 下能否正常加载；
  2) 给「small → medium」的延迟代价一个本机实测数字。

用法：
  python bench/ocr_tier_bench.py --tiers small,medium --repeat 2
  python bench/ocr_tier_bench.py --tiers medium --images D:/tmp/essay1.jpg D:/tmp/essay2.jpg

注意：
  - 不给 --images 时自动合成一张**印刷体**测试页，只用于链路冒烟与延迟对比，
    **不能代表手写识别效果**；手写效果请用真实作文/听写样张跑（见 docs/PADDLEOCR_VL_1_8_EVAL_2026-12.md 的实验设计）。
  - 首次跑某个档位会下载该档模型，耗时不计入 inference_ms。
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def synth_page(path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
        font_small = ImageFont.truetype("arial.ttf", 28)
    except Exception:
        font = font_small = ImageFont.load_default()
    lines = [
        "My View on Reading Habits",
        "Reading is one of the most valuable habits in our life.",
        "It opens our minds, improves our vocabulary and thinking skills.",
        "I read for thirty minutes every day after school.",
        "Books help me look at the world in a different way.",
    ]
    y = 140
    for i, ln in enumerate(lines):
        d.text((90, y), ln, fill="black", font=font if i == 0 else font_small)
        y += 96 if i == 0 else 66
    img.save(path)


def run_tier(tier: str, images: list[Path], repeat: int) -> dict:
    os.environ["OCRCONF_MODEL_TIER"] = tier
    from src.ocr.config import OCRConfig
    from src.ocr.engine import OCREngine

    cfg = OCRConfig()
    engine = OCREngine(config=cfg)
    t0 = __import__("time").perf_counter()
    engine.load()
    load_ms = (__import__("time").perf_counter() - t0) * 1000

    out = {
        "tier": tier,
        "det": cfg.detection_model_name,
        "rec": cfg.recognition_model_name,
        "device": engine.actual_device,
        "load_ms": round(load_ms, 1),
        "images": [],
    }
    # 预热一次：首个 predict 会触发 CUDA/ONNX 会话初始化，不能计入计时
    engine.predict_image(str(images[0]))

    for p in images:
        times, last = [], None
        for _ in range(max(1, repeat)):
            last = engine.predict_image(str(p))
            times.append(float(last.get("processing_time_ms") or 0))
        out["images"].append(
            {
                "file": p.name,
                "text_len": len(last.get("text") or ""),
                "avg_conf": last.get("avg_confidence"),
                "inference_ms_avg": round(sum(times) / len(times), 1),
                "first_line": ((last.get("lines") or [""])[0])[:70],
            }
        )
    engine.unload()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="small,medium")
    ap.add_argument("--images", nargs="*", default=None)
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()

    # 合成图必须落在仓库内：本机沙箱只允许写工作区（%TEMP% 与既有子目录可能被拒）
    # 用仓库根下新建的目录，避免碰 logs/ documents/ 等既有目录的 ACL
    tmpdir = Path(__file__).resolve().parents[1] / ".ocr-bench"
    tmpdir.mkdir(parents=True, exist_ok=True)
    if args.images:
        images = [Path(p) for p in args.images]
        missing = [str(p) for p in images if not p.exists()]
        if missing:
            print(json.dumps({"error": f"图片不存在: {missing}"}, ensure_ascii=False))
            return 2
    else:
        p = tmpdir / "synthetic_print_page.png"
        synth_page(p)
        images = [p]

    results = []
    for tier in [t.strip() for t in args.tiers.split(",") if t.strip()]:
        try:
            results.append(run_tier(tier, images, args.repeat))
        except Exception as e:  # noqa: BLE001
            results.append({"tier": tier, "error": f"{type(e).__name__}: {e}"})
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
