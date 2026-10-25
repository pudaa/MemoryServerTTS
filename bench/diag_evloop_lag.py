"""判定 EVLOOP 卡顿的真实成因：是"循环被长时间独占"还是"循环被唤醒晚了"

内置监控 _event_loop_lag_monitor 的做法是：
    t0 = perf_counter(); await asyncio.sleep(0.25); lag = (now - t0 - 0.25)

它其实无法区分两种完全不同的情况：
  A) 事件循环真的被某段同步代码**独占**了 1.8s（那期间什么都不能处理）
  B) 循环没被独占，只是进程整体被 CPU 抢占（GIL 竞争/GC），
     sleep 的**唤醒**推迟了 —— 期间其它任务仍可能被调度

判别方法：同时跑两个探针
  1. `time.sleep(0.25)` 的墙钟偏差 —— 与内置一致，反映"唤醒延迟"
  2. 一个**自增计数**的密集协程 —— 若循环被独占，计数会停住；
     若只是唤醒晚，计数在同样区间内仍会持续增长
另外记录 lag 发生时是否有并发的 HTTP 请求能及时得到响应。
"""
import asyncio
import time
import socket
import threading
import json

SAMPLE = 0.25
DURATION = 22.0

results = []
tick = {"n": 0, "stop": False}


async def ticker():
    """密集自增：只要能抢到执行，就说明循环没被长占"""
    while not tick["stop"]:
        tick["n"] += 1
        await asyncio.sleep(0)


async def lag_probe():
    t_end = time.perf_counter() + DURATION
    while time.perf_counter() < t_end:
        n0 = tick["n"]
        t0 = time.perf_counter()
        await asyncio.sleep(SAMPLE)
        lag = (time.perf_counter() - t0 - SAMPLE) * 1000
        results.append((round(t0, 3), round(lag, 1), tick["n"] - n0))


def hit_health(port=8000, mark=None):
    """后台线程：打一次健康检查，记录耗时（若循环被独占，健康检查会变慢）"""
    try:
        t0 = time.perf_counter()
        s = socket.create_connection(("127.0.0.1", port), timeout=10)
        s.sendall(b"GET /api/v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        s.recv(500)
        s.close()
        print(f"    [health] 在 {mark} 触达，耗时 {(time.perf_counter()-t0)*1000:.0f}ms")
    except Exception as e:
        print(f"    [health] {mark} 失败: {type(e).__name__}")


def fire_stream(text):
    """后台线程：发起一次流式合成（制造负载）"""
    body = json.dumps({"text": text}).encode()
    s = socket.create_connection(("127.0.0.1", 8000), timeout=180)
    s.settimeout(180)
    s.sendall(
        f"POST /api/v1/tts/synthesize-stream HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n".encode() + body
    )
    first = None
    total = 0
    t0 = time.perf_counter()
    while True:
        d = s.recv(65536)
        if not d:
            break
        if first is None:
            first = time.perf_counter() - t0
        total += len(d)
    s.close()
    print(f"    [stream] 首包 {first*1000:.0f}ms，共 {total} 字节，用时 {time.perf_counter()-t0:.1f}s")


async def main():
    TEXT = ("That's a really thoughtful question, and I'm glad you asked it. "
            "Let me walk through it step by step. First, it helps to understand "
            "what you're actually trying to achieve, because the best method "
            "depends entirely on your goal.")

    asyncio.create_task(ticker())
    probe = asyncio.create_task(lag_probe())

    await asyncio.sleep(2)          # 先跑 2s 空载基线
    print("  空载基线阶段 ...")
    threading.Thread(target=fire_stream, args=(TEXT,), daemon=True).start()
    await asyncio.sleep(3)
    for i in range(6):
        threading.Thread(target=hit_health, args=(8000, f"{i}"), daemon=True).start()
        await asyncio.sleep(2.0)

    await probe
    tick["stop"] = True

    lags = [r[1] for r in results]
    ticks = [r[2] for r in results]
    print()
    print(f"  采样点数={len(lags)}  最大lag={max(lags):.0f}ms  平均lag={sum(lags)/len(lags):.0f}ms")
    print(f"  每 250ms 内 ticker 自增次数：最小={min(ticks)} 最大={max(ticks)} 平均={sum(ticks)/len(ticks):.0f}")
    print()
    print("  判读：")
    print("   - 若 lag 大的那些采样点里 ticker 仍明显在涨 -> 循环**没被独占**，")
    print("     只是进程被 CPU 抢占/唤醒推迟（GIL 竞争、GC）=> 内置告警偏敏感")
    print("   - 若 lag 大的采样点里 ticker 几乎为 0 -> 循环**确实被独占**")
    print()
    big = [(t, l, c) for t, l, c in results if l > 500]
    for t, l, c in big[:12]:
        print(f"     t={t:7.3f}  lag={l:7.1f}ms  ticker在该区间自增={c}")


if __name__ == "__main__":
    asyncio.run(main())
