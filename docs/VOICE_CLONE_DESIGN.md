# 音色克隆设计（未实现，2026-10-25 立项）

> 定位：**补齐项目缺陷的附属能力，不是重点功能**。
> 原则：默认完全关闭，不加载 Base、不改变任何现有 TTS 路径；只有显式开启才引入新进程/新模型。
> 前置约束见 `CONSTRAINTS.md` M3；改造前恢复点见文末。

---

## 1. 三种运行形态

| `clone.enabled` | `clone.mode` | 主进程模型 | 克隆能力 | 显存 |
|---|---|---|---|---|
| `false`（默认） | — | CustomVoice（现状） | 无：`/clone` 返回 501，`/voices` 不含克隆 | 3.1–3.5GB |
| `true` | `sidecar`（默认） | CustomVoice 不变 | 由独立进程提供，按需启动/空闲退出 | 平时不变，克隆时 +~2.3GB |
| `true` | `inline` | **Base 替代** CustomVoice | 本进程直接提供 | 与现状持平 |

`sidecar` 是推荐形态：主服务的模型、`model_lock`、预热、现有端点全部不动，只增加一条本地流式代理。
`inline` 用于"临时整机切到克隆模式"：省显存，但**预设音色与 instruct 均不可用**，启动日志必须显式警告。

## 2. 配置草案（`config/tts.yaml`）

```yaml
clone:
  enabled: false                 # 总开关：false 时完全不触碰 Base
  mode: sidecar                  # sidecar | inline
  prompt_mode: xvec              # xvec（默认，免 ref_text）| icl（需逐字文本）
  model_path: ./models/qwen-0.6b-base
  max_ref_seconds: 15            # 参考音频上限（官方建议 3s 起）
  min_ref_seconds: 1.5
  sidecar:
    port: 8010
    idle_unload_seconds: 600     # 空闲退出，归还显存
    start_timeout_seconds: 90    # 含模型加载
  stream:
    chunk_steps: 8
    max_new_tokens: 4096
```

`prompt_mode=xvec` 的理由：不需要 ASR 转写、不需要人工校对 `ref_text`、参考音频不占上下文（`max_seq_len=2048` 不被挤占）、跨语言更干净。代价是音色还原度略低。ICL 作为可选增强。

## 3. 数据布局

```
voices/<voice_id>/
├── meta.json      # name / language / created_at / prompt_mode / ref_duration / model / ref_sha256 / use_count
├── ref.wav        # 参考音频（统一转 24k 单声道，保留原始上传文件可选）
└── prompt.pt      # torch.save 的 clone prompt（CPU 张量）
```

- 目录整体写入：先写 `<id>.tmp/`，完成后 `os.replace`（沿用 D4 的原子写入思路）。
- `prompt.pt` 与模型版本、`prompt_mode`、`ref_sha256` 绑定；任一不符即视为失效，需重建。
- 主服务只读 `meta.json`；`prompt.pt` 由 Base 侧加载。

## 4. 接口

| 方法 | 路径 | 行为 |
|---|---|---|
| `POST` | `/api/v1/tts/clone` | 上传参考音频 → 校验（时长/采样率/静音/削波）→ 建 prompt → 落盘。`enabled=false` 返回 **501** |
| `GET` | `/api/v1/tts/voices` | 合并内置 + 克隆；`enabled=false` 时克隆列表为空 |
| `DELETE` | `/api/v1/tts/voices/{id}` | 删除目录（含 prompt） |
| `PATCH` | `/api/v1/tts/voices/{id}` | 仅改 name/语言等元数据，不重建 prompt |
| `POST` | `/api/v1/tts/synthesize-stream` | `voice` 命中克隆 → 路由到 Base（sidecar 代理或本进程），其余走 CustomVoice |

克隆请求**不需要流式**（一次性低频操作）；合成本身必须流式，Base 侧用 `generate_voice_clone_streaming`。

## 5. sidecar 协议（同机、仅 127.0.0.1）

```
GET  /health                     → {ready, model, vram_mb}
POST /prompt                     → 建 prompt（body: ref 路径 + mode）→ voice_id
POST /synthesize-stream         → 与主服务同名端点同参数，返回裸 PCM
```

- 主服务按需拉起 sidecar：首次请求等待模型加载（20–40s），UI 明示"首次克隆较慢"。
- 空闲 `idle_unload_seconds` 后进程退出；下次请求重新拉起。
- 主服务代理时**逐块转发**，不缓冲整段（保持首片延迟）。
- sidecar 崩溃/超时：主服务返回 503 并附明确原因，**不重试到无限等待**，不影响主 TTS。

## 6. 行为边界

- `instruct`：Base 不支持。克隆音色收到 `instructions` 时**显式忽略并在响应头 `X-TTS-Warning` 说明**，不得静默。
- 确定性：`generate_voice_clone_streaming` 没有 `generator` 参数，同一文本重复生成可能有细微差异；默认接受，不为此引入缓存。
- 长文本：`max_new_tokens` 不得超静态 KV 的 `max_seq_len`（2048），否则静默截断；xvec 模式下可用余量接近 CustomVoice。
- 并发：sidecar 有自己的锁；主服务 `model_lock` 不覆盖 sidecar 请求。

## 7. 验收清单（模型到位后执行）

1. Base 0.6B 单独加载的常驻显存（目标 < 2.6GB）。
2. 克隆首片 TTFA（xvec / ICL 各一组，目标 < 1s）。
3. 长文本 RTF_wall（目标 < 1.0x，能边生成边播）。
4. 客户端取消后 sidecar 释放耗时。
5. `enabled=false` 时：不加载 Base、`/clone`=501、主 TTS 首片与改造前一致。
6. sidecar 空闲退出后显存回落；再次拉起可用。
7. inline 模式启动日志明确警告"预设音色/instruct 不可用"。

## 8. 回滚

- 代码恢复点：git tag `pre-voice-clone-20261025`（打在本设计文档之前的最后一次提交；设计文档本身不影响代码）。
- 备份位置：`D:\DevVmEnv\conda-backups\memory-tts\20261025-204419\`
  （`environment.yml` / `pip-freeze.txt` / `conda-list.txt` / `*.bundle` / `*-src-*.zip`）。
- 配置回滚：`clone.enabled: false` 即恢复原路径，无需改代码。
