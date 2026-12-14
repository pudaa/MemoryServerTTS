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
  warmup_on_start: true          # 启动后跑一次最小克隆，抵消首次 3.6–22s 初始化
  min_free_vram_mb: 3200         # 拉起 sidecar 前检查空闲显存，不足则拒绝并提示
  sidecar:
    port: 8010
    idle_unload_seconds: 600     # 空闲退出，归还显存
    start_timeout_seconds: 90    # 含模型加载（实测 48s 加载 + 3s 图捕获）
  stream:
    chunk_steps: 8
    max_new_tokens: 4096
```

`prompt_mode=xvec` 的理由：不需要 ASR 转写、不需要人工校对 `ref_text`、参考音频不占上下文（`max_seq_len=2048` 不被挤占）、跨语言更干净。代价是音色还原度略低。**实测性能与 ICL 几乎相同（TTFA 396 vs 417ms，RTF 0.53 vs 0.57），因此默认 xvec 没有性能代价。**

## 2.1 实测结果（2026-10-25，RTX 4060 Laptop 8G，Base 0.6B + CUDA Graph）

参考音频 3.36s（aiden，24kHz），`chunk_size=8`，`max_seq_len=2048`，内容经 ASR 回读确认无串音。

| 指标 | xvec | ICL |
|---|---|---|
| 短文本 TTFA（热态） | **396ms** | 417ms |
| 长文本 TTFA（约 120 词） | **400ms** | 442ms |
| 短文本 RTF_wall | 0.53 | 0.57 |
| 长文本 RTF_wall | **0.49**（38.5s 音频 / 61 片） | 0.49（39.3s / 62 片） |
| 显存 allocated / peak / reserved | 2368 / 2449 / **2834 MB** | 2368 / 2570 / **2834 MB** |
| 换新参考音频的首片 | 430–435ms（**不重复初始化**） | 未测（同路径） |

冷启动：加载 **48.2s** + CUDA Graph 捕获 **3.0s** + 克隆首次预热 **3.6–21.8s**（进程级一次性，测两次分别 21.8s / 3.6s，与 CUDA 懒初始化有关），合计约 **55–73s**。

**结论与设计修正：**
1. 实时性达标：TTFA < 0.45s、RTF ≈ 0.49，长音频边生成边播不会追不上。
2. `prompt_mode` 默认 xvec 成立，且免去 ASR 校对链路。
3. **必须做克隆预热**：首个克隆请求会吃 3.6–22s 的一次性初始化；不预热就会表现为"第一次点克隆卡 20 秒"。`warmup_on_start` 不可省。
4. 首次初始化是**进程级**的，换音色只多 ~40ms，不需要为每个音色付一次。
5. 显存：Base 常驻 2.34GB / reserved 2.83GB；叠加主服务（3.1–3.5GB）后约 **6.3GB reserved**，8GB 上必须依赖空闲退出，且拉起前应检查可用显存。
6. `start_timeout_seconds=90` 与 `idle_unload_seconds=600` 有实测支撑；idle 设得太短会导致反复冷启动。

## 2.2 真人中文授课音频复测（2026-10-25）

参考音频改为 5.9 秒真人授课片段（源 48kHz 立体声，转 24k 单声道），文本与课程转录稿逐字对齐。这条比 TTS 自产参考更能反映真实音色还原度。

| 指标 | xvec | ICL |
|---|---|---|
| 短文本 TTFA（热态） | **408ms** | 455ms |
| 长文本 TTFA | **406ms** | 446ms |
| 短文本 RTF_wall | 0.54 | 0.59 |
| 长文本 RTF_wall | 0.50（29.8s / 47 片） | 0.51（27.9s / 44 片） |
| 显存 peak | 2448 MB | 2647 MB |

- 内容经 ASR 回读全部正确，无参考文本串音。
- 冷启动这次加载 **21.0s**（磁盘缓存已热），与首次 48.2s 的差异说明加载时间在 21–48s 波动；`start_timeout_seconds=90` 留有余量。
- **ICL 的文本必须逐字准确**：直接用 Whisper base 转写会把"隐喻"识别成"演育"；本次用课程转录稿校正后才做 ICL。
- 初步结论：xvec 免文本、稳定；但听感反馈 ICL 的节奏更接近原声。2.3 的调优显示「ICL + 3 秒参考 + 关闭 append_silence」可消除短音频拖长，最终默认模式待试听确认。

## 2.3 短音频拖长/失真调优（2026-10-25）

听感反馈：xvec 音色接近但韵律平缓、语速偏慢；ICL 节奏更像原声，但短音频"略有失真"。客观测量发现 ICL 短句时长 4.8s / 静音 37%（xvec 4.0s / 16%），不是高频失真，而是**停顿与拖尾**。

固定同一短句与同一说话人，做 7 组对照：

| 变体 | 参考 | append_silence | temp | chunk | 时长 | 静音 | 峰值 | TTFA |
|---|---|---|---|---|---|---|---|---|
| xvec_base | 5.9s | — | 0.9 | 8 | 4.40s | 20.0% | 0.535 | 394ms |
| icl_base | 5.9s | 是 | 0.9 | 8 | 9.44s | 66.9% | 0.738 | 451ms |
| icl_nosil | 5.9s | 否 | 0.9 | 8 | 8.72s | 56.9% | 0.504 | 449ms |
| **icl_shortref** | **2.95s** | 是 | 0.9 | 8 | **3.28s** | **7.8%** | 0.898 | 419ms |
| **icl_shortref_nosil** | **2.95s** | 否 | 0.9 | 8 | **3.44s** | **4.0%** | 0.711 | 412ms |
| icl_temp07 | 5.9s | 是 | 0.7 | 8 | 12.56s | 70.6% | 0.742 | 480ms |
| icl_chunk4 | 5.9s | 是 | 0.9 | 4 | 4.40s | 25.6% | 0.664 | 314ms |

结论：

1. **根因是参考音频过长**（5.9s 参考对 4s 目标文本），不是 ICL 模式本身。参考缩到 ~3s 后，时长与静音都回到正常区间。
2. `append_silence=False` 进一步把静音从 7.8% 降到 4.0%，ASR 回读未见串音；短参考本身是完整句子，尾部音素风险低。
3. **降 temperature 反而更差**（12.56s / 70.6%），不要用低温来"求稳"。
4. `chunk_size=4` 有改善（25.6%）但远不如缩短参考。
5. 设计修正：
   - 新增 `ref_target_seconds: 3`；上传时引导裁剪到 **3 秒左右、一两句完整话**，不是越长越好；
   - ICL 默认 `append_silence: false`；
   - 若默认改为 ICL，必须配套「ASR 自动转写 + 可编辑 ref_text」——转写错字会直接污染克隆。

## 2.4 最终默认参数（2026-10-25 定，覆盖 2.3 的短参考结论）

试听后修正：**短参考（2.95s）虽然干净，但失去了原声的抑扬顿挫，听起来"太平缓、不够像人"**；长参考（5.9s）的正文更接近真人。2.3 中"参考越短越好"的结论不成立——它只解决了拖长，牺牲了人味。

进一步测稳定性发现，ICL 短文本的采样波动很大（同一参数）：

| 配置 | 5 次结果（时长 / 前导静音） |
|---|---|
| chunk8 + rp1.05 | 22.0/14.97、20.5/11.71、5.44/1.81、3.92/0.41、6.48/2.19 |
| chunk4 + rp1.05 | 4.24/0.56、14.64/8.97、5.20/1.58、4.40/0.75、4.80/1.77 |
| **chunk4 + rp1.2** | **3.28/0.11、3.76/0.19、4.00/0.20** |

最终默认（写进 `config/tts.yaml`）：

```yaml
clone:
  prompt_mode: icl
  append_silence: true      # 保留参考尾部静音，正文连贯性更好
  stream:
    chunk_steps: 4          # 比 8 稳定，极端长静音样本明显减少
    repetition_penalty: 1.2 # 抑制连续静音 token
  ref_target_seconds: 5     # 参考 5–6 秒效果最好，3 秒会丢韵律
```

- **静音不裁剪**：多次试听确认这是模型对授课停顿的模仿，属于风格而非缺陷；用户接受保留。
- 长文本在最终参数下：26.6s 音频 / RTF 0.622 / 首片 1.23s（首次，含 prompt 预热；热态更低），仍满足实时播放。
- 仍需配套 **ASR 自动转写 + 可编辑 ref_text**（ICL 必需），这一步不能省。
- `xvec` 保留为降级项：不填文本、或参考音频不便转写时使用。

## 2.5 实现状态（2026-10-25，第一版已落地）

| 项 | 状态 |
|---|---|
| 配置开关 `tts.clone.enabled` | ✅ 默认 false，零副作用（不加载模型、不建目录、`/clone`=501） |
| `POST /tts/clone` | ✅ 真实实现：解码校验（时长/语音占比/归一化）→ 落盘 → ICL 缺文本时 ASR 自动转写 |
| `GET /tts/voices` | ✅ 启用时追加 `type:"cloned"`；关闭时仍为 9 个预设 |
| `PATCH` / `DELETE /tts/voices/{id}` | ✅ 改 transcript 会通知 sidecar 失效 prompt 缓存 |
| `src/clone/sidecar.py` | ✅ 独立进程、CUDA Graph、启动预热、空闲自退、PCM 流式 |
| `src/clone/manager.py` | ✅ 按需拉起、显存门槛、健康轮询、逐块代理 |
| 主服务代理分支 | ✅ `/synthesize-stream` 命中克隆音色时转发；`/synthesize` 返回 400 |
| 管理页两个 tab | ✅ 音色克隆（上传/模式/文本）+ 音色管理（试听参考、试合成、改文本、删除） |
| prompt 持久化 | ⬜ 第一版仅进程内缓存，重启后按需重建（约 40ms/音色） |
| 与主 TTS 共存保护 | ✅ `tts.clone.allow_with_main_tts=false`（默认）：主 TTS 已加载时拒绝拉起 sidecar |

端到端实测（轻量 app 只挂 TTS 路由 + ASR，避免与 sidecar 抢显存）：

| 场景 | 首字节 | 总耗时 | 音频 | RTF_wall |
|---|---|---|---|---|
| 首次（含 sidecar 冷启动） | 35.6s | 39.9s | 3.76s | — |
| 热态短句 | 0.82–0.86s | 4.7–5.1s | 3.1–3.8s | 1.35–1.50 |
| 热态长文本（约 120 字） | 0.92s | 19.2s | 28.2s | **0.679** |

短句 RTF >1 是每片固定开销占比高所致（首片 0.8s 已开始播放，3 秒音频多等约 1.5s）；长文本 RTF 0.68，实时播放无压力。若后续要压短句 RTF，可对短文本单独用 `chunk_steps=8`。

## 2.6 与主 TTS 共存（显存互斥）

8GB 显存上同时驻留 CustomVoice(0.6B，含 CUDA Graph 约 3.1–3.5GB) 与 Base(0.6B 约 2.3GB)，
再加 ASR/OCR，总量逼近上限，极易 OOM。因此 sidecar 启动前有两道闸：

1. **显存闸**（原有）：空闲显存 < `tts.clone.min_free_vram_mb`（默认 3200MB）直接拒绝；
2. **互斥闸**（2026-12-14 新增）：若主 TTS 模型已加载且 `tts.clone.allow_with_main_tts=false`（默认），
   拒绝拉起 sidecar，返回可读错误（提示「先停主 TTS，或显式开启 allow_with_main_tts」）。

- 配置项：`config/tts.yaml → tts.clone.allow_with_main_tts`（环境变量 `CLONECONF_ALLOW_WITH_MAIN_TTS`）；
- 服务启动时若「tts 服务开启 + clone 开启 + allow=false」，会打印一条 WARNING 说明该组合下克隆不可用；
- 单测：`tests/test_clone_guard.py`（三个分支：主 TTS 已加载拒绝 / 未加载放行 / allow=true 放行）；
- 只有「关掉主 TTS」或「显式开启 allow 且自行确认显存」两条路，避免默认配置下悄悄吃满显存。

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

## 7. 验收清单

| # | 项目 | 状态 | 结果 |
|---|---|---|---|
| 1 | Base 0.6B 常驻显存（目标 < 2.6GB） | ✅ 2026-10-25 | allocated 2.34GB / peak 2.57GB / reserved 2.83GB |
| 2 | 克隆首片 TTFA（xvec / ICL，目标 < 1s） | ✅ 2026-10-25 | 396ms / 417ms（长文本 400 / 442ms） |
| 3 | 长文本 RTF_wall（目标 < 1.0x） | ✅ 2026-10-25 | 0.49x（38.5s 音频 / 61 片） |
| 4 | 内容正确性（ASR 回读） | ✅ 2026-10-25 | xvec / ICL 四条全部匹配，无参考文本串音 |
| 5 | 客户端取消后 sidecar 释放耗时 | ⬜ 待实现 | — |
| 6 | `enabled=false` 时主 TTS 首片与改造前一致 | ⬜ 待实现 | 基线 0.42–0.50s |
| 7 | sidecar 空闲退出后显存回落、再次拉起可用 | ⬜ 待实现 | — |
| 8 | inline 模式启动日志警告预设音色/instruct 不可用 | ⬜ 延后 | 第一版不做 inline |

脚本：`bench/probe_clone_base.py`；原始数据 `bench/clone-out/result.json`；试听样本 `bench/clone-out/xvec_short_run2.wav`、`icl_short_run1.wav`、`xvec_long.wav`、`icl_long.wav`。

## 8. 回滚

- 代码恢复点：git tag `pre-voice-clone-20261025`（打在本设计文档之前的最后一次提交；设计文档本身不影响代码）。
- 备份位置：`D:\DevVmEnv\conda-backups\memory-tts\20261025-204419\`
  （`environment.yml` / `pip-freeze.txt` / `conda-list.txt` / `*.bundle` / `*-src-*.zip`）。
- 配置回滚：`clone.enabled: false` 即恢复原路径，无需改代码。
