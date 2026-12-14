# MemoryServerTTS 约束与约定文档（CONSTRAINTS）

> 本文件记录项目在演进过程中确立的**必须遵守的架构/模型/接口/性能约束**。
> 修改相关代码前请先通读本文件；新增约束时在此登记。
> 约束编号：`C`=架构、`M`=模型、`G`=生成与校验、`D`=词库缓存、`A`=接口契约、`P`=性能并发、`T`=测试。

---

## C 架构约束

### C1. TTS 服务端不注入任何情绪/风格指令

- **内容**：TTS 服务端**不得**在生成时自行附加 `instructions`（如"中性语调"）。`instruct` 参数完全由业务侧（听写模块、对话模块）传入，服务端只做透传。
- **为什么**：需要什么情绪由**业务场景**决定；服务端无法判断一个短文本（如 `well`）是听写单词还是日常对话中的一句话。这是其他模块的职责。
- **怎么做**：`src/tts/model_loader.py` 的 `generate()` 只使用调用方传入的 `instructions`；`src/dictation/generator.py` 的 `synth_fn` 只透传 `instruct`。
- **违反后果**：跨业务污染情绪风格；听写模块传入的专门指令被覆盖。

### C2. 单词语音判定是服务端唯一的自动分类依据

- **内容**：短/长文本分治的判定**只能**使用 `is_single_word()`（剥离尾部标点后 1 个词、无内部空白、长度 ≤ `verify_text_threshold`）。不得退化为"字符数 ≤ N 即视为单词"。
- **为什么**：字符数阈值会把短句（如 "Hello. This is a speed benchmark test."）误判为单词，使其承受不必要的严格 ASR 校验与确定性解码。
- **违反后果**：短句生成质量降级、延迟增加。

## M 模型约束

### M1. 0.6B 模型不支持 `instruct`（静默丢弃）

- **内容**：qwen_tts 包对 `tts_model_size == "0b6"` 的模型强制 `instruct = None`。带指令的请求在 0.6B 上**不会报错**，但指令被静默丢弃。
- **怎么做**：带 `instruct` 的场景（词库预生成）必须使用 1.7B；0.6B 仅作无指令降级兜底。词库 CLI 通过 `TTSCONF_MODEL_PATH` 强制 1.7B；服务端在 0.6B + instruct 时通过 `X-Dict-Warning` / 日志提示。

### M2. 模型按场景分工：0.6B 是对话默认，1.7B 仅用于 instruct 场景

- **内容**：`config/tts.yaml` 默认 `model_path: ./models/qwen-0.6b`（对话朗读，配 `backend: faster`）；`fallback_model_path` 同为 0.6B。需要 `instruct` 风格控制的场景（听写词库预生成）**必须显式切 1.7B**：`QWEN_TTS_MODEL_PATH=./models/qwen-1.7b` 或 `TTSCONF_MODEL_PATH`。
- **为什么**：0.6B + CUDA Graph 比 1.7B 快约 20–25%，省约 2GB 显存，与 ASR/OCR 同进程共存更安全（完整服务峰值 3.1–3.5GB / 8188MB）。
- **历史说明**：2026-08 曾规定"1.7B 主模型 / 0.6B 仅降级"；2026-09 落地 CUDA Graph 后改为按场景分工，两者不再是主备关系。读到旧文档的相反表述即为历史叙述。
- **违反后果**：默认改用 1.7B 会挤占显存余量（本机还要与 Memory 后台服务共存）；用 0.6B 跑 instruct 会被静默丢弃（见 M1）。

### M3. 音色克隆必须使用 Base 模型，且 Base 不支持 instruct

- **内容**：CustomVoice（当前的 `models/qwen-0.6b`、`qwen-1.7b`）只能使用内置 speaker，**不能克隆**。克隆必须加载 `Qwen3-TTS-12Hz-{0.6B,1.7B}-Base`（官方能力：3 秒参考音频快速克隆）。本地仓库与 HF/ModelScope 默认缓存当前都没有 Base 权重。
- **能力差异（官方能力表，已核实）**：
  | 能力 | CustomVoice | Base |
  |---|---|---|
  | 克隆 | ❌ | ✅ |
  | 流式 | ✅ | ✅ |
  | instruct | ✅（0.6B 会被静默丢弃，见 M1） | ❌ |
- **接口**：`create_voice_clone_prompt(ref_audio, ref_text, x_vector_only_mode)` 预计算并复用；`generate_voice_clone`；faster 后端的 `generate_voice_clone_streaming`（chunk_size 默认 12，带 25 帧左上下文）。**注意 `generate_voice_clone_streaming` 没有 `generator` 参数**，克隆流式不能照搬 custom_voice 流式的确定性 seed 方案。
- **模式差异**：ICL（`x_vector_only_mode=False`）要求 `ref_text` 与参考音频**逐字对应**，否则会把参考文本念出来；`x_vector_only_mode=True` 免 `ref_text`，但音色还原度下降（换来更干净的跨语言切换）。
- **约束**：克隆音色的 `instruct` 请求必须**显式降级并提示**，不得静默丢弃；克隆 prompt 落盘必须与模型版本、ICL/xvec 模式、参考音频 hash 绑定（参照 D1 的版本化思路）。
- **未决（2026-10-25）**：8GB 上 Base 与 CustomVoice 是否同进程常驻，必须实测显存后再定；在结论出来之前不得把双模型常驻写进配置默认值。

#### M3.1 第一版实现约束（sidecar，2026-10-25）

- **只支持 `mode=sidecar`**：主进程**不得**加载 Base 模型；`inline` 未实现。
- **`enabled=false` 必须零副作用**：不加载模型、不启动进程、不创建 `voices/`、`/clone` 返回 501、`/voices` 仍为 9 个预设。
- **拉起前检查显存**（`min_free_vram_mb`）：不足返回 503，不得硬上导致 OOM。
- **prompt 只在 sidecar 内存缓存**（第一版不落盘 `prompt.pt`）；`transcript` 修改或音色删除后必须调 `/invalidate` 让缓存失效。
- **克隆音色只走 `/synthesize-stream`**：`/synthesize` 返回 400，避免整段生成拖长首字延迟。
- **空闲退出**：sidecar 超过 `idle_unload_seconds` 无请求必须自行退出并归还显存；主服务不主动常驻它。

### M4. 短文本失败的根因是语音码 EOS 缺失

- **内容**：模型停止依赖输出 `codec_eos_token_id`；短文本失败时 EOS 不出现，生成会跑满 `max_new_tokens`。因此**单词语音解码必须限制** `max_new_tokens`（默认 512）并提高 `repetition_penalty`（默认 1.2），禁止回退到 `generation_config.json` 的 8192。
- **为什么**：8192 帧（12Hz ≈ 10 分钟量级）会产生长段无意义音节（"嗯嗯啊啊"）。

## G 生成与校验约束

### G1. 短/长文本策略不得互相混淆

- 单词语音：确定性解码（`decoding.short`）+ ASR 校验闭环 + 换 seed 重试（`verification.max_retries`）。
- 短句/长文本：随机采样（`decoding.long`）+ 轻量时长校验 + 重试 `long_max_retries` 次。
- 校验仅在 `verify is not False` 时启用；`verify=true` 强制校验**仅对单词语音生效**。

### G2. ASR 校验只保证内容正确，不保证质量

- **内容**：ASR 回读通过只代表"音频可被识别为目标单词"，不代表风格中性、无噪声、清晰。质量由 `quality_score`（置信度 0.7 + 时长 0.3）刻画，由管理员通过 `/admin` 词库管理反馈迭代。
- **怎么做**：不要因为"ASR 已通过"就认为音频质量达标；词条必须携带 `quality_score` 供管理员判断。

### G3. 宽松匹配是设计决策，不得随意收紧

- **内容**：校验匹配允许去空格子串包含 / 互为子串 / 编辑距离 ≤ 1（容忍 `ahead ↔ "a head" ↔ "Mm-hmm, ahead."`）。
- **为什么**：Whisper 对极短音频的分词/幻觉前缀是常态，严格匹配会造成误杀与无谓重试。
- **怎么做**：如需收紧，须先评估误杀率并更新 `tests/test_tts_verifier.py`。

### G4. ASR 中文输出统一简体

- **内容**：Whisper 的中文输出经常是繁体（base 模型尤甚）。`ASRModelManager.transcribe` 在 `language` 为 `zh*` 时，出口统一用 `zhconv` 转 `zh-cn`；明确指定中文时额外加简体 `initial_prompt` 引导。
- **为什么**：① ASR 页面不该输出繁体；② 克隆 ICL 的 `ref_text` 若为繁体，与目标简体文本字面不一致，会影响文本-语音对齐（同音但字形不同）。
- **边界**：繁转简**不能修错字**（如「隐喻」→「演育」），克隆的 `ref_text` 仍必须人工核对。
- **缺库降级**：`zhconv` 未安装时原样返回，不阻断转写。

## D 词库缓存约束

### D1. 缓存 key 必须包含 instruct 与 gen_config_version

- **内容**：`cache_key = hash(word | voice | language | instruct | gen_config_version)`。不同指令（不同情绪风格）= 不同音频，**不得共用条目**；`gen_config_version` 对生成配方（模型路径 + `decoding.short` + 校验参数 + 布局版本）自动哈希。
- **怎么做**：新增影响生成结果的参数时，必须纳入 key 或 `gen_config_version` 的哈希输入。

### D2. 配置变更即换代，禁止手动清缓存绕行

- **内容**：修改 `decoding.*` / `verification.*` / `model_path` 后，`gen_config_version` 变化，旧条目自然 miss 并按需重生成。**不要**通过手动删除 `word-cache/` 来"处理"缓存问题。
- **为什么**："升级即换代"是有意的机制设计；手动清理会破坏增量生成与审计。

### D3. 听写接口宁缺毋滥

- **内容**：`/api/v1/dictation/audio` 与预生成中，若所有候选均未通过校验 → 返回 `502` 且**不入缓存**。
- **为什么**：坏音频沉淀进缓存比请求失败更糟；听写场景的正确性承诺是产品底线。

### D4. 缓存写入必须原子

- **内容**：先写 `<key>.wav.tmp` / `<key>.json.tmp`，再 `os.replace`；`soundfile.write` 必须显式 `format="WAV"`（旧版 soundfile 无法从 `.wav.tmp` 后缀推断格式）。
- **为什么**：并发请求不得读到半个文件。

### D5. 条目元数据字段

- 每条目 JSON 必须含：`key / word / voice / language / instruct / gen_config_version / seed / verified / asr_text / avg_logprob / quality_score / duration / generated_at / served_count / bad_flags / bad_reason`。
- `bad_flags` 非空时该条目**不再对外服务**；重新生成成功（`save` 覆盖）自动清除 bad 标记。

## A 接口契约约束

### A1. 向后兼容

- `/api/v1/tts/synthesize` 默认返回 WAV 流（新增参数 `verify/seed/include_meta` 均为可选）；校验信息放 `X-TTS-*` 响应头；`include_meta=true` 才返回 JSON。
- `generate()` 返回 3 元组 `(wavs, sr, meta)`——**所有调用点必须适配 3 元组**，不得解包 2 元组。

### A2. 音色-语言匹配

- `voice` 留空时按 `language` 自动匹配母语音色（English→aiden、Chinese→vivian、Japanese→ono_anna、Korean→sohee）；`/api/v1/tts/voices` 列表必须与模型 README 官方清单一致（Ryan/Aiden 英文、Ono_Anna 日文女声等），**不得**自行杜撰音色或错标语言。

### A3. 音频 URL

- `/tts-audio/*` 静态挂载依赖服务启动时 mount；新增返回 `audioUrl` 的接口必须确认对应目录已挂载。

## P 性能与并发约束

### P1. 所有 TTS/词库生成必须持有 model_lock

- 服务内任何调用 `generate_custom_voice` 的路径（在线合成、单词语音校验、词库生成/重生成/后台任务）都必须在 `app.state.model_lock` 内执行（ASR 校验也在锁内，防 GPU 并发 OOM）。
- 后台批量任务**逐词获取/释放锁**（每个词生成后 `await asyncio.sleep(0)` 让出事件循环），避免饿死在线请求。

### P2. 大批量预生成用 CLI，不用服务内后台任务

- 词库预生成首选 `python -m src.dictation.pregenerate`（独立进程，不占在线 GPU/锁）；管理页批量预生成仅用于小批量（几十词以内）。

## S 服务级开关

### S1. `services.yaml` 只用于腾显存，不是功能开关

- **内容**：`config/services.yaml` 的 `tts/asr/pronunciation/ocr/dictation` 默认全部 `true`。这是给测试/演示临时腾显存用的，**生产环境不得关闭**——它们是项目的核心服务。
- **怎么做**：关闭后启动不加载对应模型；接口返回 503，body 含 `service` / `enabled=false`。

### S2. 关闭必须"不加载 + 明确 503"，不能半加载

- **内容**：`services.x=false` 时不仅接口要拦，模型也不得加载（否则省显存的目的落空）。
- **怎么做**：`src/server.py` 启动阶段按开关条件实例化；`asr/ocr/pronunciation/dictation` 由中间件拦截，TTS 在路由内部判断。

### S3. TTS 关闭不得影响克隆音色

- **内容**：`services.tts=false` 只关闭 CustomVoice 主路径（`/synthesize*` 非克隆），克隆音色仍走 `/synthesize-stream` → sidecar。
- **怎么做**：TTS 开关判断放在克隆分支**之后**；`/voices`、`/clone` 不依赖 CustomVoice，不受影响。
- **依赖提醒**：`pronunciation` 的音素评价依赖 `asr`（关闭 ASR 时返回 503）；`dictation` 未命中缓存时依赖 `tts`（缓存命中仍可服务）。

### S4. 主 TTS 与音色克隆不得默认同时驻留

- **内容**：8GB 显存上 CustomVoice(0.6B) 与 Base(0.6B) 同时驻留会逼近上限。`tts.clone.enabled=true` 时，
  若主 TTS 已加载且 `tts.clone.allow_with_main_tts=false`（默认），克隆 sidecar **必须拒绝启动**并给出可读原因。
- **怎么做**：`CloneManager` 启动前检查 `tts.clone.min_free_vram_mb`（显存闸）与
  `allow_with_main_tts`（互斥闸，由 `server.py` 注入 `main_tts_loaded` 回调）。启动日志在两者同时开启时打 WARNING。
- **不要**：不要为了省事把 `allow_with_main_tts` 默认改成 true；确需同跑时由使用者显式开启并自担 OOM 风险。

## T 测试约束

### T1. 校验/判定逻辑变更必须更新并跑通测试

- `tests/test_tts_verifier.py`（19 用例）、`tests/test_dictation_cache.py`（21 用例）、`tests/test_tts_model_loader.py`（10 用例）覆盖校验匹配、缓存、单词语音判定。
- 运行：`python -m unittest discover -s tests -p "test_*.py"`（约 6 秒，无需 GPU）。

### T2. 新约束登记

- 本文件与代码同步演进；新增影响架构/接口/缓存的决策时，在本文件登记并更新 `docs/API_DOCUMENTATION.md` 与 `docs/PROJECT_DOCUMENTATION.md` 对应章节。
