# MemoryServerTTS

基于 **Qwen3-TTS** + **Faster-Whisper** + **PaddleOCR** 的 AI 语音与视觉服务平台，为英语学习 APP 提供四大核心能力。

## 快速开始

```powershell
# 1. 环境
conda create -n memory-tts python=3.12 -y
conda activate memory-tts

# 2. 依赖
pip install -r requirements.txt

# 3. 启动
python main.py
```

管理后台: http://localhost:8000/admin | API 文档: http://localhost:8000/docs

## 项目结构

```
MemoryServerTTS/
├── main.py                       # 启动入口
├── requirements.txt              # Python 依赖
├── config/
│   ├── tts.yaml                  # TTS 配置（解码策略/校验闭环/词库缓存）
│   └── ocr.yaml                  # OCR 配置
├── src/
│   ├── server.py                 # FastAPI 主入口
│   ├── common/                   # 公共基础设施
│   │   ├── base_config.py        # 统一配置基类
│   │   └── logging.py            # 统一日志 [MODULE] 前缀
│   ├── tts/                      # TTS 文本转语音（含单词语音校验闭环）
│   ├── asr/                      # ASR 语音识别
│   ├── pronunciation/            # 发音评价
│   ├── ocr/                      # OCR 文字识别
│   ├── dictation/                # 🔥 听写词库缓存（预生成/管理/CLI）
│   └── dashboard/                # 管理后台
├── models/
│   ├── qwen-0.6b/                # TTS 默认（对话朗读，faster/CUDA Graph）
│   └── qwen-1.7b/                # 需要 instruct 时切换（听写词库预生成）
├── tests/                        # 单元测试（无需 GPU）
├── word-cache/                   # 🔥 听写词库缓存（运行时生成）
└── docs/                         # 详细文档
```

## API 总览

| 方法 | 路径 | 模块 | 说明 |
|------|------|------|------|
| `GET` | `/api/v1/health` | 系统 | 健康检查 |
| `GET` | `/admin` | 面板 | 管理后台（含词库管理） |
| `GET` | `/api/v1/tts/voices` | TTS | 音色列表（启用克隆时含 `type:"cloned"`） |
| `POST` | `/api/v1/tts/clone` | 克隆 | 登记克隆音色（默认关闭，返回 501） |
| `POST` | `/api/v1/tts/synthesize` | TTS | 文本合成语音（整段 WAV） |
| `POST` | `/api/v1/tts/synthesize-stream` | TTS | 🔥 流式合成（裸 PCM，首片 ~0.5s，对话朗读用） |
| `GET` | `/api/v1/dictation/audio` | 词库 | 🔥 听写单词音频（缓存感知） |
| `POST` | `/api/v1/dictation/pregenerate` | 词库 | 🔥 批量预生成（管理端） |
| `POST` | `/api/v1/asr/transcribe` | ASR | 语音转文字 |
| `POST` | `/api/v1/pronunciation/phoneme-score` | 发音 | 音素评价（仅需文本） |
| `POST` | `/api/v1/pronunciation/score` | 发音 | MFCC+DTW 评价 |
| `POST` | `/api/v1/ocr/scan` | OCR | 图片文字提取 |
| `POST` | `/api/v1/ocr/scan-file` | OCR | 文档文字提取 |
| `GET` | `/api/v1/ocr/health` | OCR | OCR 状态 |

## 听写词库（Phase 2）

听写模块通过 `GET /api/v1/dictation/audio?word=ahead&instruct=...` 获取单词音频：缓存命中零生成延迟，未命中自动生成并回填（best-of-N + ASR 校验）。批量预生成：

```bash
python -m src.dictation.pregenerate --file words.txt --best-of 5
```

管理员在 `/admin` → 词库管理页试听 / 标记 bad / 重新生成。缓存 key 含 `gen_config_version`，升级生成配置即自动换代。

## 服务开关（仅测试/演示用）

`config/services.yaml` 可临时关闭 `tts` / `asr` / `pronunciation` / `ocr` / `dictation`，默认全部启用。

- 关闭的服务**不加载模型**，接口返回 503（"暂时未启用"）；
- `services.tts: false` 只影响 CustomVoice 主合成，**克隆音色仍可用**；
- **显存互斥**：主 TTS 已加载时，克隆 sidecar 默认拒绝启动（`tts.clone.allow_with_main_tts: false`），
  避免 8GB 显存被 CustomVoice(0.6B) 与 Base(0.6B) 两个模型同时占满；确需同跑要显式置 true；
- 生产环境不要关闭这些核心服务，只在测试克隆/演示时临时使用。

## 模型配置

| 模块 | 模型 | 显存 | 配置方式 |
|------|------|------|----------|
| TTS（对话朗读，默认） | Qwen3-TTS 0.6B CustomVoice + CUDA Graph（`faster` 后端） | ~2.3GB | `config/tts.yaml` 的 `backend` / `model_path` |
| TTS（需 instruct） | Qwen3-TTS 1.7B CustomVoice | ~3.4GB | `QWEN_TTS_MODEL_PATH=./models/qwen-1.7b` 或改 yaml |
| ASR | Faster-Whisper base | ~1GB | `WHISPER_MODEL_SIZE` 环境变量 |
| OCR | PP-OCRv6 Medium（手写场景默认） | ~0.5GB | `config/ocr.yaml` 或 `OCRCONF_MODEL_TIER` |
| 发音 | G2P + ASR | 复用 ASR | — |

> 0.6B 不支持 `instruct`（会被静默丢弃），带指令的场景必须切 1.7B。详见 `docs/CONSTRAINTS.md` M1/M2。
> 音色克隆需要另载 `Qwen3-TTS-12Hz-0.6B-Base`（CustomVoice 不能克隆），见 M3。

## 硬件要求

| 组件 | 最低 | 推荐（当前） |
|------|------|-------------|
| GPU | 6GB VRAM | 8GB (RTX 4060 Laptop) |
| RAM | 8GB | 16GB |
| Python | 3.10+ | 3.12 |
| CUDA | 11.8+ | 12.x |

## 性能参考

| 操作 | 耗时 | 说明 |
|------|------|------|
| TTS（流式首片） | ~0.42–0.50s | faster 后端；HTTP 客户端首字节 ~0.53–0.86s，**与文本长度无关** |
| TTS（短句整段） | ~1.4–2.1s | 0.6B + CUDA Graph（同文本上游动态 KV 基线为 6.2–9.1s） |
| TTS（长文本 200 词） | ~7s | 基线约 31s；RTF_wall 0.53–0.61x，生成快于播放 |
| TTS（单词，命中词库缓存） | 即时 | `/api/v1/dictation/audio` 缓存命中零生成延迟 |
| TTS（单词，未命中） | ~1–5s | best-of-N 生成 + ASR 校验（最长 3 次重试） |
| ASR（1分钟） | ~2–5s | Faster-Whisper base |
| OCR（图片） | ~450ms | PP-OCRv6 Small + GPU |
| 发音评价 | ~1–3s | G2P + ASR 音素对齐 |

## 文档

- [API 集成文档](docs/API_DOCUMENTATION.md)
- [约束与约定文档](docs/CONSTRAINTS.md)（修改代码前必读）
- [OCR 集成文档](docs/OCR_INTEGRATION.md)
- [项目技术文档](docs/PROJECT_DOCUMENTATION.md)
- [故障排查](docs/TROUBLESHOOTING_SPRINGBOOT.md)
