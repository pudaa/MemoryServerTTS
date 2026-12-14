# MemoryServerTTS API 集成文档

> **项目概述**：MemoryServerTTS 是一个基于 **Qwen3-TTS**、**Faster-Whisper** 和 **PaddleOCR** 的语音与视觉服务，提供文本转语音（TTS）、语音识别（ASR）、发音评价和 OCR 文字识别四大核心功能，适用于英语学习等场景。
>
> **适用场景**：SpringBoot 后端服务通过 HTTP RESTful API 接入本服务，实现语音合成、语音转录、发音评分等功能。

---

## 目录

1. [快速启动](#1-快速启动)
2. [技术架构](#2-技术架构)
3. [API 总览](#3-api-总览)
4. [TTS 文本转语音](#4-tts-文本转语音)
   - [4.1 合成语音（REST）](#41-合成语音-rest)
   - [4.2 流式合成（HTTP PCM）](#42-流式合成http-音频流推荐)
   - [4.3 获取音色列表](#43-获取音色列表)
   - [4.4 单词语音校验闭环](#44-单词语音校验闭环)
   - [4.5 词库缓存（听写场景）](#45-词库缓存听写场景)
   - [4.6 音色克隆（可选能力）](#46-音色克隆可选能力默认关闭)
5. [ASR 语音识别](#5-asr-语音识别)
   - [5.1 转录音频](#51-转录音频)
   - [5.2 获取支持的 ASR 模型](#52-获取支持的-asr-模型)
6. [发音评价](#6-发音评价)
   - [6.1 MFCC+DTW 发音评分（需参考音频）](#61-mfccdtw-发音评分需参考音频)
   - [6.2 批量发音评分（MFCC+DTW）](#62-批量发音评分mfccdtw)
   - [6.3 音素对齐发音评分（仅需参考文本，推荐）](#63-音素对齐发音评分仅需参考文本推荐)
   - [6.4 批量音素评分](#64-批量音素评分)
7. [系统接口](#7-系统接口)
   - [7.1 健康检查](#71-健康检查)
   - [7.2 管理后台](#72-管理后台)
8. [OCR 文字识别](#8-ocr-文字识别)
   - [8.1 图片文字扫描](#81-图片文字扫描)
   - [8.2 文档文字扫描](#82-文档文字扫描)
   - [8.3 OCR 健康检查](#83-ocr-健康检查)
9. [全局错误处理](#9-全局错误处理)
10. [SpringBoot 集成示例](#10-springboot-集成示例)
11. [配置与环境变量](#11-配置与环境变量)
12. [注意事项](#12-注意事项)

---

## 1. 快速启动

### 1.1 环境要求

| 组件 | 要求 |
|------|------|
| Python | 3.10+ |
| PyTorch | 2.0.1+（推荐 GPU 版，CUDA 11.8+） |
| 显存 | 全部模块驻留约 3.1–3.5 GB（0.6B TTS + CUDA Graph + ASR + OCR，实测峰值 3532 MiB / 8188 MiB） |
| 磁盘 | 模型文件约 5-12 GB |

### 1.2 安装与启动

```bash
# 1. 创建虚拟环境（推荐 conda）
conda create -n memory-tts python=3.12
conda activate memory-tts

# 2. 安装依赖
pip install -r requirements.txt

# 3. 下载模型（已预置在 models/ 目录下）
#    支持两种模型：
#    - models/qwen-1.7b/  (推荐，效果更好)
#    - models/qwen-0.6b/  (轻量，显存需求低)

# 4. 启动服务
python src/server.py
# 或（推荐，支持热重载）
python main.py
# 或
uvicorn src.server:app --host 0.0.0.0 --port 8000 --reload
```

服务默认启动在 **`http://0.0.0.0:8000`**。

> **热重载**：`main.py` 通过环境变量 `RELOAD=1` 控制热重载模式，默认关闭。调试时可执行 `set RELOAD=1 && python main.py`（Windows）或 `RELOAD=1 python main.py`（Linux/macOS）。

### 1.3 Docker 启动

```bash
docker build -t memory-tts .
docker run -d -p 8000:8000 --gpus all memory-tts
```

---

## 2. 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                     SpringBoot 服务端                          │
│  (通过 HTTP REST 调用 TTS 服务；流式用音频流响应)              │
└─────────────────────────────┬───────────────────────────────┘
                              │
                       ┌──────▼──────┐
                       │  HTTP REST  │
                       │ (8000/tcp)  │
                       └──────┬──────┘
                              │
┌─────────────────────────────▼───────────────────────────────┐
│                     FastAPI 服务 (server.py)                   │
│                                                              │
│  ┌───────────────┐ ┌──────────────┐ ┌──────────┐ ┌────────┐  │
│  │TTSModelManager│ │ASRModelManager│ │Pronun.Eval│ │Phoneme │  │
│  │ (Qwen3-TTS)   │ │(Faster-Whisper)│ │(MFCC+DTW)│ │Eval    │  │
│  └──────┬───────┘ └──────┬───────┘ └──────────┘ │(G2P+ASR)│  │
│         │                │                       └────┬───┘  │
│  ┌──────▼────────────────▼────────────────────────────▼─────┐ │
│  │        PyTorch (CUDA/CPU) + g2p-en / pypinyin           │ │
│  └─────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### 核心组件

| 组件 | 技术方案 | 说明 |
|------|---------|------|
| **TTS** | Qwen3-TTS (`qwen_tts`) | 阿里通义千问3代语音合成模型，支持多语言、多音色、情感指令 |
| **ASR** | Faster-Whisper | 基于 CTranslate2 的 Whisper 加速版，支持转录/翻译 |
| **发音评价（旧）** | MFCC + DTW (`librosa` + `fastdtw`) | 基于声学特征对齐，需参考音频 |
| **发音评价（新）** | G2P + ASR + 音素对齐 | 基于音素语义层比对，仅需参考文本 |
| **G2P** | `g2p-en`（英文）/ `pypinyin`（中文） | 文字→音素转换 |
| **Web 框架** | FastAPI + uvicorn | 高性能异步 Python Web 框架 |
| **调试 UI** | Gradio | 提供可视化调试界面（端口 7860） |

---

## 3. API 总览

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/v1/health` | 健康检查 |
| `GET` | `/api/v1/tts/voices` | 获取所有可用音色 |
| `POST` | `/api/v1/tts/synthesize` | 文本合成语音（返回 WAV 文件） |
| `POST` | `/api/v1/tts/synthesize-stream` | 🔥 流式合成（裸 PCM 音频流，首片 ~0.5s） |
| `POST` | `/api/v1/tts/clone` | 登记克隆音色（默认关闭，未启用返回 501） |
| `GET` | `/api/v1/dictation/audio` | 🔥 听写单词音频（缓存感知，命中即回） |
| `GET` | `/api/v1/dictation/words` | 词库缓存条目列表（管理员） |
| `POST` | `/api/v1/dictation/words/{key}/regenerate` | 强制重新生成词条（管理员） |
| `POST` | `/api/v1/dictation/feedback` | 标记词条 bad 并触发后台重生成（管理员） |
| `POST` | `/api/v1/dictation/pregenerate` | 批量预生成（管理员，后台任务） |
| `GET` | `/api/v1/dictation/tasks/{id}` | 预生成任务进度轮询 |
| `POST` | `/api/v1/asr/transcribe` | 音频文件转录 |
| `GET` | `/api/v1/asr/models` | 获取支持 ASR 模型列表 |
| `POST` | `/api/v1/pronunciation/score` | 发音评分（MFCC+DTW，需参考音频） |
| `POST` | `/api/v1/pronunciation/batch-score` | 批量发音评分（MFCC+DTW） |
| `POST` | `/api/v1/pronunciation/phoneme-score` | 🔥 音素对齐发音评分（仅需参考文本） |
| `POST` | `/api/v1/pronunciation/phoneme-score-with-text` | 与 phoneme-score 接口相同（便于兼容测试） |
| `POST` | `/api/v1/pronunciation/phoneme-batch-score` | 批量音素评分（需音频在服务端） |

### 基础 URL

```
http://<server-ip>:8000
```

所有接口统一前缀为 `/api/v1/`。

---

## 4. TTS 文本转语音

### 4.1 合成语音（REST）

`POST /api/v1/tts/synthesize`

将文本合成为语音，返回 WAV 格式的音频文件。

#### 请求体 (JSON)

```json
{
  "text": "Hello, welcome to Memory English Learning App!",
  "voice": "aiden",
  "language": "English",
  "instructions": "Speak with a happy and encouraging tone.",
  "output_format": "wav",
  "verify": null,
  "seed": null,
  "include_meta": false
}
```

#### 参数字段说明

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `text` | string | ✅ | - | 要合成的文本内容 |
| `voice` | string | ❌ | `""`（自动） | 音色 ID（详见 4.3 节）；留空时按语言自动匹配母语音色（English→aiden） |
| `language` | string | ❌ | `"English"` | 语言，支持 `English`、`Chinese`、`Japanese`、`Korean` 等，兼容 `en`/`zh` 简写 |
| `instructions` | string | ❌ | `null` | 情感/风格指令，如 `"Speak with a happy tone."`（由业务侧传入，服务端不注入） |
| `output_format` | string | ❌ | `"wav"` | 输出格式，当前仅支持 `"wav"` |
| `verify` | bool\|null | ❌ | `null` | `null`=自动（仅单词语音走 ASR 校验闭环）；`true`=强制 ASR 校验（仅对单词语音生效）；`false`=跳过 ASR 校验（仍做时长检查） |
| `seed` | int\|null | ❌ | `null` | 基础随机种子；单词语音重试时使用 `seed + attempt`，留空用配置默认（42） |
| `include_meta` | bool | ❌ | `false` | `true` 时返回 JSON（含校验元信息），否则返回 WAV 二进制流 |

#### 成功响应

- **状态码**: `200 OK`
- **Content-Type**: `audio/wav`
- **响应体**: 二进制 WAV 音频数据（文件名格式：`tts_<hex>.wav`）
- **校验元信息（响应头）**:

| 响应头 | 说明 |
|--------|------|
| `X-TTS-Verified` | 是否通过 ASR 校验（`true`/`false`） |
| `X-TTS-Attempts` | 生成尝试次数 |
| `X-TTS-Strategy` | `short`（单词语音）/ `long`（短句/长文本） |
| `X-TTS-Duration` | 音频时长（秒） |
| `X-TTS-Seed` | 实际使用的 seed |
| `X-TTS-Asr-Text` | ASR 回读文本（URL 编码） |
| `X-TTS-Asr-Confidence` | ASR 平均对数概率 |

当 `include_meta=true` 时返回 JSON：

```json
{
  "audioUrl": "/tts-audio/tts_xxx.wav",
  "duration": 0.62,
  "verified": true,
  "attempts": 1,
  "strategy": "short",
  "seed": 42,
  "asrText": "ahead",
  "asrConfidence": -0.31
}
```

> **单词语音校验闭环**：当 `text` 是**单个单词**（无内部空白、剥离尾部标点后 1 个词，如 `ahead`/`well`/`你好`）时，服务端自动启用：温和确定性解码 + ASR 回读校验 + 失败换 seed 重试（最多 3 次）。重试仍失败则**宽松降级**：返回最后一次音频并标记 `verified=false`（详见 4.4 节）。短句与长文本不经过严格 ASR 校验，保持自然随机采样。

#### 错误响应

```json
{
  "detail": "Only wav output is supported currently."
}
```

可能的状态码：`400`（参数错误）、`500`（服务内部错误）。

#### SpringBoot 调用示例

```java
// 使用 RestTemplate
RestTemplate restTemplate = new RestTemplate();
String url = "http://localhost:8000/api/v1/tts/synthesize";

// 构造请求
HttpHeaders headers = new HttpHeaders();
headers.setContentType(MediaType.APPLICATION_JSON);

JSONObject requestBody = new JSONObject();
requestBody.put("text", "Hello, welcome to Memory English Learning App!");
requestBody.put("voice", "aiden");
requestBody.put("language", "English");
requestBody.put("instructions", "Speak with a happy and encouraging tone.");

HttpEntity<String> request = new HttpEntity<>(requestBody.toString(), headers);

// 发送请求，接收音频文件
ResponseEntity<byte[]> response = restTemplate.postForEntity(url, request, byte[].class);
byte[] audioData = response.getBody();

// 保存为 WAV 文件
Files.write(Paths.get("output.wav"), audioData);
```

```java
// 使用 WebClient (Reactive)
WebClient webClient = WebClient.create("http://localhost:8000");
byte[] audioBytes = webClient.post()
    .uri("/api/v1/tts/synthesize")
    .contentType(MediaType.APPLICATION_JSON)
    .bodyValue(new TTSRequest("Hello", "Ono_Anna", "English", null, "wav"))
    .retrieve()
    .bodyToMono(byte[].class)
    .block();
```

---

### 4.2 流式合成（HTTP 音频流，推荐）

`POST /api/v1/tts/synthesize-stream`

适用于长文本、实时性要求高的场景（AI 对话朗读、每日一读）。
服务端**边生成边下发裸 PCM**，客户端可边收边播，**首片约 0.5s**，
且首片延迟与文本长度无关。

> **历史说明**：早期曾有一个 `WebSocket /api/v1/tts/stream`（以及同名的 SSE
> `POST /api/v1/tts/stream`），因需要客户端自行维护连接与分帧、且 SSE 版本只推
> `audioUrl` 通知（每片还要再发一次请求下载）而效果不佳，**已于 2026-09 删除**。
> 请使用本节的 HTTP 音频流端点。

#### 请求

```
POST /api/v1/tts/synthesize-stream
Content-Type: application/json
```

```json
{
  "text": "Hello, welcome to Memory English Learning App!",
  "voice": "aiden",
  "language": "English",
  "instructions": "Speak with a happy and encouraging tone."
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `text` | string | ✅ | 待合成文本 |
| `voice` | string | ❌ | 音色 id，缺省按语言自动匹配母语音色 |
| `language` | string | ❌ | 语言（全名或 ISO 简写），缺省 `English` |
| `instructions` | string | ❌ | 情感/风格指令（服务端不注入任何指令，见约束 C1） |
| `chunk_steps` | int | ❌ | 每片帧数，缺省 8（≈640ms 音频/片） |
| `max_new_tokens` | int | ❌ | 生成上限帧数，缺省取配置 |

#### 响应

```
200 OK
Content-Type: audio/L16;rate=24000;channels=1
Transfer-Encoding: chunked

X-Audio-Sample-Rate: 24000
X-Audio-Channels: 1
X-Audio-Bits: 16
X-Audio-Format: pcm_s16le
X-TTS-TTFA-Ms: <服务端实测首片耗时>

body: 原始 int16 小端、单声道 PCM（无头部、无时长）
```

| 响应头 | 说明 |
|--------|------|
| `Content-Type` | `audio/L16;rate=<采样率>;channels=1` |
| `X-Audio-Sample-Rate` | 采样率（当前 24000） |
| `X-Audio-Format` | `pcm_s16le` |
| `X-TTS-TTFA-Ms` | 服务端测得的首片耗时，便于定位链路瓶颈 |

> ⚠️ **body 是裸 PCM**：没有容器头也没有时长字段。客户端必须按响应头解释；
> 总时长只能靠累计字节数推断（`字节数 / 2 / 采样率` 秒）。

#### 实测性能（RTX 4060 Laptop 8G，完整服务含 ASR/OCR 同进程）

| 文本 | 首片 | 分片数 | 音频 | 总耗时 | RTF |
|------|------|--------|------|--------|-----|
| 短句（23 字符） | ~0.5s | 3 | 1.52s | ~3s | — |
| 长文本（110 词） | ~0.5s | 61 | 38.6s | ~21s | ~0.55× |

#### 客户端播放建议

用 `AudioTrack`（**不是** MediaPlayer/ExoPlayer）边收边写：裸 PCM 没有容器头，
MediaPlayer/ExoPlayer 都需要容器或自定义 `MediaSource`；而 `AudioTrack` 本身就是
PCM 字节流接口，且 `write()` 写满缓冲会阻塞 —— 这个背压把读取速度限制在播放速度上，
因此**内存占用恒定**。Android 端实现见 `Memory` 仓库的
`AudioPlaybackManager.playStreaming()` / `StreamingAudioSource`。

#### 客户端示例（OkHttp，示意）

```java
Request req = new Request.Builder()
        .url(baseUrl + "/tts/synthesize-stream")
        .header("Authorization", "Bearer " + accessToken)   // 需 JWT
        .post(RequestBody.create(json, MediaType.get("application/json")))
        .build();
try (Response resp = client.newCall(req).execute()) {
    int sr = Integer.parseInt(resp.header("X-Audio-Sample-Rate", "24000"));
    InputStream in = resp.body().byteStream();   // 边读边写 AudioTrack
    // ... 读多少写多少，写完由 AudioTrack 播放
}
```

> 注意：该端点受 JWT 保护（`Authorization: Bearer <accessToken>`）。
> `MediaPlayer` 不在 OkHttp 体系内、不能自动刷新 token，若用它直连需自行处理 401；
> 用 `AudioTrack` + OkHttp 则天然享受 App 的 401 自动刷新。

---

### 4.3 获取音色列表

`GET /api/v1/tts/voices`

返回所有预设音色和已克隆的自定义音色。

#### 请求参数

无。

#### 响应示例

```json
{
  "voices": [
    {
      "id": "ryan",
      "name": "Ryan",
      "gender": "Male",
      "language": "English",
      "desc": "富有节奏感的动感男声",
      "type": "preset",
      "native": "English"
    },
    {
      "id": "aiden",
      "name": "Aiden",
      "gender": "Male",
      "language": "English",
      "desc": "阳光的美式男声，音色明亮",
      "type": "preset",
      "native": "English"
    },
    {
      "id": "vivian",
      "name": "Vivian",
      "gender": "Female",
      "language": "Chinese",
      "desc": "明亮、略带锋芒的年轻女性声音",
      "type": "preset",
      "native": "Chinese"
    },
    {
      "id": "serena",
      "name": "Serena",
      "gender": "Female",
      "language": "Chinese",
      "desc": "温暖、温柔的年轻女性声音",
      "type": "preset",
      "native": "Chinese"
    },
    {
      "id": "uncle_fu",
      "name": "Uncle_Fu",
      "gender": "Male",
      "language": "Chinese",
      "desc": "经验丰富的成熟男性嗓音",
      "type": "preset",
      "native": "Chinese"
    },
    {
      "id": "dylan",
      "name": "Dylan",
      "gender": "Male",
      "language": "Chinese",
      "desc": "年轻的北京男性嗓音",
      "type": "preset",
      "native": "Chinese (Beijing Dialect)"
    },
    {
      "id": "eric",
      "name": "Eric",
      "gender": "Male",
      "language": "Chinese",
      "desc": "活泼的成都男声",
      "type": "preset",
      "native": "Chinese (Sichuan Dialect)"
    },
    {
      "id": "ono_anna",
      "name": "Ono_Anna",
      "gender": "Female",
      "language": "Japanese",
      "desc": "活泼的日本女性声音",
      "type": "preset",
      "native": "Japanese"
    },
    {
      "id": "sohee",
      "name": "Sohee",
      "gender": "Female",
      "language": "Korean",
      "desc": "温暖的韩国女性声音",
      "type": "preset",
      "native": "Korean"
    }
  ]
}
```

#### 预设音色速查表

| 音色 ID | 母语 | 性别 | 说明 |
|---------|------|------|------|
| `ryan` | 英文 | 男 | 富有节奏感、动感 |
| `aiden` | 英文 | 男 | 阳光、音色明亮 |
| `vivian` | 中文 | 女 | 明亮、略带锋芒 |
| `serena` | 中文 | 女 | 温暖、温柔 |
| `uncle_fu` | 中文 | 男 | 低沉柔和 |
| `dylan` | 中文（北京话） | 男 | 清晰自然 |
| `eric` | 中文（四川话） | 男 | 活泼、沙哑明亮 |
| `ono_anna` | 日文 | 女 | 轻盈灵巧 |
| `sohee` | 韩文 | 女 | 情感丰富 |

> **重要**：音色 ID 不区分大小写（模型侧自动归一）。官方建议使用音色**母语**生成以获得最佳质量；`voice` 留空时服务端会按 `language` 自动匹配母语音色（English→aiden、Chinese→vivian、Japanese→ono_anna、Korean→sohee）。

如果克隆能力已启用，`GET /voices` 会追加 `type:"cloned"` 的音色（来自 `voices/<id>/meta.json`）。

> `clone.enabled=false` 时列表与改造前完全一致（仅 9 个预设）。克隆音色的合成只支持 `/synthesize-stream`，详见 4.6。

#### SpringBoot 调用示例

```java
RestTemplate restTemplate = new RestTemplate();
String url = "http://localhost:8000/api/v1/tts/voices";
JSONObject response = restTemplate.getForObject(url, JSONObject.class);
JSONArray voices = response.getJSONArray("voices");
```

---

### 4.4 单词语音校验闭环

**背景**：Qwen3-TTS 对单个单词（如 `ahead`）的合成容易产出无意义音节（"嗯嗯啊啊"），且无法人工干预。服务端对**单词语音**自动启用校验闭环：确定性解码 + ASR 回读 + 换 seed 重试。

#### 单词语音判定规则（`is_single_word`）

满足以下全部条件才视为"单词"：

1. 剥离尾部标点（含服务端自动补的句号）后非空
2. **无内部空白**（多个词 / 短句 → 不是单词）
3. 由英文字母/数字/连字符/撇号构成，或为纯中文串（无空格视为单个词）
4. 长度 ≤ `verify_text_threshold`（默认 40）

| 输入 | 判定 | 策略 |
|------|------|------|
| `ahead` / `Ahead.` / `well` / `你好` / `don't` | ✅ 单词语音 | 确定性解码 + ASR 校验 + 重试 |
| `Hello. This is a speed benchmark test.` | ❌ 短句 | 随机采样 + 轻量时长校验 |
| `How are you?` / `in the morning` | ❌ 多词/短语 | 随机采样 + 轻量时长校验 |

#### 校验流程

1. 温和确定性解码：`temperature=0.5, top_k=20, top_p=0.9, repetition_penalty=1.2, max_new_tokens=512`，固定 seed（默认 42）
2. 时长检查：超出 `0.05s ~ 5s` 判失败（填充码循环特征）
3. ASR 回读（Faster-Whisper）：宽松匹配（去空格子串/编辑距离≤1，容忍 `ahead ↔ "a head" ↔ "Mm-hmm, ahead."`）+ 置信度门槛（`avg_logprob ≥ -1.0`）
4. 失败则 `seed + 1` 重试，最多 3 次
5. 全部失败 → **宽松降级**：返回最后一次音频，`X-TTS-Verified: false`（客户端可提示重听/重生成）

#### 行为边界

- 校验仅在 `verify != false` 时启用；`verify=true` 可强制，但**仅对单词语音生效**
- 流式端点 `/synthesize-stream` **默认不做校验**（实时性优先）
- 0.6B 模型不支持 `instruct`（静默丢弃）；需要 instruct 的单词语音必须切 1.7B

---

### 4.5 词库缓存（听写场景）

听写模块的单词音频走**缓存感知接口**：命中直接返回（零生成延迟），未命中实时生成并回填缓存。词库由管理员通过 CLI 或管理页批量预生成，可试听、标记 bad、重新生成。

> 设计要点：缓存 key = hash(单词 | 音色 | 语言 | **instruct** | gen_config_version)。
> `gen_config_version` 对生成配方（模型路径 + 解码参数 + 校验参数）自动哈希——升级生成配置即**自动整库换代**，无需手动清缓存。
> `instruct` 由业务侧传入并参与缓存 key：不同指令（不同情绪风格）= 不同音频，互不污染。

#### 4.5.1 获取单词音频

`GET /api/v1/dictation/audio`

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `word` | string | ✅ | - | 目标单词 |
| `voice` | string | ❌ | `""`（按语言自动） | 音色 ID |
| `language` | string | ❌ | `"English"` | 语言 |
| `instruct` | string | ❌ | `null` | 风格指令（业务侧控制情绪，如 `"Speak in a calm tone"`） |
| `include_meta` | bool | ❌ | `false` | `true` 返回 JSON，否则返回 WAV |
| `best_of` | int | ❌ | `3` | 在线生成时候选数（多 seed 择优） |

- **命中缓存**（且未被标记 bad）→ 直接返回，`X-Dict-Source: cache`
- **未命中 / 被标 bad** → 实时生成（best-of-N + ASR 校验）并回填，`X-Dict-Source: generated`
- **所有候选未通过校验** → `502` 且**不入缓存**（宁缺毋滥）

响应头（WAV 模式）：`X-Dict-Key`、`X-Dict-Source`（cache/generated）、`X-Dict-Verified`、`X-Dict-Score`、`X-Dict-Duration`、`X-Dict-Bad`、`X-Dict-Warning`（0.6B 丢 instruct 时提示）。

`include_meta=true` 返回：

```json
{
  "audioUrl": "/api/v1/dictation/audio?word=ahead&voice=aiden&language=English",
  "key": "9f2c...",
  "source": "cache",
  "verified": true,
  "score": 0.92,
  "duration": 0.61,
  "bad": false,
  "asrText": "ahead"
}
```

#### 4.5.2 管理员接口

| 接口 | 说明 |
|------|------|
| `GET /api/v1/dictation/words` | 缓存条目列表 + 统计（`summary.total/verified/unverified/bad`） |
| `POST /api/v1/dictation/words/{key}/regenerate` | 按词条规格重新生成（body：`{"best_of": 3}`），择优替换 |
| `POST /api/v1/dictation/feedback` | 标记 bad 并触发后台重生成，body：`{"key": "...", "reason": "emotion"}`，返回 `taskId` |
| `POST /api/v1/dictation/pregenerate` | 批量预生成（后台任务），body：`{"words": [{"word","voice","language","instruct"}], "best_of": 3}`，返回 `taskId` |
| `GET /api/v1/dictation/tasks/{id}` | 任务进度：`{status, total, done, current, results}` |

`feedback` 的 `reason` 建议值：`emotion` / `noise` / `wrong_pronunciation` / `unclear` / 自定义。标记 bad 后该词条不再对外服务，后台自动重生成并择优替换（新条目自动清除 bad 标记）。

#### 4.5.3 离线批量预生成（CLI，推荐）

```bash
# 纯单词列表
python -m src.dictation.pregenerate --words ahead,behind,cat

# 词表文件（一行一个单词）
python -m src.dictation.pregenerate --file words.txt

# CSV：word,voice,language,instruct（instruct 可留空）
python -m src.dictation.pregenerate --file words.csv --best-of 5
```

- **强制使用 1.7B 模型**（0.6B 不支持 instruct）
- 每个词 best-of-N 多 seed 生成 + ASR 校验，仅最优候选入库（`word-cache/` 目录）
- 退出码：全部成功 `0`，有失败 `1`（可在 CI/批处理中检测）

#### 4.5.4 管理员页面

`/admin` → "词库管理" tab：缓存统计、批量预生成表单（任务进度轮询）、词条表格（试听 / 标记 bad / 重新生成）。

---

### 4.6 音色克隆（可选能力，默认关闭）

> **默认 `tts.clone.enabled=false`**：`POST /clone` 返回 **501**，`GET /voices` 不含克隆音色，不加载 Base 模型、不创建 `voices/` 目录，主 TTS 路径完全不受影响。
>
> **显存互斥**：即使 `enabled=true`，只要主 TTS（CustomVoice）已加载且
> `tts.clone.allow_with_main_tts=false`（默认），sidecar 也会被拒绝启动（返回 503 + 可读原因），
> 避免 8GB 显存被两个 0.6B 模型同时占满。
>
> 启用后由**独立 sidecar 进程**提供推理（主服务不持有 Base 模型）。首次克隆请求会拉起 sidecar，冷启动约 20–60s（加载 Base + CUDA Graph），之后热态首片约 0.5–0.9s。设计与实测见 [VOICE_CLONE_DESIGN.md](VOICE_CLONE_DESIGN.md)。

#### 启用

```yaml
# config/tts.yaml
tts:
  clone:
    enabled: true
    prompt_mode: icl      # icl（默认，需参考文本）| xvec（免文本，较平缓）
```

模型需提前下载到 `./models/qwen-0.6b-base`（`Qwen/Qwen3-TTS-12Hz-0.6B-Base`）。CustomVoice 模型无法克隆。

#### 登记音色

`POST /api/v1/tts/clone`

- **Content-Type**: `multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `reference_audio` | File | ✅ | 参考音频（wav/mp3/flac/m4a），建议 5–6 秒、单人、一两句完整话 |
| `voice_name` | string | ❌ | 音色名称，缺省用 voice_id |
| `transcript` | string | ❌ | 参考音频的**逐字文本**。ICL 模式下缺省时自动用 Faster-Whisper 转写 |
| `language` | string | ❌ | 默认 `Chinese` |
| `prompt_mode` | string | ❌ | `icl` \| `xvec`，缺省取配置 |

**约束**：音频时长 1.5–15s、有效语音占比 ≥20%、不可几乎无声。不符合返回 400。

```json
{
  "id": "cloned_a1b2c3d4",
  "name": "教师音色",
  "language": "Chinese",
  "prompt_mode": "icl",
  "transcript": "好，我们再来看一下第三个叫教育的隐喻……",
  "ref_duration": 5.9,
  "status": "ready",
  "tip": "已自动转写参考文本，如读音不准请在管理页修正 transcript"
}
```

> ICL 的 `transcript` 必须与音频**逐字对应**。Whisper 对专业术语可能转错（例如把「隐喻」转成「演育」），建议在管理页核对后再用于正式合成。

#### 修改 / 删除

| 方法 | 路径 | 说明 |
|------|------|------|
| `PATCH` | `/api/v1/tts/voices/{voice_id}` | 改 `name` / `transcript` / `language`；改 transcript 后 sidecar 的 prompt 缓存自动失效 |
| `DELETE` | `/api/v1/tts/voices/{voice_id}` | 删除音色目录与缓存 |

#### 用克隆音色合成

```json
POST /api/v1/tts/synthesize-stream
{
  "text": "同学们好，今天我们来学习教育学的基本概念。",
  "voice": "cloned_a1b2c3d4",
  "language": "Chinese"
}
```

- 返回与普通流式合成一致的裸 PCM（int16LE / 24kHz / 单声道），逐块转发，不缓冲整段；
- 响应头额外带 `X-Clone-Voice`；`X-TTS-TTFA-Ms` 为 sidecar 内部首片耗时（不含冷启动）；
- 克隆音色**仅支持** `/synthesize-stream`，调用 `/synthesize` 会返回 400；
- Base 不支持 `instruct`，克隆音色的 `instructions` 会被忽略。

```bash
curl -X POST http://localhost:8000/api/v1/tts/synthesize-stream \
  -H "Content-Type: application/json" \
  -d '{"text":"同学们好","voice":"cloned_a1b2c3d4","language":"Chinese"}' \
  --output clone.pcm
```

#### 资源与降级

- 拉起 sidecar 前检查空闲显存（`tts.clone.min_free_vram_mb`，默认 3200MB），不足返回 503 而不是 OOM；
- sidecar 空闲 `idle_unload_seconds`（默认 600s）后自动退出并归还显存；
- sidecar 崩溃不影响主服务的合成 / ASR / OCR。

---

## 5. ASR 语音识别

### 5.1 转录音频

`POST /api/v1/asr/transcribe`

将上传的音频文件转录为文字，基于 Faster-Whisper 模型。

> 中文（`language=zh` 或自动检测为中文）的输出统一转为**简体**；`zhconv` 未安装时降级为原样输出。

#### 请求

- **Content-Type**: `multipart/form-data`

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `audio` | File | ✅ | - | 音频文件，支持格式：`.wav`、`.mp3`、`.flac`、`.m4a` |
| `language` | string | ❌ | `null`（自动检测） | 语言代码，如 `"en"`、`"zh"`、`"ja"`。留空则自动检测 |
| `task` | string | ❌ | `"transcribe"` | 任务类型：`"transcribe"`（转录）或 `"translate"`（翻译为英文） |
| `beam_size` | int | ❌ | `5` | 束搜索大小，越大结果越准确但越慢 |
| `word_timestamps` | bool | ❌ | `false` | 是否返回单词级时间戳 |

#### 成功响应

```json
{
  "text": "Hello, welcome to Memory English Learning App.",
  "language": "en",
  "language_probability": 0.95,
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 1.2,
      "text": " Hello, welcome to Memory English Learning App.",
      "confidence": -0.12
    }
  ]
}
```

当 `word_timestamps: true` 时，每个 segment 会包含 `words` 字段：

```json
{
  "text": "Hello, welcome to Memory English Learning App.",
  "language": "en",
  "language_probability": 0.95,
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 3.5,
      "text": " Hello, welcome to Memory English Learning App.",
      "confidence": -0.12,
      "words": [
        {
          "word": "Hello",
          "start": 0.0,
          "end": 0.3,
          "probability": 0.98
        },
        {
          "word": "welcome",
          "start": 0.4,
          "end": 0.8,
          "probability": 0.96
        }
      ]
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `text` | string | 完整转录文本 |
| `language` | string | 检测到的语言代码 |
| `language_probability` | float | 语言检测置信度（0~1） |
| `segments` | array | 分段结果列表 |
| `segments[].id` | int | 分段序号 |
| `segments[].start` | float | 开始时间（秒） |
| `segments[].end` | float | 结束时间（秒） |
| `segments[].text` | string | 该段文字 |
| `segments[].confidence` | float | 置信度（平均对数概率） |
| `segments[].words` | array | 单词级时间戳（仅 `word_timestamps=true` 时） |
| `segments[].words[].word` | string | 单词 |
| `segments[].words[].start` | float | 单词开始时间（秒） |
| `segments[].words[].end` | float | 单词结束时间（秒） |
| `segments[].words[].probability` | float | 单词识别概率 |

#### SpringBoot 调用示例

```java
RestTemplate restTemplate = new RestTemplate();
String url = "http://localhost:8000/api/v1/asr/transcribe";

// 构建 multipart 请求
LinkedMultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
body.add("audio", new FileSystemResource("audio.wav"));
body.add("language", "en");
body.add("task", "transcribe");
body.add("beam_size", 5);
body.add("word_timestamps", true);

HttpHeaders headers = new HttpHeaders();
headers.setContentType(MediaType.MULTIPART_FORM_DATA);

HttpEntity<LinkedMultiValueMap<String, Object>> requestEntity = new HttpEntity<>(body, headers);

JSONObject response = restTemplate.postForObject(url, requestEntity, JSONObject.class);
String transcribedText = response.getString("text");
```

---

### 5.2 获取支持的 ASR 模型

`GET /api/v1/asr/models`

返回 Faster-Whisper 支持的所有模型尺寸列表。

#### 响应

```json
{
  "models": [
    "tiny",
    "base",
    "small",
    "medium",
    "large-v1",
    "large-v2",
    "large-v3",
    "distil-large-v2"
  ]
}
```

当前服务默认使用 `base` 模型，可通过环境变量 `WHISPER_MODEL_SIZE` 修改。

---

## 6. 发音评价

本项目提供两种发音评价方式：

| 方式 | 接口 | 输入 | 原理 | 适用场景 |
|------|------|------|------|---------|
| **MFCC + DTW**（旧） | `/api/v1/pronunciation/score` | 学生录音 + 标准参考音频 | 声学特征对齐 | 有标准参考音频时 |
| **G2P + 音素对齐**（新）🔥 | `/api/v1/pronunciation/phoneme-score` | 学生录音 + 参考文本 | ASR→G2P→音素比对 | 无参考音频、语义层评价 |

### 6.1 MFCC+DTW 发音评分（需参考音频）

`POST /api/v1/pronunciation/score`

比较学生录音和标准参考录音，基于 **MFCC 特征 + DTW 动态时间规整**算法计算发音相似度评分。

#### 请求

- **Content-Type**: `multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `student_audio` | File | ✅ | 学生/用户的录音文件（`.wav`、`.mp3`、`.flac`） |
| `reference_audio` | File | ✅ | 标准参考音频文件（同格式） |

#### 成功响应

```json
{
  "score": 85.3,
  "distance": 147.0,
  "max_distance": 1000,
  "level": "good",
  "feedback": "发音良好，注意个别音节的准确性"
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `score` | float | 综合评分（0~100，越高越好） |
| `distance` | float | DTW 距离值（越小越好） |
| `max_distance` | float | 归一化最大距离（用于评分计算） |
| `level` | string | 等级：`excellent`(≥90)、`good`(≥75)、`fair`(≥60)、`poor`(≥40)、`very_poor`(<40) |
| `feedback` | string | 中文反馈建议 |

#### SpringBoot 调用示例

```java
RestTemplate restTemplate = new RestTemplate();
String url = "http://localhost:8000/api/v1/pronunciation/score";

LinkedMultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
body.add("student_audio", new FileSystemResource("student.wav"));
body.add("reference_audio", new FileSystemResource("reference.wav"));

HttpHeaders headers = new HttpHeaders();
headers.setContentType(MediaType.MULTIPART_FORM_DATA);

HttpEntity<LinkedMultiValueMap<String, Object>> requestEntity = new HttpEntity<>(body, headers);

JSONObject response = restTemplate.postForObject(url, requestEntity, JSONObject.class);
double score = response.getDouble("score");
String level = response.getString("level");
String feedback = response.getString("feedback");
```

---

### 6.2 批量发音评分（MFCC+DTW）

`POST /api/v1/pronunciation/batch-score`

对多对学生/参考音频对进行批量评分。

#### 请求体 (JSON)

```json
[
  {
    "student": "/path/to/student1.wav",
    "reference": "/path/to/ref1.wav"
  },
  {
    "student": "/path/to/student2.wav",
    "reference": "/path/to/ref2.wav"
  }
]
```

> **注意**：当前服务端的批量接口要求传入的是**服务端本地文件路径**。建议在 SpringBoot 端先行上传音频文件到 TTS 服务器，再调用此接口。

#### 响应

```json
{
  "results": [
    {
      "score": 85.3,
      "distance": 147.0,
      "max_distance": 1000,
      "level": "good",
      "feedback": "发音良好，注意个别音节的准确性",
      "student_audio": "/path/to/student1.wav",
      "reference_audio": "/path/to/ref1.wav"
    },
    {
      "score": 62.1,
      "distance": 379.0,
      "max_distance": 1000,
      "level": "fair",
      "feedback": "发音基本正确，需要加强练习",
      "student_audio": "/path/to/student2.wav",
      "reference_audio": "/path/to/ref2.wav"
    }
  ]
}
```

---

### 6.3 音素对齐发音评分（仅需参考文本，推荐）🔥

`POST /api/v1/pronunciation/phoneme-score`

基于 **G2P + ASR + 音素对齐** 的发音评价。**不需要标准参考音频**，只需要参考文本。内部流程为：

```
学生录音 → ASR（带时间戳）→ 单词序列 → G2P → 实际音素
参考文本 ───────────────────────→ G2P → 期望音素
                                          ↓
                              编辑距离对齐 → 音素级比对 → 综合评分
```

#### 请求

- **Content-Type**: `multipart/form-data`

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `student_audio` | File | ✅ | - | 学生录音文件（`.wav`、`.mp3`、`.flac`、`.m4a`），自动标准化为 16-bit PCM WAV |
| `reference_text` | string | ✅ | - | 期望朗读的参考文本 |
| `language` | string | ❌ | `null`（英语） | 语言代码：`"en"` 英文、`"zh"` 中文 |

> **音频处理**：上传的音频会自动标准化为 16-bit PCM WAV 格式，且要求时长 ≥ 0.3 秒。过短或静音的音频将被拒绝（`400 Bad Request`）。

#### 成功响应

```json
{
  "overall_score": 85.3,
  "phoneme_accuracy": 0.92,
  "word_count_reference": 5,
  "word_count_spoken": 5,
  "asr_transcript": "Hello, welcome to Memory English Learning App.",
  "reference_text": "Hello, welcome to Memory English Learning App.",
  "level": "good",
  "feedback": "发音良好。需重点练习的词汇：welcome",
  "words": [
    {
      "word": "Hello",
      "spoken_word": "Hello",
      "start_time": 0.0,
      "end_time": 0.42,
      "score": 100.0,
      "expected_phonemes": ["HH", "AH", "L", "OW"],
      "actual_phonemes": ["HH", "AH", "L", "OW"],
      "phoneme_accuracy": 1.0,
      "errors": [],
      "status": "correct"
    },
    {
      "word": "welcome",
      "spoken_word": "welcom",
      "start_time": 0.42,
      "end_time": 1.1,
      "score": 80.0,
      "expected_phonemes": ["W", "EH", "L", "K", "AH", "M"],
      "actual_phonemes": ["W", "EH", "L", "K", "AH", "M"],
      "phoneme_accuracy": 1.0,
      "errors": [],
      "status": "mispronounced"
    },
    {
      "word": "Learning",
      "spoken_word": "Learning",
      "start_time": 2.0,
      "end_time": 2.8,
      "score": 88.9,
      "expected_phonemes": ["L", "ER", "N", "IH", "NG"],
      "actual_phonemes": ["L", "AH", "N", "IH", "NG"],
      "phoneme_accuracy": 0.8,
      "errors": [
        {
          "type": "substitution",
          "expected": "ER",
          "actual": "AH",
          "position": 1
        }
      ],
      "status": "mispronounced"
    }
  ]
}
```

#### 响应字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `overall_score` | float | 综合评分 0-100，音素准确率 × 100 减去缺失/多余词惩罚 |
| `phoneme_accuracy` | float | 全局音素准确率（0.0~1.0） |
| `word_count_reference` | int | 参考文本中的单词数 |
| `word_count_spoken` | int | ASR 识别出的单词数 |
| `asr_transcript` | string | ASR 转写出的完整文本 |
| `reference_text` | string | 输入的参考文本 |
| `asr_transcript` | string | ASR 转写出的完整文本 |
| `reference_text` | string | 输入的参考文本 |
| `level` | string | 等级：`excellent`/`good`/`fair`/`poor`/`very_poor` |
| `feedback` | string | 中文反馈建议（包含需重点练习的词汇） |
| `words[].word` | string | 参考单词 |
| `words[].spoken_word` | string\|null | 学生实际说出的词，`null` 表示未读 |
| `words[].start_time` | float\|null | 该词在音频中的起始时间（秒） |
| `words[].end_time` | float\|null | 该词在音频中的结束时间（秒） |
| `words[].score` | float | 该词的发音评分 |
| `words[].expected_phonemes` | [string] | 期望音素序列（ARPAbet 去重音） |
| `words[].actual_phonemes` | [string] | 实际音素序列 |
| `words[].phoneme_accuracy` | float | 该词音素准确率 |
| `words[].errors` | array | 音素错误列表 |
| `words[].errors[].type` | string | 错误类型：`substitution`（替换）、`deletion`（缺失）、`insertion`（多余） |
| `words[].errors[].expected` | string\|null | 期望的音素 |
| `words[].errors[].actual` | string\|null | 实际的音素 |
| `words[].errors[].position` | int | 错误在音素序列中的位置 |
| `words[].status` | string | `correct`/`mispronounced`/`missing`/`extra` |

#### SpringBoot 调用示例

```java
/**
 * 音素对齐发音评分（无需参考音频，仅需参考文本）
 */
public JSONObject phonemeScore(File studentAudio, String referenceText, String language) {
    String url = baseUrl + "/api/v1/pronunciation/phoneme-score";

    LinkedMultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
    body.add("student_audio", new FileSystemResource(studentAudio));
    body.add("reference_text", referenceText);
    if (language != null) body.add("language", language);

    HttpHeaders headers = new HttpHeaders();
    headers.setContentType(MediaType.MULTIPART_FORM_DATA);

    HttpEntity<LinkedMultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);
    return restTemplate.postForObject(url, request, JSONObject.class);
}

// 使用示例（注意：响应字段为 camelCase 格式）
File audioFile = new File("student_recording.wav");
String refText = "Hello, welcome to Memory English Learning App!";
JSONObject result = phonemeScore(audioFile, refText, "en");

double score = result.getDouble("overallScore");       // camelCase
String asrTranscript = result.getString("asrTranscript"); // camelCase
JSONArray words = result.getJSONArray("words");
for (int i = 0; i < words.size(); i++) {
    JSONObject word = words.getJSONObject(i);
    if ("mispronounced".equals(word.getString("status"))) {
        System.out.println("发音有问题的词: " + word.getString("word") +
            " → 学生说的是: " + word.optString("spokenWord", "(未读)"));
    }
}
```

---

### 6.4 批量音素评分

`POST /api/v1/pronunciation/phoneme-batch-score`

> **注意**：phoneme-score 系列的响应字段采用 **camelCase** 命名风格（如 `overallScore`、`phonemeAccuracy`、`wordCountReference`、`asrTranscript`、`referenceText`），这是服务端 `_snake_to_camel()` 自动转换的结果。上方 JSON 示例为方便阅读保留了 snake_case，实际调用时请以 camelCase 方式访问。

> **注意**：当前批量接口要求音频已存在于服务端。建议在 SpringBoot 端先将音频上传到 TTS 服务器再调用，或循环调用单条接口。

#### 请求体 (JSON)

```json
[
  {
    "audio": "/data/audio/student1.wav",
    "reference_text": "Hello, welcome to Memory English Learning App!",
    "language": "en"
  },
  {
    "audio": "/data/audio/student2.wav",
    "reference_text": "我喜欢学习英语",
    "language": "zh"
  }
]
```

> 批量接口的 `reference_text` 字段同时充当音频路径标识（当前简化实现）。如需完整批量上传功能，建议先通过文件上传接口将音频保存到服务端。
>
> **注意**：批量音素评分接口当前**不支持逐项指定语言**，所有项统一使用默认语言（英语）。返回的响应字段为 **snake_case** 格式（与单条 phoneme-score 的 camelCase 不同）。

#### 响应

```json
{
  "results": [
    { /* 与单条接口返回格式一致 */ },
    { /* 与单条接口返回格式一致 */ }
  ]
}
```

---

## 7. 系统接口

### 7.1 健康检查

`GET /api/v1/health`

检查服务状态，包括模型加载状态和 GPU 信息。

#### 响应

```json
{
  "status": "healthy",
  "model_loaded": true,
  "gpu_available": true,
  "gpu_utilization_percent": 0,
  "vram_used_mb": 4096.0,
  "vram_total_mb": 8192.0
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `status` | string | `"healthy"` 或 `"unhealthy"` |
| `model_loaded` | bool | 模型是否已加载 |
| `gpu_available` | bool | 是否可用 GPU |
| `gpu_utilization_percent` | float | GPU 利用率百分比 |
| `vram_used_mb` | float | 已用显存（MB） |
| `vram_total_mb` | float | 总显存（MB） |

#### SpringBoot 调用示例

```java
RestTemplate restTemplate = new RestTemplate();
String url = "http://localhost:8000/api/v1/health";
JSONObject health = restTemplate.getForObject(url, JSONObject.class);
boolean isHealthy = "healthy".equals(health.getString("status"));
```

---

## 8. OCR 文字识别

### 8.1 图片文字扫描

```http
POST /api/v1/ocr/scan
Content-Type: multipart/form-data
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| image | file | 是 | PNG/JPG/BMP/WEBP |
| language | string | 否 | en/ch/Multilingual，默认 en |

**成功响应：**
```json
{
    "success": true,
    "text": "Hello world\nThis is a test",
    "lines": ["Hello world", "This is a test"],
    "confidences": [0.985, 0.972],
    "avg_confidence": 0.9785,
    "model_tier": "medium",
    "processing_time_ms": 483
}
```

> 默认档位为 **PP-OCRv6 medium**（2026-12-14 起，原 small）：项目两个场景都是手写，
> 官方内部基准手写 EN 小档 61.1% → 中档 67.8%。本机实测（RTX 4060 Laptop 8G、合成印刷页、
> 预热后 3 次均值）small 334ms / medium 483ms，约 +44% 延迟；手写样张需另测，
> 用 `bench/ocr_tier_bench.py`。

### 8.2 文档文字扫描

```http
POST /api/v1/ocr/scan-file
Content-Type: multipart/form-data
```

支持 PDF 文件，返回逐页文本。

### 8.3 OCR 健康检查

```http
GET /api/v1/ocr/health
```

返回 OCR 模型状态、当前配置（模型档位/预处理/检测参数）、可用档位和预设列表。

### 8.4 管理后台

```http
GET /admin
```

内嵌的单页管理面板，支持 TTS/ASR/OCR/发音评价的在线调试和测速。

---

## 9. 全局错误处理

所有接口在出错时返回统一格式：

```json
{
  "detail": "错误描述信息"
}
```

常见 HTTP 状态码：

| 状态码 | 含义 | 常见原因 |
|--------|------|---------|
| `400` | 参数错误 | 不支持的音频格式、缺少必填字段 |
| `500` | 服务内部错误 | 模型推理失败、文件读写异常 |

---

## 9. SpringBoot 集成示例

### 9.1 添加依赖

```xml
<!-- pom.xml -->
<dependency>
    <groupId>org.springframework.boot</groupId>
    <artifactId>spring-boot-starter-web</artifactId>
</dependency>
<dependency>
    <groupId>org.springframework.boot</groupId>
    <artifactId>spring-boot-starter-websocket</artifactId>
</dependency>
<dependency>
    <groupId>com.alibaba</groupId>
    <artifactId>fastjson</artifactId>
    <version>2.0.x</version>
</dependency>
```

### 9.2 配置类

```java
@Configuration
public class TtsServiceConfig {

    @Value("${tts.service.url:http://localhost:8000}")
    private String ttsServiceUrl;

    @Bean
    public RestTemplate restTemplate() {
        return new RestTemplate();
    }

    @Bean
    public String ttsServiceUrl() {
        return ttsServiceUrl;
    }
}
```

### 9.3 服务调用封装

```java
@Service
public class TtsService {

    @Autowired
    private RestTemplate restTemplate;

    @Value("${tts.service.url}")
    private String baseUrl;

    /**
     * 健康检查
     */
    public boolean healthCheck() {
        try {
            String url = baseUrl + "/api/v1/health";
            JSONObject response = restTemplate.getForObject(url, JSONObject.class);
            return "healthy".equals(response.getString("status"));
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * 文本合成语音
     * @return WAV 音频字节数组
     */
    public byte[] synthesize(String text, String voice, String language, String instructions) {
        String url = baseUrl + "/api/v1/tts/synthesize";

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);

        JSONObject body = new JSONObject();
        body.put("text", text);
        body.put("voice", voice != null ? voice : "Ono_Anna");
        body.put("language", language != null ? language : "English");
        body.put("instructions", instructions);
        body.put("output_format", "wav");

        HttpEntity<String> request = new HttpEntity<>(body.toString(), headers);
        ResponseEntity<byte[]> response = restTemplate.postForEntity(url, request, byte[].class);
        return response.getBody();
    }

    /**
     * 转录音频
     */
    public JSONObject transcribe(File audioFile, String language, boolean wordTimestamps) {
        String url = baseUrl + "/api/v1/asr/transcribe";

        LinkedMultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("audio", new FileSystemResource(audioFile));
        if (language != null) body.add("language", language);
        body.add("word_timestamps", wordTimestamps);

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);

        HttpEntity<LinkedMultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);
        return restTemplate.postForObject(url, request, JSONObject.class);
    }

    /**
     * 发音评分
     */
    public JSONObject scorePronunciation(File studentAudio, File referenceAudio) {
        String url = baseUrl + "/api/v1/pronunciation/score";

        LinkedMultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("student_audio", new FileSystemResource(studentAudio));
        body.add("reference_audio", new FileSystemResource(referenceAudio));

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);

        HttpEntity<LinkedMultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);
        return restTemplate.postForObject(url, request, JSONObject.class);
    }

    /**
     * 音素对齐发音评分（无需参考音频）
     */
    public JSONObject phonemeScore(File studentAudio, String referenceText, String language) {
        String url = baseUrl + "/api/v1/pronunciation/phoneme-score";

        LinkedMultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("student_audio", new FileSystemResource(studentAudio));
        body.add("reference_text", referenceText);
        if (language != null) body.add("language", language);

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);

        HttpEntity<LinkedMultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);
        return restTemplate.postForObject(url, request, JSONObject.class);
    }

    /**
     * 获取音色列表
     */
    public JSONArray getVoices() {
        String url = baseUrl + "/api/v1/tts/voices";
        JSONObject response = restTemplate.getForObject(url, JSONObject.class);
        return response.getJSONArray("voices");
    }
}
```

### 9.4 application.yml 配置

```yaml
tts:
  service:
    url: http://localhost:8000   # TTS 服务地址
```

---

## 10. 配置与环境变量

### 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `QWEN_TTS_MODEL_PATH` | `"./models/qwen-0.6b"` | 本地 TTS 模型路径（对话默认 0.6B） |
| `QWEN_TTS_MODEL` | `"Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"` | HuggingFace 模型名称（本地路径不存在时的回退） |
| `TTSCONF_MODEL_PATH` | 同 `QWEN_TTS_MODEL_PATH` | TTSConfig 环境变量覆盖（词库 CLI 用它强制 1.7B） |
| `WHISPER_MODEL_SIZE` | `"base"` | Faster-Whisper 模型尺寸（可选：tiny/base/small/medium/large-v3 等） |
| `RELOAD` | `"0"` | 设为 `"1"` 启用 uvicorn 热重载（开发调试用，生产环境建议关闭） |

### 模型加载策略

TTS 模型加载优先级（**按场景分工，2026-09 起**）：

1. **主尝试**：加载 `QWEN_TTS_MODEL_PATH` 指定的本地路径（默认 `./models/qwen-0.6b`）；`tts.backend=faster` 时走 `FasterQwen3TTS`（CUDA Graph + 静态 KV），否则走上游 `Qwen3TTSModel`
2. **回退**：若本地路径不存在，从 HuggingFace 下载 `QWEN_TTS_MODEL`（默认 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`）
3. **降级**：若主尝试全部失败，加载 `tts.fallback_model_path`（默认 `./models/qwen-0.6b`），再退到 `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`

> 0.6B 是**对话朗读默认模型**（省显存、配 CUDA Graph 更快）；需要 `instruct` 的场景（听写词库预生成）通过 `TTSCONF_MODEL_PATH=./models/qwen-1.7b` 显式切 1.7B。2026-08 的"1.7B 主 / 0.6B 降级"说法已废弃。
> ⚠️ **0.6B 不支持 `instruct`**（qwen_tts 静默丢弃指令）。当 GPU 支持 Ampere 架构（SM 8.0+）时自动启用 `bfloat16` 精度，否则使用 `float32`；CUDA Graph 之外另有 `torch.compile` / TF32 可选（`config/tts.yaml`）。
> ⚠️ **音色克隆不能用 CustomVoice 模型**：必须加载 `Qwen3-TTS-12Hz-0.6B-Base`，且 Base 不支持 `instruct`（见 `CONSTRAINTS.md` M3）。

### 服务端口

| 服务 | 端口 | 说明 |
|------|------|------|
| FastAPI 主服务 | `8000` | REST（含流式 PCM）+ 管理后台（`/admin`） |

> Gradio 调试界面已移除，调试请使用 `/admin` 管理后台。

---

## 11. 注意事项

### 11.1 已知限制

1. **TTS 输出格式**：目前仅支持 WAV 格式输出。
2. **音色克隆**：当前为**占位实现**（只写元数据文件，不调用模型）；真实实现需 Base 模型，见 4.6。
3. **单线程模型锁**：TTS 模型使用 `asyncio.Lock`，并发场景下需排队。
4. **音素评价依赖**：英文 G2P 需安装 `g2p-en`（含神经网络模型，首次使用会下载约 20MB 的模型文件）；中文 G2P 需 `pypinyin`。
5. **批量音素评分**：`/api/v1/pronunciation/phoneme-batch-score` 当前为简化实现，建议在 SpringBoot 端循环调用单条接口。
6. **单词语音校验开销**：单词语音（`is_single_word`）生成后会在**模型锁内**做 ASR 回读校验（最长重试 3 次），单次请求延迟增加约 0.5-1.5s；短句与长文本不受影响。听写场景建议走词库缓存（4.5 节）消除重复校验。
7. **0.6B 模型不支持 `instruct`**：0.6B 会**静默丢弃** `instructions` 参数（qwen_tts 包行为）；听写词库预生成固定使用 1.7B。
8. **词库缓存自动换代**：缓存 key 含 `gen_config_version`（模型路径 + 解码参数 + 校验参数的自动哈希），修改生成配置后旧条目自动失效并按需重生成，无需手动清缓存。
9. **服务级开关**：`config/services.yaml` 可临时关闭 `tts/asr/pronunciation/ocr/dictation`（默认全开），被关闭的服务启动不加载模型、接口返回 **503**（`{"detail": "...暂时未启用", "service": "...", "enabled": false}`）。仅用于测试/演示腾显存，生产环境不要关闭。关闭 `tts` 不影响克隆音色。

### 11.2 性能建议

- 推荐使用 GPU 运行。0.6B + CUDA Graph（默认）：短句整段约 1.4–2.1s，流式首片约 0.42–0.5s，长文本 RTF_wall 0.53–0.61x（生成快于播放）。
- 0.6B 适合 8GB 显存（完整服务驻留约 3.1–3.5GB）；需要 `instruct` 时切 1.7B（约 3.4GB）。
- 高并发场景建议部署多个 TTS 服务实例，前端做负载均衡。
- 长文本请用 `/synthesize-stream`（边生成边下发 PCM），首片延迟与文本长度无关。
- 听写单词音频建议走**词库缓存**（`/api/v1/dictation/audio`）：命中零生成延迟；大批量词库用 CLI 离线预生成（独立进程，不占用在线 GPU 资源）。
- 服务内后台预生成/重生成任务与在线请求**共用模型锁**（串行排队），大批量任务请用 CLI 而非管理页批量触发。

### 11.3 网络与代理

服务端 `main.py` 默认配置了 SSL 验证禁用（内网/代理环境），生产环境建议配置正确的 CA 证书：

```python
# 恢复 SSL 验证（生产环境）
# os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '0'
```

### 11.4 项目文件结构

```
MemoryServerTTS/
├── main.py                         # 启动入口（支持 RELOAD 环境变量控制热重载）
├── requirements.txt                # Python 依赖
├── Dockerfile                      # Docker 构建文件
├── config/                         # 模块配置（tts.yaml / ocr.yaml）
├── start_server.bat / start_server.sh  # 一键启动脚本
├── README.md                       # 项目 README
├── src/
│   ├── server.py                   # FastAPI 主服务（路由挂载 + 生命周期 + 事件循环监控）
│   ├── common/                     # base_config.py / logging.py
│   ├── tts/                        # Qwen3-TTS（config / model_loader / router / verifier）
│   ├── asr/                        # Faster-Whisper（model_loader / router）
│   ├── pronunciation/              # 发音评价（evaluator / phoneme_evaluator / g2p_engine / router）
│   ├── ocr/                        # PaddleOCR（config / engine / router）
│   ├── dictation/                  # 🔥 词库缓存（cache / generator / spec / router / pregenerate CLI）
│   └── dashboard/                  # /admin 管理后台（templates/index.html）
├── models/
│   ├── qwen-0.6b/                  # Qwen3-TTS 0.6B CustomVoice（默认，对话朗读，不支持 instruct）
│   └── qwen-1.7b/                  # Qwen3-TTS 1.7B CustomVoice（instruct 场景）
├── tests/                          # 单元测试（test_tts_verifier / test_dictation_cache / test_tts_model_loader ...）
├── tts-audio/                      # 流式/合成输出音频（/tts-audio 静态挂载）
├── word-cache/                     # 🔥 词库缓存（运行时生成，/api/v1/dictation 使用）
├── voices/                         # 音色克隆数据目录
└── docs/
    ├── API_DOCUMENTATION.md        # 本文件
    ├── CONSTRAINTS.md              # 🔥 约束与约定文档（修改代码前必读）
    ├── PROJECT_DOCUMENTATION.md    # 项目完整技术文档
    ├── OCR_INTEGRATION.md
    └── TROUBLESHOOTING_SPRINGBOOT.md  # SpringBoot 接入排错指南
```

---

> **文档版本**：v1.2.0  
> **最后更新**：2026-05-24  
> **如有问题**，请检查服务端日志或调用 `/api/v1/health` 确认服务状态。
