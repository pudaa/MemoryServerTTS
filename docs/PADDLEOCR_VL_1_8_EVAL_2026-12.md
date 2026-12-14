# PaddleOCR-VL-1.8 评估：水滴Memory 的 OCR 板块要不要升级、怎么升

> 调研日期：2026-12-14 ｜ 范围：Memory（Android）+ MemoryServer（Spring Boot）+ MemoryServerTTS（FastAPI）OCR 链路 ｜ 本文只做判断与路线，不含任何代码改动。

## 0. 一句话结论

**可以升级，但不建议这轮把主链路换成 PaddleOCR-VL-1.8。**

它是"文档版面解析"模型，公开基准里没有任何手写专项指标；而我们的两个场景（手写作文、手写听写答案）恰恰是手写。能立刻拿到确定收益的是「PP-OCRv6 升 medium 档 + 通专用听写链路 + 建指标闭环」；PaddleOCR-VL-1.8 适合作为**作文整页**的第二引擎候选，先用免费云额度花钱最少地验一次，再由数据决定是否本地部署。

## 1. 现状盘点（代码事实）

调用链：

```text
Memory(Android) 拍照 + 裁剪（最长边 1280 / JPEG 85）
  ├ 作文：POST /composition/extractText
  └ 听写：同一个 /composition/extractText（客户端自己过滤 headWord、取首个候选）
        ↓
MemoryServer：CompositionServiceImpl
  ├ 主路：RemoteOcrClient → MemoryServerTTS POST /api/v1/ocr/scan（超时 15s，失败降级）
  └ 兜底：Tesseract 5.11(tess4j) + OcrPreprocessUtil 五步预处理（灰度→中值滤波→deskew→CLAHE→Otsu）
        ↓
MemoryServerTTS：OCREngine
  PaddleOCR 3.7.0 + PP-OCRv6 **small**，onnxruntime-gpu(CUDA 12)
  essay 预设 = doc orientation + unwarping；约 450ms/张；文档标称英文 96.9%
```

环境硬约束：

| 项 | 值 | 影响 |
|---|---|---|
| 系统 / Python | Windows 11 / conda `memory-tts` Python 3.12.13 | 与 Linux 部署文档有差异 |
| torch | 2.7.0+cu128 | 不能随便换 |
| transformers | **4.57.3（被 qwen-tts 钉死）** | VL 官方 Transformers 路径要求 5.25.0 → 直接冲突 |
| onnxruntime-gpu | 1.21.0（<1.27） | 升 1.27 需 CUDA 13，会打断 OCR |
| 显卡 | RTX 4060 Laptop **8GB** | 整服务实测峰值 3532 MiB / 8188 MiB |
| 服务开关 | services.yaml 可按模块关服务腾显存 | 已有做实验的抓手 |

**先修这三件"非模型"的事，比换模型更值：**

1. **听写专用链路闲置**：服务端已有 `/composition/extractDictation`（水平线切行 + 右侧约 28% 书写框 ROI + 词典纠偏），但 Android 客户端实际调的是通用 `/composition/extractText`，靠客户端过滤提示词取首个候选。
2. **场景判定靠文件大小**：`/extractText` 用"<200KB 视为听写"的启发式分流，与内容无关，换机型/换压缩率就会误判。
3. **词典纠偏可能虚高评分**：纠偏规则（编辑距离 ≤2 且首字母一致 → 校正到目标词）会把学生的错拼"修"成正确答案；`corrected` 字段有标记，但评分链路没有区分。
4. 附带：`docs/midterm_report.md` 4.3.3 仍写"OCR 使用 Tesseract 5.11 + OpenCV 五步预处理"，与代码（远程 PaddleOCR 为主链路）已脱节。

## 2. PaddleOCR-VL-1.8 是什么（事实 + 来源）

- **2026-12-03** 随 PaddleOCR 3.8.0 发布并成为默认产线；**Apache-2.0**；技术报告 arXiv:2612.04209。
- 两阶段：**PP-DocLayoutV4**（HGNetV2 + RT-DETR，一次前向同时出类别、四边形框、阅读顺序、页面形变 roll/shear/perspective）+ **0.9B VLM**（NaViT 视觉编码器 + ERNIE-4.5-0.3B），逐 block 输出 Markdown / HTML 表格 / LaTeX。
- 官方指标（均为百度自报）：OmniDocBench v1.6 **97.44**（开启形变校正；1.6 为 96.34，第三方榜第 9）、Real5-OmniDocBench 94.67、Wild-OmniDocBench 91.18、MDPBench 91.02、CHAOS-Bench（忠实转写）31.41、生僻字 1−CER 98.91%、单 A100 **4.34 页/秒**（≈230ms/页）。
- 真正的新东西：**拍摄/变形页的版面定位与阅读顺序**（Real5 的倾斜、弯折、屏摄子项都在 91 分以上），以及长尾字（生僻字、8 种少数民族文字）、复杂表格与公式。
- **没有手写专项指标**：OmniDocBench 只把手写笔记作为 10 类文档之一、把 formula_type=handwriting 当属性，未公布手写占比，也没有手写专项分数。

一句话：**它解决"文档拍歪了"，不解决"字写歪了"。**

## 3. 逐场景判断

### 3.1 作文拍照批改（手写整页）

- 潜在收益：版面切分与阅读顺序更稳、段落还原更好；形变校正对斜拍/弯折页有用。
- 主要风险：
  1. **手写不是它的训练目标**。第三方手写基准 OmniHandwritingOCR（CIKM 2026，arXiv:2608.18586）中 PaddleOCR-VL 综合 60.85，Qwen3-VL-8B 72.16、Qwen2.5-VL-72B 69.76、Nanonets-OCR2-3B 65.46、DeepSeek-OCR 61.25。注意：该评测主要跑 VL v1 代，不能直接等同 1.8，但足以说明"VL 系列不是手写强项"。
  2. **会改写学生的错误**。CHAOS-Bench（忠实转写故意写错的字词）只有 31.41 分，说明生成式解码倾向于"改顺"。而作文批改的价值恰恰是抓拼写/语法错误——现网 Tesseract 专门关掉词典纠错（`load_system_dawg=F`）就是为了保真。
  3. **幻觉与重复输出**有实锤：官方 issue #16710、HF discussion #73；官方文档明确"只把整页丢给 VLM、不跑完整版面流程，不等于 PaddleOCR-VL，会出现大量幻觉文本"。
- 结论：收益存在但**没打在痛点上**，风险恰好落在"评分有效性"上。可作候选，不宜直接替换。

### 3.2 听写答案拍照（印刷单 + 手写单词）

- 场景特征：单行/小块、目标词表已知、要判对错。
- VL 适配度：**低**。官方明确单裁小块送 VLM 属"非完整流程"，不保证精度；而听写要的是稳定逐词结果 + 与目标词比对，VL 的自由 Markdown 反而增加解析不确定性。
- 现网更该做的：medium 档（官方内部基准 手写 EN 61.1% → 67.8%）、模板 ROI（听写单是服务端 PDF 导出，行列坐标本就知道）、纠偏策略可解释化。
- 结论：**不需要 VL**。

### 3.3 如果目标是"手写英文"质变

- 本地 8GB 放不下 8B 级 VLM，还要与 TTS/ASR 共存。
- 云端两条现实路径，都比"本地塞 VL-1.8"更可能真正解决手写：
  - 百度「手写作文识别（多模态）」：**0.3 元/次**，个人免费 200 次，教育场景专用。
  - 通义 Qwen3-VL-Plus：约 **$0.2–0.3/百万输入 token**，单页成本不到 1 分钱，手写基准领先。

## 4. 部署可行性（如果真要上 VL-1.8）

| 路线 | Windows 原生 | 代价 | 与现网冲突 |
|---|---|---|---|
| PaddlePaddle + PaddleOCRVL | 是（pip paddlepaddle-gpu 3.2.1 cu126） | 新增整套 paddle 运行时；CPU 回退慢 | numpy/onnxruntime 可能互相牵制 |
| vLLM / SGLang / FastDeploy | **否**，官方要求 Docker | Docker Desktop + WSL2 GPU 直通，另立一套栈 | 与现有 conda 环境割裂 |
| HF Transformers | 是 | 官方测试版本 **transformers 5.25.0** | **与钉死的 4.57.3 直接冲突，必须独立 env** |
| GGUF + llama.cpp | 是 | 只有 VLM 部分，版面模型仍需 paddle | 仍需 paddle 跑 PP-DocLayoutV4 |
| 百度云 API | 是 | **0.05 元/页**，个人免费 200 页 | 数据出网、依赖联网 |

显存：0.9B BF16 约 1.8GB，加 PP-DocLayoutV4 与激活；官方不给最低显存，唯一参考是 12GB 的 RTX 3060 配 0.7 利用率。现网已占 3.5GB/8GB，**没有任何公开数据能证明共存可行，只能自己实测**。

## 5. 三方案对比与推荐

| 方案 | 收益 | 成本 / 风险 | 建议 |
|---|---|---|---|
| **A 现状微调**（medium 档 + 修链路 + 埋点） | 手写 EN +6.7pp（官方），听写走专用 ROI，评分更可信 | 1 行配置 + 少量 Java/客户端改动；A100 延迟 0.25→0.29s（+16%） | **先做（P0）** |
| **B 云 API 验证 VL**（文档解析 200 页免费 / 手写作文识别 200 次免费） | 用自家样张拿到"是否值得迁移"的硬数据，零部署 | 几天可完成，成本几乎为 0；数据出网 | **紧接着做（P1）** |
| **C 本地部署 VL-1.8 第二引擎** | 若 B 通过：作文走 VL、听写不变，架构最干净 | 独立 env/子服务、显存吃紧、维护两套栈 | **B 通过后才立项（P2）** |

推荐 **A → B →（数据支持才）C**。**"升级 OCR 板块"不等于"换一个更大的模型"**；这一轮最该升级的是场景化流程与可度量性。

## 6. 建议的验证实验（可直接照做）

- **先导实测（2026-12-14，已落地 P0）**：本机 RTX 4060 Laptop 8G、合成印刷页、预热后 3 次均值——
  PP-OCRv6 small 334ms / 置信 0.986，medium 483ms / 置信 0.9997（约 +44% 延迟，高于官方 A100 的 +16%，
  小图固定开销占比更大）。medium 模型本机已缓存，无需下载。**手写样张的差异仍需下列实验确认**，
  脚本：`bench/ocr_tier_bench.py`。
- 样张：20–30 张真实手写，覆盖 工整/潦草、有/无横线、平拍/斜拍、阴影/暗光、铅笔/中性笔；人工标注真值转写。
- 对照组：① 现网 small ② medium ③ 百度手写作文识别 ④ 百度文档解析（VL-1.8）⑤ 可选 Qwen3-VL-Plus。
- 指标：
  - 字符错误率 CER / 词错误率 WER（作文）
  - 单词级 Top1 准确率（听写）
  - **忠实性**：学生原始拼写被保留的比例（错拼被"自动改对"= 失败）
  - 产品指标：耗时 P50/P95、用户修改字符比例、重拍率
- 通过标准（建议）：作文 CER 相对现网降 ≥30%，忠实性不低于现网，单页 ≤3s（本地）/ ≤2s（云），成本可接受。
- 注意：样本量小，结论只用于"是否继续投入"，不要当统计结论写进论文。

## 7. 对论文的影响（需要同步）

- 4.3.3 与 8.4 仍写 Tesseract 单引擎，与代码不符；建议改写为"多引擎分级降级：PP-OCRv6(远程) → Tesseract(本地兜底)"，并补一张链路图。
- 若采纳 A，可写"模型档位与场景适配"（medium 对长尾/手写的收益）。
- 若 B/C 落地，可写"文档解析 VLM 的适用边界"（手写 vs 版面）。"选型有依据、有反例"比"用了最新模型"更能回答答辩追问。
- 升级后凡引用识别率，必须标注口径（印刷 / 手写），否则"96.9%"很容易被质疑。

## 8. 待核实 / 风险清单

1. PaddleOCR-VL-1.8 在英文手写上的实测（目前只有 v1 代第三方数据）。
2. 8GB 显存与 TTS+ASR 共存的真实余量。
3. 百度云 API 的 QPS、图片大小限制、数据留存条款。
4. paddleocr 3.7 → 3.8 对 onnxruntime 后端的影响（需克隆环境验证，勿在原 env 直接升）。

---

## 事实来源

- PaddleOCR 3.8.0 发布（2026-12-03）：https://github.com/PaddlePaddle/PaddleOCR/releases/tag/v3.8.0
- 模型卡（Apache-2.0、参数量、指标、Transformers 用法）：https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8
- 百度云发布记录：文档解析原地升级到 1.8（2026-12-03）：https://cloud.baidu.cn/doc/OCR/s/zk3h7xw5e
- 部署与硬件矩阵（含 Windows/vLLM 说明、Docker 镜像）：https://paddleocr.dev/zh/paddleocr-vl
- OmniDocBench 榜单：https://github.com/opendatalab/OmniDocBench
- 手写第三方基准 OmniHandwritingOCR：https://arxiv.org/abs/2608.18586
- 价格：文档解析 0.05 元/页 https://ai.baidu.com/ai-doc/OCR/tlrzzplc1 ｜ 手写作文识别 0.3 元/次 https://cloud.baidu.cn/doc/OCR/s/Ek3h7xvq7 ｜ Qwen3-VL-Plus https://help.aliyun.com/zh/model-studio/qwen3-vl-plus
- 本地现状：`MemoryServerTTS/config/ocr.yaml`、`docs/OCR_INTEGRATION.md`、`docs/API_DOCUMENTATION.md`、`MemoryServer/src/main/java/.../CompositionServiceImpl.java`、`.../DictationOcrServiceImpl.java`、`Memory/docs/features/{composition,dictation}.md`
