import os
import torch
from faster_whisper import WhisperModel
from src.common.logging import get_logger

_logger = get_logger("ASR")

# Whisper 的中文输出经常是繁体（base 模型尤甚）。统一转简体，避免：
#   - ASR 页面输出繁体
#   - ICL 克隆的 ref_text 与目标简体文本字面不一致（影响文本-语音对齐）
try:
    from zhconv import convert as _zh_convert
except ImportError:  # 缺库时静默降级，不影响转写
    _zh_convert = None


def to_simplified(text: str) -> str:
    """繁体 → 简体（仅中文场景调用；zhconv 未安装时原样返回）。"""
    if not text or _zh_convert is None:
        return text
    try:
        return _zh_convert(text, "zh-cn")
    except Exception:  # noqa: BLE001
        return text


class ASRModelManager:
    """Faster Whisper模型管理器，支持音频转录"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        """加载Faster Whisper模型"""
        model_size = os.environ.get("WHISPER_MODEL_SIZE", "base")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"

        _logger.info(f"加载 Faster-Whisper: {model_size} on {device} (compute={compute_type})")

        try:
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
            )
            _logger.success(f"模型加载成功: {model_size}")
        except Exception as e:
            raise RuntimeError(f"Faster Whisper模型加载失败: {e}")

    def transcribe(self, audio_path: str, language: str = "", 
                   task: str = "transcribe", beam_size: int = 5,
                   word_timestamps: bool = False,
                   initial_prompt: str | None = None):
        """
        转录音频文件
        
        Args:
            audio_path: 音频文件路径
            language: 语言代码 (如 'en', 'zh', 'ja')，None则自动检测
            task: 任务类型 ('transcribe' 或 'translate')
            beam_size: 束搜索大小
            word_timestamps: 是否返回单词级时间戳
            initial_prompt: 初始提示，可引导简体输出/提供领域词
                           （中文场景未指定时自动加简体引导）
            
        Returns:
            dict: 包含转录文本、语言、置信度等信息
        """
        try:
            # Faster-Whisper 不接受空字符串作为 language，转为 None 让其自动检测
            lang = language if language else None
            # 中文明确指定时，默认用简体提示引导（Whisper 不加引导常输出繁体）
            if lang and str(lang).lower().startswith("zh") and not initial_prompt:
                initial_prompt = "以下是简体中文的普通话内容。"
            segments, info = self.model.transcribe(
                audio_path,
                language=lang,
                task=task,
                beam_size=beam_size,
                word_timestamps=word_timestamps,
                initial_prompt=initial_prompt,
            )

            result = {
                "text": "",
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": getattr(info, "duration", None),
                "avg_logprob": None,
                "segments": [],
            }

            for segment in segments:
                segment_dict = {
                    "id": segment.id,
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text,
                    "confidence": segment.avg_logprob,
                }
                
                if word_timestamps and segment.words is not None:
                    segment_dict["words"] = [
                        {
                            "word": word.word,
                            "start": word.start,
                            "end": word.end,
                            "probability": word.probability,
                        }
                        for word in segment.words
                    ]
                
                result["segments"].append(segment_dict)
                result["text"] += segment.text + " "

            result["text"] = result["text"].strip()
            # 中文统一转简体：Whisper 常输出繁体，而业务侧（听写/克隆）用简体。
            # 繁简字形不同会影响 ICL 的文本-语音对齐，必须在转写出口统一。
            if str(result.get("language") or "").lower().startswith("zh"):
                result["text"] = to_simplified(result["text"])
                for seg in result["segments"]:
                    seg["text"] = to_simplified(seg["text"])
                    for w in seg.get("words") or []:
                        w["word"] = to_simplified(w["word"])
            # 平均对数概率（各 segment 均值），供 TTS 校验闭环做置信度门槛
            confs = [s.get("confidence") for s in result["segments"] if s.get("confidence") is not None]
            if confs:
                result["avg_logprob"] = sum(confs) / len(confs)
            return result

        except Exception as e:
            raise RuntimeError(f"音频转录失败: {e}")

    def get_supported_models(self):
        """获取支持的模型列表"""
        return [
            "tiny", "base", "small", "medium", "large-v1", 
            "large-v2", "large-v3", "distil-large-v2"
        ]