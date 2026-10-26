"""ASR 中文繁转简的单元测试（不加载模型）。"""
import unittest

from src.asr.model_loader import to_simplified


class TestSimplified(unittest.TestCase):
    def test_common_traditional(self):
        self.assertEqual(to_simplified("我們再來看一下第三個"), "我们再来看一下第三个")

    def test_mixed_text(self):
        self.assertEqual(
            to_simplified("這是簡體與繁體 mixed 混排"),
            "这是简体与繁体 mixed 混排",
        )

    def test_empty_and_none(self):
        self.assertEqual(to_simplified(""), "")
        self.assertEqual(to_simplified(None), None)

    def test_simplified_unchanged(self):
        text = "同学们好，今天我们来学习教育学的基本概念。"
        self.assertEqual(to_simplified(text), text)


if __name__ == "__main__":
    unittest.main()
